# SPDX-License-Identifier: Apache-2.0
"""Check the real 950 stream path and inspect saved Guard runs. No model or profiler."""

import argparse
import ctypes as ct
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from audit_guard_history import report
from audit_native_window import PCI_ADDRESS
from moe_host_affinity import resolve_host_cpus
from moe_numa_exec import launch_prefix

SOURCE = Path(__file__).resolve().parent / "ascend950_probe"
ROOT = SOURCE.parents[1]
PCI_DEVICES = Path("/sys/bus/pci/devices")
LINK_FIELDS = ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width", "numa_node")
# aclrtDevAttr and ACL_RT_DEVS_TOPOLOGY_* from the runtime C API.
AICPU_CORE_NUM = 1
TOPOLOGY = {1: "HCCS", 2: "PIX", 8: "PHB", 16: "SYS", 32: "SIO", 64: "HCCS_SW"}
CCU_SYMBOLS = ("HcommCcuKernelRegister", "HcommCcuKernelLaunch")
MAX_MESSAGE = 2400


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "?"


def pci_hops(address, base=PCI_DEVICES):
    if not PCI_ADDRESS.fullmatch(address):
        return
    name = address.lower() if address.count(":") == 2 else "0000:" + address.lower()
    path = (base / name).resolve()
    for hop in (path, *path.parents):
        if PCI_ADDRESS.fullmatch(hop.name):
            yield hop.name, {key: read(hop / key) for key in LINK_FIELDS}


def link_rate(speed, width):
    """Single-direction coding ceiling in decimal GB/s for Gen1..5, before protocol overhead."""
    try:
        rate, unit, *_ = speed.split()
        rate, lanes = float(rate), int(width)
    except ValueError:
        return None
    if unit != "GT/s" or rate not in (2.5, 5, 8, 16, 32) or lanes not in (1, 2, 4, 8, 12, 16, 32):
        return None
    return lanes * rate * (0.8 if rate < 8 else 128 / 130) / 8


def show_path(address):
    rates = []
    for name, fields in pci_hops(address):
        speed, width, max_speed, max_width, node = (fields[k] for k in LINK_FIELDS)
        current = link_rate(speed, width)
        if current is not None:
            rates.append(current)
        print(f"PCI {name} NUMA={node} current={speed} x{width} max={max_speed} x{max_width}")
    if rates:
        print(f"可见链路最低单向编码上限 {min(rates):.2f} GB/s，当前快照，未测 H2D。")


def bus_id(acl, device):
    if not hasattr(acl, "aclrtDeviceGetPCIBusId"):
        return None
    buf = ct.create_string_buffer(64)
    rc = acl.aclrtDeviceGetPCIBusId(device, buf, len(buf))
    return buf.value.decode("ascii", errors="replace") if not rc else None


def acl_inventory():
    """Query visible devices without enabling peer access or establishing a communicator."""
    acl = ct.CDLL("libascendcl.so")
    rc = acl.aclInit(None)
    if rc:
        raise RuntimeError(f"aclInit={rc}")
    try:
        count = ct.c_uint32()
        rc = acl.aclrtGetDeviceCount(ct.byref(count))
        if rc or not count.value:
            raise RuntimeError(f"device count={count.value} rc={rc}")
        if hasattr(acl, "aclrtGetSocName"):
            acl.aclrtGetSocName.restype = ct.c_char_p
            print("ACL soc=", acl.aclrtGetSocName(), "visible=", count.value)
        for device in range(count.value):
            physical = ct.c_int32()
            phy = "?"
            if hasattr(acl, "aclrtGetPhyDevIdByUserDevId") and not acl.aclrtGetPhyDevIdByUserDevId(
                device, ct.byref(physical)
            ):
                phy = physical.value
            cores = ct.c_int64()
            rc = (
                acl.aclrtGetDeviceInfo(device, AICPU_CORE_NUM, ct.byref(cores))
                if hasattr(acl, "aclrtGetDeviceInfo")
                else "?"
            )
            address = bus_id(acl, device)
            print(f"ACL logical={device} physical={phy} AICPU={cores.value if not rc else f'rc={rc}'} BDF={address}")
            if address:
                show_path(address)
            for peer in range(device + 1, count.value):
                bits, access = ct.c_uint64(), ct.c_int32()
                topo = "?"
                if hasattr(acl, "aclrtGetDevicesTopo"):
                    rc = acl.aclrtGetDevicesTopo(device, peer, ct.byref(bits))
                    names = [text for bit, text in TOPOLOGY.items() if bits.value & bit]
                    topo = f"{bits.value:#x} {','.join(names)}" if not rc else f"rc={rc}"
                rc = (
                    acl.aclrtDeviceCanAccessPeer(ct.byref(access), device, peer)
                    if hasattr(acl, "aclrtDeviceCanAccessPeer")
                    else "?"
                )
                print(f"ACL logical {device}->{peer} topo={topo} peer={access.value if not rc else f'rc={rc}'}")
    finally:
        acl.aclFinalize()
    for library in ("libhcomm.so", "libhccl.so"):
        try:
            handle = ct.CDLL(library)
        except OSError:
            print(library, "not loaded")
            continue
        print(library, {key: hasattr(handle, key) for key in CCU_SYMBOLS})


def execute(cmd, seconds, *, env=None, cwd=None):
    """Bound a single process group, including compiler children, on Linux."""
    try:
        process = subprocess.Popen(
            cmd,
            start_new_session=True,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except OSError as exc:
        return -1, str(exc)
    try:
        return_output, _ = process.communicate(timeout=seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return_output, _ = process.communicate()
        if isinstance(exc, KeyboardInterrupt):
            raise
        return -1, f"{return_output}\nTIMEOUT {seconds}s"
    return process.returncode, return_output


def selection(npu, inherited, peer=None):
    if npu < 0 or (peer is not None and (peer < 0 or peer == npu)):
        raise ValueError("NPU IDs must be distinct and nonnegative")
    devices = [str(npu)] if peer is None else [str(npu), str(peer)]
    if inherited is not None and not set(devices).issubset(x.strip() for x in inherited.split(",")):
        raise ValueError(f"NPU {devices} outside inherited visibility {inherited!r}")
    return dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(devices))


def bound_command(executable, numa, cpus):
    return [*launch_prefix(numa, cpus, functional=True), str(executable)]


def sdk_layouts(env):
    """Keep a toolkit's top-level and architecture-specific files together."""
    keys = ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_CANN_PACKAGE_PATH")
    roots = [Path(env[key]) for key in keys if env.get(key)]
    compiler = shutil.which("bisheng", path=env.get("PATH"))
    if compiler:
        roots.extend(p for p in Path(compiler).resolve().parents if (p / "include/acl/acl.h").is_file())
    base = Path("/usr/local/Ascend")
    roots.extend((base / "cann", base / "cann-9.1.0", base / "ascend-toolkit/latest"))
    roots.extend(sorted(base.glob("cann-9.1.*"), reverse=True))
    arch = f"{platform.machine()}-linux"
    seen = set()
    for root in roots:
        if root.name == arch:
            root = root.parent
        if root.is_dir() and root.resolve() not in seen:
            seen.add(root.resolve())
            yield (root, root / arch)


def sdk_paths():
    for layout in sdk_layouts(os.environ):
        inc = next((p / "include" for p in layout if (p / "include/hccl/hccl_rank_graph.h").is_file()), None)
        lib = next(
            (
                p / "lib64"
                for p in layout
                if any((p / "lib64" / name).is_file() for name in ("libhccl.so", "libhcomm.so"))
            ),
            None,
        )
        if inc and lib:
            return inc, lib
    return None


def ccu_includes(inc, lib):
    """hccl_ccu_res.h includes ccu_types.h without its installation subdirectory."""
    root = inc.parent
    arch = f"{platform.machine()}-linux"
    root = root.parent if root.name == arch else root
    includes = [inc, lib.parent / "include", root / "include", root / arch / "include"]
    paths = []
    for parent in dict.fromkeys(includes):
        for child in ("", "hccl", "hcomm", "hcomm/ccu", "hccl/ccu", "ccu"):
            path = parent / child
            if path.is_dir():
                paths.append(path)
    if not any((p / "ccu_types.h").is_file() for p in paths):
        for parent in dict.fromkeys(includes):
            for header in parent.glob("*/**/ccu_types.h"):
                if header.is_file() and header.parent not in paths:
                    paths.append(header.parent)
    return paths


def check_links(build, npu, peer, numa, cpus):
    env = selection(npu, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), peer)
    paths = sdk_paths()
    if not paths:
        print("CCU_LINKS INCONCLUSIVE 找不到 hccl_rank_graph.h 或可用的 HCCL/HCOMM 库。")
        return False
    inc, lib = paths
    print(f"CCU_LINKS physical_npu={npu},{peer} headers={inc} libs={lib}", flush=True)
    includes = ccu_includes(inc, lib)
    query = any((path / "hccl/hccl_ccu_res.h").is_file() for path in includes)
    if query:
        types = next((path / "ccu_types.h" for path in includes if (path / "ccu_types.h").is_file()), None)
        print("CCU_INSTANCE ccu_types.h", types or "未在 HCOMM 开发头文件中找到，尝试编译器默认搜索路径。")
    else:
        print("CCU_INSTANCE SKIP 缺少 hccl/hccl_ccu_res.h，仅查询链路。")
    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        *(f"-I{path}" for path in includes),
        f"-L{lib}",
        f"-Wl,-rpath,{lib}",
        str(SOURCE / "ccu_links.cpp"),
        "-Wl,--no-as-needed",
    ]
    for library in ("hccl", "hcomm"):
        if (lib / f"lib{library}.so").is_file():
            cmd.append(f"-l{library}")
    binary = build / "ccu_links"
    cmd.extend(["-lascendcl", "-o", str(binary)])
    rc, out = execute([*cmd, "-DPROBE_CCU_INSTANCE"] if query else cmd, 60, cwd=build, env=env)
    if rc and query:
        print("CCU_INSTANCE BUILD_UNAVAILABLE", rc, out[-MAX_MESSAGE:])
        rc, out = execute(cmd, 60, cwd=build, env=env)
    if rc:
        print("CCU_LINKS BUILD_UNAVAILABLE", rc, out[-MAX_MESSAGE:])
        return False
    rc, out = execute(bound_command(binary, numa, cpus), 60, cwd=build, env=env)
    for line in out[:-MAX_MESSAGE].splitlines():
        if line.startswith("CCU_INSTANCE "):
            print(line)
    print(out[-MAX_MESSAGE:].strip())
    print("HCCL_EXIT", rc, "查询两卡链路和可用的实例接口，未执行 CCU Read。")
    return rc == 0 and any(
        line in ("CCU_LINKS BIDIRECTIONAL_CANDIDATE", "CCU_LINKS NO_BIDIRECTIONAL_CANDIDATE")
        for line in out.splitlines()
    )


def cmake_config_dirs(layout, env):
    """Handle both packages in cmake/asc and separate lib64/cmake/<name> layouts."""
    dirs = {}
    names = {
        "ASCConfig.cmake": "ASC",
        "asc-config.cmake": "ASC",
        "AICPUConfig.cmake": "AICPU",
        "aicpu-config.cmake": "AICPU",
    }
    for filename, name in names.items():
        explicit = env.get(f"{name}_DIR")
        if explicit and (Path(explicit) / filename).is_file():
            dirs[name] = Path(explicit)
    # Search only development directories. Do not traverse OPP, model data or user home.
    roots = (
        "lib64/cmake",
        "cmake",
        "lib/cmake",
        "share/cmake",
        "asc/cmake",
        "asc/lib64/cmake",
        "ascendc/cmake",
        "ascendc/lib64/cmake",
        "compiler/lib64/cmake",
        "compiler/latest/lib64/cmake",
        "compiler/tikcpp",
        "tools/tikcpp",
        "ascendc_devkit",
        "asc-devkit",
        "compiler/cmake",
        "ccec_compiler/lib/cmake",
    )
    for sdk in layout:
        for rel in roots:
            for directory, children, files in os.walk(sdk / rel):
                path = Path(directory)
                # CANN packages can be symlinked into lib64/cmake. Do not follow
                # arbitrary directory symlinks recursively.
                aliases = [path / c for c in children if c.lower() in ("asc", "aicpu") and (path / c).is_symlink()]
                for filename, name in names.items():
                    if filename in files:
                        dirs.setdefault(name, path)
                    for alias in aliases:
                        if (alias / filename).is_file():
                            dirs.setdefault(name, alias)
                if len(dirs) == 2:
                    return dirs
    return dirs


def first_file(layout, *paths):
    return next((p / name for p in layout for name in paths if (p / name).is_file()), None)


def kernel_toolchain(env):
    """Select one SDK, never pair an ASC package with a different release's AICPU package."""
    layout = next(sdk_layouts(env), ())
    packages = cmake_config_dirs(layout, env)
    if layout:
        env.setdefault("ASCEND_HOME_PATH", str(layout[0]))
        print("AICPU_SDK", layout[0])
    compiler = first_file(
        layout, "bin/bisheng", "ccec_compiler/bin/bisheng", "compiler/ccec_compiler/bin/bisheng", "compiler/bin/bisheng"
    )
    if compiler:
        env["PATH"] = str(compiler.parent) + os.pathsep + env.get("PATH", "")
    for name in ("ASC", "AICPU"):
        print(f"AICPU_SDK {name}_DIR", packages.get(name, f"未定位 {name}Config.cmake，尝试 CMake 默认搜索。"))
    return layout, [f"-D{name}_DIR={path}" for name, path in packages.items()]


def build_with_bisheng(build, layout, env):
    """CANN 9.1's documented standalone build when the CMake packages are unavailable."""
    compiler = shutil.which("bisheng", path=env.get("PATH"))
    header = first_file(
        layout,
        "include/ascendc/aicpu_api/aicpu_api.h",
        "asc/include/aicpu_api/aicpu_api.h",
        "include/aicpu_api/aicpu_api.h",
    )
    archive = first_file(layout, "lib64/device/lib64/libaicpu_api.a", "lib64/device/libaicpu_api.a")
    acl = first_file(layout, "include/acl/acl.h")
    missing = [
        name
        for name, path in (
            ("bisheng", compiler),
            ("aicpu_api.h", header),
            ("libaicpu_api.a", archive),
            ("acl/acl.h", acl),
        )
        if not path
    ]
    if missing:
        print("AICPU_BUILD UNAVAILABLE 未找到 CANN 编译组件", ", ".join(missing))
        return False
    print("AICPU_BUILD BiSheng", compiler, header, archive, flush=True)
    for cmd in (
        [
            compiler,
            "-O2",
            str(SOURCE / "missing.aicpu"),
            f"--cce-aicpu-L{archive.parent}",
            "--cce-aicpu-laicpu_api",
            f"-I{header.parent}",
            "-c",
            "-o",
            "missing.o",
        ],
        [compiler, "--npu-arch=dav-3510", f"-I{acl.parent.parent}", str(SOURCE / "main.asc"), "-c", "-o", "main.o"],
        [compiler, "missing.o", "main.o", "-o", "probe"],
    ):
        rc, out = execute(cmd, 90, cwd=build, env=env)
        if rc:
            print("AICPU_BUILD BiSheng FAILED", rc, out[-MAX_MESSAGE:])
            return False
    return True


def test_kernel(build, npu, numa, cpus):
    env = selection(npu, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    print(f"AICPU_CHECK physical_npu={npu} logical=0 NUMA={numa} CPU={cpus}", flush=True)
    layout, options = kernel_toolchain(env)
    for cmd in (
        ["cmake", "-S", str(SOURCE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", *options],
        ["cmake", "--build", str(build), "-j2"],
    ):
        rc, out = execute(cmd, 90, cwd=build, env=env)
        if rc:
            print("AICPU_BUILD CMake FAILED", rc, out[-MAX_MESSAGE:])
            if not build_with_bisheng(build, layout, env):
                return False
            break
    cmd = bound_command(build / "probe", numa, cpus)
    rc, out = execute(cmd, 45, cwd=build, env=env)
    markers = {s.strip() for s in out.splitlines() if s.startswith("AICPU_")}
    print(out[-MAX_MESSAGE:].strip())
    print("AICPU_EXIT", rc)
    return rc == 0 and {"AICPU_EAGER PASS", "AICPU_GRAPH PASS"} <= markers


def show_boards(requested):
    # Some 950 drivers lack aclrtDeviceGetPCIBusId. Query board IDs without
    # "-c 0" first, as in the original benchmark hardware snapshot.
    rc, listing = execute(["npu-smi", "info", "-l"], 10)
    devices = set(requested)
    if not rc:
        for line in listing.splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() == "npu id" and value.strip().isdecimal():
                devices.add(int(value.strip()))
    for device in sorted(devices):
        for extra in ([], ["-c", "0"]):
            rc, board = execute(["npu-smi", "info", "-t", "board", "-i", str(device), *extra], 10)
            addresses = set(PCI_ADDRESS.findall(board)) if not rc else set()
            if addresses:
                break
        if not addresses:
            print(f"NPU {device} BOARD_UNAVAILABLE", board[-240:])
        for address in sorted(addresses):
            print(f"NPU {device} board", address)
            show_path(address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, required=True)
    parser.add_argument("--peer", type=int, help="opt in to HCCL link discovery using a second free NPU")
    parser.add_argument("--numa", type=int, required=True)
    parser.add_argument("--host-cpus", default="auto")
    parser.add_argument("--results", type=Path, default=ROOT / "bench_results")
    parser.add_argument("--acl-inventory", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or min(args.npu, args.numa) < 0:
        parser.error("requires Linux and nonnegative NPU and NUMA ids")
    if args.acl_inventory:
        acl_inventory()
        return 0
    try:
        selection(args.npu, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), args.peer)
    except ValueError as exc:
        parser.error(str(exc))
    print("优化二 · 核对原计时和链路。950 功能验证 · 固定 24 槽、BS2 形状的两轮调度及图重放，不测模型性能。")
    report(args.results, args.npu)
    inspect = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        "--acl-inventory",
        "--npu",
        str(args.npu),
        "--numa",
        str(args.numa),
    ]
    rc, out = execute(inspect, 30)
    print(out.strip())
    if rc:
        print("ACL_INVENTORY UNAVAILABLE", rc)
    physical = {int(word[9:]) for word in out.split() if word.startswith("physical=") and word[9:].isdecimal()}
    show_boards(physical | {d for d in (args.npu, args.peer) if d is not None})
    if args.peer is None:
        print("CCU_LINKS SKIP 未指定第二张卡，仅查询可见设备拓扑和库符号。")
    try:
        cpus = resolve_host_cpus(args.host_cpus)
        if cpus is None:
            raise ValueError("two host CPUs required")
        for cpu in cpus:
            nodes = [p.name for p in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")]
            print("CPU", cpu, "nodes", nodes)
        with tempfile.TemporaryDirectory(prefix=".moe950-", dir=ROOT) as tmp:
            passed = test_kernel(Path(tmp), args.npu, args.numa, cpus)
            if args.peer is not None:
                links_ok = check_links(Path(tmp), args.npu, args.peer, args.numa, cpus)
                passed = passed and links_ok
    except (OSError, ValueError) as exc:
        print("PROBE UNAVAILABLE", exc)
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
