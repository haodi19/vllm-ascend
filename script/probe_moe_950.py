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
    return ["numactl", f"--membind={numa}", "--physcpubind=" + ",".join(map(str, cpus)), str(executable)]


def sdk_paths():
    compiler = shutil.which("bisheng")
    roots = []
    if os.environ.get("ASCEND_HOME_PATH"):
        roots.append(Path(os.environ["ASCEND_HOME_PATH"]))
    if compiler:
        roots.extend(Path(compiler).resolve().parents)
    roots.extend([Path("/usr/local/Ascend/cann-9.1.0"), Path("/usr/local/Ascend/ascend-toolkit/latest")])
    for root in roots:
        for sdk in (root, root / f"{platform.machine()}-linux"):
            if (sdk / "include/hccl/hccl_rank_graph.h").is_file() and any(
                (sdk / "lib64" / lib).is_file() for lib in ("libhccl.so", "libhcomm.so")
            ):
                return sdk / "include", sdk / "lib64"
    return None


def check_links(build, npu, peer, numa, cpus):
    env = selection(npu, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), peer)
    paths = sdk_paths()
    if not paths:
        print("CCU_LINKS INCONCLUSIVE 找不到 hccl_rank_graph.h 或可用的 HCCL/HCOMM 库。")
        return False
    inc, lib = paths
    print(f"CCU_LINKS physical_npu={npu},{peer} headers={inc} libs={lib}", flush=True)
    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        f"-I{inc}",
        f"-I{inc / 'hccl'}",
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
    query = (inc / "hccl/hccl_ccu_res.h").is_file()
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


def test_kernel(build, npu, numa, cpus):
    env = selection(npu, os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    print(f"AICPU_CHECK physical_npu={npu} logical=0 NUMA={numa} CPU={cpus}", flush=True)
    for cmd in (
        ["cmake", "-S", str(SOURCE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", str(build), "-j2"],
    ):
        rc, out = execute(cmd, 90, cwd=build, env=env)
        if rc:
            print("AICPU_BUILD UNAVAILABLE", rc, out[-MAX_MESSAGE:])
            return False
    cmd = bound_command(build / "probe", numa, cpus)
    rc, out = execute(cmd, 45, cwd=build, env=env)
    markers = {s.strip() for s in out.splitlines() if s.startswith("AICPU_")}
    print(out[-MAX_MESSAGE:].strip())
    print("AICPU_EXIT", rc)
    return rc == 0 and {"AICPU_EAGER PASS", "AICPU_GRAPH PASS"} <= markers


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
    print("优化二 · 核对历史时延及当前链路。950 功能验证只检查跨流传递与图重放，不测模型性能。")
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
    rc, board = execute(["npu-smi", "info", "-i", str(args.npu), "-c", "0", "-t", "board"], 10)
    for address in sorted(set(PCI_ADDRESS.findall(board))) if not rc else []:
        print("npu-smi board", args.npu, "chip 0", address)
        show_path(address if address.count(":") == 2 else "0000:" + address)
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
