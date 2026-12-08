# SPDX-License-Identifier: Apache-2.0
"""Run the November 25 shared-scale native implementation in an isolated checkout."""

import argparse
import importlib.util
import json
import os
import re
import shlex
import site
import subprocess
import sys
from pathlib import Path

HISTORICAL_COMMIT = "b01197bc"
ROOT = Path(__file__).resolve().parents[1]


def link_runtime_artifacts(source, destination):
    """Reuse installed general NPU operators, never the MoE Host extensions."""
    artifacts = [source / name for name in ("_build_info.py", "_version.py", "_cann_ops_custom")]
    artifacts.extend(source.glob("*.so"))
    for artifact in artifacts:
        target = destination / artifact.name
        if artifact.exists() and not target.exists():
            target.symlink_to(artifact.resolve(), target_is_directory=artifact.is_dir())


def launch_source(source, repo):
    match = re.search(r"(?m)^vllm\s+serve\s+", source)
    if match is None:
        raise ValueError("test_graph2.sh has no vllm serve command")
    words = shlex.split(source[match.start() :] + "\n", comments=True)
    model = Path(words[2])
    if not model.is_absolute() and (repo / model).exists():
        words[2] = str((repo / model).resolve())
    index = words.index("--additional-config") + 1
    config = json.loads(words[index])
    offload = config["expert_offload_config"]
    for key in list(offload):
        if key.startswith("native_") or key in ("host_sync_worker_cpu", "host_sync_dma_cpu"):
            offload.pop(key)
    offload["expert_prefetch_num"] = 1
    hot = offload.get("hot_experts_file")
    if hot and not Path(hot).is_absolute():
        offload["hot_experts_file"] = str((repo / hot).resolve())
    words[index] = json.dumps(config)
    return shlex.join(words) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=6)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run inside the Linux container after sourcing env.sh; NPU must be non-negative")
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        raise RuntimeError("vllm missing: source ../env.sh first")
    upstream = Path(spec.origin).resolve().parent.parent
    plugin = importlib.util.find_spec("vllm_ascend")
    if plugin is None or not plugin.origin:
        raise RuntimeError("vllm_ascend missing: source ../env.sh first")
    source = launch_source((ROOT / "script/test_graph2.sh").read_text(), ROOT)
    subprocess.run(["git", "cat-file", "-e", HISTORICAL_COMMIT + "^{commit}"], cwd=ROOT, check=True)
    for number in range(1, 10000):
        old = ROOT / "build" / f"native_1125_code_{number:02d}"
        output = ROOT / "bench_results" / f"native_1125_{number:02d}"
        if not old.exists() and not output.exists():
            break
    else:
        raise RuntimeError("No unused sequential result directory")
    old.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "worktree", "add", "--detach", str(old), HISTORICAL_COMMIT], cwd=ROOT, check=True)
    link_runtime_artifacts(Path(plugin.origin).resolve().parent, old / "vllm_ascend")
    venv = old / ".repro_venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    python = venv / "bin/python"
    local_site = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
    )
    # Local historical extensions take precedence; parent dependencies remain installed.
    (local_site / "repro_dependencies.pth").write_text(
        "import site; " + "; ".join(f"site.addsitedir({p!r})" for p in site.getsitepackages()) + "\n"
    )
    cli = venv / "bin/vllm"
    cli.write_text(f"#!{python}\nfrom vllm.entrypoints.cli.main import main\nif __name__ == '__main__': main()\n")
    cli.chmod(0o755)
    launch = old / "repro_launch.sh"
    launch.write_text(source)
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.pathsep.join((str(old), str(upstream)))
    print(f"HISTORICAL_COMMIT={HISTORICAL_COMMIT}; physical_npu={args.npu}; tokens=5", flush=True)
    print("Current dependencies/model; historical native implementation and separate profile service.", flush=True)
    print(f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    command = [
        str(python),
        "-u",
        "-B",
        str(old / "script/run_native_moe_compare.py"),
        "--case",
        "native",
        "--npu",
        str(args.npu),
        "--max-tokens",
        "5",
        "--warmup-requests",
        "5",
        "--requests",
        "20",
        "--port",
        "8156",
        "--timing-port",
        "18156",
        "--profile-timeout",
        "600",
        "--min-profile-free-gib",
        "0.001",
        "--test-script",
        str(launch),
        "--build-dir",
        str(old / "build/native_moe_handshake"),
        "--output-dir",
        str(output),
    ]
    result = subprocess.run(command, cwd=old, env=env)
    print(f"EXIT={result.returncode}; SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
