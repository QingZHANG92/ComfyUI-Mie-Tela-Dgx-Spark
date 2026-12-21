"""Build a pinned Tela for DGX Spark and optionally switch the user CLI."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install import REQUIRED_COMMON_FILES, linux_arm64, verify_runtime


TAG = "v0.5.26"
COMMIT = "653beed99c32d467e848fbab55383c0b1ef86e99"
REPOSITORY = "https://github.com/sfumato-ai/tela.git"
REQUIRED = (*REQUIRED_COMMON_FILES, "assets/qwen3vl-act-scales.safetensors",
            "assets/h3-image-act-scales.safetensors", "bin/tela", "lib/libtela.so", "lib/libtela_w4a4.so")


def verify(prefix):
    missing = [name for name in REQUIRED if not (prefix / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete Tela at {prefix}: {', '.join(missing)}")
    verify_runtime(prefix, {"version": TAG, "abi": 5}, library=prefix / "lib/libtela.so")
    result = subprocess.run([prefix / "bin/tela", "doctor", "--json"], capture_output=True, text=True, timeout=20)
    # Doctor also checks the standalone model directory, which ComfyUI doesn't use.
    report = json.loads(result.stdout)
    gpu = report["gpu"]
    if (not gpu["ok"] or gpu["cc"] != 121 or gpu.get("kernel_image_ok") is not True
            or gpu.get("support") == "unsupported" or report["abi_version"] != 5 or report["version"] != TAG[1:]):
        raise RuntimeError(f"Tela {TAG} did not initialize on SM 12.1: {gpu}")
    print(f"Verified Tela {TAG} / ABI 5 on {gpu['name']} at {prefix}")


def build(cache, prefix, jobs):
    if prefix.exists():
        verify(prefix)
        return
    source, output = cache / "source", cache / "build"
    cache.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        with TemporaryDirectory(dir=cache) as tmp:
            subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG, REPOSITORY, tmp], check=True)
            Path(tmp).rename(source)
    git = ["git", "-C", source]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT or subprocess.check_output([*git, "status", "--porcelain"]):
        raise RuntimeError(f"Expected a clean {TAG} checkout at {COMMIT}. Check {source}.")
    compiler = shutil.which("g++-13")
    if not compiler:
        raise RuntimeError("g++-13 is required on PATH.")
    subprocess.run(["cmake", "-S", source / "native", "-B", output, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={compiler}",
                    f"-DCMAKE_CUDA_HOST_COMPILER={compiler}", "-DCMAKE_CUDA_ARCHITECTURES=121",
                    "-DTELA_TESTS=OFF", "-DTELA_ROOFLINE_BENCH=OFF"], check=True)
    subprocess.run(["cmake", "--build", output, "--parallel", str(jobs)], check=True)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=prefix.parent) as tmp:
        staged = Path(tmp) / "install"
        subprocess.run(["cmake", "--install", output, "--prefix", staged], check=True)
        verify(staged)
        staged.rename(prefix)


def backup_path(link, prefix):
    # Each upgrade owns its predecessor. Never consume the legacy tela.previous backup.
    return link.with_name(f"{link.name}.before-{prefix.name}")


def activate(link, prefix):
    verify(prefix)
    target = prefix / "bin/tela"
    previous = backup_path(link, prefix)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if previous.exists() or previous.is_symlink():
        raise RuntimeError(f"Refusing to overwrite an existing backup: {previous}")
    with TemporaryDirectory(dir=link.parent) as tmp:
        new_link = Path(tmp) / "tela"
        new_link.symlink_to(target)
        # Preserve the original entry beside its libraries, including relative symlinks.
        backup = link.exists() or link.is_symlink()
        if backup:
            os.link(link, previous, follow_symlinks=False)
        try:
            new_link.replace(link)
        except OSError:
            if backup:
                previous.unlink()
            raise
    print(f"Activated {link} -> {target}")


def rollback(link, prefix):
    previous = backup_path(link, prefix)
    if not link.is_symlink() or link.resolve() != (prefix / "bin/tela").resolve():
        raise RuntimeError(f"{link} does not point at this Tela build. Nothing changed.")
    if not previous.is_file() or not os.access(previous, os.X_OK):
        raise RuntimeError(f"No executable backup at {previous}. Nothing changed.")
    previous.replace(link)
    print(f"Restored {link}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--activate", action="store_true", help="Switch ~/.local/bin/tela to the verified build.")
    action.add_argument("--rollback", action="store_true", help=f"Restore the CLI used before {TAG}.")
    parser.add_argument("--jobs", type=int, default=16, help="Number of parallel build jobs (default 16).")
    args = parser.parse_args()
    if not linux_arm64():
        parser.error("This script requires Linux ARM64 and an NVIDIA DGX Spark.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    local = Path.home() / ".local"
    prefix = local / "opt" / "tela" / TAG
    link = local / "bin/tela"
    if args.rollback:
        rollback(link, prefix)
    elif args.activate:
        activate(link, prefix)
    else:
        build(Path.home() / ".cache" / "mie-tela" / TAG, prefix, args.jobs)
        print(f"Test with TELA_EXECUTABLE={prefix}/bin/tela before running with --activate.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Tela setup failed: {error}")
