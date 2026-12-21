"""Install or update an official Tela runtime for ComfyUI."""

import argparse
from contextlib import contextmanager
from functools import lru_cache
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile


REQUIRED_COMMON_FILES = (
    "assets/qwen2-tokenizer/vocab.json",
    "assets/qwen2-tokenizer/merges.txt",
    "assets/h3-act-scales.safetensors",
    "presets/default.txt",
)
REQUIRED_WINDOWS_FILES = (
    "bin/tela.exe",
    "bin/tela.dll",
    "bin/cublasLt64_12.dll",
    "bin/cudart64_12.dll",
    *REQUIRED_COMMON_FILES,
)
REQUIRED_LINUX_FILES = ("bin/tela", "lib/libh3.so", *REQUIRED_COMMON_FILES)

CHUNK_SIZE = 4 * 1024 * 1024
PROGRESS_INTERVAL = 64 * 1024 * 1024
INSTALLED_RELEASE = "mie-tela-release.json"
ACTIVE_RELEASE = "mie-tela-active.json"
MANUAL_RUNTIME = "mie-tela-manual.json"
ABANDONED_STAGE = ".mie-tela-cleanup"
COPY_PENDING = ".mie-copy-pending"

# Feature approval is separate from ABI compatibility. Audit new releases once
# here for both CUDA builds. Unlisted identities get no optional native features.
_FEATURES_0520 = frozenset({"resident", "native_replay", "replay_audio", "native_upscale", "unified_library",
                            "ram_budget", "gpu_limit"})
_FEATURES_0522 = _FEATURES_0520 | {"refiner_residency", "guidance", "native_preview"}
_FEATURES_0524 = _FEATURES_0522 | {"spectral", "spectral_speed", "liteca", "refvsr", "ideogram_canvas"}
_FEATURES_0525 = _FEATURES_0524 | {"strict_fastpath", "hf_cache"}
RUNTIME_FEATURES = {
    ("0.4.8", 2): frozenset(),
    ("0.5.1", 4): frozenset(),
    ("0.5.8", 5): frozenset(),
    ("0.5.16", 5): frozenset({"ram_budget"}),
    ("0.5.18", 5): frozenset({"ram_budget"}),
    ("0.5.19", 5): frozenset({"resident", "native_replay", "window_audio", "ram_budget"}),
    ("0.5.20", 5): _FEATURES_0520,
    ("0.5.21", 5): _FEATURES_0520,
    ("0.5.22", 5): _FEATURES_0522,
    ("0.5.23", 5): _FEATURES_0522 | {"spectral"},
    ("0.5.24", 5): _FEATURES_0524,
    ("0.5.25", 5): _FEATURES_0525,
    ("0.5.26", 5): _FEATURES_0525 | {"progress_pass"},
}


def runtime_features(version, abi):
    return RUNTIME_FEATURES.get((version.removeprefix("v"), abi), frozenset())


def linux_arm64():
    return sys.platform == "linux" and platform.machine().lower() in {"aarch64", "arm64"}


ARM64_SETUP = ("Linux ARM64 uses a local Tela build. Set TELA_EXECUTABLE or install to ~/.local/bin/tela. "
               "On DGX Spark run python scripts/build_dgx_spark.py, then use --activate or --rollback.")


def load_runtime_release(root):
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        return None
    return runtime_catalog(root)


def runtime_catalog(root):
    """Known versions and ABIs. Only load_runtime_release authorizes binary packages."""
    if sys.platform not in {"win32", "linux"}:
        return None
    manifest = json.loads((root / "runtime_release.json").read_text(encoding="utf-8"))
    releases = sorted(manifest.get(sys.platform, ()),
                      key=lambda item: (runtime_build(item) == "cu128", version_key(item["version"])), reverse=True)
    if not releases:
        return None
    if (len({runtime_key(item) for item in releases}) != len(releases)
            or len({runtime_directory(root, item) for item in releases}) != len(releases)):
        raise RuntimeError("Tela runtime manifest contains duplicate release keys or installation directories.")
    latest, *older = releases
    return {**latest, "older": older}


def runtime_build(release):
    return release.get("cuda", "cu128")


def runtime_key(release):
    version = release["version"]
    build = runtime_build(release)
    # Keep existing cu128 directories and saved activation records valid.
    return version if build == "cu128" else f"{version}-{build}"


def runtime_directory(runtime_root, release):
    return runtime_root / release.get("directory", f"tela-{runtime_key(release)}")


def approved_runtime_releases(release):
    return (release, *release.get("older", ()))


def detect_cuda_driver_version():
    name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    try:
        driver = ctypes.CDLL(name)
        version = ctypes.c_int()
        if driver.cuDriverGetVersion(ctypes.byref(version)) == 0 and version.value > 0:
            return version.value
    except (OSError, AttributeError):
        pass
    return None


def format_cuda_driver_version(version):
    return f"{version // 1000}.{version % 1000 // 10}"


def cuda_build_error(build, driver_version):
    if build == "cu128" and driver_version is not None and driver_version < 12000:
        return ("cu128 requires an NVIDIA driver supporting CUDA 12. "
                f"The driver reports CUDA {format_cuda_driver_version(driver_version)}.")
    if build == "cu134" and (driver_version is None or driver_version < 13000):
        detected = (f"The driver reports CUDA {format_cuda_driver_version(driver_version)}."
                    if driver_version is not None else "The NVIDIA driver version could not be detected.")
        return f"cu134 requires an NVIDIA driver with CUDA 13.0 support (R580 or newer). {detected}"
    return None


def version_key(version):
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", version)
    return tuple(map(int, match.groups())) if match else ()


# 0.19.4 installed Linux 0.5.22 in the 0.5.20 directory, sometimes without
# an installation record. Match both files from the checksum-verified archives
# without executing anything during discovery. Size excludes real 0.5.20 cheaply.
_LINUX_0522_FILES = {
    "cu128": (166457776, "2863b47179d618d0bb0e9b39d8344aafcb7049b13218962e8ca4be0522a58e65",
              "bf8d78bf0050620c45c228103595cb49ee29b0ff0be43c32dfaf34141e98c0c2"),
    "cu134": (143184672, "39966a569a212437eb9a4fd3eb0180b1cf9854f0b746a9d6f32151db058f0eb9",
              "e173b2d9f6583f416df023ece7719725e9b45f2a017ec0365d1342df55d6b228"),
}


@lru_cache(maxsize=8)
def _matches_linux_0522(directory, build, _file_identity):
    _, cli_hash, lib_hash = _LINUX_0522_FILES[build]
    return (matches_checksum(directory / "bin/tela", cli_hash)
            and matches_checksum(directory / "lib/libtela.so", lib_hash))


def _misplaced_linux_runtime(directory, release):
    if sys.platform != "linux" or release["version"] != "v0.5.20":
        return False
    build = runtime_build(release)
    if build not in _LINUX_0522_FILES:
        return False
    cli, lib = directory / "bin/tela", directory / "lib/libtela.so"
    if not cli.is_file() or cli.stat().st_size != _LINUX_0522_FILES[build][0] or not lib.is_file():
        return False
    identity = tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (cli.stat(), lib.stat()))
    return _matches_linux_0522(directory, build, identity)


def repair_linux_layout(root, catalog):
    """Move only proven, unambiguous managed installations before loading ComfyUI."""
    if sys.platform != "linux" or os.environ.get("TELA_EXECUTABLE") or os.environ.get("TELA_HOME"):
        return
    runtime = root.resolve() / ".runtime"
    if (not runtime.is_dir() or runtime.is_symlink() or (runtime / MANUAL_RUNTIME).exists()
            or (runtime / "active.json").exists()):
        return
    releases = {(r["version"], runtime_build(r)): r for r in approved_runtime_releases(catalog)}
    for build in _LINUX_0522_FILES:
        old, new = releases.get(("v0.5.20", build)), releases.get(("v0.5.22", build))
        if not old or not new:
            continue
        source, target = runtime_directory(runtime, old), runtime_directory(runtime, new)
        try:
            if (source.is_symlink() or os.path.lexists(target)
                    or not is_complete(source, required_runtime_files(new)) or not _misplaced_linux_runtime(source, old)):
                continue
            record = source / INSTALLED_RELEASE
            if record.exists():
                data = json.loads(record.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or any(data.get(k) != new.get(k)
                                                    for k in ("version", "abi", "name", "cuda", "sha256")):
                    print(f"[Mie-Tela] Conflicting runtime record, leaving {source} in place.", file=sys.stderr)
                    continue
            if any((source / name).resolve() != source / name for name in ("bin/tela", "lib/libtela.so")):
                continue
            source.rename(target)
            print(f"[Mie-Tela] Recovered Tela 0.5.22 ({build}): {source} -> {target}", flush=True)
            selection = runtime_selection(runtime)
            if selection.get("active") == runtime_key(old):
                previous = selection.get("previous")
                activate_runtime(runtime, runtime_key(new), previous if previous != runtime_key(new) else None)
        except (OSError, ValueError) as error:
            print(f"[Mie-Tela] Could not complete Tela directory recovery: {error}", file=sys.stderr)


def installed_runtimes(runtime_root, bundled):
    installed = {}
    releases = approved_runtime_releases(bundled)
    for release in releases:
        directory = runtime_directory(runtime_root, release)
        try:
            if not is_complete(directory, required_runtime_files(release)):
                continue
            misplaced = _misplaced_linux_runtime(directory, release)
        except OSError as error:
            print(f"[Mie-Tela] Cannot verify {directory}: {error}", file=sys.stderr)
            continue
        if misplaced:
            # Read-only installations and duplicate copies must never appear
            # as a 0.5.20 rollback target. Prefer the canonical 0.5.22 path.
            actual = next((r for r in releases if r["version"] == "v0.5.22"
                           and runtime_build(r) == runtime_build(release)), None)
            if actual:
                installed.setdefault(runtime_key(actual), (directory, actual))
            continue
        installed.setdefault(runtime_key(release), (directory, release))
    return installed


def runtime_selection(runtime_root):
    try:
        selection = json.loads((runtime_root / ACTIVE_RELEASE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return selection if isinstance(selection, dict) else {}


def selected_runtime(installed, selection):
    active = selection.get("active")
    if isinstance(active, str) and active in installed:
        return installed[active]
    return next(iter(installed.values()), None)


def managed_runtime(runtime_root, bundled):
    return selected_runtime(installed_runtimes(runtime_root, bundled), runtime_selection(runtime_root))


def previous_runtime(installed, selection):
    current = selected_runtime(installed, selection)
    if current is None:
        return None
    previous = selection.get("previous")
    if isinstance(previous, str) and previous in installed and installed[previous] != current:
        return installed[previous]
    release = current[1]
    return next((item for item in installed.values() if runtime_build(item[1]) == runtime_build(release)
                 and version_key(item[1]["version"]) < version_key(release["version"])), None)


def activate_runtime(runtime_root, version, previous=None):
    write_selection(runtime_root / ACTIVE_RELEASE, {"active": version, "previous": previous})


def manual_executable(root):
    try:
        data = json.loads((root / ".runtime" / MANUAL_RUNTIME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise RuntimeError("Invalid local Tela selection. Disconnect it and select Tela again.") from error
    path = data.get("executable") if isinstance(data, dict) else None
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise RuntimeError("Invalid local Tela path. Disconnect it and select Tela again.")
    return Path(path)


def write_selection(path, data):
    runtime_root = path.parent
    runtime_root.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=runtime_root, prefix="active-", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump(data, file)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rollback_runtime(root, *, verify=None):
    bundled = load_runtime_release(root)
    if bundled is None:
        raise RuntimeError("Managed Tela runtimes are available on Windows and Linux x86_64.")
    runtime_root = root / ".runtime"
    installed = installed_runtimes(runtime_root, bundled)
    selection = runtime_selection(runtime_root)
    previous = previous_runtime(installed, selection)
    if previous is None:
        raise RuntimeError("No previous Tela version is installed.")
    directory, release = previous
    if verify is not None:
        verify(directory, release)
    current = selected_runtime(installed, selection)[1]
    # Allow switching back between two builds of the same release.
    reverse = runtime_key(current) if current["version"] == release["version"] else None
    activate_runtime(runtime_root, runtime_key(release), reverse)
    return directory


def is_complete(directory, required=REQUIRED_WINDOWS_FILES):
    return not (directory / COPY_PENDING).exists() and all((directory / name).is_file() for name in required)


def runtime_library_path(release):
    linux = release["name"].endswith(".tar.gz")
    if "unified_library" in runtime_features(release.get("version", ""), release.get("abi")):
        return "lib/libtela.so" if linux else "bin/tela.dll"
    return "lib/libh3.so" if linux else "bin/h3.dll"


def required_runtime_files(release):
    linux = release["name"].endswith(".tar.gz")
    files = REQUIRED_LINUX_FILES if linux else REQUIRED_WINDOWS_FILES
    library = runtime_library_path(release)
    if linux:
        files = (files[0], library, *REQUIRED_COMMON_FILES)
    elif library == "bin/h3.dll":
        files = (*files, library)
    if not linux and runtime_build(release) == "cu134":
        files = tuple(name.replace("64_12.dll", "64_13.dll") for name in files)
    if release.get("abi", 0) >= 4:
        files += ("assets/qwen3vl-act-scales.safetensors",)
    return files


def archive_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def matches_checksum(path, expected):
    return archive_sha256(path) == expected


def download_archive(url, path, on_progress=None, *, chunk_size=CHUNK_SIZE):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Tela runtime downloads require an HTTPS URL.")
    print(f"[Mie-Tela] Downloading {url}", flush=True)
    with urlopen(url, timeout=60) as response, path.open("wb") as target:
        received = 0
        next_progress = PROGRESS_INTERVAL
        total = int(response.headers.get("Content-Length", 0)) if on_progress else 0
        while chunk := response.read(chunk_size):
            target.write(chunk)
            received += len(chunk)
            if on_progress:
                on_progress({"event": "progress", "phase": "download", "received": received, "total": total})
            if received >= next_progress:
                print(f"[Mie-Tela] Downloaded {received // (1024 * 1024)} MiB", flush=True)
                next_progress += PROGRESS_INTERVAL


def validate_archive_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or chr(92) in name or ":" in name:
        raise RuntimeError(f"Invalid Tela archive entry: {name}")


def extract_tar_links(members, destination):
    pending = {}
    for entry in members:
        if not entry.issym():
            continue
        link = entry.linkname
        if not link or posixpath.isabs(link) or chr(92) in link or ":" in link:
            raise RuntimeError(f"Invalid Tela archive entry: {entry.name}")
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(entry.name), link))
        validate_archive_path(resolved)
        pending[entry.name] = (link, destination / resolved)

    while pending:
        ready = [name for name, (_, target) in pending.items() if target.is_file()]
        if not ready:
            raise RuntimeError(f"Invalid Tela archive entry: {next(iter(pending))} has a missing or circular link")
        for name in ready:
            link, _ = pending.pop(name)
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(link)


def extract_archive(archive, destination, on_progress=None):
    extracted = 0
    total = 0

    def write_member(incoming, target):
        nonlocal extracted
        target.parent.mkdir(parents=True, exist_ok=True)
        with incoming, target.open("wb") as outgoing:
            while chunk := incoming.read(CHUNK_SIZE):
                outgoing.write(chunk)
                extracted += len(chunk)
                if on_progress:
                    on_progress({"event": "progress", "phase": "extract", "received": extracted, "total": total})

    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as source:
            members = source.getmembers()
            total = sum(entry.size for entry in members if entry.isfile())
            for entry in members:
                validate_archive_path(entry.name)
                if not (entry.issym() or entry.isfile() or entry.isdir()):
                    raise RuntimeError(f"Invalid Tela archive entry: {entry.name}")
            for entry in members:
                if entry.issym():
                    continue
                target = destination / entry.name
                if entry.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    write_member(source.extractfile(entry), target)
                    target.chmod(0o755 if entry.mode & 0o111 else 0o644)
            extract_tar_links(members, destination)
        return
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        total = sum(entry.file_size for entry in members if not entry.is_dir())
        for entry in members:
            name = entry.filename
            validate_archive_path(name)
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"Invalid Tela archive entry: {name}")
        for entry in members:
            target = destination / entry.filename
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                write_member(source.open(entry), target)


def discard_archive(archive):
    try:
        archive.unlink(missing_ok=True)
    except OSError as error:
        print(f"[Mie-Tela] Could not remove {archive}: {error}", file=sys.stderr, flush=True)


def discard_cached_archive(cached, releases):
    try:
        if cached.is_file() and archive_sha256(cached) in {item["sha256"] for item in releases}:
            discard_archive(cached)
    except OSError as error:
        print(f"[Mie-Tela] Could not verify the archive for cleanup at {cached}: {error}", file=sys.stderr, flush=True)


@contextmanager
def staging_directory(runtime_root):
    temp = TemporaryDirectory(prefix="install-", dir=runtime_root, ignore_cleanup_errors=True)
    try:
        with temp as scratch:
            yield Path(scratch)
    finally:
        # Only a finished install can mark its own leftovers. Never guess from a
        # name or age whether another process is still extracting a large file.
        directory = Path(temp.name)
        if directory.is_dir() and directory.resolve() == runtime_root.resolve() / directory.name:
            try:
                (directory / ABANDONED_STAGE).touch(exist_ok=False)
            except OSError:
                pass


def cleanup_candidates(root, catalog):
    runtime = root.resolve() / ".runtime"
    if not runtime.is_dir() or runtime.resolve() != runtime or (runtime / "active.json").exists():
        return []
    installed = installed_runtimes(runtime, catalog)
    selection = runtime_selection(runtime)
    if (runtime / ACTIVE_RELEASE).exists() and (
        not isinstance(selection.get("active"), str) or selection["active"] not in installed
    ):
        print("[Mie-Tela] Skipping cleanup: cannot verify the active installation.", file=sys.stderr)
        return []
    keep = {item[0] for item in (selected_runtime(installed, selection), previous_runtime(installed, selection))
            if item}
    # Preserve a usable copy of every CUDA variant, even after switching builds.
    builds = set()
    for directory, item in installed.values():
        if runtime_build(item) not in builds:
            builds.add(runtime_build(item))
            keep.add(directory)
    overrides = [Path(os.environ[k]).expanduser().resolve() for k in ("TELA_EXECUTABLE", "TELA_HOME")
                 if os.environ.get(k)]
    if local := manual_executable(root):
        overrides.append(local.resolve())
    candidates = []
    for directory in runtime.iterdir():
        if (directory in keep or not directory.is_dir() or directory.resolve() != directory
                or any(path == directory or directory in path.parents or path in directory.parents
                       for path in overrides)):
            continue
        if directory.name.startswith("install-") and (directory / ABANDONED_STAGE).is_file():
            candidates.append(directory)
            continue
        if not directory.name.startswith("tela-v") or not any(directory == d for d, _ in installed.values()):
            continue
        try:
            recorded = json.loads((directory / INSTALLED_RELEASE).read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if any(directory == runtime_directory(runtime, item) and isinstance(recorded, dict)
               and all(recorded.get(k) == item.get(k) for k in ("version", "abi", "name", "cuda", "sha256"))
               for item in approved_runtime_releases(catalog)):
            candidates.append(directory)
    return candidates


def cleanup_runtime(root, *, apply=False):
    catalog = load_runtime_release(root)
    if not catalog:
        return 0
    targets = cleanup_candidates(root, catalog)
    for directory in targets:
        print(f"[Mie-Tela] {'Removing' if apply else 'Would remove'} {directory}")
        if apply:
            if directory not in cleanup_candidates(root, catalog):
                raise RuntimeError(f"Runtime selection changed. Keeping {directory}.")
            shutil.rmtree(directory)
    print(f"[Mie-Tela] {len(targets)} cleanup candidate(s).")
    return len(targets)


def install_runtime(runtime_root, release, *, offline_archive=None, offline_only=False, verify=None, on_progress=None):
    runtime_root.mkdir(parents=True, exist_ok=True)
    known = [item for item in approved_runtime_releases(release) if runtime_build(item) == runtime_build(release)]
    cached = runtime_root / release["name"]
    destination = runtime_directory(runtime_root, release)
    required = required_runtime_files(release)
    if _misplaced_linux_runtime(destination, release):
        raise RuntimeError(f"Cannot install Tela 0.5.20 over a recovered 0.5.22 runtime at {destination}.")
    if is_complete(destination, required):
        discard_cached_archive(cached, known)
        print(f"[Mie-Tela] Runtime already prepared: {destination}", flush=True)
        return destination

    with staging_directory(runtime_root) as work:
        archive = None
        if offline_archive is not None and offline_archive.is_file():
            checksum = archive_sha256(offline_archive)
            previous = next((item for item in known[1:] if item["sha256"] == checksum), None)
            if checksum == release["sha256"]:
                archive = offline_archive
            elif previous is not None:
                if offline_only:
                    return install_runtime(runtime_root, previous, offline_archive=offline_archive, offline_only=True,
                                           verify=verify, on_progress=on_progress)
                print(f"[Mie-Tela] Keeping the offline archive for Tela {previous['version']}: {offline_archive}", flush=True)
            else:
                if not offline_only:
                    raise RuntimeError(f"Backup archive failed the SHA-256 check for Tela {release['version']}: {offline_archive}")
                print(f"[Mie-Tela] Keeping unverified archive: {offline_archive}. Its SHA-256 is not in this plugin's approved releases.", flush=True)

        if archive is None and cached.is_file() and matches_checksum(cached, release["sha256"]):
            archive = cached
        if archive is None:
            if offline_only:
                return None
            archive = work / release["name"]
            download_archive(release["url"], archive, on_progress)
            if not matches_checksum(archive, release["sha256"]):
                raise RuntimeError("Tela archive SHA-256 does not match the official release.")
        else:
            print(f"[Mie-Tela] Using verified archive: {archive}", flush=True)

        staged = work / "runtime"
        print("[Mie-Tela] SHA-256 verified. Extracting Tela runtime.", flush=True)
        if on_progress:
            on_progress({"event": "progress", "phase": "extract"})
        extract_archive(archive, staged, on_progress)
        if not is_complete(staged, required):
            raise RuntimeError("The verified Tela archive is missing required runtime or tokenizer files.")
        if verify is not None:
            if on_progress:
                on_progress({"event": "progress", "phase": "verify"})
            release = record_verified_runtime(staged, release, verify)
            required = required_runtime_files(release)

        if (destination / COPY_PENDING).exists():
            raise RuntimeError(f"Tela installation in progress or interrupted at {destination}. "
                               "If no installer is running, move this incomplete folder aside before retrying.")
        if destination.exists() and not is_complete(destination, required):
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            else:
                destination.unlink()

        publish_runtime(staged, destination, required, on_progress)
        discard_archive(archive)
        if cached != archive:
            discard_cached_archive(cached, known)
        print(f"[Mie-Tela] Runtime ready: {destination}", flush=True)
        return destination


def windows_access_error(error):
    return getattr(error, "winerror", None) in (5, 32, 33)


def publish_directory(staged, destination, on_progress=None):
    """Prefer an atomic rename. Some Windows shares allow writes but deny directory moves."""
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, None):
        try:
            staged.rename(destination)
            return
        except OSError as error:
            if not windows_access_error(error) or destination.exists():
                raise
            if delay is None:
                break
            if on_progress:
                on_progress({"event": "progress", "phase": "publish_retry"})
            sleep(delay)

    if on_progress:
        on_progress({"event": "progress", "phase": "publish_copy"})
    print(f"[Mie-Tela] Windows blocked the directory move. Copying and verifying files at {destination}.", flush=True)
    copy_verified_directory(staged, destination)


def copy_verified_directory(staged, destination):
    # Only populate a new directory. Readers ignore it until every byte has been verified.
    destination.mkdir()
    pending = destination / COPY_PENDING
    created = [destination]

    def copy_contents(parent, output):
        # iterdir propagates access errors. A recursive glob could silently skip files.
        for source in parent.iterdir():
            target = output / source.name
            if source.is_symlink() or getattr(source, "is_junction", lambda: False)():
                raise RuntimeError(f"Unexpected link in staged installation: {source}")
            if source.is_dir():
                target.mkdir()
                created.append(target)
                copy_contents(source, target)
                continue
            digest = hashlib.sha256()
            with source.open("rb") as incoming, target.open("xb") as outgoing:
                created.append(target)
                while chunk := incoming.read(CHUNK_SIZE):
                    outgoing.write(chunk)
                    digest.update(chunk)
            if archive_sha256(target) != digest.hexdigest():
                raise RuntimeError(f"SHA-256 mismatch after copying {target}. Check the destination drive.")

    try:
        pending.touch(exist_ok=False)
        created.append(pending)
        copy_contents(staged, destination)
        pending.unlink()
    except BaseException:
        # Never remove an unrelated file a concurrent installer or user may have added.
        for path in reversed(created):
            try:
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                break  # Keep the pending marker if a partial install cannot be removed.
        raise


def publish_runtime(staged, destination, required, on_progress=None):
    try:
        publish_directory(staged, destination, on_progress)
    except OSError as error:
        if is_complete(destination, required):
            return
        if isinstance(error, PermissionError) or windows_access_error(error):
            raise RuntimeError(f"Cannot write the Tela runtime to {destination}. Check folder permissions "
                               f"or set TELA_EXECUTABLE to a local executable and restart ComfyUI. {error}") from error
        raise


def record_verified_runtime(directory, release, verify):
    abi = verify(directory, release)
    if release.get("abi", abi) != abi:
        raise RuntimeError(f"Tela {release['version']} reported H3 ABI {abi}. The approved ABI is {release['abi']}.")
    release = {**release, "abi": abi}
    if not is_complete(directory, required_runtime_files(release)):
        raise RuntimeError("The verified Tela archive is missing files required by its H3 ABI.")
    (directory / INSTALLED_RELEASE).write_text(json.dumps(release), encoding="utf-8")
    return release


def verify_runtime(staged, release, *, library=None):
    windows = sys.platform == "win32"
    exe = staged / "bin" / ("tela.exe" if windows else "tela")
    if library is None:
        library = staged / runtime_library_path(release)
    env = os.environ.copy()
    if not windows:
        previous = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = str(library.parent) + (f":{previous}" if previous else "")
    options = dict(capture_output=True, encoding="utf-8", errors="replace", timeout=15, env=env,
                   creationflags=subprocess.CREATE_NO_WINDOW if windows else 0)
    worker = Path(__file__).resolve().with_name("latent_worker.py")
    try:
        args = [sys.executable, str(worker), "--verify-abi", str(library)]
        if linux_arm64():
            args.append("tela" if "unified_library" in runtime_features(release["version"], release["abi"]) else "h3")
        native = subprocess.run(args, **options)
        if native.returncode:
            message = native.stderr.strip().splitlines()
            raise RuntimeError(message[-1] if message else f"H3 library probe exited with {native.returncode}.")
        abi = int(native.stdout.strip())
        cli = subprocess.run([str(exe), "--version"], **options)
        help_result = subprocess.run([str(exe), "--help"], **options)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Could not verify Tela {release['version']}: {error}") from error
    version = re.fullmatch(r"sfumato tela (\S+) \(abi v(\d+)\)", cli.stdout.strip())
    if cli.returncode or not version or (f"v{version[1]}", int(version[2])) != (release["version"], abi):
        raise RuntimeError("The Tela executable version or ABI does not match the downloaded release and library.")
    if abi != release.get("abi", abi):
        raise RuntimeError(f"Tela {release['version']} reported H3 ABI {abi}. The approved ABI is {release['abi']}.")
    help_text = help_result.stdout + help_result.stderr
    required = ("render --request", "--first-frame", "--last-frame", "--audio", "--lora", "--quant", "--vram-budget", "--window-frames")
    missing = [option for option in required if option not in help_text]
    if help_result.returncode or missing:
        raise RuntimeError("Tela CLI compatibility check failed: " + (", ".join(missing) or f"help exited with {help_result.returncode}"))
    return abi


def update_runtime(root, *, build=None, on_progress=None, allow_offline_recovery=False, verify=verify_runtime,
                   before_install=None):
    catalog = load_runtime_release(root)
    if catalog is None:
        raise RuntimeError("Automatic runtime setup is available on Windows and Linux x86_64.")
    runtime_root = root / ".runtime"
    if on_progress:
        on_progress({"event": "progress", "phase": "release"})
    installed_versions = installed_runtimes(runtime_root, catalog)
    selection = runtime_selection(runtime_root)
    current = selected_runtime(installed_versions, selection)
    build = build or runtime_build(current[1] if current else catalog)
    releases = [item for item in approved_runtime_releases(catalog) if runtime_build(item) == build]
    if not releases:
        raise RuntimeError(f"CUDA build {build} is not approved on this platform.")
    if reason := cuda_build_error(build, detect_cuda_driver_version()):
        raise RuntimeError(reason)
    latest = releases[0]
    if before_install:
        before_install(latest)
    best = installed_versions.get(runtime_key(latest))
    if best is not None:
        if best != current:
            verify(best[0], best[1])
            activate_runtime(runtime_root, runtime_key(best[1]), runtime_key(current[1]) if current else None)
        print(f"[Mie-Tela] Runtime is up to date: {best[0]}", flush=True)
        return best[0]
    previous = runtime_key(current[1]) if current else None
    offline = root / latest["name"]
    checksum = archive_sha256(offline) if offline.is_file() else None
    try:
        installed = install_runtime(runtime_root, latest, offline_archive=offline if checksum == latest["sha256"] else None,
                                    verify=verify, on_progress=on_progress)
    except (OSError, RuntimeError) as error:
        recovery = next((item for item in releases[1:] if checksum == item["sha256"]), None)
        if not allow_offline_recovery or current or recovery is None:
            raise
        print(f"[Mie-Tela] Tela {latest['version']} could not be installed: {error}. Using the approved local {recovery['version']} archive.", flush=True)
        latest = recovery
        installed = install_runtime(runtime_root, latest, offline_archive=offline, offline_only=True,
                                    verify=verify, on_progress=on_progress)
    activate_runtime(runtime_root, runtime_key(latest), previous)
    return installed


def main(*, offline_only=False, update=False):
    root = Path(__file__).resolve().parent
    if linux_arm64():
        if not offline_only:
            print(f"[Mie-Tela] {ARM64_SETUP}")
        return int(update)
    if not update and (os.environ.get("TELA_EXECUTABLE") or (root / ".runtime" / MANUAL_RUNTIME).is_file()):
        print("[Mie-Tela] Manual runtime selected. Skipping automatic installation.", flush=True)
        return 0
    release = load_runtime_release(root)
    if release is None:
        if not offline_only:
            print("[Mie-Tela] Automatic runtime setup is available on Windows and Linux x86_64.")
        return 0

    offline_archive = root / release["name"]
    runtime_root = root / ".runtime"
    repair_linux_layout(root, release)
    if offline_only and not (offline_archive.is_file() or (runtime_root / release["name"]).is_file()):
        return 0
    if update or os.environ.get("TELA_EXECUTABLE") or os.environ.get("TELA_HOME"):
        print("[Mie-Tela] This installer manages only the plugin's .runtime folder. "
              "TELA_EXECUTABLE and shared installations take precedence in ComfyUI.", flush=True)
    if not update and (current := managed_runtime(runtime_root, release)) is not None:
        if not offline_only or offline_archive.is_file():
            print(f"[Mie-Tela] Keeping installed Tela {current[1]['version']}. Use Update Tela or install.py --update to update it.", flush=True)
        return 0
    try:
        if offline_only:
            install_runtime(runtime_root, release, offline_archive=offline_archive, offline_only=True)
        else:
            update_runtime(root, allow_offline_recovery=not update)
    except Exception as error:
        print(f"[Mie-Tela] Runtime setup failed: {error}", file=sys.stderr, flush=True)
        print(
            f"[Mie-Tela] To install offline, place the complete Tela {release['version']} archive at {offline_archive} "
            "and restart ComfyUI.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--update", action="store_true", help="Install and activate the latest approved Tela release.")
    action.add_argument("--cleanup", action="store_true", help="List retired managed runtimes and abandoned staging folders.")
    parser.add_argument("--apply", action="store_true", help="Remove cleanup candidates. Stop ComfyUI first.")
    args = parser.parse_args()
    if args.cleanup:
        cleanup_runtime(Path(__file__).resolve().parent, apply=args.apply)
    elif args.apply:
        parser.error("--apply requires --cleanup")
    else:
        sys.exit(main(update=args.update))
