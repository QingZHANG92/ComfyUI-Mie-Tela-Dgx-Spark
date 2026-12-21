"""Optional FFmpeg tools shared by Tela runtimes. Never modify the parent environment."""
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from tempfile import TemporaryDirectory
import zipfile

from .install import COPY_PENDING, archive_sha256, download_archive, publish_directory, windows_access_error

TOOLS = ("ffmpeg", "ffprobe")
SOURCE = "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/"
PACKAGES = {
    "win32": ("ffmpeg-n8.1.3-1018-g945159fc5b-win64-gpl-8.1.zip", 197534738,
              "69f58130894c67902d03a475cc3faec8ed621118f803b32a954d430035762264"),
    "linux": ("ffmpeg-n8.1.3-1018-g945159fc5b-linux64-gpl-8.1.tar.xz", 62407624,
              "3bd3f0fbc19de29dc1ab395ca8539cd4f202d6a95be6a7ff7a8e2ddb966f92da"),
}


def package():
    if platform.machine().lower() not in {"x86_64", "amd64"} or sys.platform not in PACKAGES:
        return None
    name, size, sha = PACKAGES[sys.platform]
    return dict(name=name, size=size, sha256=sha, url=SOURCE + name,
                folder=name.removesuffix(".zip").removesuffix(".tar.xz"))


def filename(tool):
    return tool + (".exe" if sys.platform == "win32" else "")


def resolve_tools(root, executable=None):
    # Only absolute search directories. Never probe a file in the submitted task's cwd.
    folders = [Path(p.strip('"')) for p in os.environ.get("PATH", "").split(os.pathsep)
               if p and os.path.isabs(p.strip('"'))]
    if executable:
        folders.append(Path(executable).absolute().parent)
    if sys.platform == "linux":
        folders.append(Path.home() / ".local" / "bin")
    home = root / ".runtime" / "ffmpeg"
    plugin_dirs = [home / "bin"]
    pkg = package()
    managed = home / pkg["folder"] / "bin" if pkg else None
    if managed and not (managed.parent / COPY_PENDING).exists():
        plugin_dirs.append(managed)
    folders.extend(plugin_dirs)
    paths = {}
    for tool in TOOLS:
        override = os.environ.get("TELA_" + tool.upper())
        if override:
            paths[tool] = override
            continue
        for directory in folders:
            path = directory / filename(tool)
            if path.is_file() and os.access(path, os.X_OK):
                # A broken PATH entry must not shadow a manual or managed repair.
                for candidate in plugin_dirs:
                    fallback = candidate / filename(tool)
                    if candidate == directory or not fallback.is_file():
                        continue
                    if not checked_tool(tool, str(path)):
                        break
                    if not checked_tool(tool, str(fallback)):
                        path = fallback
                        break
                paths[tool] = str(path)
                break
    return paths


def media_env(root, executable):
    env = os.environ.copy()
    # 0.5.23 understands absolute overrides. Older builds launch tools by basename.
    first, last = [], []
    for tool, value in resolve_tools(root, executable).items():
        key = "TELA_" + tool.upper()
        dirs = first if env.get(key) or Path(value).is_relative_to(root / ".runtime" / "ffmpeg") else last
        env[key] = value
        directory = str(Path(value).parent)
        if os.path.isabs(directory) and directory not in dirs and (
                dirs is first or directory not in env.get("PATH", "").split(os.pathsep)):
            dirs.append(directory)
    if first or last:
        env["PATH"] = os.pathsep.join(filter(None, [*first, env.get("PATH"), *last]))
    return env


def probe_tool(tool, path):
    if not path:
        return "missing"
    if not os.path.isabs(path):
        return "expected an absolute path"
    try:
        result = subprocess.run([path, "-version"], capture_output=True, timeout=4,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if result.returncode or not result.stdout.startswith((tool + " version ").encode()):
        return f"invalid {tool} -version output (exit {result.returncode})"
    return None


@lru_cache(maxsize=32)
def _probe_cached(tool, path, identity, minute):
    return probe_tool(tool, path)


def checked_tool(tool, path):
    if not path or not os.path.isabs(path):
        return probe_tool(tool, path)
    try:
        info = os.stat(path)
    except OSError as exc:
        return str(exc)
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode)
    return _probe_cached(tool, path, stamp, int(time.monotonic() // 60))


def media_status(root, executable=None):
    paths = resolve_tools(root, executable)
    errors = {tool: error for tool in TOOLS if (error := checked_tool(tool, paths.get(tool)))}
    for tool in errors:
        key = "TELA_" + tool.upper()
        if os.environ.get(key):
            errors[tool] += f". Fix or unset {key} first. This override takes priority over installed tools."
    pkg = package()
    return dict(ready=not errors, paths=paths, errors=errors, package=pkg if errors else None,
                install_supported=pkg is not None)


def extract_tools(archive, destination, pkg):
    # Never extract arbitrary paths, executables, links or ffplay from an uploaded archive.
    files = ["LICENSE.txt", *("bin/" + filename(tool) for tool in TOOLS)]
    wanted = {pkg["folder"] + "/" + name: destination / name for name in files}
    windows = pkg["name"].endswith(".zip")
    with (zipfile.ZipFile(archive) if windows else tarfile.open(archive, "r|xz")) as src:
        for member in (src.infolist() if windows else src):
            name = member.filename if windows else member.name
            if name not in wanted:
                continue
            if (stat.S_ISLNK(member.external_attr >> 16) if windows else not member.isfile()):
                raise RuntimeError("Invalid link in FFmpeg package.")
            out = wanted.pop(name)
            out.parent.mkdir(parents=True, exist_ok=True)
            with (src.open(member) if windows else src.extractfile(member)) as data, out.open("xb") as dest:
                shutil.copyfileobj(data, dest, 1024 * 1024)
            if not windows and out.name in TOOLS:
                out.chmod(0o755)
            if not wanted:
                break
    if wanted:
        raise RuntimeError("FFmpeg archive is missing required files.")


MANIFEST = ".mie-ffmpeg.json"


def tool_files():
    return ("LICENSE.txt", *("bin/" + filename(tool) for tool in TOOLS))


def _linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def retire_previous(home, current):
    """Only retire intact versions previously installed by this plugin."""
    if _linked(home):
        return
    for old in home.glob("ffmpeg-*"):
        try:
            if old == current or _linked(old) or _linked(old / "bin") or _linked(old / MANIFEST):
                continue
            if {p.name for p in old.iterdir()} != {"bin", "LICENSE.txt", MANIFEST}:
                continue
            if {p.name for p in (old / "bin").iterdir()} != {filename(t) for t in TOOLS}:
                continue
            paths = [old / name for name in tool_files()]
            if any(_linked(p) or not p.is_file() for p in paths):
                continue
            manifest = json.loads((old / MANIFEST).read_text(encoding="utf8"))
            if manifest != {name: archive_sha256(old / name) for name in tool_files()}:
                continue
            for path in paths:
                path.unlink()
            (old / "bin").rmdir()
            (old / MANIFEST).unlink()
            old.rmdir()
        except (OSError, ValueError):
            # An in-use binary or a user-managed folder must not block the new version.
            continue


def publish_tools(stage, target, on_progress=None):
    hashes = {name: archive_sha256(stage / name) for name in tool_files()}
    manifest = stage / MANIFEST
    manifest.write_text(json.dumps(hashes), encoding="utf8")
    if not target.exists():
        publish_directory(stage, target, on_progress)
        return
    # A user may have lost just ffprobe. Repair only missing files in a matching
    # managed build, without replacing existing binaries or touching manual installs.
    directories = (target, target / "bin")
    if (target / COPY_PENDING).exists():
        raise RuntimeError(f"FFmpeg installation in progress or interrupted at {target}. "
                           "If no installer is running, move this incomplete folder aside before retrying.")
    if any(_linked(p) or not p.is_dir() for p in directories):
        raise RuntimeError(f"Check the existing FFmpeg installation at {target}.")
    record = target / MANIFEST
    if _linked(record):
        raise RuntimeError(f"Check the existing FFmpeg installation record at {record}.")
    missing = []
    for name in tool_files():
        src, dest = stage / name, target / name
        if not dest.exists() and not dest.is_symlink():
            missing.append((src, dest))
        elif dest.is_symlink() or not dest.is_file() or archive_sha256(dest) != hashes[name]:
            raise RuntimeError(f"Existing file differs from the FFmpeg package. Check {dest}.")
    for src, dest in missing:
        try:
            os.link(src, dest)
        except OSError:
            # Some Windows shares lack hard links. Windows rename also refuses to overwrite.
            if os.name != "nt" or dest.exists() or _linked(dest):
                raise
            os.rename(src, dest)
    # All present files matched the verified package and missing files now point
    # to its staged copies. Publish the record last, including on pre-manifest builds.
    if not record.is_file() or record.read_bytes() != manifest.read_bytes():
        manifest.replace(record)


def install_tools(root, on_progress, *, archive=None):
    try:
        _install_tools(root, on_progress, archive=archive)
    except OSError as error:
        if not isinstance(error, PermissionError) and not windows_access_error(error):
            raise
        raise RuntimeError(media_permission_hint(root, error)) from error


def media_permission_hint(root, error):
    folder = root / ".runtime" / "ffmpeg" / "bin"
    return (f"Access denied. Check folder permissions or manually place {filename('ffmpeg')} and "
            f"{filename('ffprobe')} in {folder} on the ComfyUI server, then click Check Runtime. {error}")


def _install_tools(root, on_progress, *, archive=None):
    pkg = package()
    if not pkg:
        raise RuntimeError("Automatic FFmpeg installation requires Windows or Linux x86_64.")
    home = root / ".runtime" / "ffmpeg"
    target = home / pkg["folder"]
    on_progress(dict(event="progress", phase="confirm", current="Missing media tools",
                     target=pkg["name"], message=(
                         ("Import the local archive" if archive else
                          f"Download {pkg['size'] / 1048576:.1f} MiB from FFmpeg-Builds on GitHub")
                         + " and install both tools in the plugin's .runtime/ffmpeg folder. System PATH stays unchanged.")))
    home.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=home, prefix="install-", ignore_cleanup_errors=True) as work:
        stage = Path(work) / "tools"
        if archive is None:
            archive = Path(work) / pkg["name"]
            # Show progress even on slow connections. Runtime archives use larger blocks.
            download_archive(pkg["url"], archive, on_progress, chunk_size=256 * 1024)
        on_progress({"event": "progress", "phase": "checksum"})
        received = archive.stat().st_size
        if received != pkg["size"]:
            reason = "Incomplete FFmpeg archive" if received < pkg["size"] else "Unexpected FFmpeg archive size"
            raise RuntimeError(f"{reason} ({received} of {pkg['size']} bytes). Retry or import the original {pkg['name']}.")
        if archive_sha256(archive) != pkg["sha256"]:
            raise RuntimeError(f"FFmpeg SHA-256 verification failed. Use the original {pkg['name']}.")
        on_progress({"event": "progress", "phase": "media_extract"})
        extract_tools(archive, stage, pkg)
        on_progress({"event": "progress", "phase": "media_verify"})
        for tool in TOOLS:
            if error := probe_tool(tool, str(stage / "bin" / filename(tool))):
                raise RuntimeError(f"Cannot start {tool} on this host: {error}")
        publish_tools(stage, target, on_progress)
        _probe_cached.cache_clear()
        retire_previous(home, target)
