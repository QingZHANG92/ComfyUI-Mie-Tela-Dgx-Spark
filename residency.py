"""Own the persistent Tela worker and coordinate its GPU with ComfyUI."""

import atexit
from contextlib import suppress
from functools import wraps
from inspect import Parameter, signature
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Condition, Lock
from time import monotonic, sleep

from .install import runtime_features
from .worker_job import attach_windows_job


logger = logging.getLogger(__name__)
AUTOMATIC = "Automatic"
RELEASE_AFTER_RUN = "Release After Run"
POLICIES = [AUTOMATIC, RELEASE_AFTER_RUN]


def normalize_residency(policy):
    # API prompts saved before the two-option UI can still send the former default.
    if policy == "Follow Server Default":
        return AUTOMATIC
    if policy not in POLICIES:
        raise ValueError("Model Residency must be Automatic or Release After Run.")
    return policy


class WorkerUnavailable(RuntimeError):
    """The worker could not start, before any render was submitted."""


class ResidentWorker:
    def __init__(self, device):
        self.device = device
        self.state_lock = Condition()
        self.busy = False
        self.pending_stop = False
        self.process = None

    def _start(self, command, env, key):
        from .backend import _terminate_process_tree

        self.directory = None
        self.job_close = None
        self.key = key
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        try:
            self.directory = tempfile.TemporaryDirectory(prefix="mie-tela-worker-")
            path = Path(self.directory.name)
            self.response = path / "response.json"
            self.log_path = path / "worker.log"
            self.log_offset = 0
            with self.log_path.open("wb") as log:
                self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                                encoding="utf-8", env=env, cwd=path, **flags)
            self.job_close = attach_windows_job(self.process)
        except OSError as error:
            if self.process is not None:
                _terminate_process_tree(self.process)
            self.process = None
            if self.directory is not None:
                with suppress(OSError):
                    self.directory.cleanup()
            raise WorkerUnavailable(str(error)) from error
        logger.info("[Mie-Tela] Started worker pid=%s device=%s", self.process.pid, self.device)

    def _send(self, operation, **payload):
        self.response.unlink(missing_ok=True)
        message = dict(operation=operation, response=str(self.response), **payload)
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def _wait(self, tick, deadline=None):
        while True:
            tick()
            if self.response.is_file():
                result = json.loads(self.response.read_text(encoding="utf-8"))
                if not result["ok"]:
                    raise RuntimeError(result["message"])
                return
            if self.process.poll() is not None:
                raise RuntimeError(f"Tela worker exited with status {self.process.returncode}.")
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("Tela did not acknowledge VRAM release.")
            sleep(0.10)

    def _copy_log(self, target):
        with self.log_path.open("rb") as source:
            source.seek(self.log_offset)
            chunk = source.read()
            self.log_offset = source.tell()
        target.write(chunk)
        target.flush()

    def _close(self):
        from .backend import _terminate_process_tree

        if self.process is None:
            return
        process = self.process
        try:
            if process.poll() is None:
                try:
                    self._send("stop")
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    if self.job_close is None:
                        _terminate_process_tree(process)
            if self.job_close is not None:
                self.job_close()
                self.job_close = None
            if process.poll() is None:
                _terminate_process_tree(process)
            with suppress(OSError):
                process.stdin.close()
            logger.info("[Mie-Tela] Released worker pid=%s device=%s", process.pid, self.device)
        finally:
            self.process = None
            try:
                self.directory.cleanup()
            except OSError:
                logger.debug("Could not remove Tela worker directory", exc_info=True)

    def _claim(self, *, wait):
        with self.state_lock:
            if not wait and self.busy:
                return False
            self.state_lock.wait_for(lambda: not self.busy)
            self.busy = True
            return True

    def _finish(self):
        with self.state_lock:
            if not self.pending_stop:
                self.busy = False
                self.state_lock.notify_all()
                return
        try:
            self._close()
        finally:
            with self.state_lock:
                self.pending_stop = False
                self.busy = False
                self.state_lock.notify_all()

    def request_stop(self):
        with self.state_lock:
            self.pending_stop = True
            if self.busy:
                return
            self.busy = True
        self._finish()

    def release_for_pressure(self, free_bytes, required, *, close=False):
        if not self._claim(wait=False):
            return
        started = monotonic()
        try:
            if self.process is None:
                return
            if close:
                self._close()
                return
            before = free_bytes()
            if before >= required:
                return
            pid = self.process.pid
            logger.info("[Mie-Tela] Parking worker pid=%s: %.0f MiB free, %.0f MiB required",
                        pid, before / 2**20, required / 2**20)
            self._send("park")
            self._wait(lambda: None, monotonic() + 15)
            after = free_bytes()
            logger.info("[Mie-Tela] Parked worker pid=%s in %.2fs: %.0f MiB free, %s",
                        pid, monotonic() - started, after / 2**20,
                        "retaining worker" if after >= required else "still short, closing worker")
            if after < required:
                self._close()
        except (RuntimeError, OSError, ValueError):
            logger.warning("[Mie-Tela] Could not park Tela after %.2fs; closing worker",
                           monotonic() - started, exc_info=True)
            self._close()
        finally:
            self._finish()

    def run(self, command, config, output, check_interrupted, description, *, key, env,
            prepare, release, progress_file, preview_file, on_progress, on_media):
        from .backend import _emit_tela_summary, _read_live_preview, _read_progress

        self._claim(wait=True)
        log_path = output.with_suffix(".log")
        try:
            check_interrupted()
            if self.process is not None and (self.key != key or self.process.poll() is not None):
                self._close()
            # The previous call may have handed the GPU back to a ComfyUI encoder.
            # Hold the busy claim so our own pressure hook cannot evict this worker.
            prepare()
            if self.process is None:
                self._start(command, env, key)

            with log_path.open("wb") as log:
                last_progress = None
                sequence = 0

                def update():
                    nonlocal last_progress, sequence
                    check_interrupted()
                    self._copy_log(log)
                    last_progress = _read_progress(progress_file, last_progress, on_progress)
                    sequence = _read_live_preview(preview_file, sequence, last_progress, on_progress, on_media)

                self._send("render", config=str(config), output=str(output), device=self.device.index or 0)
                try:
                    self._wait(update)
                    self._copy_log(log)
                except BaseException:
                    self._copy_log(log)
                    raise
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError(f"Tela did not produce {description}.")
        except (RuntimeError, OSError) as error:
            if isinstance(error, WorkerUnavailable):
                raise
            if self.process is not None:
                self._close()
            raise RuntimeError(f"Tela failed to produce {description}. Log: {log_path}\n{error}") from error
        except BaseException:
            self._close()
            raise
        finally:
            _emit_tela_summary(log_path)
            if release:
                with self.state_lock:
                    self.pending_stop = True
            self._finish()


_workers = {}
_workers_lock = Lock()
_memory_hook_active = False


def release_all_workers():
    with _workers_lock:
        workers = tuple(_workers.values())
    for worker in workers:
        worker.request_stop()


atexit.register(release_all_workers)


def install_memory_hook(model_management):
    global _memory_hook_active

    original = getattr(model_management, "free_memory", None)
    if getattr(original, "_mie_tela_memory_hook", False):
        _memory_hook_active = True
        return
    try:
        params = tuple(signature(original).parameters.values())
    except (TypeError, ValueError):
        params = ()
    # Only these two arguments are interpreted here. Forward all other arguments unchanged.
    positional = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    if (tuple(p.name for p in params[:2]) != ("memory_required", "device")
            or any(p.kind not in positional or p.default is not Parameter.empty for p in params[:2])):
        _memory_hook_active = False
        logger.info("[Mie-Tela] Unrecognized ComfyUI memory manager; using one-shot workers.")
        return

    @wraps(original)
    def free_memory(memory_required, device, *args, **kwargs):
        result = original(memory_required, device, *args, **kwargs)
        if getattr(device, "type", None) == "cuda" and device.index is None:
            device = model_management.get_torch_device()
        with _workers_lock:
            worker = _workers.get(device)
        if worker is not None:
            worker.release_for_pressure(lambda: model_management.get_free_memory(device), memory_required,
                                        close=memory_required >= 1e29)
        return result

    free_memory._mie_tela_memory_hook = True
    model_management.free_memory = free_memory
    _memory_hook_active = True


def register_lifecycle(server):
    import asyncio
    from aiohttp import web
    from comfy import model_management

    app = getattr(server, "app", None)
    if app is None or app.frozen or app.middlewares.frozen or getattr(server, "_mie_tela_lifecycle", False):
        return

    @web.middleware
    async def free_tela(request, handler):
        response = await handler(request)
        if request.method == "POST" and request.path in ("/free", "/api/free") and response.status == 200:
            try:
                payload = await request.json()
            except (ValueError, TypeError, OSError):
                return response
            if isinstance(payload, dict) and (payload.get("unload_models") or payload.get("free_memory")):
                await asyncio.to_thread(release_all_workers)
        return response

    async def stop(_app):
        await asyncio.to_thread(release_all_workers)

    app.middlewares.append(free_tela)
    app.on_shutdown.append(stop)
    server._mie_tela_lifecycle = True
    install_memory_hook(model_management)


def residency_fallback_reason(version, abi, device):
    """An empty reason means Automatic can try to reuse a worker, not that weights are loaded."""
    if sys.platform not in ("win32", "linux"):
        return "unsupported platform"
    if "resident" not in runtime_features(version, abi):
        return "unsupported Tela version or ABI"
    if not _memory_hook_active:
        return "ComfyUI memory hook unavailable"
    if device is None:
        return "ComfyUI device unavailable"
    if getattr(device, "type", None) != "cuda":
        return "ComfyUI is not using CUDA"
    return ""


def try_resident_task(executable, library, config, output, model_management, description, *,
                      residency_policy=AUTOMATIC, progress_file=None, preview_file=None, on_progress=None, on_media=None):
    from .backend import manual_runtime_identity, prepare_vram_for_subprocess, tela_subprocess_env

    worker_script = str(Path(__file__).with_name("latent_worker.py"))
    env = tela_subprocess_env(executable, library=library)
    # A running worker cannot inherit newly installed media tools.
    media_key = tuple((env or {}).get(k) for k in ("TELA_FFMPEG", "TELA_FFPROBE", "PATH"))
    check = model_management.throw_exception_if_processing_interrupted
    residency_policy = normalize_residency(residency_policy)

    def prepare():
        prepare_vram_for_subprocess(model_management, device=device)

    if _memory_hook_active and sys.platform in ("win32", "linux"):
        device = model_management.get_torch_device()
        stat = executable.stat()
        identity = manual_runtime_identity(executable, stat.st_mtime_ns, stat.st_size)
        if not residency_fallback_reason(*identity, device):
            with _workers_lock:
                resident = _workers.get(device)
                if resident is None and residency_policy == AUTOMATIC:
                    resident = _workers[device] = ResidentWorker(device)
            if resident is not None:
                try:
                    resident.run([sys.executable, worker_script, "--worker"], config, output, check, description,
                                 key=(library, library.stat().st_mtime_ns, media_key), env=env, prepare=prepare,
                                 release=residency_policy == RELEASE_AFTER_RUN, progress_file=progress_file,
                                 preview_file=preview_file, on_progress=on_progress, on_media=on_media)
                except WorkerUnavailable as error:
                    logger.warning("[Mie-Tela] Could not start a persistent worker; using one-shot execution: %s", error)
                else:
                    return True
        # When switching to an older runtime, free any idle worker on this device first.
        else:
            with _workers_lock:
                resident = _workers.get(device)
            if resident is not None:
                resident.request_stop()

    return False
