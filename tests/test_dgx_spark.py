import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from _comfy_stubs import load_plugin_module
from scripts import build_dgx_spark as builder

backend = load_plugin_module("backend")
install = load_plugin_module("install")
runtime = load_plugin_module("runtime_node")


class ArmRuntimeTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.home = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.object(sys, "platform", "linux"))
        stack.enter_context(patch("platform.machine", return_value="aarch64"))
        stack.enter_context(patch.object(Path, "home", return_value=self.home))
        stack.enter_context(patch.object(runtime, "__file__", str(self.home / "plugin/runtime_node.py")))
        stack.enter_context(patch.object(backend, "__file__", str(self.home / "plugin/backend.py")))
        stack.enter_context(patch.dict(os.environ, TELA_EXECUTABLE="", TELA_HOME="", TELA_FFMPEG="",
                                       TELA_FFPROBE="", PATH=str(self.home / "bin")))
        self.which = stack.enter_context(patch.object(backend.shutil, "which", return_value=None))
        self.identity = stack.enter_context(patch.object(backend, "manual_runtime_identity", return_value=("0.5.20", 5)))
        self.run = stack.enter_context(patch.object(backend.subprocess, "run", return_value=Mock(
            returncode=0, stdout="5", stderr="")))

    def make_runtime(self, root):
        exe = root / "bin/tela"
        for name in ("bin/tela", "lib/libtela.so", "lib/libh3.so", *install.REQUIRED_COMMON_FILES,
                     "assets/qwen3vl-act-scales.safetensors"):
            p = root / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.touch()
        exe.chmod(0o755)
        return exe

    def test_arm_never_installs_managed_binaries(self):
        with (patch.object(install, "install_runtime") as extract,
              patch.object(install, "urlopen") as download,
              contextlib.redirect_stdout(io.StringIO())):
            for arch in ("arm64", "aarch64", "ARM64"):
                with self.subTest(arch=arch), patch("platform.machine", return_value=arch):
                    self.assertIsNone(install.load_runtime_release(self.home))
                    self.assertEqual(install.main(offline_only=True), 0)
                    self.assertEqual(install.main(), 0)
                    self.assertEqual(install.main(update=True), 1)
                    self.assertEqual(install.cleanup_runtime(self.home, apply=True), 0)
                    self.assertTrue(runtime.runtime_build_choices(self.home)["external"])
                    for operation in (runtime.update_runtime_status, runtime.rollback_runtime_status):
                        with self.assertRaisesRegex(RuntimeError, "build_dgx_spark"):
                            operation(None)
            extract.assert_not_called()
            download.assert_not_called()
            self.run.assert_not_called()

    def test_runtime_priority_and_real_prefix(self):
        root = self.home / "plugin"
        configured = self.make_runtime(self.home / "custom")
        shared = self.make_runtime(self.home / "share/tela-v0.5.20")
        (self.home / "share/active.json").write_text('{"active":"v0.5.20"}')
        user = self.make_runtime(self.home / ".local/opt/tela/v0.5.20")
        manual = self.make_runtime(self.home / "manual")
        install.write_selection(root / ".runtime" / install.MANUAL_RUNTIME, {"executable": str(manual)})
        link = self.home / ".local/bin/tela"
        link.parent.mkdir()
        link.symlink_to(user)
        local = self.make_runtime(root / ".runtime/tela")
        on_path = self.make_runtime(self.home / "path")
        self.which.return_value = str(on_path)
        os.environ.update(TELA_HOME=str(self.home / "share"), TELA_EXECUTABLE=str(configured))
        self.assertEqual(backend.resolve_runtime(root), (configured, "TELA_EXECUTABLE"))
        os.environ["TELA_EXECUTABLE"] = str(self.home / "missing")
        with self.assertRaisesRegex(FileNotFoundError, "TELA_EXECUTABLE"):
            backend.resolve_runtime(root)
        del os.environ["TELA_EXECUTABLE"]
        self.assertEqual(backend.resolve_runtime(root), (manual, "manual"))
        (root / ".runtime" / install.MANUAL_RUNTIME).unlink()
        self.assertEqual(backend.resolve_runtime(root), (shared, "shared"))
        del os.environ["TELA_HOME"]
        self.assertEqual(backend.resolve_runtime(root), (user, "user"))
        self.assertEqual(backend.runtime_root(backend.find_executable()), user.parent.parent)
        link.unlink()
        self.assertEqual(backend.resolve_runtime(root), (local, "local"))
        local.unlink()
        self.assertEqual(backend.resolve_runtime(root), (on_path, "PATH"))

    def test_mixed_prefix_and_abi_cache(self):
        exe = self.make_runtime(self.home / ".local")
        for version, filename, api in (("0.5.18", "libh3.so", "h3"), ("0.5.20", "libtela.so", "tela"),
                                       ("0.5.21", "libtela.so", "tela"), ("0.5.26", "libtela.so", "tela")):
            self.identity.return_value = (version, 5)
            lib = self.home / ".local/lib" / filename
            self.assertEqual(backend.find_executable(), exe)
            self.assertEqual(backend.find_h3_library(exe), lib)
            self.assertEqual(self.run.call_args.args[0][-3:], ["--verify-abi", str(lib), api])
            self.assertEqual(backend.find_executable(), exe)
        self.assertEqual(self.run.call_count, 4)
        lib.write_bytes(b"replaced")
        self.run.return_value.stdout = "4"
        with self.assertRaisesRegex(RuntimeError, "CLI.*5.*library.*4"):
            backend.find_executable()
        self.run.return_value = Mock(returncode=1, stderr="Tela ABI size mismatch for Outputs.")
        with self.assertRaisesRegex(RuntimeError, "ABI size mismatch"):
            backend.find_executable()

    def test_unknown_version_and_wrong_abi_fail_closed(self):
        self.make_runtime(self.home / ".local")
        for identity in (("0.5.99", 5), ("0.5.20", 4), ("0.5.26", 4)):
            self.identity.return_value = identity
            with self.assertRaisesRegex(RuntimeError, "Unsupported ARM64"):
                backend.find_executable()
        self.run.assert_not_called()

    def test_runtime_status_with_and_without_a_local_install(self):
        status = runtime.check_runtime_status()
        self.assertFalse(status["runtime_ready"])
        self.assertTrue(status["external"])
        self.assertNotIn("download", status)
        self.assertFalse(status["media"]["install_supported"])
        self.assertEqual(set(status["media"]["errors"]), {"ffmpeg", "ffprobe"})
        self.assertIn("TELA_EXECUTABLE", status["status"])
        exe = self.make_runtime(self.home / ".local")
        self.identity.return_value = ("0.5.26", 5)
        gpu = dict(name="NVIDIA GB10", cc=121, unified=True, kernel_image_ok=True, cuda_toolkit="13.0", version="0.5.26",
                   vram_total_mb=124607, vram_free_mb=64000, library=str(backend.find_h3_library(exe)), abi_version=5)
        with patch.object(runtime, "probe_tela_runtime", return_value=gpu):
            status = runtime.check_runtime_status()
            self.assertTrue(status["runtime_ready"])
            self.assertTrue(status["external"])
            for detail in ("aarch64", "GB10", "SM 12.1", "unified memory", "13.0", "libtela.so", "ABI 5",
                           "0.5.26", "Model residency", "CUDA kernel check passed"):
                self.assertIn(detail, status["status"])
            self.assertNotIn("active_build", status)
            (self.home / ".local/assets/qwen3vl-act-scales.safetensors").unlink()
            failure = runtime.check_runtime_status()
            self.assertFalse(failure["runtime_ready"])
            self.assertIn("qwen3vl", failure["status"])


@unittest.skipUnless(sys.platform == "linux", "Linux CLI switching")
class SparkBuildTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.link = Path(temp.name) / "bin/tela"
        self.link.parent.mkdir()
        self.prefix = Path(temp.name) / "opt/tela" / builder.TAG
        self.target = self.prefix / "bin/tela"
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"new")
        self.target.chmod(0o755)

    def test_missing_kernel_image_blocks_activation_even_if_cuda_initialized(self):
        for name in builder.REQUIRED:
            path = self.prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        gpu = dict(ok=True, name="GB10", cc=121, kernel_image_ok=False, support="no_kernel_image")
        report = dict(gpu=gpu, version=builder.TAG[1:], abi_version=5)
        self.link.write_bytes(b"old")
        with (patch.object(builder, "verify_runtime"),
              patch.object(builder.subprocess, "run", return_value=Mock(stdout=json.dumps(report)))):
            with self.assertRaisesRegex(RuntimeError, "no_kernel_image"):
                builder.activate(self.link, self.prefix)
        self.assertEqual(self.link.read_bytes(), b"old")
        self.assertFalse(builder.backup_path(self.link, self.prefix).exists())

    def test_rollback_restores_executable_or_relative_symlink(self):
        legacy = self.link.with_name("tela.previous")
        legacy.write_bytes(b"0.5.18")
        for symlink in (False, True):
            with self.subTest(symlink=symlink), patch.object(builder, "verify"):
                if symlink:
                    self.link.symlink_to("old")
                self.link.write_bytes(b"old")
                self.link.chmod(0o755)
                builder.activate(self.link, self.prefix)
                builder.activate(self.link, self.prefix)
                self.assertEqual(self.link.resolve(), self.target)
                self.assertEqual(builder.backup_path(self.link, self.prefix).read_bytes(), b"old")
                builder.rollback(self.link, self.prefix)
                self.assertEqual(legacy.read_bytes(), b"0.5.18")
                self.assertEqual(self.link.is_symlink(), symlink)
                self.assertEqual(self.link.read_bytes(), b"old")
                self.link.unlink()

    def test_verify_failure_or_existing_backup_preserves_cli(self):
        self.link.write_bytes(b"old")
        with patch.object(builder, "verify", side_effect=RuntimeError("incompatible")):
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                builder.activate(self.link, self.prefix)
        backup = builder.backup_path(self.link, self.prefix)
        self.assertFalse(backup.exists())
        backup.write_bytes(b"other")
        with patch.object(builder, "verify"), self.assertRaisesRegex(RuntimeError, "backup"):
            builder.activate(self.link, self.prefix)
        with self.assertRaisesRegex(RuntimeError, "Nothing changed"):
            builder.rollback(self.link, self.prefix)
        self.assertEqual(backup.read_bytes(), b"other")
        self.assertEqual(self.link.read_bytes(), b"old")

    def test_failed_switch_leaves_backup_slot_free(self):
        self.link.write_bytes(b"old")
        with patch.object(builder, "verify"), patch.object(Path, "replace", side_effect=OSError("busy")):
            with self.assertRaisesRegex(OSError, "busy"):
                builder.activate(self.link, self.prefix)
        self.assertEqual(self.link.read_bytes(), b"old")
        self.assertFalse(builder.backup_path(self.link, self.prefix).exists())

    def test_wrong_source_revision_cannot_build(self):
        cache = Path(self.link).parent
        (cache / "source").mkdir()
        with (patch.object(builder.subprocess, "check_output", return_value="wrong"),
              patch.object(builder.subprocess, "run") as run):
            with self.assertRaisesRegex(RuntimeError, builder.COMMIT):
                builder.build(cache, self.prefix / "new", 1)
            run.assert_not_called()
