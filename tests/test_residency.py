import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from _comfy_stubs import load_plugin_module


residency = load_plugin_module("residency")


class ResidentWorkerTest(unittest.TestCase):
    def test_hook_forwards_new_optional_and_keyword_arguments_once(self):
        def free_memory(memory_required, device, keep_loaded=(), *, extra=False):
            return memory_required, device, keep_loaded, extra

        gpu = Mock(type="cuda", index=1)
        worker = Mock()
        manager = SimpleNamespace(free_memory=free_memory)
        with patch.object(residency, "_memory_hook_active", False), \
             patch.object(residency, "_workers", {gpu: worker}):
            residency.install_memory_hook(manager)
            residency.install_memory_hook(manager)
            self.assertTrue(residency._memory_hook_active)
            self.assertEqual(manager.free_memory(42, gpu, ["v"], extra=True), (42, gpu, ["v"], True))
            worker.release_for_pressure.assert_called_once()
            self.assertEqual(manager.free_memory(device=gpu, memory_required=1e30), (1e30, gpu, (), False))
            self.assertTrue(worker.release_for_pressure.call_args.kwargs["close"])

    def test_incompatible_hook_stays_one_shot(self):
        for method in (lambda device, memory_required: None,
                       lambda memory_required, *, device: None,
                       lambda memory_required, device=None: None, None):
            manager = SimpleNamespace(free_memory=method)
            with self.subTest(method=method), patch.object(residency, "_memory_hook_active", False):
                residency.install_memory_hook(manager)
                self.assertIs(manager.free_memory, method)
                self.assertFalse(residency._memory_hook_active)

    def test_residency_choices_and_saved_api_prompts(self):
        self.assertEqual(residency.POLICIES, ["Automatic", "Release After Run"])
        self.assertEqual(residency.normalize_residency("Follow Server Default"), "Automatic")
        for policy in residency.POLICIES:
            self.assertEqual(residency.normalize_residency(policy), policy)
        with self.assertRaises(ValueError):
            residency.normalize_residency("invalid")
        v1 = load_plugin_module("sampler_node")
        for cls in (v1.TelaFL2VASampler, v1.TelaRef2VASampler, load_plugin_module("sampler_v2").TelaRuntimeSettings):
            self.assertTrue(cls.validate_inputs() is True)
            self.assertTrue(cls.validate_inputs("Follow Server Default") is True)
            self.assertTrue(cls.validate_inputs("Release After Run") is True)
            self.assertIsInstance(cls.validate_inputs("invalid"), str)

    def test_runtime_settings_normalize_old_api_values_and_preserve_chained_policy(self):
        settings = load_plugin_module("sampler_v2").TelaRuntimeSettings
        previous = {"residency_policy": "Release After Run"}
        updated = settings.execute(options=previous, residency_policy="Follow Server Default").args[0]
        self.assertEqual(updated["residency_policy"], "Automatic")
        inherited = settings.execute(options=previous, vram_budget="auto").args[0]
        self.assertEqual(inherited["residency_policy"], "Release After Run")

    def test_handoff_targets_only_the_worker_device_and_skips_empty_model_list(self):
        backend = load_plugin_module("backend")
        manager = Mock()
        manager.loaded_models.side_effect = [[], [object()]]
        backend.prepare_vram_for_subprocess(manager, device="cuda:1")
        manager.free_memory.assert_not_called()
        backend.prepare_vram_for_subprocess(manager, device="cuda:1")
        manager.free_memory.assert_called_once_with(1e30, "cuda:1")
        manager.unload_all_models.assert_not_called()
        self.assertEqual(manager.soft_empty_cache.call_count, 2)

    def test_prepare_runs_under_worker_claim_on_cold_and_warm_calls(self):
        worker = residency.ResidentWorker(Mock(index=0))
        worker._send = Mock()
        worker._wait = Mock()
        worker._copy_log = Mock()
        def start(command, env, key):
            worker.process = Mock()
            worker.process.poll.return_value = None
            worker.key = key
        worker._start = Mock(side_effect=start)
        prepare = Mock(side_effect=lambda: self.assertTrue(worker.busy))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "render.npz"
            output.write_bytes(b"ok")
            for _ in range(2):
                worker.run([], "config", output, lambda: None, "video", key="same", env={},
                           prepare=prepare, release=False, progress_file=None, preview_file=None,
                           on_progress=None, on_media=None)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(worker._send.call_count, 2)
        worker._start.assert_called_once()

    def test_unload_waits_for_result_while_pressure_leaves_active_worker_alone(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock()
        worker._close = Mock()
        worker._send = Mock()
        self.assertTrue(worker._claim(wait=False))
        worker.release_for_pressure(lambda: 0, 1)
        worker._send.assert_not_called()
        worker.request_stop()
        worker.request_stop()
        worker._close.assert_not_called()
        worker._finish()
        worker._close.assert_called_once()
        self.assertFalse(worker.busy)
        self.assertFalse(worker.pending_stop)

    def test_pressure_checks_headroom_and_restores_idle_state(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock()
        worker._close = Mock()
        worker._send = Mock()
        worker._wait = Mock()
        worker.release_for_pressure(lambda: 2, 1)
        worker._send.assert_not_called()
        worker.release_for_pressure(Mock(side_effect=[0, 1]), 1)
        worker._send.assert_called_once_with("park")
        worker._close.assert_not_called()
        self.assertFalse(worker.busy)

    def test_pressure_logs_remaining_shortfall_and_closes_idle_worker(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock(pid=23)
        worker._close = Mock()
        worker._send = Mock()
        worker._wait = Mock()
        with self.assertLogs(residency.__name__, level="INFO") as logs:
            worker.release_for_pressure(Mock(side_effect=[1 << 20, 2 << 20]), 3 << 20)
        worker._close.assert_called_once()
        self.assertIn("still short", logs.output[-1])
        self.assertFalse(worker.busy)

    def test_park_timeout_closes_worker_and_explicit_unload_bypasses_park(self):
        worker = residency.ResidentWorker("cuda:0")
        worker.process = Mock(pid=23)
        worker._close = Mock()
        worker._send = Mock()
        worker._wait = Mock(side_effect=TimeoutError("park timeout"))
        with self.assertLogs(residency.__name__, level="WARNING") as logs:
            worker.release_for_pressure(lambda: 0, 1)
        self.assertIn("park timeout", logs.output[-1])
        self.assertFalse(worker.busy)
        worker.release_for_pressure(lambda: self.fail("unexpected VRAM check"), 1, close=True)
        worker._send.assert_called_once_with("park")
        self.assertEqual(worker._close.call_count, 2)

    @unittest.skipUnless(sys.platform == "win32", "covers Windows DLL loader and stdin interaction")
    def test_worker_can_import_native_dependencies_after_receiving_a_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            response = root / "response.json"
            config = root / "render.json"
            config.write_text(json.dumps({
                "library": str(root / "missing-h3.dll"), "width": 32, "height": 32,
                "frames": 5, "vram_budget": "auto",
            }), encoding="utf-8")
            worker = Path(residency.__file__).with_name("latent_worker.py")
            message = dict(operation="render", response=str(response), config=str(config),
                           output=str(root / "result"), device=0)
            with subprocess.Popen([sys.executable, str(worker), "--worker"], cwd=root, stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, encoding="utf-8",
                                  creationflags=subprocess.CREATE_NO_WINDOW) as process:
                try:
                    process.stdin.write(json.dumps(message) + "\n")
                    process.stdin.flush()
                    process.wait(timeout=8)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            result = json.loads(response.read_text(encoding="utf-8"))
            self.assertFalse(result["ok"])
            self.assertIn("missing-h3.dll", result["message"])
