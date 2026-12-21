"""Contracts for Tela 0.5.22, including both legacy and native audio paths."""
import base64
import contextlib
import ctypes as c
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from _comfy_stubs import load_plugin_module

backend = load_plugin_module("backend")
sampler = load_plugin_module("sampler_node")
v2 = load_plugin_module("sampler_v2")
worker = load_plugin_module("latent_worker")


class RuntimeContracts(unittest.TestCase):
    def test_real_doctor_formats_and_failures(self):
        for unit, ok in [("GB", True), ("GiB", True), ("MiB", False), ("", False)]:
            line = f"gpu RTX 5080 (sm_120) | 14.6 {unit} / 15.9 {unit} free | supported"
            with patch.object(backend.subprocess, "run", return_value=Mock(stdout="tela doctor v0.5.22 (abi v5)\n" + line)):
                gpu = backend.read_doctor_text([], {}, 0)["gpu"]
                self.assertEqual(gpu["ok"], ok)
                if ok:
                    self.assertEqual(gpu["vram_total_mb"], 16282)

    def test_real_diagnostic_error_is_preserved(self):
        with (patch.object(backend.subprocess, "run", return_value=Mock(stdout="", stderr="other failure")),
              patch.object(backend, "read_doctor_text") as fallback):
            with self.assertRaisesRegex(RuntimeError, "other failure"):
                backend.probe_tela_runtime(Path("tela.exe"))
            fallback.assert_not_called()

    def test_log_levels_and_per_run_dedup(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "tela.log"
            log.write_text("preview disabling TAE preview for this render: x\n"
                           "tela: warning: duplicate LoRA skipped\n" * 2)
            with self.assertLogs(backend.logger, "INFO") as records:
                for _ in range(2):
                    backend._emit_tela_summary(log)
            self.assertEqual(sum("WARNING" in l and "duplicate" in l for l in records.output), 2)
            self.assertEqual(sum("INFO" in l and "disabling TAE" in l for l in records.output), 4)
            log.write_text("")
            with self.assertNoLogs(backend.logger, "INFO"):
                backend._emit_tela_summary(log)

    def test_pcm_reason_reaches_worker_and_comfy_logs(self):
        for lib, reason in [(object(), "getter_unavailable"),
                            (Mock(tela_get_audio_latent=Mock(return_value=0)), "empty_result")]:
            with contextlib.redirect_stderr(StringIO()) as captured:
                self.assertIsNone(worker.generated_audio_latent(lib, None, 207))
            self.assertIn("source=pcm fallback=" + reason, captured.getvalue())
            with tempfile.TemporaryDirectory() as folder:
                log = Path(folder) / "test.log"
                log.write_text(captured.getvalue())
                with self.assertLogs(backend.logger, "INFO") as records:
                    backend._emit_tela_summary(log)
                self.assertIn(reason, records.output[0])
                self.assertIn("Audio VAE", records.output[0])

    def test_failure_does_not_use_pcm_and_replay_requires_data(self):
        lib = Mock(tela_get_audio_latent=Mock(return_value=1), h3_error=Mock(return_value=b"native error"))
        with contextlib.redirect_stderr(StringIO()) as captured:
            with self.assertRaisesRegex(RuntimeError, "native error"):
                worker.generated_audio_latent(lib, None, 207)
        self.assertNotIn("pcm", captured.getvalue())
        with self.assertRaisesRegex(RuntimeError, "invalid audio"):
            worker.copy_audio_latent(Mock(return_value=0), None, 207)

    def test_gpu_limit_default_and_chaining(self):
        for raw, expected in [("", None), (" ", None), ("10", 10), (" 60% ", 60), (100, 100)]:
            self.assertEqual(sampler.parse_gpu_limit(raw), expected)
        for raw in ("9", "101%", True, "True", False, "60.0", "60%%", 10.0, "off", "auto", "-5"):
            with self.assertRaises(ValueError):
                sampler.parse_gpu_limit(raw)
        r = v2.TelaRuntimeSettings.execute
        prev = r(gpu_limit="60").args[0]
        self.assertEqual(r(options=prev).args[0]["gpu_limit"], "60")
        self.assertEqual(r(options=prev, gpu_limit="").args[0]["gpu_limit"], "")

    def test_settings_to_generation_and_replay(self):
        model = v2.TelaH3Models.execute("base", "text", "video", "audio").args[0]
        latent = {"samples": torch.zeros((1, 24, 7, 12, 20))}
        opts = v2.TelaRuntimeSettings.execute(gpu_limit="60%", refiner_residency="host").args[0]
        guide = v2.TelaGuidanceSettings.execute(3, "负面", "zero-star", "7,8", opts).args[0]
        settings = v2.TelaWindowSettings.execute(window_frames=56, options=guide).args[0]
        with (patch.object(sampler, "encode_conditions", return_value=([], None)),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate,
              patch.object(sampler, "refine_latent", return_value={}) as refine,
              patch.object(sampler, "sampler_outputs")):
            run = v2.TelaFL2VASamplerV2.execute
            run(model, "prompt", latent, options=settings)
            args = generate.call_args.kwargs
            self.assertEqual(args["host_options"], {"gpu-limit": "60", "refiner-residency": "host",
                                                     "guidance": "zero-star", "slg": "7,8"})
            self.assertEqual((args["cfg"], args["negative_prompt"]), (3, "负面"))
            self.assertFalse(args["force_single_pass"])
            self.assertEqual(args["window_settings"]["window_frames"], 56)
            run(model, "prompt", latent, options=opts, start_from="input latent")
            self.assertEqual(refine.call_args.kwargs["host_options"], {"gpu-limit": "60"})
            with self.assertRaisesRegex(ValueError, "replay request"):
                run(model, "prompt", latent, options=guide, start_from="input latent")
            run(model, "prompt", latent)
            self.assertEqual(generate.call_args.kwargs["host_options"], {})

    def test_native_guidance_and_window_reach_abi_and_do_not_leak(self):
        calls = []
        lib = Mock()

        def spec(engine, ptr):
            result = ptr._obj
            result.family, result.latent_c, result.fps = b"h3", 24, 24
            return 0

        def reject(engine, inputs, outputs):
            calls.append((inputs._obj.cfg_scale, inputs._obj.prompt_neg))
            return 1

        lib.h3_get_output_spec.side_effect = spec
        lib.h3_render.side_effect = reject
        lib.h3_error.return_value = b"upstream render failure"
        lib.h3_open.return_value = 1
        lib.h3_set.return_value = 0
        job = dict(checkpoint="m", text_encoder="q", video_vae="v", audio_vae="a", tokenizer="t",
                   library="tela", seed=12, prompt="test", frames=124, height=544, width=960,
                   references=[], loras=[], sampler="euler", knots="1,0", vram_budget="auto")
        custom = dict(cfg=3.0, negative_prompt="负面", window_settings={"window_frames": 56},
                      host_options={"guidance": "zero-star", "slg": "7,8", "gpu-limit": "60"})
        session = worker.EngineSession()
        session.library = lib
        with patch.object(session, "load", return_value=(lib, 5, worker.InputsV5)):
            for settings in (custom, {}):
                with self.assertRaisesRegex(RuntimeError, "upstream render failure"):
                    worker.render({**job, **settings}, None, session)
        self.assertEqual(calls, [(3, "负面".encode()), (1, None)])
        options = list(lib.h3_open.call_args.args[0])
        reset = list(lib.h3_set.call_args.args[1])
        self.assertEqual(reset[0], b"reset")
        for option in (b"guidance=zero-star", b"slg=7,8", b"gpu-limit=60", b"window-frames=56"):
            self.assertIn(option, options)
            self.assertNotIn(option, reset)
        self.assertFalse(any(s.startswith(b"window-") for s in reset))

    def test_native_preview_density_and_no_frame(self):
        settings = dict(native_path="C:/a/taeh3.safetensors", frames=4, fps=30, factors=[], bias=[])
        self.assertEqual(worker.preview_option({"live_preview": settings, "frames": 124}),
                         "preview=C:/a/taeh3.safetensors:fps=1")
        self.assertEqual(worker.preview_option({}), "preview=off")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.json"
            view = worker.LivePreview(dict(settings, path=str(path), frames=1), path)
            with contextlib.redirect_stderr(StringIO()) as output:
                view.submit(worker.ProgressEvent(), (2, 5))
            self.assertFalse(path.exists())
            self.assertFalse(output.getvalue())

    def test_native_preview_copies_and_downsizes_inside_callback(self):
        rgb = np.zeros((6, 80, 100, 3), dtype=np.uint8)
        rgb[:, :, :, 0] = np.arange(6)[:, None, None] * 45
        def get(engine, ptr, count, width, height, fps):
            c.cast(ptr, c.POINTER(worker.RGB))[0] = rgb.ctypes.data_as(worker.RGB)
            count._obj.value, height._obj.value, width._obj.value = rgb.shape[:3]
            return 0
        event = worker.ProgressEvent(decoded_rgb=rgb[3].ctypes.data_as(worker.RGB), decoded_w=100, decoded_h=80)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.json"
            settings = dict(path=str(path), native_path="taeh3", frames=3, size=64, factors=[], bias=[])
            view = worker.LivePreview(settings, path, Mock(tela_get_preview_frames=Mock(side_effect=get)))
            view.submit(event, (2, 5))
            rgb.fill(0)
            packet = json.loads(path.read_text())
            with Image.open(BytesIO(base64.b64decode(packet["webp"]))) as image:
                self.assertEqual(image.n_frames, 3)
                self.assertEqual(image.size[0], 64)
                image.seek(2)
                self.assertGreater(image.convert("RGB").getpixel((0, 0))[0], 190)
