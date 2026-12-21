"""Spectral tracing is opt-in and the runtime owns combination checks."""
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

v2 = load_plugin_module("sampler_v2")
sampler = load_plugin_module("sampler_node")
media = load_plugin_module("cli_media")


class SpectralTests(unittest.TestCase):
    def test_mode_switch_preserves_other_settings_and_only_sends_active_fields(self):
        original = {"gpu_limit": "70"}
        build = v2.TelaSpectralSettings.execute
        automatic = build(options=original).args[0]
        self.assertEqual(automatic, {"gpu_limit": "70", "spectral": "on"})
        self.assertNotIn("spectral", original)
        for mode, schedule, expected in [
            ("on", "discarded", "on:0.02:0.75"),
            ("fixed", " 0.65@0,1.0@2 ", "fixed:0.65@0,1.0@2"),
            ("fixed", "fixed:24x40@0,1@2", "fixed:24x40@0,1@2"),
            ("fixed", "", "fixed:"),
            ("off", "discarded", "off"),
        ]:
            opts = build(mode, 0.02, 0.75, schedule, automatic).args[0]
            self.assertEqual(opts["spectral"], expected)
            argv = media.runtime_args(opts, h3=True)
            self.assertEqual(argv.count("--spectral"), 1)
            self.assertEqual(argv[argv.index("--spectral") + 1], expected)
            self.assertIn("--gpu-limit", argv)
        self.assertEqual(automatic["spectral"], "on")
        self.assertNotIn("--spectral", media.runtime_args(original, h3=True))

    def test_native_generation_replay_and_legacy_default(self):
        model = v2.TelaH3Models.execute("base", "text", "video", "audio").args[0]
        latent = {"samples": torch.zeros((1, 24, 7, 12, 20))}
        opts = v2.TelaSpectralSettings.execute().args[0]
        window = v2.TelaWindowSettings.execute(window_frames=56, options=opts).args[0]
        with (patch.object(sampler, "encode_conditions", return_value=([], None)),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate,
              patch.object(sampler, "refine_latent", return_value={}) as refine,
              patch.object(sampler, "sampler_outputs")):
            for cls in (v2.TelaFL2VASamplerV2, v2.TelaRef2VASamplerV2):
                cls.execute(model, "prompt", latent, options=window)
                self.assertEqual(generate.call_args.kwargs["host_options"]["spectral"], "on")
                self.assertEqual(generate.call_args.kwargs["window_settings"]["window_frames"], 56)
                cls.execute(model, "prompt", latent, options=opts, start_from="input latent")
                self.assertEqual(refine.call_args.kwargs["host_options"]["spectral"], "on")
                cls.execute(model, "prompt", latent)
                self.assertNotIn("spectral", generate.call_args.kwargs["host_options"])
