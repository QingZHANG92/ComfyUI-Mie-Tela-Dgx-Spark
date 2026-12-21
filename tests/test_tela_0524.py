"""0.5.24 option translation, file inputs and rendering paths."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from _comfy_stubs import load_plugin_module

backend = load_plugin_module("backend")
v2 = load_plugin_module("sampler_v2")
ref = load_plugin_module("refvsr_node")
media = load_plugin_module("cli_media")
ideo = load_plugin_module("ideogram_node")
sampler = load_plugin_module("sampler_node")


class Tela0524Tests(unittest.TestCase):
    def test_fixed_schedule_depends_on_selected_runtime_without_mutating_graph(self):
        opts = {"spectral": "fixed:0.65@0,1@2", "ram-budget": "16gb"}
        for version, prefix in [("0.5.23", "fixed"), ("0.5.24", "on"), ("0.5.25", "on"), ("0.5.26", "on")]:
            with patch.object(backend, "manual_runtime_identity", return_value=(version, 5)):
                new = backend.spectral_wire_options(opts, Path(__file__))
                self.assertEqual(new["spectral"], prefix + ":0.65@0,1@2")
                self.assertEqual(new["ram-budget"], "16gb")
                self.assertEqual(opts["spectral"], "fixed:0.65@0,1@2")
        self.assertEqual(backend.spectral_wire_options(None, None), {})

    def test_speed_and_cache(self):
        build = v2.TelaSpectralSettings.execute
        for mode, schedule, expected in [("speed", "ignored", "speed:0.02:0.5"),
                                        ("speed fixed", "on:20x36@0,1@2", "speed:20x36@0,1@2")]:
            options = build(mode, .02, .5, schedule).args[0]
            settings = v2.TelaStepCacheSettings.execute(options=options).args[0]
            args = media.runtime_args(settings, h3=True)
            self.assertEqual(args[args.index("--step-cache") + 1], "liteca")
            self.assertEqual(args[args.index("--spectral") + 1], expected)
            self.assertNotIn("step_cache", options)

    def test_cache_first_pass_and_replay(self):
        model = v2.TelaH3Models.execute("base", "text", "video", "audio").args[0]
        latent = {"samples": torch.zeros((1, 24, 7, 12, 20))}
        with (patch.object(sampler, "encode_conditions", return_value=([], None)),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as gen,
              patch.object(sampler, "refine_latent", return_value={}) as replay,
              patch.object(sampler, "sampler_outputs")):
            for start, fn in (("empty latent", gen), ("input latent", replay)):
                v2.TelaFL2VASamplerV2.execute(model, "prompt", latent, options={"step_cache": "liteca"}, start_from=start)
                self.assertEqual(fn.call_args.kwargs["host_options"]["step-cache"], "liteca")

    def test_strict_fastpath_runtime_settings(self):
        settings = v2.TelaRuntimeSettingsV2.execute
        model = v2.TelaH3Models.execute("base", "text", "video", "audio").args[0]
        latent = {"samples": torch.zeros((1, 24, 7, 12, 20))}
        options = {}
        with (patch.object(sampler, "encode_conditions", return_value=([], None)),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as gen,
              patch.object(sampler, "refine_latent", return_value={}) as replay,
              patch.object(sampler, "sampler_outputs")):
            for mode in (None, "on", "off", "default"):
                options = settings(options=options, **({"strict_fastpath": mode} if mode else {})).args[0]
                expected = {} if mode in (None, "default") else {"strict-fastpath": mode}
                self.assertEqual(media.runtime_args(options), ["--strict-fastpath", mode] if expected else [])
                for start, fn in (("empty latent", gen), ("input latent", replay)):
                    v2.TelaFL2VASamplerV2.execute(model, "prompt", latent, options=options, start_from=start)
                    self.assertEqual(fn.call_args.kwargs["host_options"], expected)
        with self.assertRaisesRegex(ValueError, "Strict Fastpath"):
            media.runtime_args({"strict_fastpath": True})

    def test_codec_switch_drops_old_preset(self):
        build = ref.TelaVideoEncodingOptions.execute
        options = build({"codec": "h264_nvenc", "preset": "p4"}).args[0]
        self.assertEqual(media.runtime_args(options), ["--video-codec", "h264_nvenc", "--video-preset", "p4"])
        auto = build({"codec": "auto"}, options).args[0]
        self.assertEqual(media.runtime_args(auto), ["--video-codec", "auto"])
        self.assertEqual(media.runtime_args({}), [])

    def test_canvas_and_white_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            image = torch.zeros(1, 2, 2, 3)
            mask = torch.tensor([[[0., 1.], [.5, 0.]]])
            args = ideo.canvas_args(work, image, mask, .7, "auto", True, True, 2, 3)
            self.assertIn(str(work / "mask.png") + ":invert:grow=2:feather=3", args)
            self.assertIn("--facefix", args)
            with Image.open(work / "mask.png") as png:
                self.assertEqual(png.tobytes(), bytes([0, 255, 128, 0]))
            args = ideo.canvas_args(work, image, None, .5, "off", False, False, 0, 0)
            self.assertNotIn("--mask", args)
            self.assertNotIn("--size", args)
