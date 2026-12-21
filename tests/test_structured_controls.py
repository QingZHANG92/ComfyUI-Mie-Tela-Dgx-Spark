import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

sampler = load_plugin_module("sampler_v2")
media = load_plugin_module("media_v2")
up = load_plugin_module("upscaler")
legacy = load_plugin_module("legacy_controls")


def custom(name, value):
    return {name: "Custom", "value": value}


class StructuredInputTests(unittest.TestCase):
    def test_runtime_resets_overrides_and_distinguishes_full_speed(self):
        run = sampler.TelaRuntimeSettingsV2.execute
        previous = {"custom_vram_budget": "6gb", "gpu_limit": "75"}
        opts = run(options=previous, vram_budget=dict(vram_budget="Custom", amount=7230, unit="MB"),
                   ram_budget=dict(ram_budget="Custom", amount=48, unit="GB"),
                   gpu_limit=dict(gpu_limit="Custom", percent=100)).args[0]
        self.assertEqual(opts, {"vram_budget": "7230mb", "ram_budget": "48gb", "gpu_limit": "100"})
        self.assertEqual(previous["custom_vram_budget"], "6gb")
        reset = run(options=opts, vram_budget=dict(vram_budget="auto", amount=0),
                    gpu_limit=dict(gpu_limit="default", percent=55)).args[0]
        self.assertEqual(reset, {"vram_budget": "auto", "ram_budget": "48gb", "gpu_limit": ""})
        for invalid in [dict(gpu_limit=dict(gpu_limit="Custom", percent=9)),
                        dict(ram_budget=dict(ram_budget="Custom", amount=1025, unit="GB"))]:
            with self.assertRaises(ValueError):
                run(**invalid)

    def test_modifiers_preserve_defaults_and_zero(self):
        params = up.upscale_values(dict(scale=custom("scale", 1.5), seed=custom("seed", 0),
            family=dict(family="SeedVR2", detail=1, batch={"batch": "auto"},
                        overlap=custom("overlap", 0), tile={"tile": "default", "value": 512},
                        noise=custom("noise", 0.0))))
        self.assertEqual(up.upscale_spec("model", None, **params), "model:x1.5:seed=0:batch=0:overlap=0:noise=0")
        for key, value in [("batch", 4), ("detail", 1.1), ("interval", 0), ("tile", -1), ("noise", float("nan"))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                up.modifier(key, custom(key, value))
        self.assertEqual(up.modifier("batch", custom("batch", 13)), "13")

    def test_frame_pins_both_modes(self):
        run = sampler.TelaRef2VAFramePinsV2.execute
        batch = torch.zeros(3, 2, 2, 3)
        for mode, expected in [(dict(frame_indices="Consecutive", start=5), [5, 6, 7]),
                               (dict(frame_indices="Custom", indices="0,12,24"), [0, 12, 24])]:
            self.assertEqual([i for i, _ in run(batch, mode).args[0]], expected)
        with self.assertRaises(ValueError):
            run(batch, dict(frame_indices="Custom", indices="1,2"))

    def test_viggle_sigmas_and_picture_order(self):
        pack = media.TelaViggleOptions.execute
        opts = pack(pins="none,0", sigmas=torch.tensor([1., .5, 0.])).args[0]
        self.assertEqual(opts["media"][1]["knots"], "1,0.5,0")
        with self.assertRaises(ValueError):
            pack(sigmas=torch.tensor([0., 1.]))
        with patch.object(media.TelaViggleRemake, "execute") as render:
            for n in (1, 2):
                refs = {"ref_image_0": torch.zeros(n, 2, 2, 3)}
                if n == 1:
                    with self.assertRaisesRegex(ValueError, "Picture 2"):
                        media.TelaViggleRemakeV2.execute(opts, frames=22, reference_images=refs)
                else:
                    media.TelaViggleRemakeV2.execute(opts, frames=22, reference_images=refs)
            self.assertEqual(render.call_count, 1)
            self.assertEqual(render.call_args.kwargs["pins"], "none,0")

    def test_ideogram_match_discards_dimensions(self):
        options = media.TelaIdeogramOptions.execute().args[0]
        with patch.object(media.TelaIdeogramImage, "execute") as render:
            for mode in ("custom", "match first picture"):
                media.TelaIdeogramImageV2.execute(options, size_mode=mode, width=512, height=768)
                args = load_plugin_module("ideogram_node").ideogram_args(
                    "c", "te", "vae", "text", render.call_args.kwargs["size_mode"], 512, 768, 12, 42,
                    "auto", "default", ["image.png"], [])
                self.assertEqual("--size" in args, mode == "custom")
                self.assertIn("image.png", args)

    def test_published_node_ids_keep_their_widget_layouts(self):
        for original, current, node_id, order in [
            (sampler.TelaRuntimeSettings, sampler.TelaRuntimeSettingsV2, "MieTelaRuntimeSettings",
             ["vram_budget", "custom_vram_budget", "attention_mode", "vae_tileshare", "residency_policy",
              "preload_codecs", "ram_budget", "gpu_limit", "refiner_residency", "options"]),
            (sampler.TelaRef2VAFramePins, sampler.TelaRef2VAFramePinsV2, "MieTelaRef2VAFramePins",
             ["images", "frame_indices", "frame_pins"]),
            (media.TelaUpscalerOptions, media.TelaUpscalerOptionsV2, "MieTelaUpscalerOptions",
             ["upscaler", "decoder", "scale", "quant", "seed", "family", "options"]),
        ]:
            with self.subTest(node=node_id):
                old, new = original.define_schema(), current.define_schema()
                self.assertEqual(old.node_id, node_id)
                self.assertTrue(old.is_deprecated)
                self.assertEqual([p.id for p in old.inputs], order)
                self.assertEqual(new.node_id, node_id + "V2")
                self.assertFalse(new.is_deprecated)
                self.assertEqual(old.outputs, new.outputs)

    def test_old_and_new_options_interoperate(self):
        runtime = sampler.TelaRuntimeSettings.execute(vram_budget="auto", custom_vram_budget="7230mb",
                                                      gpu_limit="65%").args[0]
        self.assertEqual(sampler.TelaRuntimeSettingsV2.execute(
            options=runtime, vram_budget={"vram_budget": "12gb"}).args[0],
            {"vram_budget": "12gb", "gpu_limit": "65%"})
        old = media.TelaUpscalerOptions.execute(options=runtime, scale="1.5", seed="0",
            family={"family": "SeedVR2", "batch": "0", "noise": "0"}).args[0]
        new = media.TelaUpscalerOptionsV2.execute(options=runtime, scale=custom("scale", 1.5),
            seed=custom("seed", 0), family={"family": "SeedVR2", "batch": {"batch": "auto"},
                                         "noise": custom("noise", 0)}).args[0]
        self.assertEqual(old, new)
        batch = torch.zeros(2, 2, 2, 3)
        pins = sampler.TelaRef2VAFramePins.execute(batch, "0,4").args[0]
        combined = sampler.TelaRef2VAFramePinsV2.execute(batch, {"frame_indices": "Consecutive", "start": 5},
                                                        frame_pins=pins).args[0]
        self.assertEqual([i for i, _ in combined], [0, 4, 5, 6])

    def test_original_and_dynamic_size_prompts(self):
        for node, values, expected in [
            ("MieTelaUpscalerOptions", {"family.batch": "0", "seed": "0", "scale": ""},
             {"family.batch": "0", "seed": "0", "scale": ""}),
            ("MieTelaRef2VAFramePins", {"frame_indices": ["7", 0]}, {"frame_indices": ["7", 0]}),
            ("MieTelaRuntimeSettings", {"custom_vram_budget": ["8", 0], "gpu_limit": "60%"},
             {"custom_vram_budget": ["8", 0], "gpu_limit": "60%"}),
            ("MieTelaIdeogramImageV2", {"size_mode": "custom", "size_mode.width": 512, "size_mode.height": 768},
             {"size_mode": "custom", "width": 512, "height": 768}),
            ("MieTelaIdeogramImageV2", {"size_mode": "match first picture"},
             {"size_mode": "match first picture", "width": 1024, "height": 1024}),
            ("MieTelaViggleRemakeV2", {"size": ["3", 0]}, {"size": ["3", 0]}),
            ("MieTelaViggleRemakeV2", {"size_mode": "Megapixels", "size_mode.megapixels": .6},
             {"size": "", "size_mode": "Megapixels", "megapixels": .6}),
            ("OtherNode", {"seed": "0"}, {"seed": "0"}),
        ]:
            for _ in range(2):
                legacy.upgrade_prompt({"prompt": {"1": {"class_type": node, "inputs": values}}})
                self.assertEqual(values, expected)
