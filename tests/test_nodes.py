import importlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

nodes = load_plugin_module("nodes")


class NodesHelperTest(unittest.TestCase):
    def test_plato_keys_in_local_and_shared_libraries(self):
        with (patch.object(nodes.folder_paths, "models_dir", "local/models", create=True),
              patch.object(nodes.folder_paths, "get_folder_paths",
                           return_value=["shared/text_encoders", "shared/clip", "local/models/text_encoders"]),
              patch.object(nodes.folder_paths, "add_model_folder_path", create=True) as register):
            nodes.register_plato_keys()
            self.assertEqual([args.args for args in register.call_args_list], [
                ("plato_keys", str(pathlib.Path("local/models/plato_keys"))),
                ("plato_keys", str(pathlib.Path("shared/plato_keys"))),
            ])
        with patch.object(nodes.folder_paths, "get_filename_list", return_value=["folder/key.safetensors"]):
            for kind in ("MieTelaH3Models", "MieTelaH3ImageOptions"):
                inputs = {"plato_key": "folder\\key.safetensors"}
                nodes.normalize_prompt_model_paths({"prompt": {"1": {"class_type": kind, "inputs": inputs}}})
                self.assertEqual(inputs["plato_key"], "folder/key.safetensors")

    def test_ordered_reference_pictures_sorts_double_digit_indices_numerically(self):
        refs = {
            "ref_image_2": "second",
            "ref_image_10": "tenth",
            "ref_image_1": "first",
            "ref_image_0": None,
        }
        self.assertEqual(nodes.ordered_reference_pictures(refs), ["first", "second", "tenth"])

    def test_save_reference_strips_alpha_and_expands_grayscale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            rgba = torch.ones((1, 4, 6, 4), dtype=torch.float32)
            rgba_path = nodes.save_reference(rgba, root / "rgba.png")
            with Image.open(rgba_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (6, 4))

            gray = torch.full((1, 4, 6, 1), 0.5, dtype=torch.float32)
            gray_path = nodes.save_reference(gray, root / "gray.png")
            with Image.open(gray_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (6, 4))

    def test_lora_strength_range_and_defaults(self):
        refine = load_plugin_module("refine_node")
        for cls, key, default, step in (
            (nodes.TelaAddLoRA, "strength", 1.0, 0.05),
            (nodes.TelaRender, "lora_strength", 1.0, 0.05),
            (refine.TelaRefineLatent, "lora_strength", 0.75, 0.01),
        ):
            with self.subTest(node=cls.__name__):
                port = next(p for p in cls.define_schema().inputs if p["id"] == key)
                self.assertEqual((port["min"], port["max"]), (-10.0, 10.0))
                self.assertEqual((port["default"], port["step"]), (default, step))

    def test_lora_stack_forwards_extreme_weights_without_clipping(self):
        with patch.object(nodes.folder_paths, "get_full_path_or_raise", side_effect=lambda _, name: name):
            stack = nodes.TelaAddLoRA.execute("a.safetensors", -10.0, "branch").args[0]
            stack = nodes.TelaAddLoRA.execute("skip.safetensors", 0.0, "auto", stack).args[0]
            stack = nodes.TelaAddLoRA.execute("b.safetensors", 10.0, "fold", stack).args[0]
        self.assertEqual([entry.argument().split(".safetensors")[-1] for entry in stack],
                         [":-10:branch", ":10:fold"])

    def test_lora_rows_append_in_order_and_keep_legacy_stack(self):
        names = ["角色/猫.safetensors", "style.safetensors"]
        rows = [
            {"lora": "角色\\猫.safetensors", "strength": -10, "apply_mode": "ref"},
            {"lora": "muted.safetensors", "strength": 0},
            {"lora": "none"},
            {"lora": "style.safetensors", "strength": 10, "apply_mode": "fold"},
        ]
        with patch.object(nodes.folder_paths, "get_filename_list", return_value=names), \
             patch.object(nodes.folder_paths, "get_full_path_or_raise", side_effect=lambda _, name: name):
            add = nodes.TelaAddLoRA.execute
            prev = add("old.safetensors", 1, "branch").args[0]
            stack = add("first.safetensors", 0.4, "auto", prev, json.dumps(rows)).args[0]
            self.assertEqual(len(prev), 1)
            self.assertEqual([(item.path.name, item.strength, item.mode) for item in stack], [
                ("old.safetensors", 1, "branch"), ("first.safetensors", 0.4, "auto"),
                ("猫.safetensors", -10, "ref"), ("style.safetensors", 10, "fold"),
            ])
            extras = add("none", 1, "auto", extra_loras=json.dumps([{"lora": names[1]}])).args[0]
            self.assertEqual((extras[0].strength, extras[0].mode), (1, "auto"))

    def test_lora_rows_validate_file_mode_and_weight(self):
        with patch.object(nodes.folder_paths, "get_filename_list", return_value=["ok.safetensors"]):
            for raw in ("bad", "{}", "null"):
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "JSON list"):
                    nodes.TelaAddLoRA.execute("none", 1, "auto", extra_loras=raw)
            invalid = [{"lora": "../outside.safetensors"}, {"apply_mode": "invalid"}]
            invalid.extend({"strength": v} for v in (False, -11, 10.1, "1", float("nan")))
            for entry in invalid:
                raw = json.dumps([{"lora": "ok.safetensors", **entry}])
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "LoRA 2"):
                    nodes.TelaAddLoRA.execute("none", 1, "auto", extra_loras=raw)

    def test_add_lora_supports_ref_mode_and_skips_zero_strength(self):
        schema = nodes.TelaAddLoRA.define_schema()
        mode_input = next(item for item in schema.inputs if item["id"] == "apply_mode")
        self.assertEqual(mode_input["options"], ["branch", "fold", "ref", "auto"])
        self.assertEqual(mode_input["default"], "auto")

        with tempfile.TemporaryDirectory() as folder:
            lora_file = pathlib.Path(folder) / "test.safetensors"
            lora_file.write_bytes(b"weights")
            with patch.object(nodes.folder_paths, "get_full_path_or_raise", return_value=str(lora_file)):
                skipped = nodes.TelaAddLoRA.execute("test.safetensors", 0.0, "branch").args[0]
                self.assertEqual(skipped, ())
                added = nodes.TelaAddLoRA.execute("test.safetensors", 0.6, "ref").args[0]
                self.assertEqual(len(added), 1)
                self.assertEqual(added[0].mode, "ref")


if __name__ == "__main__":
    unittest.main()
