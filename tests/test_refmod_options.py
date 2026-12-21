import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from _comfy_stubs import load_plugin_module

ref = load_plugin_module("refmod_options")
replay = load_plugin_module("refmod_replay")
sampler = load_plugin_module("sampler_node")
v2 = load_plugin_module("sampler_v2")


class RefModTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(ref.folder_paths, "get_filename_list",
                                       return_value=["a.safetensors", "dir/b.safetensors", "skip.pt"]))
        self.enterContext(patch.object(ref.folder_paths, "get_full_path_or_raise",
                                       side_effect=lambda _, name: str(self.work / name)))

    def options(self, **kwargs):
        return ref.TelaRefModOptions.execute(**kwargs).args[0]

    def test_optional_inputs_and_empty_passthrough(self):
        schema = ref.TelaRefModOptions.define_schema()
        self.assertEqual(schema.inputs[0]["options"], ["none", "a.safetensors", "dir/b.safetensors"])
        self.assertEqual([p.id for p in schema.inputs[-2:]], ["options", "refmods"])
        self.assertEqual([p["id"] for p in schema.outputs], ["options"])
        self.assertEqual(self.options(options={"cfg": 2}, strength=0, refmod="a.safetensors"), {"cfg": 2})

    def test_summary_reads_only_header_and_matches_bundle_members(self):
        path = self.work / "a.safetensors"
        shapes = [(1, 24, 1, 8, 8), (1, 32, 2, 40), (1, 24, 7, 8, 8), (1, 24, 1, 8, 8)]
        meta = {"_format_version": 5, "kind": "bundle",
                "members": [{"kind": kind} for kind in ("image", "audio", "video", "image")]}
        save_file({f"ref_{i}": torch.zeros(shape) for i, shape in enumerate(shapes)}, str(path),
                  metadata={"refmod_meta": json.dumps(meta)})
        with patch.object(replay, "_members", side_effect=AssertionError("must not read tensors")):
            self.assertEqual(replay.file_counts(path), dict(image=2, audio=1, video=1))
        path.unlink()

    def test_summary_accepts_legacy_audio_and_sidecar(self):
        path = self.work / "a.safetensors"
        save_file({"latent": torch.zeros(1, 32, 2, 40)}, str(path), metadata={"audio_refmod_meta": "{}"})
        self.assertEqual(replay.file_counts(path), dict(image=0, audio=1, video=0))
        save_file({"latent": torch.zeros(1, 24, 7, 8, 8)}, str(path))
        with self.assertRaisesRegex(ValueError, "missing RefMod metadata"):
            replay.file_counts(path)
        path.with_suffix(".json").write_text('{"kind":"video"}', encoding="utf8")
        self.assertEqual(replay.file_counts(path), dict(image=0, audio=0, video=1))

    def test_mixed_chain_preserves_members_weights_and_copies(self):
        video = torch.ones(1, 24, 3, 8, 8)
        member = SimpleNamespace(metadata=lambda: {"kind": "video", "latent_t": 3}, latent=video)
        previous = self.options(options={"cfg": 2}, refmod="a.safetensors", strength=0.5)
        out = self.options(options=previous, refmods=[(member, 0.75), (member, 0.75), (member, 0)],
                           refmod="a.safetensors", copies=2,
                           extra_refmods=json.dumps([dict(refmod=r"dir\b.safetensors", strength=0.4, copies=3)]))
        self.assertEqual(len(previous["refmod_entries"]), 1)
        self.assertEqual(out["cfg"], 2)
        with patch("safetensors.torch.save_file") as save:
            args = [entry.argument(self.work, i) for i, entry in enumerate(out["refmod_entries"])]
        self.assertEqual(args, [f"{self.work / 'a.safetensors'}:0.5:1",
                                f"{self.work / 'refmod-1.safetensors'}:0.75:1",
                                f"{self.work / 'refmod-2.safetensors'}:0.75:1",
                                f"{self.work / 'a.safetensors'}:1.0:2",
                                f"{self.work / 'dir/b.safetensors'}:0.4:3"])
        self.assertEqual(save.call_count, 2)
        self.assertTrue(torch.equal(save.call_args.args[0]["latent"], video))
        self.assertEqual(json.loads(save.call_args.kwargs["metadata"]["refmod_meta"]), member.metadata())

    def test_invalid_settings(self):
        for kwargs in [dict(strength=True), dict(strength=1.01), dict(strength=-0.1), dict(copies=0),
                       dict(copies=11), dict(copies=1.5), dict(extra_refmods='{}'), dict(extra_refmods='['),
                       dict(refmod="../test.safetensors"), dict(refmods=[(object(), 1)])]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.options(**kwargs)

    def test_ref2va_without_pins_forwards_options_and_keeps_sampler_inputs(self):
        opts = self.options(refmod="a.safetensors")
        keywords = dict(samples={"samples": torch.zeros(1, 24, 7, 12, 20)},
                        model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
                        prompt="test", options=opts)
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent", return_value=({}, {}, None)) as generate):
            v2.TelaRef2VASamplerV2.execute(**keywords)
            self.assertEqual(generate.call_args.kwargs["pins"], ())
            self.assertEqual(generate.call_args.kwargs["refmods"], opts["refmod_entries"])
            for start in ("empty latent", "input latent"):
                with self.assertRaisesRegex(ValueError, "Ref2VA"):
                    v2.TelaFL2VASamplerV2.execute(**keywords, start_from=start)
            generate.assert_called_once()

    def test_replay_appends_loader_and_bundle_without_mutating_conditioning(self):
        video = torch.arange(24*3*2*4).reshape(1, 24, 3, 2, 4).half()
        audio = torch.arange(32*2*4).reshape(1, 32, 2, 4).float()
        meta = dict(kind="bundle", _format_version=5, members=[dict(kind="video"), dict(kind="audio")])
        save_file({"ref_0": video, "ref_1": audio}, self.work / "a.safetensors",
                  metadata={"refmod_meta": json.dumps(meta)})
        member = SimpleNamespace(latent=video[:, :, :1], metadata=lambda: dict(kind="image"))
        opts = self.options(refmods=[(member, 1)], refmod="a.safetensors", strength=.5, copies=2)
        original = {"kind": "image"}
        metadata = dict(minimax_refs=[original], minimax_keyframes=[{"frame": 0}])
        with (patch.object(sampler, "sampler_outputs"),
              patch.object(sampler, "generate_latent") as generate,
              patch.object(sampler, "encode_conditions", return_value=([[None, metadata]], None)),
              patch.object(sampler, "refine_latent") as refine):
            v2.TelaRef2VASamplerV2.execute(
                samples={"samples": torch.ones(1, 24, 7, 12, 20)}, prompt="test", options=opts,
                model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"),
                start_from="input latent", sampler="euler", steps=3, denoise=.2)
        generate.assert_not_called()
        refine.assert_called_once()
        updated = refine.call_args.args[2][0][1]
        self.assertEqual(metadata["minimax_refs"], [original])
        self.assertEqual(updated["minimax_keyframes"], metadata["minimax_keyframes"])
        blocks = updated["minimax_refs"]
        self.assertEqual([b["kind"] for b in blocks], ["image", "image", "video", "video", "audio", "audio"])
        self.assertEqual(blocks[2]["latent_t"], 3)
        self.assertEqual(blocks[4]["ref_audio_t"], 4)
        torch.testing.assert_close(blocks[1]["latent"], member.latent.float())
        torch.testing.assert_close(blocks[2]["latent"], .5 * (video.float() + video.float().mean((-2, -1), True)))
        torch.testing.assert_close(blocks[4]["audio_latent"], .5 * (audio + audio.mean(-1, True)))

    def test_replay_metadata_curve_and_retention(self):
        path = self.work / "a.safetensors"
        x = torch.arange(32*2*3).reshape(1, 32, 2, 3).float()
        save_file({"latent": x}, path)
        path.with_suffix(".json").write_text(json.dumps(dict(
            refmod_config=json.dumps(dict(retention="attribute_transfer", curve="fade_in")))))
        entries = self.options(refmod=path.name)["refmod_entries"]
        block, = replay.replay_blocks(entries)
        weights = torch.tensor([0., .2, .4])
        torch.testing.assert_close(block["audio_latent"], x * weights + x.mean(-1, True) * (1-weights))
        save_file({"latent": x}, path, metadata={"audio_refmod_meta": '{"refmod_config":{"retention":0}}'})
        self.assertEqual(replay.replay_blocks(entries), [])

    def test_replay_malformed_file_fails_before_encoding(self):
        path = self.work / "a.safetensors"
        for meta in ("{", '{"kind":"bundle"}', '{"kind":"image"}'):
            save_file({"latent": torch.zeros(1, 24, 1, 3, 4)}, path, metadata={"refmod_meta": meta})
            with (patch.object(sampler, "encode_conditions") as encode,
                  self.assertRaisesRegex(ValueError, "RefMod 1 .*a.safetensors")):
                v2.TelaRef2VASamplerV2.execute(
                    samples={"samples": torch.ones(1, 24, 7, 12, 20)}, prompt="test",
                    options=self.options(refmod=path.name), start_from="input latent",
                    model=dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio"))
            encode.assert_not_called()
