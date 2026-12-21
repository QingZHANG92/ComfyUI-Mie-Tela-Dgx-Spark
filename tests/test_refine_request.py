import pathlib
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from latent_worker import generation_options
from refine_request import (
    align_audio_latent, build_request, condition_rows, fit_audio_to_frames,
    h3_audio_steps, make_start, sampling_profile, silent_audio,
    simple_refine_sigmas, temporal_noise_mask, video_geometry,
)

class TelaRefineRequestTest(unittest.TestCase):
    def test_missing_h3_internals_give_actionable_error(self):
        with patch.dict(sys.modules, {"comfy.ldm.minimax.model": None}):
            with self.assertRaisesRegex(RuntimeError, "Update ComfyUI"):
                build_request(None, None, [], [], 1)

    def test_only_temporal_video_masks_are_supported_for_replay(self):
        video = torch.zeros(1, 24, 2, 4, 4)
        weights = torch.tensor([0., 0.75])
        full = weights.reshape(1, 1, 2, 1, 1).expand(1, 1, 2, 4, 4).clone()
        self.assertIsNone(temporal_noise_mask({}, video))
        self.assertTrue(torch.equal(temporal_noise_mask({"noise_mask": full}, video).flatten(), weights))
        full[0, 0, 0, 0, 1] = 1
        for bad in (full, torch.tensor([0., float("nan")]), torch.tensor([-1., 1.]), torch.ones(3)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                temporal_noise_mask({"noise_mask": bad}, video)

    def test_simple_3_step_schedule_uses_tail_and_ends_at_zero(self):
        sigmas = simple_refine_sigmas(3, 0.2)
        expected = torch.tensor([12*0.2/(1+11*0.2), 12*0.134/(1+11*0.134), 12*0.067/(1+11*0.067), 0])
        torch.testing.assert_close(sigmas, expected)

    def test_start_is_seeded_noise_blended_into_draft(self):
        draft = torch.ones(24, 2, 4, 6)
        other_draft = torch.zeros_like(draft)
        start, noise = make_start(draft, 0.4, 17)
        start_other, noise_other = make_start(other_draft, 0.4, 17)
        torch.testing.assert_close(start, 0.6 * draft + 0.4 * noise)
        torch.testing.assert_close(noise, noise_other)
        torch.testing.assert_close(start - start_other, 0.6 * draft)

    def test_canvas_and_duration_come_from_the_h3_latent(self):
        self.assertEqual(video_geometry(torch.empty(1, 24, 22, 54, 30)), (480, 864, 73))

    def test_pika_schedule_always_has_six_steps(self):
        sampler, sigmas = sampling_profile("pika_6", 18, 1.0)
        self.assertEqual(sampler, "lcm")
        torch.testing.assert_close(sigmas, torch.tensor([1, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0]))
        options = generation_options(dict(
            checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio",
            tokenizer="tokenizer", vram_budget="auto", sampler=sampler, loras=[],
            knots=",".join(format(sigma, ".8g") for sigma in sigmas.tolist()),
        ))
        self.assertIn("steps=6", options)

    def test_custom_sigmas_override_steps_and_denoise(self):
        _, pika = sampling_profile("pika_6", 6, 1.0)
        sampler, sigmas = sampling_profile("lcm", 20, 0, custom_sigmas=pika)
        self.assertEqual(sampler, "lcm")
        torch.testing.assert_close(sigmas, pika)
        with self.assertRaisesRegex(ValueError, "pika_6"):
            sampling_profile("pika_6", 6, 1.0, custom_sigmas=pika)

    def test_piflow_default_matches_the_tela_four_step_schedule(self):
        sampler, sigmas = sampling_profile("piflow", 4, 1.0)
        self.assertEqual(sampler, "piflow")
        expected = torch.tensor([1, 30 / 31, 0.9, 2 / 3, 0])
        torch.testing.assert_close(sigmas, expected)
        _, tail = sampling_profile("piflow", 2, 0.5)
        torch.testing.assert_close(tail, expected[-3:])
        selected = torch.tensor([0.8, 0.4, 0])
        _, override = sampling_profile("piflow", 4, 1.0, custom_sigmas=selected, scheduler="karras")
        torch.testing.assert_close(override, selected)

    def test_selected_scheduler_is_separate_from_the_sampler(self):
        from unittest.mock import patch
        import refine_request

        generated = torch.tensor([0.9, 0.6, 0])
        with patch.object(refine_request, "comfy_h3_sigmas", return_value=generated) as schedule:
            sampler, sigmas = sampling_profile("piflow", 2, 0.5, 8, scheduler="karras")
        self.assertEqual(sampler, "piflow")
        torch.testing.assert_close(sigmas, generated)
        schedule.assert_called_once_with("karras", 2, 4, 8)
        with self.assertRaisesRegex(ValueError, "pika_6"):
            sampling_profile("pika_6", 6, 1.0, scheduler="karras")

    def test_custom_sigmas_reject_an_invalid_h3_schedule(self):
        for sequence in ([[1, 0]], [1.1, 0], [1, 0.5, 0.5, 0], [1, 0.5], [float("nan"), 0]):
            with self.subTest(sequence=sequence), self.assertRaisesRegex(ValueError, "SIGMAS"):
                sampling_profile("euler", 6, 1.0, custom_sigmas=torch.tensor(sequence))

    def test_condition_rows_uses_independent_noise_across_multiple_items(self):
        first = torch.zeros((2, 4))
        second = torch.zeros((2, 4))
        rows = condition_rows([first, second], lambda x: x, 4, 0.9, seed=42)
        self.assertEqual(tuple(rows.shape), (4, 4))
        self.assertFalse(torch.allclose(rows[:2], rows[2:]))

    def test_fit_audio_to_frames_trims_and_pads_to_video_duration(self):
        self.assertEqual(h3_audio_steps(39), 65)
        self.assertEqual(h3_audio_steps(56), 93)
        self.assertEqual(h3_audio_steps(73), 122)
        self.assertEqual(h3_audio_steps(124), 207)
        self.assertEqual(h3_audio_steps(141), 235)
        for frames in range(5, 3601, 17):
            self.assertEqual(h3_audio_steps(frames), round(frames / 24 * 40))

        long_clip = {"waveform": torch.ones((1, 2, 100000)), "sample_rate": 32000}
        trimmed_39 = fit_audio_to_frames(long_clip, frames=39)
        self.assertEqual(tuple(trimmed_39["waveform"].shape), (1, 2, 52000))

        # 56 frames corresponds to 93 H3 audio steps (74400 samples at 32 kHz, not 74667 -> 94 steps).
        trimmed_56 = fit_audio_to_frames(long_clip, frames=56)
        self.assertEqual(tuple(trimmed_56["waveform"].shape), (1, 2, 74400))
        self.assertEqual((trimmed_56["waveform"].shape[-1] + 799) // 800, 93)

        short_clip = {"waveform": torch.ones((1, 2, 1000)), "sample_rate": 32000}
        padded = fit_audio_to_frames(short_clip, frames=39)
        self.assertEqual(tuple(padded["waveform"].shape), (1, 2, 52000))
        self.assertEqual(float(padded["waveform"][0, 0, -1]), 0.0)

        silence = silent_audio(frames=56)
        self.assertEqual(tuple(silence["waveform"].shape), (1, 2, 74400))
        self.assertEqual(silence["sample_rate"], 32000)

        padded_latent = torch.ones((1, 32, 2, 94))
        self.assertEqual(tuple(align_audio_latent(padded_latent, frames=56).shape), (1, 32, 2, 93))

    def test_build_request_follows_packed_layout_segment_order(self):
        import types
        from unittest.mock import patch

        class FakeLayout:
            def __init__(self, *_args, **_kwargs):
                # Emit ref_img BEFORE cond to verify segment-order collection.
                self.segments = [(0, 2, "text"), (2, 3, "ref_img"), (3, 4, "cond"), (4, 4, "audio"), (4, 5, "video")]
                self.position_ids = torch.zeros((5, 3), dtype=torch.int32)

        fake_minimax = types.ModuleType("comfy.ldm.minimax.model")
        fake_minimax.VISUAL_COND_TIMESTEP = 1.0
        fake_minimax.AUDIO_COND_TIMESTEP = 1.0
        fake_minimax.PackedLayout = FakeLayout
        fake_minimax.patchify_video = lambda x: x.reshape(-1, 96)
        fake_minimax.pack_audio = lambda x: x.reshape(-1, 32)

        with patch.dict(sys.modules, {
            "comfy": types.ModuleType("comfy"),
            "comfy.ldm": types.ModuleType("comfy.ldm"),
            "comfy.ldm.minimax": types.ModuleType("comfy.ldm.minimax"),
            "comfy.ldm.minimax.model": fake_minimax,
        }):
            video = torch.zeros((1, 24, 2, 4, 4))
            positive = [(
                torch.zeros((1, 2, 5120)),
                {
                    "minimax_keyframes": [{"latent": torch.full((1, 24, 1, 2, 2), 2.0)}],
                    "minimax_refs": [{"kind": "image", "latent": torch.full((1, 24, 1, 2, 2), 7.0), "latent_h": 2, "latent_w": 2}],
                },
            )]
            req = build_request(video, None, positive, torch.tensor([0.2, 0.0]), seed=9)
            self.assertEqual(req["mask_video"].numel(), 0)
            audio = torch.ones(1, 32, 2, 65)
            fixed = build_request(video, audio, positive, torch.tensor([1., 0.]), seed=9)
            self.assertFalse(fixed["mask_audio"].any())
            joint = build_request(video, audio, positive, torch.tensor([1., 0.]), seed=9, audio_history_steps=36)
            self.assertTrue(torch.all(joint["mask_audio"][..., :36] == 0))
            self.assertTrue(torch.all(joint["mask_audio"][..., 36:] == 1))
            # The three-segment example carries 39 frames into a 124-frame render.
            clip = torch.zeros(1, 24, 37, 4, 4)
            prefix = temporal_noise_mask({"noise_mask": torch.tensor([0.] * 12 + [1.] * 25)}, clip)
            continued = build_request(clip, torch.ones(1, 32, 2, 207), positive, torch.tensor([1., 0.]),
                                      seed=9, video_mask=prefix, audio_history_steps=65)
            self.assertTrue(torch.equal(continued["mask_video"], prefix[0].expand_as(clip[0])))
            self.assertFalse(continued["mask_audio"][..., :65].any())
            self.assertTrue(torch.all(continued["mask_audio"][..., 65:] == 1))
            with self.assertRaisesRegex(ValueError, "Audio history"):
                build_request(video, audio, positive, torch.tensor([1., 0.]), seed=9, audio_history_steps=65)
            mask = temporal_noise_mask({"noise_mask": torch.tensor([0., 1.])}, video)
            masked = build_request(video, None, positive, torch.tensor([0.2, 0.0]), seed=9, video_mask=mask)
            self.assertTrue(torch.equal(masked["mask_video"], mask[0].expand_as(video[0])))
            self.assertTrue(masked["mask_video"].is_contiguous())
            self.assertTrue(torch.equal(masked["noise_video"], req["noise_video"]))
            self.assertEqual(req["shift_audio"].item(), 3.0)
            self.assertEqual(req["audio_scale"].item(), 4.0)
            self.assertEqual(req["segments"][:, :3].tolist(), [[0, 2, 0], [2, 3, 3], [3, 4, 1], [4, 5, 6]])
            self.assertEqual(float(req["cond_video"][0, 0]), 7.0)
            self.assertEqual(float(req["cond_video"][1, 0]), 2.0)

            fake_minimax.VISUAL_COND_TIMESTEP = 0.9
            zero_pos = [(
                torch.zeros((1, 2, 5120)),
                {
                    "minimax_keyframes": [{"latent": torch.zeros((1, 24, 1, 2, 2))}],
                    "minimax_refs": [{"kind": "image", "latent": torch.zeros((1, 24, 1, 2, 2)), "latent_h": 2, "latent_w": 2}],
                },
            )]
            req_aug = build_request(video, None, zero_pos, torch.tensor([0.1, 0.0]), seed=9, audio_shift=2.0)
            self.assertEqual(req_aug["shift_audio"].item(), 2.0)
            self.assertEqual(req_aug["audio_scale"].item(), 6.0)
            self.assertFalse(torch.allclose(req_aug["cond_video"][0], req_aug["cond_video"][1]))
            self.assertFalse(torch.allclose(req_aug["cond_video"][0], 0.1 * req_aug["noise_video"].reshape(-1)[:96]))

if __name__ == "__main__":
    unittest.main()
