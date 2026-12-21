import unittest

import torch

from _comfy_stubs import load_plugin_module

PlatoProjection = load_plugin_module("plato").PlatoProjection


class PlatoTests(unittest.TestCase):
    def setUp(self):
        self.key = dict(weight=torch.tensor([[1., 2.], [3., 4.], [5., 6.]]),
                        mu_x=torch.tensor([1., 2.]), mu_y=torch.tensor([3., 4., 5.]))
        self.states = torch.tensor([[[1., 2.], [2., 3.], [3., 4.]]])
        self.tags = torch.tensor([1, 0, 1])

    def test_paired_ridge_routes_vision_and_applies_sink_after_affine(self):
        key = dict(self.key, weight_vision=-self.key["weight"], mu_x_vision=torch.tensor([1., 3.]),
                   mu_y_vision=torch.ones(3), token0_sink=torch.tensor([[8., 7., 6.]]),
                   scale=torch.tensor(9.))  # Only rotation keys use this field.
        proj = PlatoProjection(key, {"plato.contrast": "2", "contrast": "3"}, 2, 3)
        result = proj(self.states.repeat(2, 1, 1), self.tags)
        expected = torch.tensor([[[8., 7., 6.], [-1., -5., -9.], [15., 32., 49.]]])
        torch.testing.assert_close(result, expected.repeat(2, 1, 1))

    def test_text_only_uses_one_affine_for_all_tags_with_h3_target(self):
        key = dict(weight=torch.ones(5120, 2), mu_x=torch.zeros(2), mu_y=torch.ones(5120))
        result = PlatoProjection(key, {}, 2)(self.states, self.tags)
        self.assertEqual(tuple(result.shape), (1, 3, 5120))
        self.assertEqual(result[0, :, 0].tolist(), [4., 6., 8.])

    def test_procrustes_orientation_and_independent_scales(self):
        key = dict(R=self.key["weight"].T, donor_mean=self.key["mu_x"], target_mean=self.key["mu_y"],
                   scale=torch.tensor([2.]), vision_R=torch.ones(2, 3), vision_scale=torch.tensor(3.),
                   vision_donor_mean=torch.ones(2), vision_target_mean=torch.zeros(3))
        proj = PlatoProjection(key, {}, 2, 3)
        expected = torch.tensor([[[3., 4., 5.], [9., 9., 9.], [15., 32., 49.]]])
        torch.testing.assert_close(proj(self.states, self.tags), expected)

    def test_invalid_keys_and_widths_fail_before_projection(self):
        for bad in ({}, dict(self.key, mu_x=torch.zeros(3)), dict(self.key, weight_vision=torch.eye(2)),
                    dict(self.key, token0_sink=torch.zeros(3, 1)), dict(self.key, mu_y=torch.ones(3)*torch.nan),
                    dict(self.key, weight=self.key["weight"].T)):
            with self.assertRaises(ValueError):
                PlatoProjection(bad, {}, 2, 3)
        for contrast in ("nan", "0", "-1", "inf", "invalid"):
            with self.assertRaises(ValueError):
                PlatoProjection(self.key, {"contrast": contrast}, 2, 3)
        proj = PlatoProjection(self.key, {}, 2, 3)
        for states, tags in ((self.states, None), (self.states, self.tags[:2]), (self.states[..., :1], self.tags)):
            with self.assertRaises(ValueError):
                proj(states, tags)
