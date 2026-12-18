import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from PIL import Image

from export_hf import export_hf
from pano_jepa import models
from pano_jepa.geometry import (
    area_fisheye,
    directions,
    fisheye_directions,
    warp,
    warp_fisheye,
    warp_se3,
)
from pano_jepa.predictor import VitPredictor


class PredictorTests(unittest.TestCase):
    def test_vit_predictor_forward_backward_and_mask_tokens(self):
        net = VitPredictor(
            img_size=(256, 512),
            patch_size=16,
            embed_dim=1024,
            teacher_embed_dim=1024,
            predictor_embed_dim=384,
            depth=12,
            num_heads=12,
            num_mask_tokens=8,
            return_all_tokens=True,
        )
        sd = net.state_dict()
        self.assertEqual(len(sd), 162)
        self.assertIn("predictor_embed.weight", sd)
        self.assertIn("predictor_proj.weight", sd)
        self.assertIn("predictor_proj_context.weight", sd)
        self.assertIn("img_mod_embed", sd)
        self.assertIn("video_mod_embed", sd)
        self.assertIn("mask_tokens.7", sd)
        self.assertEqual(sd["predictor_blocks.11.attn.qkv.weight"].shape, (1152, 384))

        # Distinct mask tokens produce distinct predictions when indexed.
        with torch.no_grad():
            for i, mt in enumerate(net.mask_tokens):
                mt.fill_(0.05 * (i + 1))

        x = torch.randn(2, 256, 1024, requires_grad=True)
        mx = torch.arange(0, 512, 2).unsqueeze(0).expand(2, -1)
        my = torch.arange(1, 512, 2).unsqueeze(0).expand(2, -1)

        pred_a, ctx_a = net(x, mx, my, mod="image", mask_index=0)
        pred_b, _ = net(x, mx, my, mod="image", mask_index=3)
        self.assertEqual(pred_a.shape, (2, 256, 1024))
        self.assertEqual(ctx_a.shape, (2, 256, 1024))
        self.assertGreater((pred_a - pred_b).abs().max().item(), 1e-4)

        (pred_a.sum() + ctx_a.sum()).backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.norm().item(), 0.0)


class SafetensorsAndHFTests(unittest.TestCase):
    def test_safetensors_and_hf_export_roundtrip(self):
        cfg = {
            "backbone": "dinov3",
            "student_size": "vit_small",
            "student_vit_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
        }
        model = models.encoder(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_st = root / "student.safetensors"
            models.save_weights(ckpt_st, model.state_dict())
            loaded_sd = models.weights(ckpt_st)
            self.assertIn("body.embeddings.patch_embeddings.weight", loaded_sd)

            cfg_path = root / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            hf_dir = root / "hf_out"
            export_hf(cfg_path, ckpt_st, hf_dir)

            self.assertTrue((hf_dir / "config.json").is_file())
            self.assertTrue((hf_dir / "model.safetensors").is_file())

            reloaded = models.encoder(cfg, checkpoint=hf_dir).eval()
            inp = torch.randn(1, 3, 1, 256, 512)
            with torch.no_grad():
                y1 = model(inp)
                y2 = reloaded(inp)
            torch.testing.assert_close(y1, y2)


class SingleProcessCrossCapacityTrainTests(unittest.TestCase):
    def test_single_process_cross_capacity_cpu_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            paths = []
            for idx in range(4):
                p = img_dir / f"pano_{idx}.png"
                Image.new("RGB", (512, 256), color=(20 * idx, 80, 140)).save(p)
                paths.append(f"imgs/{p.name}")
            manifest = root / "manifest.txt"
            manifest.write_text("\n".join(paths) + "\n", encoding="utf8")

            cfg = {
                "backbone": "dinov3",
                "student_backbone": "dinov3",
                "student_embed_dim": 32,
                "student_vit_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                },
                "teacher_backbone": "dinov3",
                "teacher_width": 64,
                "teacher_embed_dim": 64,
                "teacher_vit_config": {
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                },
                "predictor_embed_dim": 32,
                "predictor_depth": 2,
                "predictor_heads": 4,
                "objective": "continuous_l1",
                "target_frame": "cross",
                "seed": 42,
                "mask_seed": 420,
                "rotation_seed": 1234,
                "encoder_lr": 1e-4,
                "predictor_lr": 1e-4,
                "weight_decay": 0.01,
                "ema": 1.0,
                "context_weight": 0.5,
            }
            cfg_path = root / "distill_tiny.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            out_dir = root / "out"

            repo_root = Path(__file__).parent
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "train.py"),
                    "--config",
                    str(cfg_path),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dir),
                    "--microbatch",
                    "2",
                    "--grad-accum",
                    "2",
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                    "--no-amp",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((out_dir / "encoder.pt").is_file())
            self.assertTrue((out_dir / "encoder.safetensors").is_file())
            self.assertTrue((out_dir / "progress.json").is_file())
            self.assertTrue((out_dir / "loss.jsonl").is_file())
            progress = json.loads((out_dir / "progress.json").read_text())
            self.assertEqual(progress["step"], 1)
            self.assertEqual(progress["microbatch"], 2)
            self.assertEqual(progress["grad_accum"], 2)
            self.assertTrue(math.isfinite(progress["loss"]))

            loaded = models.encoder(cfg, checkpoint=out_dir / "encoder.safetensors").eval()
            self.assertEqual(models.model_embed_dim(loaded), 32)

    def test_shipped_configs_parse(self):
        repo_root = Path(__file__).parent
        for name in (
            "configs/spark_vjepa_c_apache2.yaml",
            "configs/distill_dinov3_7b_to_vits.yaml",
            "configs/distill_dinov3_7b_to_vitb.yaml",
        ):
            cfg = yaml.safe_load((repo_root / name).read_text())
            self.assertIn(cfg["objective"], ("continuous_l1", "patch_ce"))
            self.assertIn(cfg["target_frame"], ("cross", "same"))


class FisheyeAndSE3GeometryTests(unittest.TestCase):
    def test_fisheye_roundtrip_and_dual_hemisphere_swap(self):
        k = (-0.08, 0.02, 0.0, 0.0)
        rays, valid = fisheye_directions(128, 128, fov=math.pi, k=k, return_mask=True)
        torch.testing.assert_close(
            rays.norm(dim=-1), torch.ones(128, 128), atol=1e-5, rtol=0
        )
        # Smooth spherical field f(x, y, z) = [x, y, z] inside central region
        src = rays.permute(2, 0, 1).unsqueeze(0)
        eye = torch.eye(3).unsqueeze(0)
        sampled, sample_valid = warp_fisheye(
            src, rays, eye, fov=math.pi, k=k, return_mask=True
        )
        inner = valid & sample_valid[0, 0]
        # Avoid outer 2px boundary where bilinear interpolation blends zero padding
        inner_safe = torch.zeros_like(inner)
        inner_safe[3:-3, 3:-3] = inner[3:-3, 3:-3]
        err = (sampled[0, :, inner_safe] - src[0, :, inner_safe]).abs().max().item()
        self.assertLess(err, 5e-3)

        # Dual fisheye: 180 deg rotation around Y maps front (+z) <-> back (-z)
        rays_dual = fisheye_directions(64, 128, fov=math.pi, dual=True)
        src_dual = torch.cat(
            (torch.ones(1, 1, 64, 64), torch.full((1, 1, 64, 64), -1.0)), dim=-1
        )
        rot_y180 = torch.tensor(
            [[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]]
        )
        warped_dual = warp_fisheye(src_dual, rays_dual, rot_y180, fov=math.pi, dual=True)
        self.assertGreater(warped_dual[0, 0, 32, 32].item(), 0.99 * -1.0 - 2.0)
        self.assertLess(warped_dual[0, 0, 32, 32].item(), -0.99)
        self.assertGreater(warped_dual[0, 0, 32, 96].item(), 0.99)

    def test_fisheye_solid_angle_conservation(self):
        w_single = area_fisheye(256, 256, fov=math.pi, k=(-0.05, 0.01, 0.0, 0.0))
        self.assertAlmostEqual(w_single.sum().item(), 2.0 * math.pi, delta=0.05)
        w_cap = area_fisheye(256, 256, fov=2.0 * math.pi / 3.0)
        expected_cap = 2.0 * math.pi * (1.0 - math.cos(math.pi / 3.0))
        self.assertAlmostEqual(w_cap.sum().item(), expected_cap, delta=0.05)
        w_dual = area_fisheye(256, 512, fov=math.pi, dual=True)
        self.assertAlmostEqual(w_dual.sum().item(), 4.0 * math.pi, delta=0.1)

    def test_warp_se3_zero_translation_parity(self):
        src = torch.randn(2, 4, 32, 64)
        rays = directions(16, 32)
        rot = torch.tensor(
            [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
        ).expand(2, -1, -1)
        depth = torch.full((2, 16, 32), 4.25)
        t_zero = torch.zeros(2, 3)

        expected = warp(src, rays, rot)
        actual, vis = warp_se3(src, rays, depth, rot, t_zero)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        self.assertTrue(vis.all().item())

    def test_warp_se3_parallax_occlusion_and_depth_validity(self):
        h, w = 32, 64
        rays = directions(h, w)
        rot = torch.eye(3).unsqueeze(0)
        # Camera translates +0.5 along +X toward a foreground blocker at (x=1, y=0, z=0).
        trans = torch.tensor([[-0.5, 0.0, 0.0]])

        # Target view has background at d=5.0, except a foreground patch near +X (row 16, col 32).
        depth = torch.full((1, h, w), 5.0)
        depth[0, 12:20, 28:36] = 1.2
        depth[0, 0, 0] = -1.0  # invalid non-positive depth

        # 1) Z-buffer self-occlusion test (source_depth=None):
        # Foreground at d=1.2 projects near +X with r_proj=0.7; a translated background ray
        # falling onto the same direction has r_proj=4.5 > 0.7 -> occluded!
        # Construct an explicit multi-surface target: foreground strip + background behind it
        # in the teacher frame by placing rays at (col 30..33) with d=5.0 and (col 28..29) at d=1.2
        # that converge toward the same teacher direction under lateral translation along +Y.
        trans_lat = torch.tensor([[0.0, 0.8, 0.0]])
        depth_lat = torch.full((1, h, w), 5.0)
        # Ray near lon=0 (x=1, y~0) at d=1.2 -> p' = (1.2, 0.8, 0) -> lon' = atan2(0.8, 1.2) = 0.588 rad, r'=1.44
        # Ray at lon~0.588 at d=5.0 -> Wait: ray at lon_bg=atan2(y_bg, x_bg):
        # Set a pixel with ray direction (cos(a), sin(a), 0) at d=5.0 such that (5 cos a, 5 sin a + 0.8, 0)
        # points along lon'=0.588 -> 5 sin a + 0.8 = tan(0.588) * 5 cos a -> a ~ 0.44 rad (col ~36).
        depth_lat[0, 16, 32] = 1.2  # foreground pixel
        src = torch.ones(1, 1, h, w)
        # Also test explicit teacher depth occlusion: teacher sees a foreground wall at d_src=1.0
        # around +X while target ray sees d=5.0 behind it.
        source_depth = torch.full((1, 1, h, w), 5.0)
        source_depth[0, 0, 12:20, 28:36] = 1.0
        _, vis_with_src = warp_se3(
            src, rays, depth, rot, trans, source_depth=source_depth
        )
        self.assertFalse(vis_with_src[0, 0, 0, 0].item())
        # Center pixel has target d=1.2 -> p'=(0.7, 0, 0), r_proj=0.7 <= d_src=1.0 -> visible
        self.assertTrue(vis_with_src[0, 0, 16, 32].item())
        # Far-side background pixel (col 0, looking -X) has p'=(-5.5, 0, 0), r_proj=5.5,
        # wait: source_depth at -X is 5.0, so let's check a background pixel just outside
        # the foreground box whose translated ray lands inside the teacher's foreground box:
        # Take target pixel at (16, 27) where d=5.0; its ray is rotated slightly negative lon,
        # and with translation (-0.5, 0, 0) it still points roughly along lon=-0.5, Wait:
        # Let's test lateral translation along +Y with teacher blocker at lon' = atan2(0.8, 5.0)!
        # Target pixel at (16, 32) has u=(1, 0, 0), d=5.0 -> p'=(5.0, 0.8, 0) -> u'=(0.987, 0.158, 0).
        # At u', teacher has foreground blocker source_depth=1.0 -> r_proj=5.06 > 1.0 -> OCCLUDED!
        source_depth_occ = torch.full((1, 1, h, w), 5.0)
        source_depth_occ[0, 0, 14:19, 32:38] = 1.0
        depth_bg = torch.full((1, h, w), 5.0)
        depth_bg[0, 0, 0] = 0.0  # invalid depth
        _, vis_occ = warp_se3(
            src, rays, depth_bg, rot, torch.tensor([[0.0, 0.8, 0.0]]), source_depth=source_depth_occ
        )
        self.assertFalse(vis_occ[0, 0, 0, 0].item())
        self.assertFalse(vis_occ[0, 0, 16, 32].item())
        self.assertTrue(vis_occ[0, 0, 16, 0].item())

        # Z-buffer occlusion without source_depth:
        # Craft rays where pixel A (col 32, d=1.2) and pixel B (col 35, d=5.0) land in same z-buffer bin.
        custom_rays = rays.clone()
        # Point pixel (16, 35) such that p' = d_B * u_B + t is collinear with p'_A = d_A * u_A + t
        t_vec = torch.tensor([0.0, 0.8, 0.0])
        p_a = 1.2 * custom_rays[16, 32] + t_vec
        u_a = p_a / p_a.norm()
        # Choose u_B so 5.0 * u_B + t_vec is parallel to u_a (solve 5.0 * u_B = 4.0 * u_a - t_vec roughly,
        # exact: let p_b = 4.0 * u_a, u_b = (p_b - t_vec) / norm; then depth_b = (p_b - t_vec).norm())
        p_b_target = 4.0 * u_a
        vec_b = p_b_target - t_vec
        depth_zbuf = torch.full((1, h, w), 5.0)
        depth_zbuf[0, 16, 32] = 1.2
        depth_zbuf[0, 16, 35] = vec_b.norm()
        custom_rays[16, 35] = vec_b / vec_b.norm()
        _, vis_zbuf = warp_se3(src, custom_rays, depth_zbuf, rot, t_vec.unsqueeze(0))
        self.assertTrue(vis_zbuf[0, 0, 16, 32].item())
        self.assertFalse(vis_zbuf[0, 0, 16, 35].item())


if __name__ == "__main__":
    unittest.main()
