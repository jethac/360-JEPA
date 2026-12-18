# 360°-JEPA Ecosystem Extensions & Upstream Contribution Guide

This branch (`feat/ecosystem-extensions`) adds Day-0 open-source extensions to [360-JEPA](https://github.com/DeepCybo-PhysAI/360-JEPA) while keeping all existing geometry, dataset inventory, and `train.py` / `extract.py` workflows 100% backward-compatible.

## 1. Standalone V-JEPA 2.1 Predictor (`pano_jepa/predictor.py`)

- **Zero-external-clone `VitPredictor`**: Pure-PyTorch implementation of V-JEPA 2.1's 12-layer, width-384, 12-head RoPE predictor (`num_mask_tokens=8`, `return_all_tokens=True`, 2D/3D axial RoPE natively parameterized for rectangular `16x32` grids).
- **Exact checkpoint key parity**: When `student_embed_dim == teacher_embed_dim == 1024`, all 162 `state_dict` keys match `vjepa2_1_vitl_dist_vitG_384.pt`.
- **Configurable projections**: Supports mismatched `student_embed_dim` and `teacher_embed_dim` (e.g. `384 -> 4096` or `768 -> 4096`) for cross-capacity distillation.
- **Graceful fallback**: `pano_jepa/models.py` tries `external/vjepa2` when installed for the standard `1024 -> 1024` shape and falls back automatically to `VitPredictor` when `external/vjepa2` is absent.

## 2. Native `.safetensors` & Hugging Face Export (`export_hf.py`)

- `pano_jepa/models.py` adds format-agnostic `weights(path)` and `save_weights(path, state)` supporting `.safetensors`, `.pt`, and `.pth` (including `transformers` 4.x `body.layer.*` and 5.x `body.model.layer.*` key normalization).
- `extract.py` loads `.safetensors`/`.pt`/`.pth` checkpoints and writes `{"features": grid}` when `--output` ends with `.safetensors`.
- `train.py` exports both `encoder.pt` and `encoder.safetensors` by default (configurable via `--save-format {both,pt,safetensors}`).
- `export_hf.py` converts any adapted student checkpoint into a self-contained Hugging Face `DINOv3ViTModel` directory (`config.json` + `model.safetensors`):

```bash
python export_hf.py \
  --config configs/dino_c.yaml \
  --checkpoint outputs/dino_c/encoder.safetensors \
  --output outputs/hf-360-jepa-c
```

## 3. Single-GPU, Multi-Backend & Microbatch Execution (`train.py`)

- **No `torchrun` required for 1 GPU / CPU**: `python train.py ...` runs in single-process mode when `WORLD_SIZE=1` or `LOCAL_RANK` is unset, avoiding `nccl` initialization failures on single-GPU workstations, DGX Spark (`sm_121a`), AMD Strix Halo ROCm (`gfx1151`), Apple Silicon (`mps`), or CPU dry-runs.
- **Configurable microbatching & gradient accumulation**:
  - `--microbatch` (default `4` or config `microbatch`)
  - `--grad-accum` (default `8` or config `grad_accum`)
  - `--device {auto,cuda,mps,cpu}`, `--num-workers`, and `--no-amp`

```bash
python train.py \
  --config configs/spark_vjepa_c_apache2.yaml \
  --manifest data/train85k.txt \
  --output outputs/spark_vjepa_c \
  --microbatch 4 --grad-accum 8
```

## 4. Cross-Capacity Teacher -> Student Distillation (`6.7B / ViT-L -> ViT-S / ViT-B`)

- `pano_jepa/models.py` adds `DINOV3_PRESETS` (`vit_small` D=384 L=12 H=6, `vit_base` D=768 L=12 H=12, `vit_large` D=1024 L=24 H=16, `vit_7b` D=4096 L=40 H=32) and distinct `teacher_*` vs `student_*` configuration fields (`teacher_backbone`, `teacher_dino_dir`, `teacher_width`, `student_backbone`, `student_size`).
- `train.py` supports frozen teacher mode (`ema: 1.0`) and decoupled `student_width` / `teacher_width` without deep-copying the student into the teacher.
- Ready-to-run configs:
  - `configs/spark_vjepa_c_apache2.yaml`
  - `configs/distill_dinov3_7b_to_vits.yaml`
  - `configs/distill_dinov3_7b_to_vitb.yaml`

## 5. Beyond Fixed-Center ERP (`pano_jepa/geometry.py`)

All existing ERP helpers (`directions`, `warp`, `masks`, `area`) remain unchanged.

- **Kannala-Brandt Fisheye & Dual-Fisheye**:
  - `fisheye_directions(height, width, fov=math.pi, k=(0,0,0,0), dual=False, return_mask=False)` unprojects equidistant or polynomial Kannala-Brandt single/dual-fisheye pixels into unit 3D rays.
  - `warp_fisheye(source, rays, rotation, fov=math.pi, k=(0,0,0,0), dual=False, return_mask=False)` warps raw single or dual-fisheye feature maps under arbitrary `SO(3)` camera rotations without ERP stitching (sampling front/back hemispheres independently in `dual=True` to avoid cross-seam bleeding).
  - `area_fisheye(height, width, fov=math.pi, k=(0,0,0,0), dual=False)` computes exact per-pixel differential solid angle $\mathrm{d}\Omega = \frac{\sin\theta}{r(\theta) r'(\theta)} \Delta u \Delta v$ for spherical loss weighting.
- **SE(3) Depth-Aware Ray Transport (`warp_se3`)**:
  - `warp_se3(source, rays, depth, rotation, translation, source_depth=None, min_depth=1e-4, rel_tol=0.05, abs_tol=0.05)` transports depth-equipped rays via $p' = R (d u) + t$, projects onto the target sphere $u' = p' / \|p'\|$, warps teacher features, and returns `(warped, visible)` checking positive depth and depth-consistency (against `source_depth` when provided, or via scatter-min z-buffer self-occlusion when `source_depth is None`).

## 6. Verification

Run the full test suite (baseline geometry/release checks + 8 new ecosystem tests):

```bash
python -m unittest discover -v
```

## 7. Upstream PR Split Guide

Commits on `feat/ecosystem-extensions` are cleanly separated by feature so each can be cherry-picked into an independent upstream PR:

| Suggested Upstream PR | Commit(s) | Scope |
|---|---|---|
| **PR 1: Standalone V-JEPA 2.1 Predictor** | `7d9cbac` | `pano_jepa/predictor.py`, `pano_jepa/models.py` |
| **PR 2: Native `safetensors` + HF Export** | `18df195` (+ `transformers` 4.x/5.x layer-layout fix) | `pano_jepa/models.py`, `extract.py`, `train.py`, `export_hf.py`, `requirements.txt` |
| **PR 3: Single-GPU / Multi-Backend + Microbatch** | `dff3d67` | `train.py` |
| **PR 4: Cross-Capacity Distillation + Configs** | `6a5d4e4` | `pano_jepa/models.py`, `train.py`, `configs/*.yaml` |
| **PR 5: Fisheye & SE(3) Ray Geometry** | `042b704` | `pano_jepa/geometry.py` |
| **PR 6: Ecosystem Tests & Docs** | Final commit | `test_ecosystem.py`, `ECOSYSTEM_CONTRIBUTIONS.md`, `.gitignore` |
