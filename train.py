import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from pano_jepa import models
from pano_jepa.data import Panoramas, normalize
from pano_jepa.geometry import area, directions, masks, warp


def options():
    parser = argparse.ArgumentParser(
        description="One-pass 360-JEPA adaptation (single-process, single-GPU, or torchrun)"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--microbatch",
        type=int,
        default=None,
        help="Panoramas per microbatch (default: config microbatch or 4).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Microbatches per optimizer update across all ranks (default: config grad_accum or 8).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Compute backend (CUDA/ROCm use 'cuda').",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed-precision autocast.",
    )
    parser.add_argument(
        "--save-format",
        choices=("both", "pt", "safetensors"),
        default="both",
        help="Checkpoint format for the final exported encoder.",
    )
    return parser.parse_args()


def _resolve_device(requested: str, rank: int) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", rank)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/ROCm device requested, but torch.cuda.is_available() is False")
        return torch.device("cuda", rank)
    return torch.device(requested)


def save(path, state):
    models.save_weights(path, state)


def report(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def main():
    args = options()
    out = args.output
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    if world != local_world:
        raise ValueError("Use a single node")
    distributed = world > 1
    device = _resolve_device(args.device, rank)
    if device.type == "cuda":
        torch.cuda.set_device(rank)
    if distributed:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend)

    cfg = yaml.safe_load(args.config.read_text())
    if cfg["objective"] not in ("patch_ce", "continuous_l1") or cfg[
        "target_frame"
    ] not in ("same", "cross"):
        raise ValueError("Invalid objective or target_frame")
    use_ibot = cfg["objective"] == "patch_ce"
    cross = cfg["target_frame"] == "cross"

    microbatch = args.microbatch if args.microbatch is not None else int(cfg.get("microbatch", 4))
    grad_accum = args.grad_accum if args.grad_accum is not None else int(cfg.get("grad_accum", 8))
    if microbatch < 1 or grad_accum < 1:
        raise ValueError("microbatch and grad_accum must be >= 1")
    if grad_accum % world != 0:
        raise ValueError(f"grad_accum ({grad_accum}) must be divisible by world size ({world})")
    batch = microbatch * grad_accum
    ema = float(cfg.get("ema", 0.996))

    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    folder = out
    folder.mkdir(parents=True, exist_ok=True)
    rows = Panoramas(args.manifest)
    steps = len(rows) // batch
    if not steps:
        raise ValueError(f"The manifest must contain at least {batch} samples")
    cohort = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[
        : steps * batch
    ]
    ids = (
        cohort
        if cfg["seed"] == 42
        else cohort[
            torch.randperm(
                len(cohort), generator=torch.Generator().manual_seed(cfg["seed"])
            )
        ]
    )
    order = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    signature = {
        "config": cfg,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "world": world,
        "microbatch": microbatch,
        "grad_accum": grad_accum,
        "order": order,
    }
    if (out / "encoder.pt").exists() or (out / "encoder.safetensors").exists():
        raise FileExistsError("Completed run. Choose a new output directory.")

    student = models.encoder(cfg).to(device).train()
    teacher, distinct_teacher = models.teacher_encoder(cfg, student=student)
    teacher = teacher.to(device).requires_grad_(False).eval()
    student_width = models.model_embed_dim(student)
    teacher_width = models.model_embed_dim(teacher)
    update_teacher_ema = (not distinct_teacher) and (ema < 1.0)
    predictor = models.predictor(
        cfg,
        student_embed_dim=student_width,
        teacher_embed_dim=teacher_width,
    ).to(device)
    if distributed:
        ddp_kwargs = dict(
            broadcast_buffers=False,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [rank]
        enc = DDP(student, **ddp_kwargs)
        pred = DDP(predictor, **ddp_kwargs)
    else:
        enc = student
        pred = predictor

    aux = torch.nn.ModuleDict().to(device)
    if use_ibot:
        aux["prototypes"] = torch.nn.Sequential(
            torch.nn.Linear(teacher_width, 2048),
            torch.nn.GELU(),
            torch.nn.Linear(2048, cfg["prototypes"]),
        ).to(device)
        target_head = copy.deepcopy(aux["prototypes"]).eval().requires_grad_(False)
        center = torch.zeros(cfg["prototypes"], device=device)
    if distributed:
        heads = {
            k: DDP(v, device_ids=[rank] if device.type == "cuda" else None)
            for k, v in aux.items()
        }
    else:
        heads = aux

    active = (
        list(student.parameters())
        + list(predictor.parameters())
        + list(aux.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": student.parameters(), "lr": cfg["encoder_lr"]},
            {
                "params": list(predictor.parameters()) + list(aux.parameters()),
                "lr": cfg["predictor_lr"],
            },
        ],
        weight_decay=cfg["weight_decay"],
    )
    mgen = torch.Generator().manual_seed(cfg["mask_seed"])
    rgen = np.random.RandomState(cfg["rotation_seed"])
    resume = folder / "resume.pt"
    done = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["signature"] != signature:
            raise ValueError("Resume configuration mismatch")
        state["rgen"][1] = state["rgen"][1].numpy().astype(np.uint32)
        for model, key in [
            (student, "student"),
            (predictor, "predictor"),
        ]:
            model.load_state_dict(state[key])
        if state.get("teacher") is not None:
            teacher.load_state_dict(state["teacher"])
        aux.load_state_dict(state["aux"])
        if use_ibot:
            target_head.load_state_dict(state["target_head"])
            center.copy_(state["center"])
        opt.load_state_dict(state["opt"])
        done = state["step"]
        mgen.set_state(state["mgen"])
        rgen.set_state(tuple(state["rgen"]))
        del state
    if rank == 0:
        report(out / "settings.json", signature)

    indices = ids.reshape(-1, grad_accum, microbatch)[done:, rank::world].reshape(-1)
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(cfg.get("num_workers", 0 if os.name == "nt" or device.type != "cuda" else 2))
    )
    loader = DataLoader(
        torch.utils.data.Subset(rows, indices.tolist()),
        batch_size=batch // world,
        num_workers=num_workers,
    )
    pixels = directions(256, 512, device)
    high_pixels = directions(384, 768, device)
    patches = directions(16, 32, device)

    def amp_context():
        if device.type == "cuda" and not args.no_amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    group_size = 8 if (batch >= 8 and batch % 8 == 0 and 8 % microbatch == 0) else batch
    num_groups = batch // group_size
    microbatches_per_group = group_size // microbatch

    start = time.monotonic()
    for step, (low_batch, high_batch) in enumerate(loader, done + 1):
        vis, hid = masks(batch, mgen, device)
        rot_chunks = max(4, (batch + 7) // 8)
        rotations = []
        for _ in range(rot_chunks):
            axes = rgen.normal(size=(8, 3))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            rotations.append(axes * rgen.uniform(0, np.pi / 2, (8, 1)))
        matrices = Rotation.from_rotvec(np.concatenate(rotations)[:batch]).as_matrix()
        update_loss = torch.zeros((), device=device)
        for virtual_rank, lo, hi in zip(
            range(rank, grad_accum, world),
            low_batch.split(microbatch),
            high_batch.split(microbatch),
        ):
            sl = slice(virtual_rank * microbatch, (virtual_rank + 1) * microbatch)
            mat = torch.tensor(matrices[sl], device=device, dtype=torch.float32)
            gh, gw = hi.shape[-2] // 16, hi.shape[-1] // 16
            hidden = hid[sl]
            x = warp(normalize(lo.to(device))[:, :, 0], pixels, mat)[:, :, None]
            indices_for_logits = torch.cat([hidden, vis[sl]], dim=1)
            torch.manual_seed(cfg["seed"] * 1000000 + step * grad_accum + virtual_rank)
            transform = mat if cross else torch.eye(3, device=mat.device).expand_as(mat)
            image = normalize(hi.to(device))
            if not cross:
                image = warp(image[:, :, 0], high_pixels, mat)[:, :, None]
            with torch.no_grad(), amp_context():
                tokens = teacher(image)
            if use_ibot:
                with torch.no_grad(), amp_context():
                    logits = target_head(tokens).float()
                mean = logits.mean((0, 1))
                if distributed:
                    dist.all_reduce(mean)
                center.lerp_(mean / world, 1 - cfg["center_momentum"])
                grid = logits.transpose(1, 2).reshape(microbatch, -1, gh, gw)
                aligned = warp(grid, patches, transform).flatten(2).transpose(1, 2)
                q = (
                    (
                        aligned.gather(
                            1,
                            indices_for_logits[:, :, None].expand(
                                -1, -1, logits.shape[-1]
                            ),
                        )
                        - center
                    )
                    / cfg["teacher_temp"]
                ).softmax(-1)
                del grid, logits, aligned
            else:
                field = (
                    F.layer_norm(tokens.float(), (teacher_width,))
                    .transpose(1, 2)
                    .reshape(microbatch, teacher_width, gh, gw)
                )
                aligned = warp(field, patches, transform).flatten(2).transpose(1, 2)
                targets = F.layer_norm(aligned, (teacher_width,)).gather(
                    1, indices_for_logits[:, :, None].expand(-1, -1, teacher_width)
                )
            with amp_context():
                features = enc(x, masks=[vis[sl]])
                a, b = pred(features, vis[sl], hidden, mod="image")
                if use_ibot:
                    student_logits = heads["prototypes"](
                        torch.cat([a, b], dim=1)
                    ).float()
                    error = -(
                        q * (student_logits / cfg["student_temp"]).log_softmax(-1)
                    ).sum(-1)
                else:
                    error = (torch.cat([a, b], dim=1).float() - targets).abs().mean(-1)
                group_idx = virtual_rank // microbatches_per_group
                masked_error = error[:, : hidden.shape[1]]
                weights = area(hid)
                denom = weights.reshape(num_groups, group_size, -1)[group_idx].sum()
                loss = (
                    microbatches_per_group
                    * (masked_error * weights[sl]).sum()
                    / denom
                )
                weights = area(vis)
                denom = weights.reshape(num_groups, group_size, -1)[group_idx].sum()
                loss = (
                    loss
                    + cfg["context_weight"]
                    * microbatches_per_group
                    * (error[:, hidden.shape[1] :] * weights[sl]).sum()
                    / denom
                )
            (loss * (world / grad_accum)).backward()
            update_loss += loss.detach() * (world / grad_accum)
        grad = torch.nn.utils.clip_grad_norm_(active, 1, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if update_teacher_ema:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(teacher.parameters()), list(student.parameters()), 1 - ema
                )
        if use_ibot and ema < 1.0:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(target_head.parameters()),
                    list(aux["prototypes"].parameters()),
                    1 - ema,
                )
        if step == 1 or step % 32 == 0 or step == steps:
            avg = update_loss.clone()
            if distributed:
                dist.all_reduce(avg)
            avg /= world
            peak_val = (
                torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda"
                else 0.0
            )
            peak = torch.tensor(peak_val, device=device)
            if distributed:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                rec = {
                    "step": step,
                    "seconds": time.monotonic() - start,
                    "from_step": done,
                    "loss": avg.item(),
                    "grad": grad.item(),
                    "gpus": world,
                    "microbatch": microbatch,
                    "grad_accum": grad_accum,
                    "device": str(device),
                    "peak_allocated_mib": peak.item(),
                }
                report(out / "progress.json", rec)
                with (out / "loss.jsonl").open("a") as stream:
                    stream.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
        if step % 625 == 0 or step == steps:
            if rank == 0:
                if step == steps:
                    if args.save_format in ("both", "pt"):
                        save(folder / "encoder.pt", student.state_dict())
                    if args.save_format in ("both", "safetensors"):
                        save(folder / "encoder.safetensors", student.state_dict())
                else:
                    rng = list(rgen.get_state())
                    rng[1] = torch.from_numpy(rng[1].astype(np.int64))
                    save(
                        resume,
                        {
                            "signature": signature,
                            "aux": aux.state_dict(),
                            "target_head": target_head.state_dict()
                            if use_ibot
                            else None,
                            "center": center if use_ibot else None,
                            "step": step,
                            "student": student.state_dict(),
                            "teacher": teacher.state_dict()
                            if update_teacher_ema
                            else None,
                            "predictor": predictor.state_dict(),
                            "opt": opt.state_dict(),
                            "mgen": mgen.get_state(),
                            "rgen": rng,
                        },
                    )
            if distributed:
                dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
