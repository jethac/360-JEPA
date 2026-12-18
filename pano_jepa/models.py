import copy
from pathlib import Path

import torch
from torch import nn


DINOV3_PRESETS = {
    "vit_small": dict(
        hidden_size=384,
        intermediate_size=1536,
        num_hidden_layers=12,
        num_attention_heads=6,
    ),
    "vit_base": dict(
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
    ),
    "vit_large": dict(
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=24,
        num_attention_heads=16,
    ),
    "vit_7b": dict(
        hidden_size=4096,
        intermediate_size=8192,
        num_hidden_layers=40,
        num_attention_heads=32,
        use_gated_mlp=True,
    ),
}


class Dino(nn.Module):
    def __init__(self, folder=None, size="vit_large", vit_config=None):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        if folder is None:
            if size not in DINOV3_PRESETS:
                raise ValueError(f"Unknown DINOv3 size '{size}'; expected one of {tuple(DINOV3_PRESETS)}")
            cfg_kwargs = dict(
                patch_size=16,
                num_register_tokens=4,
                layer_norm_eps=1e-5,
                rope_theta=100.0,
                pos_embed_rescale=2.0,
                key_bias=False,
                query_bias=True,
                value_bias=True,
                use_gated_mlp=False,
                layerscale_value=1.0,
            )
            cfg_kwargs.update(DINOV3_PRESETS[size])
            if vit_config:
                cfg_kwargs.update(vit_config)
            self.body = DINOv3ViTModel(DINOv3ViTConfig(**cfg_kwargs))
        else:
            self.body = DINOv3ViTModel.from_pretrained(folder, local_files_only=True)
        self.prefix = 1 + self.body.config.num_register_tokens
        self.embed_dim = self.body.config.hidden_size

    def forward(self, x, masks=None):
        x = x.squeeze(2)
        if masks is None:
            return self.body(x).last_hidden_state[:, self.prefix :]
        (ids,) = masks
        tokens = self.body.embeddings(x)
        patches = tokens[:, self.prefix :].gather(
            1, ids[..., None].expand(-1, -1, tokens.size(-1))
        )
        hidden = torch.cat((tokens[:, : self.prefix], patches), dim=1)
        rope_fn = (
            self.body.rotary_emb
            if hasattr(self.body, "rotary_emb")
            else self.body.rope_embeddings
        )
        rope = tuple(v[ids].unsqueeze(1) for v in rope_fn(x))
        layers = (
            self.body.layer
            if hasattr(self.body, "layer")
            else self.body.model.layer
        )
        for layer in layers:
            hidden = layer(hidden, position_embeddings=rope)
        return self.body.norm(hidden)[:, self.prefix :]


def weights(path):
    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(p), device="cpu")
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def save_weights(path, state):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    if p.suffix == ".safetensors":
        from safetensors.torch import save_file

        tensors = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        save_file(tensors, str(tmp))
    else:
        torch.save(state, tmp)
    tmp.replace(p)


def model_embed_dim(model):
    if hasattr(model, "embed_dim"):
        return int(model.embed_dim)
    if hasattr(model, "body") and hasattr(model.body, "config"):
        return int(model.body.config.hidden_size)
    raise ValueError("Cannot infer embedding dimension from encoder")


def _infer_dino_size(width):
    for name, spec in DINOV3_PRESETS.items():
        if spec["hidden_size"] == width:
            return name
    return "vit_large"


def _build_encoder(
    backbone,
    dino_dir=None,
    vjepa_path=None,
    size="vit_large",
    vit_config=None,
    checkpoint=None,
):
    ckpt_path = Path(checkpoint) if checkpoint is not None else None
    if backbone == "dinov3":
        if ckpt_path is not None and ckpt_path.is_dir():
            return Dino(ckpt_path)
        model = Dino(
            None if checkpoint else dino_dir,
            size=size,
            vit_config=vit_config,
        )
    elif backbone == "vjepa":
        from src.hub.backbones import _clean_backbone_key as clean_key
        from src.hub.backbones import vjepa2_1_vit_large_384

        model, predictor_unused = vjepa2_1_vit_large_384(pretrained=False)
        del predictor_unused
        if checkpoint is None:
            model.load_state_dict(clean_key(weights(vjepa_path)["ema_encoder"]))
    else:
        raise ValueError("Expected dinov3 or vjepa")
    if checkpoint:
        state = weights(checkpoint)
        cleaned = dict(state)
        if backbone == "dinov3":
            if (
                any(k.startswith("embeddings.") for k in cleaned)
                and not any(k.startswith("body.") for k in cleaned)
            ):
                cleaned = {f"body.{k}": v for k, v in cleaned.items()}
            has_nested_model = hasattr(model.body, "model") and hasattr(
                model.body.model, "layer"
            )
            if has_nested_model:
                cleaned = {
                    k.replace("body.layer.", "body.model.layer."): v
                    for k, v in cleaned.items()
                }
            else:
                cleaned = {
                    k.replace("body.model.layer.", "body.layer."): v
                    for k, v in cleaned.items()
                }
        model.load_state_dict(cleaned)
    return model


def encoder(config, checkpoint=None):
    backbone = config.get("student_backbone", config["backbone"])
    dino_dir = config.get("student_dino_dir", config.get("dino_dir"))
    vit_config = config.get("student_vit_config")
    size = config.get("student_size")
    if size is None:
        width = config.get("student_embed_dim", config.get("student_width"))
        size = _infer_dino_size(width) if width is not None else "vit_large"
    return _build_encoder(
        backbone=backbone,
        dino_dir=dino_dir,
        vjepa_path=config.get("vjepa"),
        size=size,
        vit_config=vit_config,
        checkpoint=checkpoint,
    )


def teacher_encoder(config, student=None):
    distinct_keys = (
        "teacher_backbone",
        "teacher_dino_dir",
        "teacher_size",
        "teacher_width",
        "teacher_embed_dim",
        "teacher_vit_config",
        "teacher_vjepa",
    )
    has_distinct_teacher = any(k in config for k in distinct_keys)
    if not has_distinct_teacher and student is not None:
        return copy.deepcopy(student).requires_grad_(False).eval(), False

    backbone = config.get("teacher_backbone", config["backbone"])
    dino_dir = config.get("teacher_dino_dir", config.get("dino_dir"))
    vit_config = config.get("teacher_vit_config")
    size = config.get("teacher_size")
    if size is None:
        width = config.get("teacher_embed_dim", config.get("teacher_width"))
        size = _infer_dino_size(width) if width is not None else "vit_large"
    if vit_config is None and config.get("teacher_width") is not None:
        tw = int(config["teacher_width"])
        if DINOV3_PRESETS[size]["hidden_size"] != tw:
            vit_config = {"hidden_size": tw}
    teacher = _build_encoder(
        backbone=backbone,
        dino_dir=dino_dir,
        vjepa_path=config.get("teacher_vjepa", config.get("vjepa")),
        size=size,
        vit_config=vit_config,
        checkpoint=None,
    )
    return teacher.requires_grad_(False).eval(), True


def _clean_backbone_key(state_dict):
    return {
        k.replace("module.", "").replace("backbone.", ""): v
        for k, v in state_dict.items()
    }


def rectangular_coords(block, args, kwargs):
    kwargs.update(T=1, H_patches=16, W_patches=32, mode="img")
    return args, kwargs


def _build_predictor(
    embed_dim=1024,
    teacher_embed_dim=1024,
    predictor_embed_dim=384,
    depth=12,
    num_heads=12,
    num_mask_tokens=8,
):
    use_external = (
        embed_dim == 1024
        and teacher_embed_dim == 1024
        and predictor_embed_dim == 384
        and depth == 12
        and num_heads == 12
        and num_mask_tokens == 8
    )
    if use_external:
        try:
            from app.vjepa_2_1.models.predictor import vit_predictor

            net = vit_predictor(
                img_size=(256, 512),
                patch_size=16,
                num_frames=1,
                tubelet_size=1,
                embed_dim=embed_dim,
                teacher_embed_dim=teacher_embed_dim,
                predictor_embed_dim=predictor_embed_dim,
                depth=depth,
                num_heads=num_heads,
                num_mask_tokens=num_mask_tokens,
                use_mask_tokens=True,
                use_rope=True,
                uniform_power=False,
                use_sdpa=True,
                use_silu=False,
                wide_silu=True,
                n_output_distillation=1,
                return_all_tokens=True,
                img_temporal_dim_size=1,
            )
            for block in net.predictor_blocks:
                block.register_forward_pre_hook(rectangular_coords, with_kwargs=True)
            return net
        except ImportError:
            pass

    from pano_jepa.predictor import VitPredictor

    return VitPredictor(
        img_size=(256, 512),
        patch_size=16,
        num_frames=1,
        tubelet_size=1,
        embed_dim=embed_dim,
        teacher_embed_dim=teacher_embed_dim,
        predictor_embed_dim=predictor_embed_dim,
        depth=depth,
        num_heads=num_heads,
        num_mask_tokens=num_mask_tokens,
        use_mask_tokens=True,
        use_rope=True,
        use_sdpa=True,
        n_output_distillation=1,
        return_all_tokens=True,
        img_temporal_dim_size=1,
    )


def predictor(config, student_embed_dim=None, teacher_embed_dim=None):
    if student_embed_dim is None:
        student_size = config.get("student_size")
        default_student_dim = (
            DINOV3_PRESETS[student_size]["hidden_size"]
            if student_size in DINOV3_PRESETS
            else 1024
        )
        embed_dim = config.get(
            "student_embed_dim", config.get("embed_dim", default_student_dim)
        )
    else:
        embed_dim = int(student_embed_dim)

    if teacher_embed_dim is None:
        teacher_size = config.get("teacher_size")
        default_teacher_dim = (
            DINOV3_PRESETS[teacher_size]["hidden_size"]
            if teacher_size in DINOV3_PRESETS
            else embed_dim
        )
        teacher_dim = config.get(
            "teacher_embed_dim", config.get("teacher_width", default_teacher_dim)
        )
    else:
        teacher_dim = int(teacher_embed_dim)

    predictor_embed_dim = config.get("predictor_embed_dim", 384)
    depth = config.get("predictor_depth", 12)
    num_heads = config.get("predictor_heads", 12)
    num_mask_tokens = config.get("num_mask_tokens", 8)

    net = _build_predictor(
        embed_dim=embed_dim,
        teacher_embed_dim=teacher_dim,
        predictor_embed_dim=predictor_embed_dim,
        depth=depth,
        num_heads=num_heads,
        num_mask_tokens=num_mask_tokens,
    )
    ckpt_path = config.get("vjepa")
    if ckpt_path:
        raw = weights(ckpt_path)
        state = _clean_backbone_key(raw["predictor"] if "predictor" in raw else raw)
        for name, tensor in net.state_dict().items():
            if name not in state or state[name].shape != tensor.shape:
                if not name.startswith(
                    ("predictor_embed.", "predictor_proj.", "predictor_proj_context.")
                ):
                    raise ValueError(f"Incompatible predictor tensor {name}")
                state[name] = tensor
        net.load_state_dict(state, strict=False)
    return net
