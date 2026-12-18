from pathlib import Path

import torch
from torch import nn


class Dino(nn.Module):
    def __init__(self, folder):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        if folder is None:
            config = DINOv3ViTConfig(
                hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                num_attention_heads=16, patch_size=16, num_register_tokens=4,
                layer_norm_eps=1e-5, rope_theta=100.0, pos_embed_rescale=2.0,
                key_bias=False, query_bias=True, value_bias=True,
                use_gated_mlp=False, layerscale_value=1.0,
            )
            self.body = DINOv3ViTModel(config)
        else:
            self.body = DINOv3ViTModel.from_pretrained(folder, local_files_only=True)
        self.prefix = 1 + self.body.config.num_register_tokens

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
        rope = tuple(v[ids].unsqueeze(1) for v in self.body.rope_embeddings(x))
        for layer in self.body.layer:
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


def encoder(config, checkpoint=None):
    ckpt_path = Path(checkpoint) if checkpoint is not None else None
    if config["backbone"] == "dinov3":
        if ckpt_path is not None and ckpt_path.is_dir():
            return Dino(ckpt_path)
        model = Dino(None if checkpoint else config.get("dino_dir"))
    elif config["backbone"] == "vjepa":
        from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_large_384

        model, predictor = vjepa2_1_vit_large_384(pretrained=False)
        del predictor
        if checkpoint is None:
            model.load_state_dict(
                _clean_backbone_key(weights(config["vjepa"])["ema_encoder"])
            )
    else:
        raise ValueError("Expected dinov3 or vjepa")
    if checkpoint:
        state = weights(checkpoint)
        cleaned = {
            k.replace("body.model.layer.", "body.layer."): v for k, v in state.items()
        }
        if (
            config["backbone"] == "dinov3"
            and any(k.startswith("embeddings.") for k in cleaned)
            and not any(k.startswith("body.") for k in cleaned)
        ):
            cleaned = {f"body.{k}": v for k, v in cleaned.items()}
        model.load_state_dict(cleaned)
    return model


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


def predictor(config):
    embed_dim = config.get("student_embed_dim", config.get("embed_dim", 1024))
    teacher_embed_dim = config.get("teacher_embed_dim", config.get("teacher_width", embed_dim))
    predictor_embed_dim = config.get("predictor_embed_dim", 384)
    depth = config.get("predictor_depth", 12)
    num_heads = config.get("predictor_heads", 12)
    num_mask_tokens = config.get("num_mask_tokens", 8)

    net = _build_predictor(
        embed_dim=embed_dim,
        teacher_embed_dim=teacher_embed_dim,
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
