import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


def rotate_queries_or_keys(x, pos, n_registers: int = 0, has_cls_first: bool = False):
    """Apply 1D rotary position embeddings to query or key slices."""
    _, _, seq_len, dim = x.size()
    if dim == 0:
        return x
    if dim % 2 != 0:
        raise ValueError("Embedding dimension must be even for RoPE")

    n_cls = 1 if has_cls_first else 0
    end_ctx = seq_len - n_registers

    x_cls = x[..., :n_cls, :] if n_cls else None
    x_ctx = x[..., n_cls:end_ctx, :]
    x_reg = x[..., end_ctx:, :] if n_registers > 0 else None

    omega = torch.arange(dim // 2, dtype=torch.float32, device=x.device)
    omega = omega / (dim / 2.0)
    omega = 1.0 / (10000.0**omega)
    freq = torch.einsum("..., f -> ... f", pos.float(), omega)

    emb_sin = freq.sin().repeat_interleave(2, dim=-1).to(x.dtype)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1).to(x.dtype)

    y = x_ctx.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)

    out_ctx = (x_ctx * emb_cos) + (y * emb_sin)

    if n_cls == 0 and n_registers == 0:
        return out_ctx
    parts = []
    if n_cls:
        parts.append(x_cls)
    parts.append(out_ctx)
    if n_registers:
        parts.append(x_reg)
    return torch.cat(parts, dim=-2)


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class RoPEAttention(nn.Module):
    """Multi-head self-attention with 3D/2D axial RoPE matching V-JEPA 2.1."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
        grid_size: int = 16,
        grid_width: int | None = None,
        is_causal: bool = False,
        n_registers: int = 0,
        has_cls_first: bool = False,
        interpolate_rope: bool = False,
        patch_size: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_drop_prob = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.grid_width = grid_width if grid_width is not None else grid_size
        self.is_causal = is_causal
        self.n_registers = n_registers
        self.has_cls_first = has_cls_first
        self.interpolate_rope = interpolate_rope
        self.pretrained_patch_size = patch_size
        self.pretrained_grid_size = int((252 if patch_size == 14 else 256) / patch_size)

    def separate_positions(self, ids, H_patches=None, W_patches=None):
        h_p = self.grid_size if H_patches is None else int(H_patches)
        w_p = self.grid_width if W_patches is None else int(W_patches)
        tokens_per_frame = h_p * w_p
        frame_ids = ids // tokens_per_frame
        rem = ids - tokens_per_frame * frame_ids
        height_ids = rem // w_p
        width_ids = rem - w_p * height_ids
        return frame_ids.float(), height_ids.float(), width_ids.float()

    def forward(
        self,
        x,
        mask=None,
        T=None,
        H_patches=None,
        W_patches=None,
        return_attn: bool = False,
    ):
        bsz, seq_len, channels = x.size()
        h_p = self.grid_size if H_patches is None else int(H_patches)
        w_p = self.grid_width if W_patches is None else int(W_patches)
        n_ctx = seq_len - self.n_registers
        grid_depth = max(1, n_ctx // (h_p * w_p))

        qkv = (
            self.qkv(x)
            .unflatten(-1, (3, self.num_heads, -1))
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if mask is not None:
            pos_ids = mask.unsqueeze(1).repeat(1, self.num_heads, 1)
        else:
            t_p = grid_depth if T is None else int(T)
            pos_ids = torch.arange(t_p * h_p * w_p, device=x.device)
        d_mask, h_mask, w_mask = self.separate_positions(pos_ids, h_p, w_p)

        if self.interpolate_rope:
            if h_p > 1:
                h_mask = h_mask * (self.pretrained_grid_size - 1) / (h_p - 1)
            if w_p > 1:
                w_mask = w_mask * (self.pretrained_grid_size - 1) / (w_p - 1)

        s = 0
        qd = rotate_queries_or_keys(
            q[..., s : s + self.d_dim],
            pos=d_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        kd = rotate_queries_or_keys(
            k[..., s : s + self.d_dim],
            pos=d_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        s += self.d_dim

        qh = rotate_queries_or_keys(
            q[..., s : s + self.h_dim],
            pos=h_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        kh = rotate_queries_or_keys(
            k[..., s : s + self.h_dim],
            pos=h_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        s += self.h_dim

        qw = rotate_queries_or_keys(
            q[..., s : s + self.w_dim],
            pos=w_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        kw = rotate_queries_or_keys(
            k[..., s : s + self.w_dim],
            pos=w_mask,
            n_registers=self.n_registers,
            has_cls_first=self.has_cls_first,
        )
        s += self.w_dim

        if s < self.head_dim:
            q = torch.cat([qd, qh, qw, q[..., s:]], dim=-1)
            k = torch.cat([kd, kh, kw, k[..., s:]], dim=-1)
        else:
            q = torch.cat([qd, qh, qw], dim=-1)
            k = torch.cat([kd, kh, kw], dim=-1)

        if self.use_sdpa and not return_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop_prob if self.training else 0.0,
                is_causal=self.is_causal,
            )
            attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(bsz, seq_len, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return (x, attn) if return_attn else (x, None)


class RoPEBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer=nn.GELU,
        norm_layer=None,
        use_sdpa: bool = True,
        is_causal: bool = False,
        grid_size: int = 16,
        grid_width: int = 32,
        n_registers: int = 0,
        has_cls_first: bool = False,
        interpolate_rope: bool = False,
        patch_size: int = 16,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = lambda d: nn.LayerNorm(d, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_sdpa=use_sdpa,
            grid_size=grid_size,
            grid_width=grid_width,
            is_causal=is_causal,
            n_registers=n_registers,
            has_cls_first=has_cls_first,
            interpolate_rope=interpolate_rope,
            patch_size=patch_size,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(
        self,
        x,
        mask=None,
        T=None,
        H_patches=None,
        W_patches=None,
        return_attn: bool = False,
        mode: str = "img",
    ):
        y, attn = self.attn(
            self.norm1(x),
            mask=mask,
            T=T,
            H_patches=H_patches,
            W_patches=W_patches,
            return_attn=return_attn,
        )
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return (x, attn) if return_attn else (x, None)


class VitPredictor(nn.Module):
    """Pure-PyTorch V-JEPA 2.1 RoPE predictor compatible with 360-JEPA and vjepa2_1_vitl_dist_vitG_384.pt."""

    def __init__(
        self,
        img_size=(256, 512),
        patch_size: int = 16,
        num_frames: int = 1,
        tubelet_size: int = 1,
        embed_dim: int = 1024,
        student_embed_dim: int | None = None,
        teacher_embed_dim: int | None = None,
        predictor_embed_dim: int = 384,
        out_embed_dim: int | None = None,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        init_std: float = 0.02,
        use_mask_tokens: bool = True,
        num_mask_tokens: int = 8,
        zero_init_mask_tokens: bool = True,
        use_rope: bool = True,
        use_sdpa: bool = True,
        return_all_tokens: bool = True,
        chop_last_n_tokens: int = 0,
        n_registers: int = 0,
        has_cls_first: bool = False,
        interpolate_rope: bool = False,
        modality_embedding: bool = True,
        img_temporal_dim_size: int | None = 1,
        n_output_distillation: int = 1,
        **kwargs,
    ):
        super().__init__()
        if student_embed_dim is not None:
            embed_dim = student_embed_dim
        if teacher_embed_dim is None:
            teacher_embed_dim = embed_dim

        self.embed_dim = embed_dim
        self.teacher_embed_dim = teacher_embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.return_all_tokens = return_all_tokens
        self.chop_last_n_tokens = chop_last_n_tokens
        self.has_cls_first = has_cls_first
        self.use_rope = use_rope

        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.grid_height = img_size[0] // patch_size
        self.grid_width = img_size[1] // patch_size
        self.grid_depth = max(1, num_frames // tubelet_size)
        self.num_patches = self.grid_depth * self.grid_height * self.grid_width
        self.init_std = init_std

        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)

        self.mask_tokens = None
        self.num_mask_tokens = 0
        if use_mask_tokens:
            self.num_mask_tokens = num_mask_tokens
            self.mask_tokens = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
                    for _ in range(num_mask_tokens)
                ]
            )

        self.modality_embedding = False
        if img_temporal_dim_size is not None and modality_embedding:
            self.video_mod_embed = nn.Parameter(
                torch.zeros(1, 1, predictor_embed_dim)
            )
            nn.init.normal_(self.video_mod_embed, std=1e-6)
            self.img_mod_embed = nn.Parameter(
                torch.zeros(1, 1, predictor_embed_dim)
            )
            nn.init.normal_(self.img_mod_embed, std=1e-6)
            self.modality_embedding = True

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        norm_layer = lambda d: nn.LayerNorm(d, eps=1e-6)
        self.predictor_blocks = nn.ModuleList(
            [
                RoPEBlock(
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_sdpa=use_sdpa,
                    grid_size=self.grid_height,
                    grid_width=self.grid_width,
                    n_registers=n_registers,
                    has_cls_first=has_cls_first,
                    interpolate_rope=interpolate_rope,
                    patch_size=patch_size,
                )
                for i in range(depth)
            ]
        )

        if out_embed_dim is None:
            out_embed_dim = teacher_embed_dim
        self.predictor_norm = norm_layer(predictor_embed_dim)
        self.predictor_proj = nn.Linear(
            predictor_embed_dim, n_output_distillation * out_embed_dim, bias=True
        )
        if self.return_all_tokens:
            self.predictor_proj_context = nn.Linear(
                predictor_embed_dim, n_output_distillation * out_embed_dim, bias=True
            )

        if self.mask_tokens is not None and not zero_init_mask_tokens:
            for mt in self.mask_tokens:
                nn.init.trunc_normal_(mt, std=init_std)

        self.apply(self._init_weights)
        self._rescale_blocks()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _rescale_blocks(self):
        for layer_id, layer in enumerate(self.predictor_blocks):
            scale = math.sqrt(2.0 * (layer_id + 1))
            layer.attn.proj.weight.data.div_(scale)
            layer.mlp.fc2.weight.data.div_(scale)

    def forward(self, x, masks_x, masks_y, mod: str = "image", mask_index: int = 1):
        if masks_x is None or masks_y is None:
            raise ValueError("Cannot run predictor without mask indices")
        if not isinstance(masks_x, (list, tuple)):
            masks_x = [masks_x]
        if not isinstance(masks_y, (list, tuple)):
            masks_y = [masks_y]

        bsz = len(x) // len(masks_x)
        x = self.predictor_embed(x)
        n_ctxt = x.shape[1]

        masks_x_cat = torch.cat(masks_x, dim=0)
        masks_y_cat = torch.cat(masks_y, dim=0)

        idx = int(mask_index) % self.num_mask_tokens
        pred_tokens = self.mask_tokens[idx].expand(
            masks_y_cat.shape[0], masks_y_cat.shape[1], -1
        )

        x = x.repeat(len(masks_x), 1, 1)
        x = torch.cat([x, pred_tokens], dim=1)
        masks = torch.cat([masks_x_cat, masks_y_cat], dim=1)

        argsort = torch.argsort(masks, dim=1)
        masks = torch.gather(masks, 1, argsort)
        x = torch.gather(x, 1, argsort.unsqueeze(-1).expand(-1, -1, x.size(-1)))

        if self.chop_last_n_tokens > 0:
            x = x[:, : -self.chop_last_n_tokens]
            masks = masks[:, : -self.chop_last_n_tokens]

        if self.modality_embedding:
            mod_embed = self.img_mod_embed if mod == "image" else self.video_mod_embed
            x = x + mod_embed

        for blk in self.predictor_blocks:
            x, _ = blk(
                x,
                mask=masks,
                T=self.grid_depth,
                H_patches=self.grid_height,
                W_patches=self.grid_width,
                mode=mod,
            )
        x = self.predictor_norm(x)

        reverse_argsort = torch.argsort(argsort, dim=1)
        x = torch.gather(
            x, 1, reverse_argsort.unsqueeze(-1).expand(-1, -1, x.size(-1))
        )

        x_pred = self.predictor_proj(x[:, n_ctxt:, :])
        if not self.return_all_tokens:
            return x_pred, None
        x_context = self.predictor_proj_context(x[:, :n_ctxt, :])
        return x_pred, x_context
