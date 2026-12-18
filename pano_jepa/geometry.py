import math

import torch
from torch.nn import functional as F


def directions(height, width, device="cpu"):
    colat, lon = torch.meshgrid(
        (torch.arange(height) + 0.5) * math.pi / height,
        (torch.arange(width) + 0.5) * 2 * math.pi / width - math.pi,
        indexing="ij",
    )
    return torch.stack(
        (colat.sin() * lon.cos(), colat.sin() * lon.sin(), colat.cos()), -1
    ).to(device)


def warp(source, rays, rotation):
    v = torch.einsum("bij,hwj->bhwi", rotation, rays)
    width = source.shape[-1]
    x = torch.atan2(v[..., 1], v[..., 0]) / math.pi * width / (width + 2)
    y = 2 * v[..., 2].clamp(-1, 1).acos() / math.pi - 1
    padded = F.pad(source, (1, 1, 0, 0), mode="circular")
    return F.grid_sample(
        padded, torch.stack((x, y), -1), padding_mode="border", align_corners=False
    )


def masks(batch, generator, device="cpu"):
    hidden = torch.zeros(batch, 16, 32, dtype=torch.bool)
    offsets = torch.randint(9, (batch, 2, 2), generator=generator)
    for b in range(batch):
        for row in range(2):
            for col in range(2):
                x = 16 * col + int(offsets[b, row, col])
                hidden[b, 8 * row : 8 * row + 8, x : x + 8] = True
    hidden = hidden.flatten(1)
    ids = torch.arange(512).expand(batch, -1)
    return tuple(
        ids[region].reshape(batch, 256).to(device) for region in (~hidden, hidden)
    )


def area(indices):
    return ((indices // 32 + 0.5) * math.pi / 16).sin()


def _kb_forward(theta, k):
    k1, k2, k3, k4 = (float(c) for c in k)
    t2 = theta * theta
    return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


def _kb_deriv(theta, k):
    k1, k2, k3, k4 = (float(c) for c in k)
    t2 = theta * theta
    return 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))


def _kb_inverse(r_d, k, iters: int = 8):
    if all(float(c) == 0.0 for c in k):
        return r_d
    theta = r_d.clone()
    for _ in range(iters):
        err = _kb_forward(theta, k) - r_d
        deriv = _kb_deriv(theta, k).clamp(min=1e-6)
        theta = (theta - err / deriv).clamp(min=0.0, max=math.pi)
    return theta


def _fisheye_intrinsics(height, width, fov, k, dual):
    lens_w = width // 2 if dual else width
    r_max = _kb_forward(torch.tensor(fov * 0.5, dtype=torch.float64), k).item()
    focal = min(lens_w, height) / (2.0 * max(r_max, 1e-6))
    return lens_w, focal, r_max


def fisheye_directions(
    height: int,
    width: int,
    fov: float = math.pi,
    k=(0.0, 0.0, 0.0, 0.0),
    dual: bool = False,
    device="cpu",
    return_mask: bool = False,
):
    """Unproject single or dual-fisheye (Kannala-Brandt) pixels into unit 3D rays."""
    if dual and width % 2 != 0:
        raise ValueError("Dual-fisheye width must be even")
    lens_w, focal, _ = _fisheye_intrinsics(height, width, fov, k, dual)
    py, px_local = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(lens_w, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    u = (px_local - lens_w * 0.5) / focal
    v = (py - height * 0.5) / focal
    r_d = torch.hypot(u, v)
    theta = _kb_inverse(r_d, k)
    phi = torch.atan2(v, u)
    sin_t = theta.sin()
    rays_local = torch.stack((sin_t * phi.cos(), sin_t * phi.sin(), theta.cos()), -1)
    valid_local = theta <= (fov * 0.5 + 1e-6)

    if not dual:
        return (rays_local, valid_local) if return_mask else rays_local

    rays_back = torch.stack(
        (-rays_local[..., 0], rays_local[..., 1], -rays_local[..., 2]), -1
    )
    rays = torch.cat((rays_local, rays_back), dim=1)
    valid = torch.cat((valid_local, valid_local), dim=1)
    return (rays, valid) if return_mask else rays


def _project_fisheye_grid(v, height, lens_w, focal, k, fov):
    r_xy = torch.hypot(v[..., 0], v[..., 1])
    theta = torch.atan2(r_xy, v[..., 2])
    r_d = _kb_forward(theta, k)
    scale = torch.where(r_xy > 1e-8, r_d / r_xy.clamp(min=1e-8), torch.zeros_like(r_d))
    px = lens_w * 0.5 + focal * v[..., 0] * scale
    py = height * 0.5 + focal * v[..., 1] * scale
    gx = 2.0 * px / lens_w - 1.0
    gy = 2.0 * py / height - 1.0
    valid = (theta <= fov * 0.5 + 1e-6) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
    return torch.stack((gx, gy), -1), valid


def warp_fisheye(
    source,
    rays,
    rotation,
    fov: float = math.pi,
    k=(0.0, 0.0, 0.0, 0.0),
    dual: bool = False,
    return_mask: bool = False,
):
    """Warp a single or dual-fisheye image/feature map via 3D spherical rotation."""
    _, _, h_src, w_src = source.shape
    if dual and w_src % 2 != 0:
        raise ValueError("Dual-fisheye source width must be even")
    lens_w, focal, _ = _fisheye_intrinsics(h_src, w_src, fov, k, dual)
    v = torch.einsum("bij,hwj->bhwi", rotation, rays)

    if not dual:
        grid, valid = _project_fisheye_grid(v, h_src, lens_w, focal, k, fov)
        sampled = F.grid_sample(
            source, grid, padding_mode="zeros", align_corners=False
        )
        return (sampled, valid.unsqueeze(1)) if return_mask else sampled

    v_back = torch.stack((-v[..., 0], v[..., 1], -v[..., 2]), -1)
    grid_f, valid_f = _project_fisheye_grid(v, h_src, lens_w, focal, k, fov)
    grid_b, valid_b = _project_fisheye_grid(v_back, h_src, lens_w, focal, k, fov)
    front = F.grid_sample(
        source[..., :lens_w], grid_f, padding_mode="zeros", align_corners=False
    )
    back = F.grid_sample(
        source[..., lens_w:], grid_b, padding_mode="zeros", align_corners=False
    )
    use_front = (v[..., 2] >= 0).unsqueeze(1)
    sampled = torch.where(use_front, front, back)
    valid = torch.where(use_front, valid_f.unsqueeze(1), valid_b.unsqueeze(1))
    return (sampled, valid) if return_mask else sampled


def area_fisheye(
    height: int,
    width: int,
    fov: float = math.pi,
    k=(0.0, 0.0, 0.0, 0.0),
    dual: bool = False,
    device="cpu",
):
    """Differential solid-angle (dOmega) per fisheye pixel for spherical loss weighting."""
    if dual and width % 2 != 0:
        raise ValueError("Dual-fisheye width must be even")
    lens_w, focal, _ = _fisheye_intrinsics(height, width, fov, k, dual)
    py, px_local = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(lens_w, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    r_d = torch.hypot(px_local - lens_w * 0.5, py - height * 0.5) / focal
    theta = _kb_inverse(r_d, k)
    deriv = _kb_deriv(theta, k).clamp(min=1e-6)
    sin_over_r = torch.where(
        theta > 1e-6, theta.sin() / r_d.clamp(min=1e-8), torch.ones_like(theta)
    )
    d_omega = (sin_over_r / deriv) * (1.0 / (focal * focal))
    valid = theta <= (fov * 0.5 + 1e-6)
    d_omega = torch.where(valid, d_omega, torch.zeros_like(d_omega))
    if dual:
        return torch.cat((d_omega, d_omega), dim=1)
    return d_omega


def _sample_erp(source, unit_rays, mode="bilinear"):
    width = source.shape[-1]
    x = torch.atan2(unit_rays[..., 1], unit_rays[..., 0]) / math.pi * width / (width + 2)
    y = 2.0 * unit_rays[..., 2].clamp(-1.0, 1.0).acos() / math.pi - 1.0
    padded = F.pad(source, (1, 1, 0, 0), mode="circular")
    return F.grid_sample(
        padded,
        torch.stack((x, y), -1),
        mode=mode,
        padding_mode="border",
        align_corners=False,
    )


def warp_se3(
    source,
    rays,
    depth,
    rotation,
    translation,
    source_depth=None,
    min_depth: float = 1e-4,
    rel_tol: float = 0.05,
    abs_tol: float = 0.05,
):
    """Depth-aware SE(3) spherical ray transport with visibility/occlusion masking."""
    bsz, _, h_src, w_src = source.shape
    if rays.ndim == 3:
        rays = rays.unsqueeze(0).expand(bsz, -1, -1, -1)
    if depth.ndim == 2:
        depth = depth.unsqueeze(0).expand(bsz, -1, -1)
    elif depth.ndim == 4:
        depth = depth.squeeze(1)
    if rotation.ndim == 2:
        rotation = rotation.unsqueeze(0).expand(bsz, -1, -1)
    if translation.ndim == 1:
        translation = translation.unsqueeze(0).expand(bsz, -1)

    v_rot = torch.einsum("bij,bhwj->bhwi", rotation, rays)
    p_prime = depth.unsqueeze(-1) * v_rot + translation[:, None, None, :]
    r_proj = torch.linalg.norm(p_prime, dim=-1)
    valid = (depth > min_depth) & (r_proj > min_depth)
    has_t = (translation.abs().amax(dim=-1) > 0).view(bsz, 1, 1, 1)
    u_prime = torch.where(
        has_t, p_prime / r_proj.clamp(min=min_depth).unsqueeze(-1), v_rot
    )

    warped = _sample_erp(source, u_prime, mode="bilinear")

    if source_depth is not None:
        if source_depth.ndim == 3:
            source_depth = source_depth.unsqueeze(1)
        d_src = _sample_erp(source_depth.float(), u_prime, mode="bilinear").squeeze(1)
        consistent = (d_src > min_depth) & (r_proj <= d_src * (1.0 + rel_tol) + abs_tol)
        visible = valid & consistent
    elif (translation.abs().amax(dim=-1) > 1e-6).any():
        h_out, w_out = rays.shape[1], rays.shape[2]
        zh, zw = max(h_out, h_src), max(w_out, w_src)
        lon = torch.atan2(u_prime[..., 1], u_prime[..., 0])
        colat = u_prime[..., 2].clamp(-1.0, 1.0).acos()
        ix = ((lon + math.pi) / (2.0 * math.pi) * zw).long().clamp(0, zw - 1)
        iy = (colat / math.pi * zh).long().clamp(0, zh - 1)
        cell_idx = (iy * zw + ix).reshape(bsz, -1)

        inf = torch.full((bsz, zh * zw), float("inf"), device=source.device, dtype=r_proj.dtype)
        r_valid = torch.where(valid, r_proj, torch.full_like(r_proj, float("inf"))).reshape(bsz, -1)
        zbuf = inf.scatter_reduce(1, cell_idx, r_valid, reduce="amin", include_self=True)
        nearest = zbuf.gather(1, cell_idx).reshape_as(r_proj)
        visible = valid & (r_proj <= nearest * (1.0 + rel_tol) + abs_tol)
    else:
        visible = valid

    return warped, visible.unsqueeze(1)
