#!/usr/bin/env python3
"""Standalone Arbitrary-Seed OOD Evaluator & Live Demo for cHRL-V4 on Frozen JEPA / DINOv2.

Verifies on ANY user-chosen --seed (proving zero test-set leakage):
  1) Gate-0 exact O(1)-VRAM reversible gradient check (rel_err < 1e-6)
  2) Fresh unseen-texture RGB maze + dynamic obstacle-drop OOD benchmark (ZERO GT wall mask)
  3) Warm-Start vs. Cold-Start replanning sweep (R=4, 8, 12, 16) + B=1 GPU wall-clock latency
  4) Optional live animated GIF export (--save_gif)

Examples:
  python eval_demo.py --mode discrete --encoder ijepa --seed 12345 --n_episodes 100
  python eval_demo.py --mode discrete --encoder dinov2_s --seed 2026 --n_episodes 100
  python eval_demo.py --mode continuous --encoder ijepa --seed 7777 --n_episodes 80 --save_gif demo.gif
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from chrl_v4_core import FastArbiterNetV4, SharedCouplingNetV4, SlowFieldNetV4

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OOD_TEST_THEMES = [
    ((0.80, 0.68, 0.52), (0.45, 0.26, 0.18), "sand", "terracotta", (-1.0, -1.0)),
    ((0.55, 0.57, 0.62), (0.19, 0.21, 0.25), "hex", "darksteel", (-0.8, 0.9)),
]


# ---------------------------------------------------------------------------
# 1. Exact O(1)-VRAM Reversible Segment & cHRL-V4 Latent Planner
# ---------------------------------------------------------------------------

class ConvexHRLSegmentV4GradX(torch.autograd.Function):
    """Exact O(1)-VRAM reversible segment with upstream x_in gradient support."""

    @staticmethod
    def forward(
        ctx, x0, y0, zs0, dh0, x_in, free, u_ext, wake_mask,
        net_fn, zf_fn, zs_fn, K, alpha_max, ema_beta,
        freeze_z_slow, zero_z_fast, zero_z_slow, n_net_p, n_zf_p, *params,
    ):
        x, y, zs, dh = x0.detach(), y0.detach(), zs0.detach(), dh0.detach()
        zf_hist, zs_hist, dh_hist = [], [], []
        az_acc = torch.zeros((), device=x.device, dtype=x.dtype)

        with torch.no_grad():
            for _ in range(K):
                dh_hist.append(dh)
                zf = (
                    torch.zeros(x.shape[0], zf_fn.z_fast_dim, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
                    if zero_z_fast else zf_fn(x, y, dh, x_in, free)
                )
                if zero_z_slow:
                    zs = torch.zeros_like(zs)
                    az = torch.zeros_like(zs)
                elif freeze_z_slow:
                    az = torch.zeros_like(zs)
                else:
                    zs, az = zs_fn(zs, zf, dh, u_ext, wake_mask, free)
                zf_hist.append(zf)
                zs_hist.append(zs)
                az_acc = az_acc + az.sum() / free.sum().clamp_min(1.0) / zs.shape[1]

                z_cat = torch.cat([zf, zs], dim=1)
                x_prev, y_prev = x, y
                alpha, fu = net_fn(y, x_in, free, -1.0, z_cat, alpha_max)
                x = ((1.0 - alpha) * x + alpha * fu) * free
                beta, gu = net_fn(x, x_in, free, +1.0, z_cat, alpha_max)
                y = ((1.0 - beta) * y + beta * gu) * free

                dx_m = torch.sqrt(((x - x_prev) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
                dy_m = torch.sqrt(((y - y_prev) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
                dh = ema_beta * dh + (1.0 - ema_beta) * torch.cat([dx_m, dy_m], dim=1)

        az_mean = az_acc / float(K)
        ctx.save_for_backward(
            x, y, zs0.detach(), torch.stack(zf_hist, 0), torch.stack(zs_hist, 0),
            torch.stack(dh_hist, 0), x_in, free, u_ext, wake_mask, *params,
        )
        ctx.net_fn, ctx.zf_fn, ctx.zs_fn = net_fn, zf_fn, zs_fn
        ctx.K, ctx.alpha_max = K, alpha_max
        ctx.freeze_z_slow, ctx.zero_z_fast, ctx.zero_z_slow = freeze_z_slow, zero_z_fast, zero_z_slow
        ctx.n_net_p, ctx.n_zf_p = n_net_p, n_zf_p
        return x, y, zs, dh, az_mean

    @staticmethod
    def backward(ctx, gx, gy, gzs, gdh_ignored, gaz_mean):
        saved = ctx.saved_tensors
        x_cur, y_cur, zs0, zf_stack, zs_stack, dh_stack, x_in, free, u_ext, wake_mask = saved[:10]
        params = saved[10:]
        n_net, n_zf = ctx.n_net_p, ctx.n_zf_p
        net_params, zf_params, zs_params = params[:n_net], params[n_net : n_net + n_zf], params[n_net + n_zf :]
        grad_net = [torch.zeros_like(p) for p in net_params]
        grad_zf = [torch.zeros_like(p) for p in zf_params]
        grad_zs = [torch.zeros_like(p) for p in zs_params]

        gx_cur, gy_cur, gzs_cur = gx.contiguous(), gy.contiguous(), gzs.contiguous()
        gu_ext_acc = torch.zeros_like(u_ext)
        need_gx_in = ctx.needs_input_grad[4]
        gx_in_acc = torch.zeros_like(x_in) if need_gx_in else None
        az_scale = gaz_mean / float(ctx.K) / free.sum().clamp_min(1.0) / float(zs0.shape[1])

        for t in range(ctx.K - 1, -1, -1):
            zf_t, zs_t, dh_t = zf_stack[t], zs_stack[t], dh_stack[t]
            z_cat = torch.cat([zf_t, zs_t], dim=1)

            with torch.no_grad():
                beta, gu = ctx.net_fn(x_cur, x_in, free, +1.0, z_cat, ctx.alpha_max)
                y_prev_d = ((y_cur - beta * gu) / (1.0 - beta)) * free

            x_in_g = x_cur.detach().requires_grad_(True)
            y_prev_g = y_prev_d.detach().requires_grad_(True)
            z_cat_g = z_cat.detach().requires_grad_(True)
            xin_yg = x_in.detach().requires_grad_(True) if need_gx_in else x_in
            with torch.enable_grad():
                beta_g, gu_g = ctx.net_fn(x_in_g, xin_yg, free, +1.0, z_cat_g, ctx.alpha_max)
                y_re = ((1.0 - beta_g) * y_prev_g + beta_g * gu_g) * free
                inputs_y = (x_in_g, y_prev_g, z_cat_g) + ((xin_yg,) if need_gx_in else ()) + net_params
                g_grads = torch.autograd.grad(y_re, inputs_y, grad_outputs=gy_cur, allow_unused=True)
            gx_mid = gx_cur + (g_grads[0] if g_grads[0] is not None else 0.0)
            gy_prev = g_grads[1] if g_grads[1] is not None else torch.zeros_like(y_prev_d)
            gz_cat = g_grads[2] if g_grads[2] is not None else torch.zeros_like(z_cat)
            p_off = 4 if need_gx_in else 3
            if need_gx_in and g_grads[3] is not None:
                gx_in_acc.add_(g_grads[3])
            for i, gp in enumerate(g_grads[p_off:]):
                if gp is not None:
                    grad_net[i].add_(gp)

            with torch.no_grad():
                alpha, fu = ctx.net_fn(y_prev_d, x_in, free, -1.0, z_cat, ctx.alpha_max)
                x_prev_d = ((x_cur - alpha * fu) / (1.0 - alpha)) * free

            y_in_f = y_prev_d.detach().requires_grad_(True)
            x_prev_f = x_prev_d.detach().requires_grad_(True)
            z_cat_f = z_cat.detach().requires_grad_(True)
            xin_fg = x_in.detach().requires_grad_(True) if need_gx_in else x_in
            with torch.enable_grad():
                alpha_f, fu_f = ctx.net_fn(y_in_f, xin_fg, free, -1.0, z_cat_f, ctx.alpha_max)
                x_re = ((1.0 - alpha_f) * x_prev_f + alpha_f * fu_f) * free
                inputs_x = (y_in_f, x_prev_f, z_cat_f) + ((xin_fg,) if need_gx_in else ()) + net_params
                f_grads = torch.autograd.grad(x_re, inputs_x, grad_outputs=gx_mid, allow_unused=True)
            gy_prev = gy_prev + (f_grads[0] if f_grads[0] is not None else 0.0)
            gx_prev = f_grads[1] if f_grads[1] is not None else torch.zeros_like(x_prev_d)
            if f_grads[2] is not None:
                gz_cat = gz_cat + f_grads[2]
            if need_gx_in and f_grads[3] is not None:
                gx_in_acc.add_(f_grads[3])
            for i, fp in enumerate(f_grads[p_off:]):
                if fp is not None:
                    grad_net[i].add_(fp)

            zf_dim = zf_t.shape[1]
            gzf_t = gz_cat[:, :zf_dim]
            gzs_cur = gzs_cur + gz_cat[:, zf_dim:]

            zs_prev_d = zs_stack[t - 1] if t > 0 else zs0
            if not ctx.freeze_z_slow and not ctx.zero_z_slow:
                zs_in = zs_prev_d.detach().requires_grad_(True)
                zf_in = zf_t.detach().requires_grad_(True)
                ue_in = u_ext.detach().requires_grad_(True)
                with torch.enable_grad():
                    zs_out, az_out = ctx.zs_fn(zs_in, zf_in, dh_t, ue_in, wake_mask, free)
                    loss_proxy = (zs_out * gzs_cur).sum() + (az_out * az_scale).sum()
                    zs_grads = torch.autograd.grad(loss_proxy, (zs_in, zf_in, ue_in) + zs_params, allow_unused=True)
                gzs_cur = zs_grads[0] if zs_grads[0] is not None else torch.zeros_like(zs_prev_d)
                if zs_grads[1] is not None:
                    gzf_t = gzf_t + zs_grads[1]
                if zs_grads[2] is not None:
                    gu_ext_acc.add_(zs_grads[2])
                for i, zp in enumerate(zs_grads[3:]):
                    if zp is not None:
                        grad_zs[i].add_(zp)
            elif ctx.zero_z_slow:
                gzs_cur = torch.zeros_like(zs_prev_d)

            if not ctx.zero_z_fast:
                x_zf = x_prev_d.detach().requires_grad_(True)
                y_zf = y_prev_d.detach().requires_grad_(True)
                xin_zfg = x_in.detach().requires_grad_(True) if need_gx_in else x_in
                with torch.enable_grad():
                    zf_out = ctx.zf_fn(x_zf, y_zf, dh_t, xin_zfg, free)
                    inputs_zf = (x_zf, y_zf) + ((xin_zfg,) if need_gx_in else ()) + zf_params
                    zf_grads = torch.autograd.grad(zf_out, inputs_zf, grad_outputs=gzf_t, allow_unused=True)
                if zf_grads[0] is not None:
                    gx_prev = gx_prev + zf_grads[0]
                if zf_grads[1] is not None:
                    gy_prev = gy_prev + zf_grads[1]
                zf_off = 3 if need_gx_in else 2
                if need_gx_in and zf_grads[2] is not None:
                    gx_in_acc.add_(zf_grads[2])
                for i, zp in enumerate(zf_grads[zf_off:]):
                    if zp is not None:
                        grad_zf[i].add_(zp)

            x_cur, y_cur = x_prev_d, y_prev_d
            gx_cur, gy_cur = gx_prev, gy_prev

        return (
            gx_cur, gy_cur, gzs_cur, None, gx_in_acc, None, gu_ext_acc,
            None, None, None, None, None, None, None, None, None, None, None, None,
            *grad_net, *grad_zf, *grad_zs,
        )


class CHRLV4CoreGradX(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 4, d_half: int = 48, hidden: int = 96, seg_K: int = 4):
        super().__init__()
        self.d_half = d_half
        self.out_ch = out_ch
        self.z_fast_dim = 4
        self.z_slow_dim = 4
        self.z_dim = 8
        self.alpha_max = 0.75
        self.seg_K = seg_K
        self.ema_beta = 0.70

        self.in_proj = nn.Conv2d(in_ch, d_half * 2, kernel_size=1)
        self.net = SharedCouplingNetV4(d_half=d_half, in_ch=in_ch, hidden=hidden, z_dim=self.z_dim)
        self.z_fast_net = FastArbiterNetV4(d_half=d_half, in_ch=in_ch, z_fast_dim=4, z_hid=48)
        self.z_slow_net = SlowFieldNetV4(z_slow_dim=4, z_fast_dim=4, z_slow_hid=32, az_min=0.01, wake_floor=0.75)
        self.head = nn.Conv2d(d_half * 2, out_ch, kernel_size=1)

    def init_state(self, x_in: torch.Tensor):
        free = x_in[:, 0:1]
        h0 = torch.tanh(self.in_proj(x_in)) * free
        x, y = h0[:, : self.d_half], h0[:, self.d_half :]
        B, _, H, W = x.shape
        zs = torch.zeros(B, self.z_slow_dim, H, W, device=x.device, dtype=x.dtype)
        dh = torch.zeros(B, 2, H, W, device=x.device, dtype=x.dtype)
        return (x, y, zs, dh)

    def readout(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([x, y], dim=1))

    def forward_steps(self, x_in: torch.Tensor, state=None, R: int = 24, wake_mask=None, wake_steps: int = 4):
        free = x_in[:, 0:1]
        if state is None:
            x, y, zs, dh = self.init_state(x_in)
        else:
            x, y, zs, dh = state
            x, y, zs, dh = x * free, y * free, zs * free, dh * free

        B, _, H, W = x.shape
        u_ext = torch.zeros(B, self.z_slow_dim, H, W, device=x.device, dtype=x.dtype)
        if wake_mask is None:
            wake_mask = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
        zero_wake = torch.zeros_like(wake_mask)

        net_p = tuple(self.net.parameters())
        zf_p = tuple(self.z_fast_net.parameters())
        zs_p = tuple(self.z_slow_net.parameters())
        all_p = net_p + zf_p + zs_p

        az_sum = torch.zeros((), device=x.device, dtype=x.dtype)
        step = 0
        while step < R:
            k_cur = min(self.seg_K, R - step)
            w_cur = wake_mask if step < wake_steps else zero_wake
            x, y, zs, dh, az_m = ConvexHRLSegmentV4GradX.apply(
                x, y, zs, dh, x_in, free, u_ext, w_cur,
                self.net, self.z_fast_net, self.z_slow_net,
                k_cur, self.alpha_max, self.ema_beta,
                False, False, False, len(net_p), len(zf_p), *all_p,
            )
            az_sum = az_sum + az_m * k_cur
            step += k_cur

        return self.readout(x, y), (x, y, zs, dh), {"az_slow_mean": az_sum / max(float(R), 1.0)}


class JEPALatentCHRLPlanner(nn.Module):
    """Unified cHRL-V4 latent planner (out_ch=4 for discrete policy, out_ch=2 for continuous velocity)."""

    def __init__(self, embed_dim: int, out_ch: int = 4, latent_ch: int = 16, d_half: int = 48, hidden: int = 96):
        super().__init__()
        self.latent_adapter = nn.Sequential(
            nn.Conv2d(embed_dim, latent_ch, kernel_size=1),
            nn.GroupNorm(4, latent_ch),
            nn.SiLU(),
        )
        self.core = CHRLV4CoreGradX(in_ch=1 + latent_ch + 2, out_ch=out_ch, d_half=d_half, hidden=hidden, seg_K=4)

    def build_x_in(self, s_patch: torch.Tensor) -> torch.Tensor:
        B, _, H, W = s_patch.shape
        ones_free = torch.ones(B, 1, H, W, device=s_patch.device, dtype=s_patch.dtype)
        lat = self.latent_adapter(s_patch)
        rr = torch.linspace(-1.0, 1.0, H, device=s_patch.device, dtype=s_patch.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        cc = torch.linspace(-1.0, 1.0, W, device=s_patch.device, dtype=s_patch.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([ones_free, lat, rr, cc], dim=1)

    def forward_steps(self, s_patch: torch.Tensor, state=None, R: int = 24, wake_mask=None, wake_steps: int = 4):
        return self.core.forward_steps(self.build_x_in(s_patch), state=state, R=R, wake_mask=wake_mask, wake_steps=wake_steps)


def compute_latent_wake(s_cur: torch.Tensor, s_prev: torch.Tensor, thresh: float = 0.12) -> torch.Tensor:
    cos_dist = 1.0 - (s_cur * s_prev).sum(dim=1, keepdim=True)
    raw = (cos_dist > thresh).to(s_cur.dtype)
    return F.max_pool2d(raw, kernel_size=3, stride=1, padding=1)


def verify_gate0_reversible_grad(embed_dim: int, out_ch: int, device: torch.device) -> float:
    # Temporarily disable TF32 so cuDNN/matmul run in strict fp32 (restored in finally).
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        m = JEPALatentCHRLPlanner(embed_dim=embed_dim, out_ch=out_ch).to(device)
        s = F.normalize(torch.randn(2, embed_dim, 8, 8, device=device), dim=1)
        wake = (torch.rand(2, 1, 8, 8, device=device) > 0.8).float()

        m.zero_grad()
        out_rev, _, tel_rev = m.forward_steps(s, R=8, wake_mask=wake)
        ((out_rev ** 2).mean() + 0.05 * tel_rev["az_slow_mean"]).backward()
        g_rev = torch.cat([p.grad.detach().flatten() for p in m.parameters() if p.grad is not None])

        m.zero_grad()
        x_in = m.build_x_in(s)
        free = x_in[:, 0:1]
        x, y, zs, dh = m.core.init_state(x_in)
        u_ext = torch.zeros(2, 4, 8, 8, device=device)
        zero_wake = torch.zeros_like(wake)
        az_acc = torch.zeros((), device=device)
        for t in range(8):
            dh_d = dh.detach()
            w_cur = wake if t < 4 else zero_wake
            zf = m.core.z_fast_net(x, y, dh_d, x_in, free)
            zs, az = m.core.z_slow_net(zs, zf, dh_d, u_ext, w_cur, free)
            az_acc = az_acc + az.sum() / free.sum().clamp_min(1.0) / zs.shape[1]
            z_cat = torch.cat([zf, zs], dim=1)
            xp, yp = x, y
            a, fu = m.core.net(y, x_in, free, -1.0, z_cat, m.core.alpha_max)
            x = ((1.0 - a) * x + a * fu) * free
            b, gu = m.core.net(x, x_in, free, +1.0, z_cat, m.core.alpha_max)
            y = ((1.0 - b) * y + b * gu) * free
            with torch.no_grad():
                dx = torch.sqrt(((x - xp) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
                dy = torch.sqrt(((y - yp) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
                dh = m.core.ema_beta * dh + (1.0 - m.core.ema_beta) * torch.cat([dx, dy], dim=1)
        out_ref = m.core.readout(x, y)
        ((out_ref ** 2).mean() + 0.05 * (az_acc / 8.0)).backward()
        g_ref = torch.cat([p.grad.detach().flatten() for p in m.parameters() if p.grad is not None])
        return float((g_rev - g_ref).norm() / g_ref.norm().clamp_min(1e-12))
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


# ---------------------------------------------------------------------------
# 2. Frozen Vision Encoder (Meta I-JEPA ViT-H/14 or DINOv2 ViT-S/14)
# ---------------------------------------------------------------------------

class FrozenVisionEncoder(nn.Module):
    def __init__(self, encoder_name: str, device: torch.device):
        super().__init__()
        self.encoder_name = encoder_name
        repo = "facebook/ijepa_vith14_1k" if encoder_name == "ijepa" else "facebook/dinov2-small"
        self.has_cls = encoder_name != "ijepa"

        from transformers import AutoModel
        loaded = False
        try:
            from modelscope import snapshot_download
            model_dir = snapshot_download(repo)
            self.model = AutoModel.from_pretrained(model_dir)
            loaded = True
        except Exception:
            pass
        if not loaded:
            self.model = AutoModel.from_pretrained(repo)

        self.embed_dim = int(self.model.config.hidden_size)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if encoder_name == "ijepa" and device.type == "cuda":
            self.model.half()
        self.model.to(device)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward_patches(self, rgb_01: torch.Tensor) -> torch.Tensor:
        x = (rgb_01 - self.mean) / self.std
        use_amp = x.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = self.model(pixel_values=x).last_hidden_state
            tokens = out[:, 1:, :] if self.has_cls else out
        tokens = tokens.float()
        B, N, D = tokens.shape
        S = int(round(math.sqrt(N)))
        feat = tokens.transpose(1, 2).reshape(B, D, S, S)
        return F.normalize(feat, dim=1, eps=1e-6)


# ---------------------------------------------------------------------------
# 3. Fresh Arbitrary-Seed OOD Maze & Textured RGB Generator
# ---------------------------------------------------------------------------

def bfs_dist_and_policy(free: np.ndarray, goal: tuple[int, int]):
    H, W = free.shape
    dist = np.full((H, W), -1, dtype=np.int16)
    if not free[goal]:
        return dist, np.zeros((4, H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
    dist[goal] = 0
    q = collections.deque([goal])
    while q:
        r, c = q.popleft()
        d_next = dist[r, c] + 1
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = d_next
                q.append((nr, nc))
    policy = np.zeros((4, H, W), dtype=np.float32)
    valid = (dist > 0).astype(np.float32)
    policy[0, 1:, :] = ((dist[1:, :] > 0) & (dist[:-1, :] == dist[1:, :] - 1)).astype(np.float32)
    policy[1, :-1, :] = ((dist[:-1, :] > 0) & (dist[1:, :] == dist[:-1, :] - 1)).astype(np.float32)
    policy[2, :, 1:] = ((dist[:, 1:] > 0) & (dist[:, :-1] == dist[:, 1:] - 1)).astype(np.float32)
    policy[3, :, :-1] = ((dist[:, :-1] > 0) & (dist[:, 1:] == dist[:, :-1] - 1)).astype(np.float32)
    return dist, policy, valid


def trace_one_shortest_path(dist: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    if dist[start] <= 0:
        return None
    H, W = dist.shape
    path, (r, c) = [start], start
    while (r, c) != goal:
        d_cur = dist[r, c]
        moved = False
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and dist[nr, nc] == d_cur - 1:
                r, c = nr, nc
                path.append((r, c))
                moved = True
                break
        if not moved:
            return None
    return path


def make_base_map_16(rng: np.random.Generator, H: int = 16, W: int = 16) -> np.ndarray:
    free = np.ones((H, W), dtype=np.bool_)
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    for _ in range(int(rng.integers(3, 6))):
        if rng.random() < 0.5:
            r = int(rng.integers(2, H - 2))
            c0 = int(rng.integers(1, W // 2))
            c1 = int(rng.integers(c0 + 3, min(W - 1, c0 + 10)))
            free[r, c0:c1] = False
            gap = int(rng.integers(c0 + 1, max(c0 + 2, c1 - 1)))
            free[r, gap : min(W - 1, gap + 2)] = True
        else:
            c = int(rng.integers(2, W - 2))
            r0 = int(rng.integers(1, H // 2))
            r1 = int(rng.integers(r0 + 3, min(H - 1, r0 + 10)))
            free[r0:r1, c] = False
            gap = int(rng.integers(r0 + 1, max(r0 + 2, r1 - 1)))
            free[gap : min(H - 1, gap + 2), c] = True
    for _ in range(int(rng.integers(3, 7))):
        bh, bw = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        r, c = int(rng.integers(2, H - bh - 1)), int(rng.integers(2, W - bw - 1))
        free[r : r + bh, c : c + bw] = False
    return free


def perturb_obstacle_16(rng, free_prev, path_prev, start, goal):
    H, W = free_prev.shape
    if len(path_prev) < 6:
        return None, None, None, None, None
    for _ in range(24):
        free_new = free_prev.copy()
        pr, pc = path_prev[int(rng.integers(2, len(path_prev) - 2))]
        r0, c0 = max(1, pr - int(rng.integers(0, 2))), max(1, pc - int(rng.integers(0, 2)))
        r1, c1 = min(H - 1, r0 + 2), min(W - 1, c0 + 2)
        if (r0 <= start[0] < r1 and c0 <= start[1] < c1) or (r0 <= goal[0] < r1 and c0 <= goal[1] < c1):
            continue
        free_new[r0:r1, c0:c1] = False
        or0, oc0 = int(rng.integers(2, H - 3)), int(rng.integers(2, W - 3))
        free_new[or0 : or0 + 2, oc0 : oc0 + 2] = True
        free_new[start] = free_new[goal] = True
        dist_new, pol_new, val_new = bfs_dist_and_policy(free_new, goal)
        if dist_new[start] >= 8:
            path_new = trace_one_shortest_path(dist_new, start, goal)
            if path_new is not None and path_new != path_prev:
                return free_new, dist_new, pol_new, val_new, path_new
    return None, None, None, None, None


def generate_episodes(n_episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    free_ep = np.zeros((n_episodes, 3, 16, 16), dtype=np.bool_)
    pol_ep = np.zeros((n_episodes, 3, 4, 16, 16), dtype=np.float32)
    val_ep = np.zeros((n_episodes, 3, 16, 16), dtype=np.float32)
    opt_ep = np.zeros((n_episodes, 3), dtype=np.int32)
    starts, goals = [], []
    count = 0
    while count < n_episodes:
        free0 = make_base_map_16(rng)
        cells = np.argwhere(free0)
        if len(cells) < 55:
            continue
        si, gi = cells[int(rng.integers(0, len(cells)))], cells[int(rng.integers(0, len(cells)))]
        start, goal = (int(si[0]), int(si[1])), (int(gi[0]), int(gi[1]))
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < 9:
            continue
        dist0, pol0, val0 = bfs_dist_and_policy(free0, goal)
        if dist0[start] < 12:
            continue
        path0 = trace_one_shortest_path(dist0, start, goal)
        if path0 is None:
            continue
        free1, dist1, pol1, val1, path1 = perturb_obstacle_16(rng, free0, path0, start, goal)
        if free1 is None:
            continue
        free2, dist2, pol2, val2, path2 = perturb_obstacle_16(rng, free1, path1, start, goal)
        if free2 is None:
            continue
        free_ep[count] = [free0, free1, free2]
        pol_ep[count] = [pol0, pol1, pol2]
        val_ep[count] = [val0, val1, val2]
        opt_ep[count] = [int(dist0[start]), int(dist1[start]), int(dist2[start])]
        starts.append(start)
        goals.append(goal)
        count += 1
    return free_ep, pol_ep, val_ep, opt_ep, starts, goals


def _smooth_noise(rng: np.random.Generator, size: int = 224, grid: int = 16) -> np.ndarray:
    coarse = rng.uniform(-1.0, 1.0, size=(1, 1, grid, grid)).astype(np.float32)
    return F.interpolate(torch.from_numpy(coarse), size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def make_episode_lighting(rng: np.random.Generator, theme: tuple, size: int = 224):
    _, _, _, _, (lx, ly) = theme
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size) - 0.5
    grad = 1.0 - 0.22 * (lx * xx + ly * yy) + rng.uniform(-0.08, 0.08)
    floor_tex = 0.65 * _smooth_noise(rng, size, 16) + 0.35 * _smooth_noise(rng, size, 56)
    wall_tex = 0.55 * _smooth_noise(rng, size, 24) + 0.45 * _smooth_noise(rng, size, 64)
    return grad.astype(np.float32), floor_tex.astype(np.float32), wall_tex.astype(np.float32)


def render_rgb_frame(free, goal, start, rng, theme, ep_lighting, tile_px: int = 14) -> np.ndarray:
    S = free.shape[0] * tile_px
    floor_base, wall_base, f_pat, w_pat, (lx, ly) = theme
    light_grad, floor_tex, wall_tex = ep_lighting
    free_px = np.repeat(np.repeat(free, tile_px, axis=0), tile_px, axis=1)
    wall_px = ~free_px

    img = np.zeros((S, S, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = floor_base[c] + 0.08 * floor_tex
    yy, xx = np.mgrid[0:S, 0:S]
    if f_pat == "hex":
        diag = (((yy + xx) % 14 == 0) | ((yy - xx) % 14 == 0)).astype(np.float32)
        img -= 0.04 * diag[:, :, None]

    sh_y, sh_x = int(round(3 * ly)), int(round(3 * lx))
    wall_shift = np.zeros_like(wall_px)
    wall_shift[max(0, sh_y) : min(S, S + sh_y), max(0, sh_x) : min(S, S + sh_x)] = wall_px[
        max(0, -sh_y) : min(S, S - sh_y), max(0, -sh_x) : min(S, S - sh_x)
    ]
    img[wall_shift & free_px] *= 0.62

    wall_img = np.zeros((S, S, 3), dtype=np.float32)
    for c in range(3):
        wall_img[:, :, c] = wall_base[c] + 0.09 * wall_tex
    in_y, in_x = yy % tile_px, xx % tile_px
    wall_img += 0.07 * ((in_y < 2) | (in_x < 2)).astype(np.float32)[:, :, None]
    wall_img -= 0.09 * ((in_y >= tile_px - 2) | (in_x >= tile_px - 2)).astype(np.float32)[:, :, None]
    if w_pat == "terracotta":
        mortar = ((in_y == 7) | ((in_x + (in_y // 7) * 7) % 14 == 0)).astype(np.float32)
        wall_img -= 0.07 * mortar[:, :, None]
    img[wall_px] = wall_img[wall_px]
    img *= light_grad[:, :, None]

    gr, gc = goal
    dist_g = np.sqrt((yy - (gr + 0.5) * tile_px) ** 2 + (xx - (gc + 0.5) * tile_px) ** 2)
    glow_g = np.exp(-0.5 * (dist_g / 7.5) ** 2)
    ring_g = ((dist_g >= 3.2) & (dist_g <= 5.6)).astype(np.float32)
    core_g = (dist_g < 3.2).astype(np.float32)
    img[:, :, 0] = np.clip(img[:, :, 0] + 0.12 * glow_g + 0.15 * core_g, 0.0, 1.0)
    img[:, :, 1] = np.clip(img[:, :, 1] + 0.45 * glow_g + 0.45 * ring_g + 0.35 * core_g, 0.0, 1.0)
    img[:, :, 2] = np.clip(img[:, :, 2] + 0.12 * glow_g + 0.10 * ring_g, 0.0, 1.0)

    sr, sc = start
    dist_s = np.sqrt((yy - (sr + 0.5) * tile_px) ** 2 + (xx - (sc + 0.5) * tile_px) ** 2)
    puck_s = (dist_s < 4.2).astype(np.float32)
    img[:, :, 0] = img[:, :, 0] * (1.0 - 0.7 * puck_s) + 0.15 * puck_s
    img[:, :, 1] = img[:, :, 1] * (1.0 - 0.5 * puck_s) + 0.45 * puck_s
    img[:, :, 2] = np.clip(img[:, :, 2] * (1.0 - 0.3 * puck_s) + 0.92 * puck_s, 0.0, 1.0)
    img += rng.normal(0.0, 0.012, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Rollout Evaluators (Discrete & Continuous 2D PointMaze)
# ---------------------------------------------------------------------------

def rollout_discrete(logits_4hw, free, start, goal, opt_steps):
    H, W = free.shape
    r, c = start
    traj = [(r, c)]
    for step in range(1, int(math.ceil(opt_steps * 1.5)) + 3):
        dr, dc = DIRS[int(np.argmax(logits_4hw[:, r, c]))]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < H and 0 <= nc < W) or not free[nr, nc]:
            return False, False, True, traj
        r, c = nr, nc
        traj.append((r, c))
        if (r, c) == goal:
            return (step == opt_steps), True, False, traj
    return False, False, False, traj


def is_point_free(y: float, x: float, free: np.ndarray, radius: float = 0.14) -> bool:
    if y < radius or y > 16.0 - radius or x < radius or x > 16.0 - radius:
        return False
    for dy, dx in ((0.0, 0.0), (radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)):
        rr = max(0, min(15, int(math.floor(y + dy))))
        cc = max(0, min(15, int(math.floor(x + dx))))
        if not free[rr, cc]:
            return False
    return True


def bilinear_sample_vel(vel_field: np.ndarray, y: float, x: float) -> tuple[float, float]:
    gy, gx = max(0.0, min(15.0, y - 0.5)), max(0.0, min(15.0, x - 0.5))
    r0, c0 = int(math.floor(gy)), int(math.floor(gx))
    r1, c1 = min(15, r0 + 1), min(15, c0 + 1)
    wy, wx = gy - r0, gx - c0
    v = (1 - wy) * ((1 - wx) * vel_field[:, r0, c0] + wx * vel_field[:, r0, c1]) + wy * (
        (1 - wx) * vel_field[:, r1, c0] + wx * vel_field[:, r1, c1]
    )
    norm = float(math.hypot(v[0], v[1]))
    return (float(v[0] / norm), float(v[1] / norm)) if norm > 1e-6 else (0.0, 0.0)


def rollout_continuous(vel_field, free, start, goal, step_size=0.45, max_steps=85, goal_tol=0.65):
    y, x = start[0] + 0.5, start[1] + 0.5
    gy, gx = goal[0] + 0.5, goal[1] + 0.5
    traj = [(y, x)]
    for _ in range(max_steps):
        if math.hypot(y - gy, x - gx) <= goal_tol:
            return True, False, traj
        vy, vx = bilinear_sample_vel(vel_field, y, x)
        ny, nx = y + step_size * vy, x + step_size * vx
        if not is_point_free(ny, nx, free, radius=0.14):
            return False, True, traj
        y, x = ny, nx
        traj.append((y, x))
        if math.hypot(y - gy, x - gx) <= goal_tol:
            return True, False, traj
    return False, False, traj


def save_demo_gif(out_gif, mode, rgb_ep, trajs, wake_maps, title_prefix):
    frames = []
    labels = ["F0: Initial Static Scene (R=32)", "F1: Obstacle Drop -> Warm-Start (R=8)", "F2: 2nd Obstacle Drop -> Warm-Start (R=8)"]
    for f_idx in range(3):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=110)
        ax1.imshow(rgb_ep[f_idx])
        tr = trajs[f_idx]
        if mode == "discrete":
            ys = [(p[0] + 0.5) * 14 for p in tr]
            xs = [(p[1] + 0.5) * 14 for p in tr]
        else:
            ys = [p[0] * 14 for p in tr]
            xs = [p[1] * 14 for p in tr]
        ax1.plot(xs, ys, color="#00E5FF", lw=2.5)
        ax1.scatter([xs[0]], [ys[0]], c="#2979FF", s=45, zorder=5)
        ax1.scatter([xs[-1]], [ys[-1]], c="#00E676", s=55, marker="*", zorder=5)
        ax1.set_title(labels[f_idx], fontsize=9.5)
        ax1.axis("off")

        ax2.imshow(wake_maps[f_idx], cmap="inferno", vmin=0.0, vmax=1.0)
        ax2.set_title("Latent Cosine-Shift Wake Mask" if f_idx > 0 else "Initial Scene (No Wake Needed)", fontsize=9.5)
        ax2.axis("off")
        fig.suptitle(title_prefix, fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        for _ in range(8):
            frames.append(Image.fromarray(buf))
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=140, loop=0)
    print(f"[Saved Demo GIF] {out_gif}")


def main():
    ap = argparse.ArgumentParser(description="Arbitrary-Seed OOD Evaluator for cHRL-V4 on Frozen JEPA/DINOv2")
    ap.add_argument("--mode", choices=["discrete", "continuous"], default="discrete")
    ap.add_argument("--encoder", choices=["ijepa", "dinov2_s"], default="ijepa")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to .pt weights (auto-resolved in ./weights/)")
    ap.add_argument("--seed", type=int, default=12345, help="Arbitrary RNG seed for fresh OOD episode generation")
    ap.add_argument("--n_episodes", type=int, default=100, help="Number of fresh OOD episodes to evaluate")
    ap.add_argument("--save_gif", type=str, default=None, help="Optional path to save a live 3-frame OOD demo GIF")
    args = ap.parse_args()

    if args.mode == "continuous" and args.encoder != "ijepa":
        raise ValueError("Released continuous PointMaze weights use --encoder ijepa.")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.checkpoint is None:
        fname = "chrl_v4_cont_ijepa.pt" if args.mode == "continuous" else f"chrl_v4_jepa_{args.encoder}_best.pt"
        args.checkpoint = os.path.join(base_dir, "weights", fname)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint} (run pack_assets.ps1 first)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    out_ch = 2 if args.mode == "continuous" else 4

    print("=== cHRL-V4 Arbitrary-Seed OOD Verification ===")
    print(f"[Device] {dev_name} | [Mode] {args.mode} | [Encoder] {args.encoder} | [Seed] {args.seed} | [N] {args.n_episodes}")

    encoder = FrozenVisionEncoder(args.encoder, device)
    rel_err = verify_gate0_reversible_grad(encoder.embed_dim, out_ch, device)
    print(f"[Gate-0] O(1)-VRAM Reversible Grad RelErr = {rel_err:.2e} ({'PASS' if rel_err < 1e-6 else 'FAIL'})")

    model = JEPALatentCHRLPlanner(embed_dim=encoder.embed_dim, out_ch=out_ch).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Weights] Loaded {os.path.basename(args.checkpoint)} ({n_params:,} params, GT Wall Mask = NONE)")

    # Generate fresh OOD unseen-texture episodes from arbitrary seed
    t0 = time.time()
    free_ep, pol_ep, val_ep, opt_ep, starts, goals = generate_episodes(args.n_episodes, seed=args.seed)
    rng_vis = np.random.default_rng(args.seed + 777)
    D = encoder.embed_dim
    latents = torch.empty((args.n_episodes, 3, D, 16, 16), dtype=torch.float16)
    previews = []
    bs = 16 if args.encoder == "ijepa" else 32
    buf_imgs, buf_idx = [], []
    for i in range(args.n_episodes):
        theme = OOD_TEST_THEMES[int(rng_vis.integers(0, len(OOD_TEST_THEMES)))]
        ep_light = make_episode_lighting(rng_vis, theme)
        ep_rgbs = []
        for f in range(3):
            rgb = render_rgb_frame(free_ep[i, f], goals[i], starts[i], rng_vis, theme, ep_light)
            if i < 6:
                ep_rgbs.append(rgb)
            buf_imgs.append(np.transpose(rgb, (2, 0, 1)))
            buf_idx.append((i, f))
            if len(buf_imgs) == bs:
                feats = encoder.forward_patches(torch.from_numpy(np.stack(buf_imgs)).to(device)).half().cpu()
                for bk, (ei, ef) in enumerate(buf_idx):
                    latents[ei, ef] = feats[bk]
                buf_imgs.clear()
                buf_idx.clear()
        if i < 6:
            previews.append(ep_rgbs)
    if buf_imgs:
        feats = encoder.forward_patches(torch.from_numpy(np.stack(buf_imgs)).to(device)).half().cpu()
        for bk, (ei, ef) in enumerate(buf_idx):
            latents[ei, ef] = feats[bk]
    print(f"[Extract] {args.n_episodes} fresh OOD episodes ({args.n_episodes*3} RGB frames) in {time.time()-t0:.1f}s")

    if args.encoder == "ijepa" and device.type == "cuda":
        encoder.model.to("cpu")
        torch.cuda.empty_cache()

    # Evaluate Warm-Start vs Cold-Start across R=4, 8, 12, 16
    print("\n--- Live OOD Replanning Results ---")
    gif_saved = False
    with torch.no_grad():
        for R_w in (4, 8, 12, 16):
            r0 = o0 = c0 = r1w = o1w = r1c = r2w = 0
            for i in range(args.n_episodes):
                s0 = latents[i : i + 1, 0].float().to(device)
                s1 = latents[i : i + 1, 1].float().to(device)
                s2 = latents[i : i + 1, 2].float().to(device)
                out0, st0, _ = model.forward_steps(s0, R=32)
                w01 = compute_latent_wake(s1, s0, 0.12)
                out1w, st1, _ = model.forward_steps(s1, state=st0, R=R_w, wake_mask=w01)
                out1c, _, _ = model.forward_steps(s1, state=None, R=R_w)
                w12 = compute_latent_wake(s2, s1, 0.12)
                out2w, _, _ = model.forward_steps(s2, state=st1, R=R_w, wake_mask=w12)

                if args.mode == "discrete":
                    opt0, ok0, col0, tr0 = rollout_discrete(out0[0].cpu().numpy(), free_ep[i, 0], starts[i], goals[i], int(opt_ep[i, 0]))
                    opt1w, ok1w, _, tr1 = rollout_discrete(out1w[0].cpu().numpy(), free_ep[i, 1], starts[i], goals[i], int(opt_ep[i, 1]))
                    _, ok1c, _, _ = rollout_discrete(out1c[0].cpu().numpy(), free_ep[i, 1], starts[i], goals[i], int(opt_ep[i, 1]))
                    _, ok2w, _, tr2 = rollout_discrete(out2w[0].cpu().numpy(), free_ep[i, 2], starts[i], goals[i], int(opt_ep[i, 2]))
                    o0 += int(opt0); o1w += int(opt1w)
                else:
                    ok0, col0, tr0 = rollout_continuous(out0[0].cpu().numpy(), free_ep[i, 0], starts[i], goals[i])
                    ok1w, _, tr1 = rollout_continuous(out1w[0].cpu().numpy(), free_ep[i, 1], starts[i], goals[i])
                    ok1c, _, _ = rollout_continuous(out1c[0].cpu().numpy(), free_ep[i, 1], starts[i], goals[i])
                    ok2w, _, tr2 = rollout_continuous(out2w[0].cpu().numpy(), free_ep[i, 2], starts[i], goals[i])
                r0 += int(ok0); c0 += int(col0); r1w += int(ok1w); r1c += int(ok1c); r2w += int(ok2w)

                if args.save_gif and not gif_saved and R_w == 8 and i < len(previews) and ok0 and ok1w and ok2w:
                    save_demo_gif(
                        args.save_gif, args.mode, previews[i], [tr0, tr1, tr2],
                        [np.zeros((16, 16)), w01[0, 0].cpu().numpy(), w12[0, 0].cpu().numpy()],
                        f"cHRL-V4 ({args.mode}, {args.encoder}) | Fresh OOD Seed={args.seed}",
                    )
                    gif_saved = True

            # Measure B=1 latency
            s0_1, s1_1 = latents[0:1, 0].float().to(device), latents[0:1, 1].float().to(device)
            w01_1 = compute_latent_wake(s1_1, s0_1, 0.12)
            _, st0_1, _ = model.forward_steps(s0_1, R=32)
            for _ in range(5):
                model.forward_steps(s1_1, state=st0_1, R=R_w, wake_mask=w01_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tb = time.perf_counter()
            for _ in range(25):
                model.forward_steps(s1_1, state=st0_1, R=R_w, wake_mask=w01_1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - tb) * 1000.0 / 25.0

            N = float(args.n_episodes)
            if args.mode == "discrete":
                print(
                    f"R={R_w:2d} | B=1 Plan={ms:5.1f}ms | F0 Reach={100*r0/N:5.1f}% (Opt {100*o0/N:5.1f}%, Coll {100*c0/N:4.1f}%) | "
                    f"F1 Warm={100*r1w/N:5.1f}% (Opt {100*o1w/N:5.1f}%) vs Cold={100*r1c/N:5.1f}% | F2 Warm={100*r2w/N:5.1f}%"
                )
            else:
                print(
                    f"R={R_w:2d} | B=1 Plan={ms:5.1f}ms | F0 Reach={100*r0/N:5.1f}% (Coll {100*c0/N:4.1f}%) | "
                    f"F1 Warm={100*r1w/N:5.1f}% vs Cold={100*r1c/N:5.1f}% | F2 Warm={100*r2w/N:5.1f}%"
                )


if __name__ == "__main__":
    main()
