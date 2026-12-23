#!/usr/bin/env python3
"""cHRL-V4: Robust Steerable Narrow Reversible Reasoning Core (§5 Frozen Spec).

Design Highlights:
  1) Reversible dual-stream core (x, y) with exact O(1)-VRAM segment backprop.
  2) Pruned pathways (per V3.4 CT scan):
       - Removed dead `z_to_gate` branch (+0.00pp).
       - Removed `z` from `head` readout (+0.83pp); `head` reads ONLY (x, y).
       - Sole causal exit of `z` is into `net.mlp`.
  3) Orthogonal split `z_t = [z_fast(4), z_slow(4)]` (z_dim=8):
       - `z_fast(4)`: memoryless cross-stream arbiter driven ONLY by `(x - y, dh, obs)`
         (mathematically blocks common-mode `(x + y)/2` answer echo chamber).
       - `z_slow(4)`: persistent potential / error notebook / external steering bus;
         slow gate init (`bias=-2.0`, `az_min=0.01`), EMA residual input (anti-chatter),
         and exogenous hard wake `wake_mask` (anti-deadlock on obs/u_ext changes).
  4) Standardized bidirectional interface:
       - Downlink: fixed geometry `obs` (5ch) + optional `u_ext` (4ch) into `z_slow`.
       - Uplink: telemetry `(az_slow_mean, dh_mean, frz_ratio)` + `z_slow` field.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def append_fixed_coords(xb_3ch: torch.Tensor) -> torch.Tensor:
    B, _, H, W = xb_3ch.shape
    rr = torch.linspace(-1.0, 1.0, H, device=xb_3ch.device, dtype=xb_3ch.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
    cc = torch.linspace(-1.0, 1.0, W, device=xb_3ch.device, dtype=xb_3ch.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
    return torch.cat([xb_3ch, rr, cc], dim=1)


def compute_exogenous_wake(obs_cur: torch.Tensor, obs_prev: torch.Tensor, thresh: float = 0.05) -> torch.Tensor:
    """Detect local exogenous observation changes and dilate 3x3 for neighborhood wake."""
    diff = (obs_cur - obs_prev).abs().amax(dim=1, keepdim=True)
    raw = (diff > thresh).to(obs_cur.dtype)
    return F.max_pool2d(raw, kernel_size=3, stride=1, padding=1)


class ExternalSteeringAdapter(nn.Module):
    """Lightweight 1x1 plug-in adapter projecting arbitrary task fields into z_slow (4ch).
    Zero-initialized so plugging it in starts as an exact identity.
    """

    def __init__(self, in_ch: int, z_slow_dim: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, z_slow_dim, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, field: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(field)) * free


class SharedCouplingNetV4(nn.Module):
    """Pruned reversible coupling vector field (no dead z_to_gate; z enters solely via mlp)."""

    def __init__(self, d_half: int = 48, in_ch: int = 5, hidden: int = 96, z_dim: int = 8):
        super().__init__()
        self.d_half = d_half
        self.z_dim = z_dim
        self.msg_conv = nn.Conv2d(d_half, d_half, kernel_size=3, padding=1, bias=False)
        self.msg_max_proj = nn.Conv2d(d_half, d_half, kernel_size=1, bias=False)
        self.norm_m = nn.GroupNorm(4 if d_half % 4 == 0 else 2, d_half)
        mlp_in = d_half * 2 + in_ch + 1 + z_dim
        self.mlp = nn.Sequential(
            nn.Conv2d(mlp_in, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, d_half * 2, kernel_size=1),
        )
        nn.init.constant_(self.mlp[-1].bias[:d_half], -0.5)
        mask4 = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("mask4", mask4.view(1, 1, 3, 3))

    def _max_pool_4n(self, h: torch.Tensor) -> torch.Tensor:
        up = F.pad(h[:, :, :-1, :], (0, 0, 1, 0), value=-2.0)
        dn = F.pad(h[:, :, 1:, :], (0, 0, 0, 1), value=-2.0)
        lt = F.pad(h[:, :, :, :-1], (1, 0, 0, 0), value=-2.0)
        rt = F.pad(h[:, :, :, 1:], (0, 1, 0, 0), value=-2.0)
        return torch.maximum(torch.maximum(up, dn), torch.maximum(lt, rt))

    def forward(
        self,
        s: torch.Tensor,
        x_in: torch.Tensor,
        free: torch.Tensor,
        stream_flag: float,
        z: torch.Tensor,
        alpha_max: float = 0.75,
    ):
        w_masked = self.msg_conv.weight * self.mask4
        m_sum = F.conv2d(s, w_masked, padding=1)
        m_max = self._max_pool_4n(self.msg_max_proj(s) * free + (1.0 - free) * (-2.0)) * free
        s_flag = torch.full_like(free, stream_flag)
        inp = torch.cat([s, self.norm_m(m_sum + m_max), x_in, s_flag, z], dim=1)
        a_logit, u_raw = self.mlp(inp).chunk(2, dim=1)
        alpha = alpha_max * torch.sigmoid(a_logit)
        u = torch.tanh(u_raw)
        return alpha, u


class FastArbiterNetV4(nn.Module):
    """Memoryless cross-stream arbiter driven ONLY by (x - y, dh_ema, obs).
    Blocks common-mode (x + y)/2 answer echo by construction.
    """

    def __init__(self, d_half: int = 48, in_ch: int = 5, z_fast_dim: int = 4, z_hid: int = 48):
        super().__init__()
        self.z_fast_dim = z_fast_dim
        self.compress = nn.Conv2d(d_half + 2 + in_ch, z_hid, kernel_size=1)
        self.spatial = nn.Conv2d(z_hid, z_hid, kernel_size=3, padding=1, groups=z_hid, bias=False)
        self.out_proj = nn.Conv2d(z_hid, z_fast_dim, kernel_size=1)
        mask4 = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("mask4", mask4.view(1, 1, 3, 3))

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dh_ema: torch.Tensor,
        x_in: torch.Tensor,
        free: torch.Tensor,
    ) -> torch.Tensor:
        diff_xy = x - y
        h = F.silu(self.compress(torch.cat([diff_xy, dh_ema, x_in], dim=1)))
        w_m = self.spatial.weight * self.mask4
        h = F.silu(h + F.conv2d(h, w_m, padding=1, groups=h.shape[1]))
        return torch.tanh(self.out_proj(h)) * free


class SlowFieldNetV4(nn.Module):
    """Persistent potential / error notebook / external steering bus.
    Features:
      - Slow gate init (bias = -2.0 -> sigmoid ~ 0.12)
      - Minimum leak floor (az_min = 0.01) to prevent permanent deadlock
      - EMA-smoothed residual input (anti-chatter)
      - Exogenous hard wake (`wake_mask`) for instant local replanning
    """

    def __init__(
        self,
        z_slow_dim: int = 4,
        z_fast_dim: int = 4,
        z_slow_hid: int = 32,
        az_min: float = 0.01,
        wake_floor: float = 0.75,
    ):
        super().__init__()
        self.z_slow_dim = z_slow_dim
        self.az_min = az_min
        self.wake_floor = wake_floor
        in_ch = z_slow_dim + z_fast_dim + 2 + z_slow_dim + 1  # z_slow, z_fast, dh_ema, u_ext, wake
        self.compress = nn.Conv2d(in_ch, z_slow_hid, kernel_size=1)
        self.spatial = nn.Conv2d(z_slow_hid, z_slow_hid, kernel_size=3, padding=1, groups=z_slow_hid, bias=False)
        self.out_proj = nn.Conv2d(z_slow_hid, z_slow_dim * 2, kernel_size=1)
        nn.init.constant_(self.out_proj.bias[:z_slow_dim], -2.0)
        mask4 = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("mask4", mask4.view(1, 1, 3, 3))

    def forward(
        self,
        z_slow_prev: torch.Tensor,
        z_fast: torch.Tensor,
        dh_ema: torch.Tensor,
        u_ext: torch.Tensor,
        wake_mask: torch.Tensor,
        free: torch.Tensor,
    ):
        inp = torch.cat([z_slow_prev, z_fast, dh_ema, u_ext, wake_mask], dim=1)
        h = F.silu(self.compress(inp))
        w_m = self.spatial.weight * self.mask4
        h = F.silu(h + F.conv2d(h, w_m, padding=1, groups=h.shape[1]))
        az_logit, uz_raw = self.out_proj(h).chunk(2, dim=1)
        az_base = self.az_min + (1.0 - self.az_min) * torch.sigmoid(az_logit)
        az = torch.maximum(az_base, wake_mask * self.wake_floor)
        uz = torch.tanh(uz_raw + u_ext)
        z_slow_next = ((1.0 - az) * z_slow_prev + az * uz) * free
        return z_slow_next, az * free


class ConvexHRLSegmentV4(torch.autograd.Function):
    """Exact O(1)-VRAM reversible segment for cHRL-V4.
    Reconstructs (x, y) backward via analytical inversion; stores only compact
    z_fast (4ch), z_slow (4ch), and dh_ema (2ch) per step inside the K-step segment.
    """

    @staticmethod
    def forward(
        ctx,
        x0,
        y0,
        zs0,
        dh0,
        x_in,
        free,
        u_ext,
        wake_mask,
        net_fn,
        zf_fn,
        zs_fn,
        K,
        alpha_max,
        ema_beta,
        freeze_z_slow,
        zero_z_fast,
        zero_z_slow,
        n_net_p,
        n_zf_p,
        *params,
    ):
        x, y = x0.detach(), y0.detach()
        zs = zs0.detach()
        dh = dh0.detach()

        zf_hist, zs_hist, dh_hist = [], [], []
        az_acc = torch.zeros((), device=x.device, dtype=x.dtype)

        with torch.no_grad():
            for _ in range(K):
                dh_hist.append(dh)
                zf = torch.zeros(x.shape[0], zf_fn.z_fast_dim, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype) if zero_z_fast else zf_fn(x, y, dh, x_in, free)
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
        zf_stack = torch.stack(zf_hist, dim=0)
        zs_stack = torch.stack(zs_hist, dim=0)
        dh_stack = torch.stack(dh_hist, dim=0)

        ctx.save_for_backward(x, y, zs0.detach(), zf_stack, zs_stack, dh_stack, x_in, free, u_ext, wake_mask, *params)
        ctx.net_fn = net_fn
        ctx.zf_fn = zf_fn
        ctx.zs_fn = zs_fn
        ctx.K = K
        ctx.alpha_max = alpha_max
        ctx.freeze_z_slow = freeze_z_slow
        ctx.zero_z_fast = zero_z_fast
        ctx.zero_z_slow = zero_z_slow
        ctx.n_net_p = n_net_p
        ctx.n_zf_p = n_zf_p
        return x, y, zs, dh, az_mean

    @staticmethod
    def backward(ctx, gx, gy, gzs, gdh_ignored, gaz_mean):
        saved = ctx.saved_tensors
        x_cur, y_cur, zs0, zf_stack, zs_stack, dh_stack, x_in, free, u_ext, wake_mask = saved[:10]
        params = saved[10:]

        n_net = ctx.n_net_p
        n_zf = ctx.n_zf_p
        net_params = params[:n_net]
        zf_params = params[n_net : n_net + n_zf]
        zs_params = params[n_net + n_zf :]

        grad_net = [torch.zeros_like(p) for p in net_params]
        grad_zf = [torch.zeros_like(p) for p in zf_params]
        grad_zs = [torch.zeros_like(p) for p in zs_params]

        gx_cur = gx.contiguous()
        gy_cur = gy.contiguous()
        gzs_cur = gzs.contiguous()
        gu_ext_acc = torch.zeros_like(u_ext)
        az_scale = gaz_mean / float(ctx.K) / free.sum().clamp_min(1.0) / float(zs0.shape[1])

        for t in range(ctx.K - 1, -1, -1):
            zf_t = zf_stack[t]
            zs_t = zs_stack[t]
            dh_t = dh_stack[t]
            z_cat = torch.cat([zf_t, zs_t], dim=1)

            # Invert y step
            with torch.no_grad():
                beta, gu = ctx.net_fn(x_cur, x_in, free, +1.0, z_cat, ctx.alpha_max)
                y_prev_d = ((y_cur - beta * gu) / (1.0 - beta)) * free

            x_in_g = x_cur.detach().requires_grad_(True)
            y_prev_g = y_prev_d.detach().requires_grad_(True)
            z_cat_g = z_cat.detach().requires_grad_(True)
            with torch.enable_grad():
                beta_g, gu_g = ctx.net_fn(x_in_g, x_in, free, +1.0, z_cat_g, ctx.alpha_max)
                y_re = ((1.0 - beta_g) * y_prev_g + beta_g * gu_g) * free
                g_grads = torch.autograd.grad(
                    y_re, (x_in_g, y_prev_g, z_cat_g) + net_params, grad_outputs=gy_cur, allow_unused=True
                )
            gx_mid = gx_cur + (g_grads[0] if g_grads[0] is not None else 0.0)
            gy_prev = g_grads[1] if g_grads[1] is not None else torch.zeros_like(y_prev_d)
            gz_cat = g_grads[2] if g_grads[2] is not None else torch.zeros_like(z_cat)
            for i, gp in enumerate(g_grads[3:]):
                if gp is not None:
                    grad_net[i].add_(gp)

            # Invert x step
            with torch.no_grad():
                alpha, fu = ctx.net_fn(y_prev_d, x_in, free, -1.0, z_cat, ctx.alpha_max)
                x_prev_d = ((x_cur - alpha * fu) / (1.0 - alpha)) * free

            y_in_f = y_prev_d.detach().requires_grad_(True)
            x_prev_f = x_prev_d.detach().requires_grad_(True)
            z_cat_f = z_cat.detach().requires_grad_(True)
            with torch.enable_grad():
                alpha_f, fu_f = ctx.net_fn(y_in_f, x_in, free, -1.0, z_cat_f, ctx.alpha_max)
                x_re = ((1.0 - alpha_f) * x_prev_f + alpha_f * fu_f) * free
                f_grads = torch.autograd.grad(
                    x_re, (y_in_f, x_prev_f, z_cat_f) + net_params, grad_outputs=gx_mid, allow_unused=True
                )
            gy_prev = gy_prev + (f_grads[0] if f_grads[0] is not None else 0.0)
            gx_prev = f_grads[1] if f_grads[1] is not None else torch.zeros_like(x_prev_d)
            if f_grads[2] is not None:
                gz_cat = gz_cat + f_grads[2]
            for i, fp in enumerate(f_grads[3:]):
                if fp is not None:
                    grad_net[i].add_(fp)

            zf_dim = zf_t.shape[1]
            gzf_t = gz_cat[:, :zf_dim]
            gzs_cur = gzs_cur + gz_cat[:, zf_dim:]

            # Backprop through z_slow_net
            zs_prev_d = zs_stack[t - 1] if t > 0 else zs0
            if not ctx.freeze_z_slow and not ctx.zero_z_slow:
                zs_in = zs_prev_d.detach().requires_grad_(True)
                zf_in = zf_t.detach().requires_grad_(True)
                ue_in = u_ext.detach().requires_grad_(True)
                with torch.enable_grad():
                    zs_out, az_out = ctx.zs_fn(zs_in, zf_in, dh_t, ue_in, wake_mask, free)
                    # Include az_mean sparsity gradient
                    loss_proxy = (zs_out * gzs_cur).sum() + (az_out * az_scale).sum()
                    zs_grads = torch.autograd.grad(
                        loss_proxy, (zs_in, zf_in, ue_in) + zs_params, allow_unused=True
                    )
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

            # Backprop through z_fast_net
            if not ctx.zero_z_fast:
                x_zf = x_prev_d.detach().requires_grad_(True)
                y_zf = y_prev_d.detach().requires_grad_(True)
                with torch.enable_grad():
                    zf_out = ctx.zf_fn(x_zf, y_zf, dh_t, x_in, free)
                    zf_grads = torch.autograd.grad(
                        zf_out, (x_zf, y_zf) + zf_params, grad_outputs=gzf_t, allow_unused=True
                    )
                if zf_grads[0] is not None:
                    gx_prev = gx_prev + zf_grads[0]
                if zf_grads[1] is not None:
                    gy_prev = gy_prev + zf_grads[1]
                for i, zp in enumerate(zf_grads[2:]):
                    if zp is not None:
                        grad_zf[i].add_(zp)

            x_cur, y_cur = x_prev_d, y_prev_d
            gx_cur, gy_cur = gx_prev, gy_prev

        return (
            gx_cur,
            gy_cur,
            gzs_cur,
            None,  # dh0 (stop-grad telemetry)
            None,  # x_in
            None,  # free
            gu_ext_acc,
            None,  # wake_mask
            None,  # net_fn
            None,  # zf_fn
            None,  # zs_fn
            None,  # K
            None,  # alpha_max
            None,  # ema_beta
            None,  # freeze_z_slow
            None,  # zero_z_fast
            None,  # zero_z_slow
            None,  # n_net_p
            None,  # n_zf_p
            *grad_net,
            *grad_zf,
            *grad_zs,
        )


class CHRLV4Core(nn.Module):
    """Finalized cHRL-V4 Robust Steerable Core (§5)."""

    def __init__(
        self,
        in_ch: int = 5,
        out_ch: int = 1,
        d_half: int = 48,
        hidden: int = 96,
        z_fast_dim: int = 4,
        z_slow_dim: int = 4,
        z_fast_hid: int = 48,
        z_slow_hid: int = 32,
        alpha_max: float = 0.75,
        seg_K: int = 4,
        ema_beta: float = 0.70,
        az_min: float = 0.01,
        wake_floor: float = 0.75,
    ):
        super().__init__()
        self.d_half = d_half
        self.out_ch = out_ch
        self.z_fast_dim = z_fast_dim
        self.z_slow_dim = z_slow_dim
        self.z_dim = z_fast_dim + z_slow_dim
        self.alpha_max = alpha_max
        self.seg_K = seg_K
        self.ema_beta = ema_beta

        self.in_proj = nn.Conv2d(in_ch, d_half * 2, kernel_size=1)
        self.net = SharedCouplingNetV4(d_half=d_half, in_ch=in_ch, hidden=hidden, z_dim=self.z_dim)
        self.z_fast_net = FastArbiterNetV4(d_half=d_half, in_ch=in_ch, z_fast_dim=z_fast_dim, z_hid=z_fast_hid)
        self.z_slow_net = SlowFieldNetV4(
            z_slow_dim=z_slow_dim,
            z_fast_dim=z_fast_dim,
            z_slow_hid=z_slow_hid,
            az_min=az_min,
            wake_floor=wake_floor,
        )
        # Head reads ONLY (x, y) — no z shortcut!
        self.head = nn.Conv2d(d_half * 2, out_ch, kernel_size=1)

    def init_state(self, x5: torch.Tensor):
        free = x5[:, 0:1, :, :]
        h0 = torch.tanh(self.in_proj(x5)) * free
        x = h0[:, : self.d_half]
        y = h0[:, self.d_half :]
        B, _, H, W = x.shape
        z_slow = torch.zeros(B, self.z_slow_dim, H, W, device=x.device, dtype=x.dtype)
        dh_ema = torch.zeros(B, 2, H, W, device=x.device, dtype=x.dtype)
        return (x, y, z_slow, dh_ema)

    def readout(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = self.head(torch.cat([x, y], dim=1))
        return out.squeeze(1) if self.out_ch == 1 else out

    def forward_steps(
        self,
        x5: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        R: int = 48,
        u_ext: torch.Tensor | None = None,
        wake_mask: torch.Tensor | None = None,
        freeze_z_slow_after: int | None = None,
        zero_z_fast: bool = False,
        zero_z_slow: bool = False,
        wake_steps: int = 8,
    ):
        free = x5[:, 0:1, :, :]
        if state is None:
            x, y, zs, dh = self.init_state(x5)
        else:
            x, y, zs, dh = state
            x = x * free
            y = y * free
            zs = zs * free
            dh = dh * free

        B, _, H, W = x.shape
        if u_ext is None:
            u_ext = torch.zeros(B, self.z_slow_dim, H, W, device=x.device, dtype=x.dtype)
        if wake_mask is None:
            wake_mask = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
        zero_wake = torch.zeros_like(wake_mask)

        net_params = tuple(self.net.parameters())
        zf_params = tuple(self.z_fast_net.parameters())
        zs_params = tuple(self.z_slow_net.parameters())
        all_params = net_params + zf_params + zs_params

        az_sum = torch.zeros((), device=x.device, dtype=x.dtype)
        step = 0
        n_segs = 0
        while step < R:
            k_cur = min(self.seg_K, R - step)
            freeze_now = (freeze_z_slow_after is not None) and (step >= freeze_z_slow_after)
            w_cur = wake_mask if step < wake_steps else zero_wake
            x, y, zs, dh, az_m = ConvexHRLSegmentV4.apply(
                x,
                y,
                zs,
                dh,
                x5,
                free,
                u_ext,
                w_cur,
                self.net,
                self.z_fast_net,
                self.z_slow_net,
                k_cur,
                self.alpha_max,
                self.ema_beta,
                freeze_now,
                zero_z_fast,
                zero_z_slow,
                len(net_params),
                len(zf_params),
                *all_params,
            )
            az_sum = az_sum + az_m * k_cur
            step += k_cur
            n_segs += 1

        logits = self.readout(x, y)
        az_mean = az_sum / max(float(R), 1.0)
        with torch.no_grad():
            dh_scalar = dh.mean(dim=1)  # (B, H, W)
            fmask = free[:, 0] > 0.5
            frz_ratio = float((dh_scalar[fmask] < 1e-2).float().mean()) if fmask.any() else 0.0
            dh_mean = float(dh_scalar[fmask].mean()) if fmask.any() else 0.0
        telemetry = {
            "az_slow_mean": az_mean,
            "dh_mean": dh_mean,
            "frz_ratio": frz_ratio,
        }
        return logits, (x, y, zs, dh), telemetry


def verify_reversible_grad(device: torch.device) -> float:
    """Gate check: verify ConvexHRLSegmentV4 backward matches plain eager unrolled autograd."""
    torch.manual_seed(0)
    m = CHRLV4Core().to(device)
    B, H, W = 2, 10, 10
    free = (torch.rand(B, 1, H, W, device=device) > 0.25).float()
    x3 = torch.cat([free, torch.zeros_like(free), torch.zeros_like(free)], dim=1)
    x5 = append_fixed_coords(x3)
    u_ext = torch.randn(B, 4, H, W, device=device) * 0.2 * free
    wake = (torch.rand(B, 1, H, W, device=device) > 0.8).float() * free

    # 1) Reversible segment path
    m.zero_grad()
    logits_rev, _, tel_rev = m.forward_steps(x5, R=8, u_ext=u_ext, wake_mask=wake)
    loss_rev = (logits_rev ** 2).mean() + 0.05 * tel_rev["az_slow_mean"]
    loss_rev.backward()
    g_rev = torch.cat([p.grad.detach().flatten() for p in m.parameters() if p.grad is not None])

    # 2) Reference plain eager unrolled autograd (with stop-grad on dh_ema matching segment)
    m.zero_grad()
    x, y, zs, dh = m.init_state(x5)
    az_acc = torch.zeros((), device=device)
    for t in range(8):
        dh_d = dh.detach()
        zf = m.z_fast_net(x, y, dh_d, x5, free)
        zs, az = m.z_slow_net(zs, zf, dh_d, u_ext, wake, free)
        az_acc = az_acc + az.sum() / free.sum().clamp_min(1.0) / zs.shape[1]
        z_cat = torch.cat([zf, zs], dim=1)
        x_p, y_p = x, y
        alpha, fu = m.net(y, x5, free, -1.0, z_cat, m.alpha_max)
        x = ((1.0 - alpha) * x + alpha * fu) * free
        beta, gu = m.net(x, x5, free, +1.0, z_cat, m.alpha_max)
        y = ((1.0 - beta) * y + beta * gu) * free
        with torch.no_grad():
            dx_m = torch.sqrt(((x - x_p) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
            dy_m = torch.sqrt(((y - y_p) ** 2).mean(dim=1, keepdim=True) + 1e-8) * free
            dh = m.ema_beta * dh + (1.0 - m.ema_beta) * torch.cat([dx_m, dy_m], dim=1)
    logits_ref = m.readout(x, y)
    loss_ref = (logits_ref ** 2).mean() + 0.05 * (az_acc / 8.0)
    loss_ref.backward()
    g_ref = torch.cat([p.grad.detach().flatten() for p in m.parameters() if p.grad is not None])

    rel_err = float((g_rev - g_ref).norm() / g_ref.norm().clamp_min(1e-12))
    return rel_err
