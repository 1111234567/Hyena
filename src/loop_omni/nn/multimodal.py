# -*- coding: utf-8 -*-
"""Native vision and audio frontends (`VisionConvStem`, `AudioConvStem`, `VisionFrontendV4`).

Provides:
- `VisionConvStem`: 4-layer 3x3/s2 Conv2d (3->48->96->192->384) + 1x1 Conv2d (384->d)
- `AudioConvStem`: 10ms 80-bin Log-Mel -> 12.5 Hz (80ms) causal 1D Conv stem
- `apply_2d_axial_rope`: split-half vertical/horizontal 2D Axial RoPE (base=100.0)
- `CoordMLP2D`: normalized 2D coordinate MLP (4->64->d, safe at H_p=1)
- `Vision2DRoPEAttnBlock`: single-frame bidirectional 2D Axial RoPE Pre-Norm MHA with sink_sigma
- `VisionFrontendV4` (alias `VisionFrontend`): full vision frontend combining stem + CoordMLP2D + 2D RoPE MHA
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.fused_ops import fused_residual_anchor_rmsnorm
from .norm import (
    AnchorRMSNorm,
    BF16Linear,
    ChannelAnchorRMSNorm,
    HeadAnchorRMSNorm,
    _SDPASinkFn,
    _run_stacked_linear_split,
)


# ---------------------------------------------------------------------------
# 原生视听卷积前端（1,070,048 + 980,224 = 2,050,272 参数）
# ---------------------------------------------------------------------------

class VisionConvStem(nn.Module):
    """4 层 3×3/s2 Conv2d (3→48→96→192→384) + 1×1 Conv2d (384→512) 原生 16×16 视觉前端。"""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.d_model = int(d_model)
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = ChannelAnchorRMSNorm(48, init_scale=1.0)
        self.conv2 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = ChannelAnchorRMSNorm(96, init_scale=1.0)
        self.conv3 = nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm3 = ChannelAnchorRMSNorm(192, init_scale=1.0)
        self.conv4 = nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm4 = ChannelAnchorRMSNorm(384, init_scale=1.0)
        self.proj = nn.Conv2d(384, self.d_model, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm5 = ChannelAnchorRMSNorm(self.d_model, init_scale=1.0)

    def _conv2d(self, conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, conv.weight.to(dtype=x.dtype), None, conv.stride, conv.padding, conv.dilation, conv.groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """支持 [N_vis, 3, 16, 16] patch 张量（返回 [N_vis, d_model]）或任意 [B, 3, H, W]（返回 [B, d_model, H/16, W/16]）。"""
        compute_dtype = self.conv1.weight.dtype if x.dtype == torch.uint8 else x.dtype
        if x.dtype == torch.uint8:
            h = x.to(dtype=compute_dtype) * (1.0 / 127.5) - 1.0
        else:
            h = x
        is_patch_16 = (h.ndim == 4 and h.shape[-2] == 16 and h.shape[-1] == 16)
        h = F.silu(self.norm1(self._conv2d(self.conv1, h)))
        h = F.silu(self.norm2(self._conv2d(self.conv2, h)))
        h = F.silu(self.norm3(self._conv2d(self.conv3, h)))
        h = F.silu(self.norm4(self._conv2d(self.conv4, h)))
        h = self.norm5(self._conv2d(self.proj, h))
        if is_patch_16:
            return h.flatten(1)
        return h


class AudioConvStem(nn.Module):
    """10ms 80-bin Log-Mel → 12.5 Hz (80ms) 原生 1D 卷积音频前端（980,224 参）。"""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.d_model = int(d_model)
        self.conv1 = nn.Conv1d(80, 256, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = ChannelAnchorRMSNorm(256, init_scale=1.0)
        self.conv2 = nn.Conv1d(256, 512, kernel_size=5, stride=4, padding=2, bias=False)
        self.norm2 = ChannelAnchorRMSNorm(512, init_scale=1.0)
        self.proj = BF16Linear(512, self.d_model, bias=False)
        self.norm3 = AnchorRMSNorm(self.d_model, init_scale=1.0)

    def _conv1d(self, conv: nn.Conv1d, x: torch.Tensor, *, padding: int | None = None) -> torch.Tensor:
        pad = conv.padding if padding is None else (padding,)
        return F.conv1d(x, conv.weight.to(dtype=x.dtype), None, conv.stride, pad, conv.dilation, conv.groups)

    def forward(
        self,
        mels: torch.Tensor,
        audio_seg_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """支持 [N_aud, 80, 8] 80ms 片段（返回 [N_aud, d_model]）或 [B, 80, 8*K]（返回 [B, K, d_model]）。"""
        if mels.shape[-1] == 8 and mels.ndim == 3:
            # 对 [N_aud, 80, 8] 构造因果跨段/段内邻接缓冲，确保 conv1(k=3,s=2) 与 conv2(k=5,s=4) 覆盖全部 8 帧
            n_aud = mels.size(0)
            if audio_seg_id is not None and n_aud > 1:
                same_prev = (audio_seg_id[1:] == audio_seg_id[:-1]).to(dtype=mels.dtype).view(-1, 1, 1)
                prev_tail = torch.cat([mels.new_zeros((1, 80, 1)), mels[:-1, :, -1:] * same_prev], dim=0)
            else:
                prev_tail = mels.new_zeros((n_aud, 80, 1))
            x1_in = torch.cat([prev_tail, mels], dim=-1)  # [N_aud, 80, 9]
            h1 = F.silu(self.norm1(self._conv1d(self.conv1, x1_in, padding=0)))  # [N_aud, 256, 4]
            if audio_seg_id is not None and n_aud > 1:
                same_prev2 = (audio_seg_id[1:] == audio_seg_id[:-1]).to(dtype=h1.dtype).view(-1, 1, 1)
                prev_h1 = torch.cat([h1.new_zeros((1, 256, 1)), h1[:-1, :, -1:] * same_prev2], dim=0)
            else:
                prev_h1 = h1.new_zeros((n_aud, 256, 1))
            x2_in = torch.cat([prev_h1, h1], dim=-1)  # [N_aud, 256, 5]
            h2 = F.silu(self.norm2(self._conv1d(self.conv2, x2_in, padding=0)))  # [N_aud, 512, 1]
            h2 = h2.squeeze(-1)  # [N_aud, 512]
            return self.norm3(self.proj(h2))

        h = F.silu(self.norm1(self._conv1d(self.conv1, mels)))
        h = F.silu(self.norm2(self._conv1d(self.conv2, h)))  # [B, 512, K]
        return self.norm3(self.proj(h.transpose(1, 2)))


# ---------------------------------------------------------------------------
# 视觉前端 VisionFrontendV4（2,416,424 参 @ d=512, H=8, dh=64）
# ---------------------------------------------------------------------------

def apply_2d_axial_rope(
    x: torch.Tensor,
    y_coord: torch.Tensor,
    x_coord: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """对 [..., H, dh] 或 [..., dh] 应用横向/竖向分半 2D Axial RoPE（base=100.0）。

    前半 dh//2 按竖向 y 旋转，后半 dh//2 按横向 x 旋转；点积严格仅依赖相对位移 (dy, dx)。
    """
    dh = x.size(-1)
    half = dh // 2
    n_pairs = half // 2
    if x.ndim == y_coord.ndim + 2:
        yc = y_coord.float().unsqueeze(-1).unsqueeze(-1)
        xc = x_coord.float().unsqueeze(-1).unsqueeze(-1)
    else:
        yc = y_coord.float().unsqueeze(-1)
        xc = x_coord.float().unsqueeze(-1)

    omega = inv_freq.to(device=x.device, dtype=torch.float32)

    def _rot(xh: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
        ang = coord * omega
        c = ang.cos().to(dtype=xh.dtype)
        s = ang.sin().to(dtype=xh.dtype)
        p = xh.reshape(*xh.shape[:-1], n_pairs, 2)
        return torch.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c], dim=-1).flatten(-2)

    return torch.cat([_rot(x[..., :half], yc), _rot(x[..., half:], xc)], dim=-1)


class CoordMLP2D(nn.Module):
    """2D 归一化坐标 MLP：4 -> 64 -> d（含 bias，d=512 时精确 33,600 参，H_p=1 单行 OCR 安全）。"""

    def __init__(self, d_model: int = 512, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = BF16Linear(4, hidden_dim, bias=True)
        self.fc2 = BF16Linear(hidden_dim, d_model, bias=True)

    @staticmethod
    def build_coord_features(
        y_pos: torch.Tensor,
        x_pos: torch.Tensor,
        h_p: torch.Tensor | int,
        w_p: torch.Tensor | int,
    ) -> torch.Tensor:
        """构造 `[y/max(H_p-1,1), x/max(W_p-1,1), log(H_p/16), log(W_p/16)]`，杜绝 H_p=1 除零 NaN。"""
        yf = y_pos.float()
        xf = x_pos.float()
        if isinstance(h_p, int):
            h_denom = float(max(h_p - 1, 1))
            h_log = torch.full_like(yf, math.log(max(h_p, 1) / 16.0))
        else:
            hf = h_p.float().clamp_min(1.0)
            h_denom = (hf - 1.0).clamp_min(1.0)
            h_log = torch.log(hf / 16.0)
        if isinstance(w_p, int):
            w_denom = float(max(w_p - 1, 1))
            w_log = torch.full_like(xf, math.log(max(w_p, 1) / 16.0))
        else:
            wf = w_p.float().clamp_min(1.0)
            w_denom = (wf - 1.0).clamp_min(1.0)
            w_log = torch.log(wf / 16.0)
        return torch.stack([yf / h_denom, xf / w_denom, h_log, w_log], dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(coords)))


class Vision2DRoPEAttnBlock(nn.Module):
    """单帧双向 2D Axial RoPE (base=100.0) Pre-Norm MHA（无 SwiGLU，d=512 时精确 1,312,776 参）。"""

    def __init__(self, d_model: int, n_head: int, head_dim: int, *, rope_base: float = 100.0, init_scale: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.rope_base = float(rope_base)
        self.attn_scale = 1.0 / math.sqrt(float(head_dim))

        self.pre_attn_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(d_model, init_scale=float(init_scale))
        self.wq = BF16Linear(d_model, d_model, bias=False)
        self.wk = BF16Linear(d_model, d_model, bias=False)
        self.wv = BF16Linear(d_model, d_model, bias=False)
        self.wo = BF16Linear(d_model, d_model, bias=False)
        self.w_gate = BF16Linear(d_model, d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((n_head,), -2.0, dtype=torch.float32))

        half = head_dim // 2
        n_pairs = half // 2
        omega = float(rope_base) ** (-2.0 * torch.arange(n_pairs, dtype=torch.float32) / float(half))
        self.register_buffer("inv_freq", omega, persistent=False)

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def _bidir_sdpa_sink(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q, k, v: [B, H, L, dh]; attn_mask: [B, 1, L, L] bool (True=visible) or None (all visible)."""
        B, H, L, dh = q.shape
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            try:
                if attn_mask is None:
                    bias_e = None
                else:
                    neg_inf = q.new_full((), float("-inf"))
                    zero = q.new_zeros(())
                    bias_e = torch.where(attn_mask, zero, neg_inf).expand(B, H, L, L)
                return _SDPASinkFn.apply(q, k, v, bias_e, self.sink_sigma, False, self.attn_scale)
            except RuntimeError:
                pass
        k_sink = torch.cat([k.new_zeros((B, H, 1, dh)), k], dim=2)
        v_sink = torch.cat([v.new_zeros((B, H, 1, dh)), v], dim=2)
        bias = q.new_full((B, H, L, L + 1), float("-inf"))
        bias[:, :, :, 0] = self.sink_sigma.to(dtype=q.dtype).view(1, H, 1)
        if attn_mask is None:
            bias[:, :, :, 1:] = 0.0
        else:
            zero_fill = bias.new_zeros((1, 1, 1, 1)).expand(B, H, L, L)
            bias[:, :, :, 1:] = torch.where(attn_mask.expand(B, H, L, L), zero_fill, bias[:, :, :, 1:])
        return F.scaled_dot_product_attention(q, k_sink, v_sink, attn_mask=bias, scale=self.attn_scale)

    def forward(
        self,
        x: torch.Tensor,
        y_coord: torch.Tensor,
        x_coord: torch.Tensor,
        frame_group_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, L, d], y_coord/x_coord: [B, L], frame_group_id: [B, L] int64 (同值互看，异值严隔)。"""
        B, L, d = x.shape
        if L == 0:
            return x
        H, dh = self.n_head, self.head_dim
        xn = self.pre_attn_norm(x)
        q_r, k_r, v_r, g_l = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, xn, (d, d, d, d)
        )
        q = apply_2d_axial_rope(self.q_norm(q_r.view(B, L, H, dh)), y_coord, x_coord, self.inv_freq).transpose(1, 2)
        k = apply_2d_axial_rope(self.k_norm(k_r.view(B, L, H, dh)), y_coord, x_coord, self.inv_freq).transpose(1, 2)
        v = v_r.view(B, L, H, dh).transpose(1, 2)

        if frame_group_id is None:
            o = self._bidir_sdpa_sink(q, k, v, attn_mask=None)
        else:
            vis = (frame_group_id[:, :, None] == frame_group_id[:, None, :]).unsqueeze(1)
            o = self._bidir_sdpa_sink(q, k, v, attn_mask=vis)

        o_flat = o.transpose(1, 2).contiguous().view(B, L, d) * torch.sigmoid(g_l)
        out = self.wo(o_flat)
        pa = self.post_attn_norm
        return fused_residual_anchor_rmsnorm(x, out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)


class VisionFrontendV4(nn.Module):
    """Loop-Omni v0.4.0 视觉前端：ConvStem + 2D 坐标 MLP + 1L 单帧双向 2D Axial RoPE (base=100.0)。"""

    def __init__(self, d_model: int = 512, n_head: int = 8, head_dim: int = 64, *, rope_base: float = 100.0, init_scale: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.conv_stem = VisionConvStem(d_model)
        self.coord_mlp = CoordMLP2D(d_model, hidden_dim=64)
        self.attn_block = Vision2DRoPEAttnBlock(d_model, n_head, head_dim, rope_base=rope_base, init_scale=init_scale)

    def forward_images(self, images: torch.Tensor) -> torch.Tensor:
        """整图输入 `[N_img, 3, H, W]`（自动右/底最小补齐至 16 倍数）→ `[N_img, H_p * W_p, d]`。"""
        N, _, H, W = images.shape
        pad_h = (16 - (H % 16)) % 16
        pad_w = (16 - (W % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            images = F.pad(images, (0, pad_w, 0, pad_h))
        feat_map = self.conv_stem(images)  # [N, d, H_p, W_p]
        if feat_map.ndim == 2:
            H_p, W_p = 1, 1
            tokens = feat_map.unsqueeze(1)
        else:
            _, d, H_p, W_p = feat_map.shape
            tokens = feat_map.flatten(2).transpose(1, 2).contiguous()

        dev = tokens.device
        yy = torch.arange(H_p, device=dev, dtype=torch.int64).repeat_interleave(W_p)
        xx = torch.arange(W_p, device=dev, dtype=torch.int64).repeat(H_p)
        coords = CoordMLP2D.build_coord_features(yy, xx, H_p, W_p).to(dtype=tokens.dtype)
        tokens = tokens + self.coord_mlp(coords).unsqueeze(0)
        y_b = yy.unsqueeze(0).expand(N, -1)
        x_b = xx.unsqueeze(0).expand(N, -1)
        return self.attn_block(tokens, y_b, x_b, frame_group_id=None)

    def forward(
        self,
        vision_patches: torch.Tensor,
        *,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        frame_group_id: torch.Tensor | None = None,
        grid_hw: torch.Tensor | list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """支持 `[N_vis, 3, 16, 16]` 打包视觉块或 `[N_img, 3, H, W]` 整图，严格单帧双向隔离。"""
        if vision_patches.ndim == 4 and (vision_patches.shape[-2] != 16 or vision_patches.shape[-1] != 16):
            return self.forward_images(vision_patches)

        feat = self.conv_stem(vision_patches)  # [N_vis, d]
        N_vis = feat.size(0)
        if N_vis == 0:
            return feat
        dev = feat.device
        dt = feat.dtype

        if h_pos is None:
            y_v = torch.zeros(N_vis, dtype=torch.int64, device=dev)
        else:
            y_v = h_pos.reshape(-1).to(device=dev, dtype=torch.int64)
        if w_pos is None:
            x_v = torch.arange(N_vis, dtype=torch.int64, device=dev)
        else:
            x_v = w_pos.reshape(-1).to(device=dev, dtype=torch.int64)
        if frame_group_id is None:
            fg = torch.zeros(N_vis, dtype=torch.int64, device=dev)
        else:
            fg = frame_group_id.reshape(-1).to(device=dev, dtype=torch.int64)

        uniq_fgs, inv_idx = torch.unique(fg, sorted=True, return_inverse=True)
        n_frames = int(uniq_fgs.numel())
        if grid_hw is not None:
            if isinstance(grid_hw, torch.Tensor):
                ghw_t = grid_hw.to(device=dev, dtype=torch.int64)
            else:
                ghw_t = torch.tensor(grid_hw, device=dev, dtype=torch.int64)
            if ghw_t.ndim == 2 and ghw_t.size(0) == N_vis:
                hp_tok = ghw_t[:, 0].clamp_min(1)
                wp_tok = ghw_t[:, 1].clamp_min(1)
            elif ghw_t.ndim == 2 and ghw_t.size(0) == n_frames:
                hp_tok = ghw_t[inv_idx, 0].clamp_min(1)
                wp_tok = ghw_t[inv_idx, 1].clamp_min(1)
            else:
                hp_tok = torch.ones(N_vis, dtype=torch.int64, device=dev)
                wp_tok = torch.ones(N_vis, dtype=torch.int64, device=dev)
        else:
            hp_per = torch.ones(n_frames, dtype=torch.int64, device=dev)
            wp_per = torch.ones(n_frames, dtype=torch.int64, device=dev)
            hp_per.scatter_reduce_(0, inv_idx, y_v + 1, reduce="amax", include_self=True)
            wp_per.scatter_reduce_(0, inv_idx, x_v + 1, reduce="amax", include_self=True)
            hp_tok = hp_per[inv_idx]
            wp_tok = wp_per[inv_idx]

        coords = CoordMLP2D.build_coord_features(y_v, x_v, hp_tok, wp_tok).to(dtype=dt)
        feat = feat + self.coord_mlp(coords)

        if n_frames == 1 or N_vis <= 1024:
            out = self.attn_block(
                feat.unsqueeze(0),
                y_v.unsqueeze(0),
                x_v.unsqueeze(0),
                frame_group_id=(None if n_frames == 1 else fg.unsqueeze(0)),
            )
            return out.squeeze(0)

        out_buf = torch.empty_like(feat)
        for fi in range(n_frames):
            sel = (inv_idx == fi).nonzero(as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            sub_out = self.attn_block(
                feat[sel].unsqueeze(0),
                y_v[sel].unsqueeze(0),
                x_v[sel].unsqueeze(0),
                frame_group_id=None,
            ).squeeze(0)
            out_buf = out_buf.index_copy(0, sel, sub_out)
        return out_buf


VisionFrontend = VisionFrontendV4

__all__ = [
    "AudioConvStem",
    "CoordMLP2D",
    "Vision2DRoPEAttnBlock",
    "VisionConvStem",
    "VisionFrontend",
    "VisionFrontendV4",
    "apply_2d_axial_rope",
]
