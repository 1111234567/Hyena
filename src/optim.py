"""优化器装配：参数分组 + AdamW / NorMuon(Polar Express + CWD + C-AdamW) + 学习率调度。

分组规则：
    AdamW 模式（cfg.optimizer == "adamw"，既有基线默认）：
        nn.Embedding 或 embed/lm_head/wte/wpe → 嵌入组（无权重衰减）
        二维及以上参数                        → 矩阵组（权重衰减 = 配置值）
        其余（一维 / 标量）                   → 标量组（无权重衰减）

    NorMuon 模式（cfg.optimizer == "normuon"，五组白/黑名单契约）：
        muon_pc      : Prelude/Coda 骨干白名单 2D/3D 权重     → Polar Express + NorMuon + CWD (wd=cfg.weight_decay)
        muon_core    : Core 骨干白名单 2D/3D 权重             → 同上（lr * core_lr_scale）
        adamw_embed  : Embedding / wte / wpe / lm_head        → Fused AdamW（lr * adamw_lr_scale, wd=0.0）
        adamw_ctrl   : 2D 控制/门控/路由黑名单权重            → Fused AdamW（lr * adamw_lr_scale, wd=0.01）
        adamw_nodcy  : Norm / Bias / Conv / 0D-1D 黑名单      → Fused AdamW（lr * adamw_lr_scale, wd=0.0）
    并在装配末尾执行 MUON_ALLOWED_LEAVES 硬断言，杜绝任何控制/偏置/卷积参数漏入 NorMuon。

学习率调度：线性预热 → 峰值 → 线性衰减到 final_lr_frac。
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch
import torch.nn as nn

from .config import TrainConfig

# NorMuon 强制白名单叶子名（按参数全名末两段匹配，如 "wq.weight" / "moe.w_gate"）
MUON_ALLOWED_LEAVES: frozenset[str] = frozenset({
    "wq.weight", "wk.weight", "wv.weight", "wo.weight",
    "w_a1.weight", "w_a2.weight", "wg1.weight", "wg2.weight",
    "w_dkv.weight", "w_q_nope.weight", "w_uk.weight", "w_uv.weight",
    "w_q_rope.weight", "w_gate.weight",
    "w_s_gate.weight", "w_s_up.weight", "w_s_down.weight",
    "moe.w_gate", "moe.w_up", "moe.w_down",
})

_CTRL_EXACT_SEGMENTS: frozenset[str] = frozenset({
    "router", "infi_scorer", "w_beta", "dyn_pkm",
})
_CONV_SEGMENTS: frozenset[str] = frozenset({"q_conv", "k_conv", "v_conv"})

# Loop-Omni v0.3.0 兼容扩展白/黑名单（严格隔离，绝不影响 v0.2.1 现有五/六组硬断言）
V3_MUON_ALLOWED_LEAVES: frozenset[str] = MUON_ALLOWED_LEAVES | frozenset({
    "w_raw_mqa.weight",
    "g_raw.weight",
    "attn.q_raw_proj",
    "proj.weight",
})
_V3_CTRL_EXACT_SEGMENTS: frozenset[str] = _CTRL_EXACT_SEGMENTS | frozenset({
    "w_beta_e", "w_beta_w", "w_b", "w_eta0", "w_eta1", "w_w", "w_core", "w_loop",
})

# Loop-Omni v0.4.0 兼容扩展白/黑名单（严格隔离，绝不影响 v0.2.1 / v0.3.0 现有硬断言）
# 说明：sleep_prelude / sleep_coda 2D Transformer 矩阵按既有 MUON_ALLOWED_LEAVES 进 muon_pc；
# 5 个睡眠教师控制头（含零初始化 sleep_w_teach，防 NorMuon 首步正交跳变）一律入 adamw_ctrl / adamw_nodcy。
V4_MUON_ALLOWED_LEAVES: frozenset[str] = V3_MUON_ALLOWED_LEAVES
_V4_CTRL_EXACT_SEGMENTS: frozenset[str] = _V3_CTRL_EXACT_SEGMENTS | frozenset({
    "w_beta",
    "w_fetch",
    "w_page_k",
    "sleep_w_teach",
    "sleep_w_obs",
    "sleep_w_distill",
    "sleep_w_plast",
    "sleep_w_decay",
    "coord_mlp",
})
_V4_FORBIDDEN_MUON_SEGMENTS: frozenset[str] = frozenset({
    "raw_w_beta_loop",
    "raw_alpha_loop",
    "raw_w_beta_slot",
    "raw_w_beta_page",
    "raw_w_beta_bw",
    "b_loop",
    "b_ctrl_loop",
    "b_slot",
    "b_page",
    "b_fetch",
    "w_ent",
    "w_page_m",
    "w_page_cos",
    "w_loop_meta",
    "sink_sigma",
    "ssmax_gamma",
    "theta_raw",
    "beta0",
    "beta1",
})


# Amsel et al. (2025/2026) "The Polar Express" 真 5 步 minimax 五阶正交化系数
# （前 4 步附 1.01 BF16 安全余量防谱半径过冲，第 5 步收口）
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563 / 1.01, -23.595886519098837 / (1.01 ** 3), 17.300387312530933 / (1.01 ** 5)),
    (4.107059111542203 / 1.01, -2.9478499167379106 / (1.01 ** 3), 0.5448431082926601 / (1.01 ** 5)),
    (3.9486908534822946 / 1.01, -2.908902115962949 / (1.01 ** 3), 0.5518191394370137 / (1.01 ** 5)),
    (3.3184196573706015 / 1.01, -2.488488024314874 / (1.01 ** 3), 0.51004894012372 / (1.01 ** 5)),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _polar_express_5_batched(g3d: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """对 [N, m, n] 批量矩阵用 torch.bmm 执行 5 步五阶 Newton-Schulz（Polar Express）正交化。"""
    if g3d.ndim != 3:
        raise ValueError(f"_polar_express_5_batched 期望 3D 张量 [N, m, n]，得到 ndim={g3d.ndim}")
    transposed = g3d.size(-2) > g3d.size(-1)
    x = g3d.transpose(-2, -1) if transposed else g3d
    work_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=work_dtype).contiguous()
    if not inplace and x.data_ptr() == g3d.data_ptr():
        x = x.clone()
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x.div_(norm * 1.02 + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        a_mat = torch.bmm(x, x.transpose(-2, -1))
        b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
        del a_mat
        x = torch.baddbmm(x, b_mat, x, beta=a, alpha=1.0)
        del b_mat
    return x.transpose(-2, -1) if transposed else x


def _polar_express_5(g: torch.Tensor) -> torch.Tensor:
    """5 步五阶 Newton-Schulz（Polar Express）正交化，支持 2D 与 3D 专家堆栈。"""
    if g.ndim == 3:
        return _polar_express_5_batched(g, inplace=False)
    transposed = g.size(-2) > g.size(-1)
    x = g.mT if transposed else g
    work_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=work_dtype)
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (norm * 1.02 + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        a_mat = torch.mm(x, x.mT)
        b_mat = torch.addmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
        x = torch.addmm(x, b_mat, x, beta=a, alpha=1.0)
    return x.mT if transposed else x


def _apply_cwd_update_(
    params: list[torch.nn.Parameter],
    upds: list[torch.Tensor],
    *,
    lr: float,
    wd: float,
    p_dtype: torch.dtype,
) -> None:
    """对同设备同 dtype 参数列表用 _foreach 执行 Cautious Weight Decay（wd>0）与参数步进。

    严格等价于：
        if wd > 0:
            mask = (upd * p_f) > 0.0
            p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
        p_f.add_(upd, alpha=-lr)
    （对任意有限浮点数，clamp_min(sign(upd * p_f), 0.0) 逐位等于 ((upd * p_f) > 0.0).float()。）
    """
    if p_dtype == torch.float32:
        p_fs = [p.data for p in params]
        if wd > 0.0:
            prod = torch._foreach_mul(upds, p_fs)
            torch._foreach_sign_(prod)
            torch._foreach_clamp_min_(prod, 0.0)
            torch._foreach_addcmul_(p_fs, p_fs, prod, value=-lr * wd)
        torch._foreach_add_(p_fs, upds, alpha=-lr)
    else:
        p_datas = [p.data for p in params]
        p_fs = [d.float() for d in p_datas]
        if wd > 0.0:
            prod = torch._foreach_mul(upds, p_fs)
            torch._foreach_sign_(prod)
            torch._foreach_clamp_min_(prod, 0.0)
            torch._foreach_addcmul_(p_fs, p_fs, prod, value=-lr * wd)
        torch._foreach_add_(p_fs, upds, alpha=-lr)
        torch._foreach_copy_(p_datas, p_fs)
    torch._C._increment_version(params)


class NorMuon(torch.optim.Optimizer):
    """NorMuon（Polar Express 正交化 + 行方差归一 + Cautious Weight Decay）+ 混合 C-AdamW。"""

    supports_grad_scale: bool = True

    def __init__(
        self,
        params,
        lr: float = 0.01,
        momentum: float = 0.95,
        beta2: float = 0.95,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.1,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            momentum=momentum,
            beta2=beta2,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            kind="muon",
        )
        super().__init__(params, defaults)
        # 仅驻留内存的 CUDA 元数据指针/标量缓存（绝不进入 state / param_groups / state_dict）
        self._mom_pack_cache: dict[
            tuple[torch.device, int, int],
            tuple[tuple, torch.Tensor, torch.Tensor],
        ] = {}
        self._rowvar_cwd_cache: dict[
            tuple[torch.device, int, int],
            tuple[tuple, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._group_lrs_cache: dict[torch.device, tuple[tuple[float, ...], torch.Tensor]] = {}
        self._zero_f32_cache: dict[torch.device, torch.Tensor] = {}

    @torch._disable_dynamo
    def zero_grad(self, set_to_none: bool = True) -> None:
        """使用 torch._foreach_zero_ 批量清零梯度（不改动 defaults/param_groups/state_dict）。"""
        if not hasattr(self, "_zero_grad_profile_name"):
            self._patch_step_function()
        per_device_and_dtype_grads: dict[
            torch.device, dict[torch.dtype, list[torch.Tensor]]
        ] = defaultdict(lambda: defaultdict(list))
        with torch.autograd.profiler.record_function(self._zero_grad_profile_name):
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            if p.grad.grad_fn is not None:
                                p.grad.detach_()
                            else:
                                p.grad.requires_grad_(False)
                            if p.grad.is_sparse:
                                p.grad.zero_()
                            else:
                                per_device_and_dtype_grads[p.grad.device][p.grad.dtype].append(p.grad)
            if not set_to_none:
                for per_dtype_grads in per_device_and_dtype_grads.values():
                    for grads in per_dtype_grads.values():
                        torch._foreach_zero_(grads)

    def _get_zero_f32(self, device: torch.device) -> torch.Tensor:
        z = self._zero_f32_cache.get(device)
        if z is None:
            z = torch.zeros((), dtype=torch.float32, device=device)
            self._zero_f32_cache[device] = z
        return z

    def _get_group_lrs_tensor(self, device: torch.device) -> torch.Tensor:
        lrs_tuple = tuple(float(g["lr"]) for g in self.param_groups)
        cached = self._group_lrs_cache.get(device)
        if cached is not None:
            old_tuple, buf = cached
            if old_tuple == lrs_tuple:
                return buf
            if buf.numel() == len(lrs_tuple):
                buf.copy_(torch.tensor(lrs_tuple, dtype=torch.float32))
                self._group_lrs_cache[device] = (lrs_tuple, buf)
                return buf
        buf = torch.tensor(lrs_tuple, dtype=torch.float32, device=device)
        self._group_lrs_cache[device] = (lrs_tuple, buf)
        return buf

    def _get_mom_pack_ptrs(
        self,
        device: torch.device,
        r_dim: int,
        c_dim: int,
        n_non: int,
        g_ptrs_list: list[int],
        buf_ptrs_list: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bkey = (device, r_dim, c_dim)
        sig = (n_non, tuple(g_ptrs_list), tuple(buf_ptrs_list))
        cached = self._mom_pack_cache.get(bkey)
        if cached is not None:
            old_sig, g_buf, b_buf = cached
            if old_sig == sig:
                return g_buf, b_buf
            if g_buf.numel() == len(g_ptrs_list):
                # 原地更新已有默认池缓冲，避免在 CUDAGraph MemPool 内新分配导致池被钉死
                g_buf.copy_(torch.tensor(g_ptrs_list, dtype=torch.int64))
                b_buf.copy_(torch.tensor(buf_ptrs_list, dtype=torch.int64))
                self._mom_pack_cache[bkey] = (sig, g_buf, b_buf)
                return g_buf, b_buf
        g_buf = torch.tensor(g_ptrs_list, dtype=torch.int64, device=device)
        b_buf = torch.tensor(buf_ptrs_list, dtype=torch.int64, device=device)
        self._mom_pack_cache[bkey] = (sig, g_buf, b_buf)
        return g_buf, b_buf

    def _get_rowvar_cwd_meta(
        self,
        device: torch.device,
        m_dim: int,
        n_dim: int,
        p_ptrs_list: list[int],
        gidx_list: list[int],
        wds_list: list[float],
        beta2s_list: list[float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bkey = (device, m_dim, n_dim)
        sig = (tuple(p_ptrs_list), tuple(gidx_list), tuple(wds_list), tuple(beta2s_list))
        cached = self._rowvar_cwd_cache.get(bkey)
        if cached is not None:
            old_sig, p_buf, gi_buf, wd_buf, b2_buf = cached
            if old_sig == sig:
                return p_buf, gi_buf, wd_buf, b2_buf
            if p_buf.numel() == len(p_ptrs_list):
                p_buf.copy_(torch.tensor(p_ptrs_list, dtype=torch.int64))
                gi_buf.copy_(torch.tensor(gidx_list, dtype=torch.int32))
                wd_buf.copy_(torch.tensor(wds_list, dtype=torch.float32))
                b2_buf.copy_(torch.tensor(beta2s_list, dtype=torch.float32))
                self._rowvar_cwd_cache[bkey] = (sig, p_buf, gi_buf, wd_buf, b2_buf)
                return p_buf, gi_buf, wd_buf, b2_buf
        p_buf = torch.tensor(p_ptrs_list, dtype=torch.int64, device=device)
        gi_buf = torch.tensor(gidx_list, dtype=torch.int32, device=device)
        wd_buf = torch.tensor(wds_list, dtype=torch.float32, device=device)
        b2_buf = torch.tensor(beta2s_list, dtype=torch.float32, device=device)
        self._rowvar_cwd_cache[bkey] = (sig, p_buf, gi_buf, wd_buf, b2_buf)
        return p_buf, gi_buf, wd_buf, b2_buf

    def load_state_dict(self, state_dict: dict) -> None:
        """加载优化器状态，并保持浮点状态张量为 fp32、step 为 Python int。"""
        raw_state = state_dict.get("state", {})
        super().load_state_dict(state_dict)
        self._mom_pack_cache.clear()
        self._rowvar_cwd_cache.clear()
        self._group_lrs_cache.clear()
        idx_to_param: dict[int, torch.nn.Parameter] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx_to_param[idx] = p
                idx += 1
        for pid, src_st in raw_state.items():
            p = idx_to_param.get(pid)
            if p is None or p not in self.state:
                continue
            dst_st = self.state[p]
            for k in ("momentum_buffer", "row_var", "exp_avg", "exp_avg_sq"):
                src_v = src_st.get(k)
                if torch.is_tensor(src_v) and src_v.is_floating_point():
                    if dst_st[k].dtype != torch.float32:
                        dst_st[k] = src_v.to(device=p.device, dtype=torch.float32, copy=True)
            if "step" in dst_st and not isinstance(dst_st["step"], int):
                dst_st["step"] = int(dst_st["step"])

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        grad_scale: torch.Tensor | float | None = None,
    ):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        has_grad_scale = grad_scale is not None
        gs_tensor_cache: dict[torch.device, torch.Tensor] = {}
        inv_gs_tensor_cache: dict[torch.device, torch.Tensor] = {}

        def _grad_scale_on(dev: torch.device) -> torch.Tensor:
            t = gs_tensor_cache.get(dev)
            if t is None:
                if torch.is_tensor(grad_scale):
                    t = grad_scale.detach()
                    if t.device != dev or t.dtype != torch.float32:
                        t = t.to(device=dev, dtype=torch.float32)
                else:
                    t = torch.tensor(float(grad_scale), dtype=torch.float32, device=dev)
                gs_tensor_cache[dev] = t
            return t

        def _inv_grad_scale_on(dev: torch.device) -> torch.Tensor:
            t = inv_gs_tensor_cache.get(dev)
            if t is None:
                t = torch.reciprocal(_grad_scale_on(dev))
                inv_gs_tensor_cache[dev] = t
            return t

        # Pass 1：严格按原 param_groups / params 顺序初始化 state 并分拣活跃参数，
        # 保证 state_dict 键、插入顺序与 dtype 与原逐参数循环 100% 一致。
        # 每个 Muon 项：(p, g_f, mom_buf, g_idx, mom, beta2, lr, wd, k_mat)
        canon_buckets: dict[
            tuple[torch.device, int, int],
            tuple[
                list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, int, float, float, float, float, int]],
                list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, int, float, float, float, float, int]],
            ],
        ] = {}
        adamw_tasks: list[tuple[dict, list[torch.nn.Parameter]]] = []

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            kind = group.get("kind", "muon")

            if kind == "muon":
                mom = float(group.get("momentum", 0.95))
                beta2 = float(group.get("beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None or p.ndim < 2 or p.numel() == 0:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        st["row_var"] = torch.ones((*p.shape[:-1], 1), dtype=torch.float32, device=p.device)
                    else:
                        if st["momentum_buffer"].dtype != torch.float32:
                            st["momentum_buffer"] = st["momentum_buffer"].float()
                        if not st["momentum_buffer"].is_contiguous():
                            st["momentum_buffer"] = st["momentum_buffer"].contiguous()
                        if st["row_var"].dtype != torch.float32:
                            st["row_var"] = st["row_var"].float()
                        if not st["row_var"].is_contiguous():
                            st["row_var"] = st["row_var"].contiguous()
                    g_f = p.grad.detach()
                    if g_f.dtype != torch.float32:
                        g_f = g_f.float()
                    if not g_f.is_contiguous():
                        g_f = g_f.contiguous()
                    m_dim, n_dim = int(p.size(-2)), int(p.size(-1))
                    k_mat = g_f.numel() // (m_dim * n_dim)
                    r_dim = m_dim if m_dim <= n_dim else n_dim
                    c_dim = n_dim if m_dim <= n_dim else m_dim
                    pair = canon_buckets.get((p.device, r_dim, c_dim))
                    if pair is None:
                        pair = ([], [])
                        canon_buckets[(p.device, r_dim, c_dim)] = pair
                    item = (p, g_f, st["momentum_buffer"], g_idx, mom, beta2, lr, wd, k_mat)
                    if m_dim <= n_dim:
                        pair[0].append(item)
                    else:
                        pair[1].append(item)
            else:
                active_params: list[torch.nn.Parameter] = []
                for p in group["params"]:
                    if p.grad is None or p.numel() == 0:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    else:
                        if st["exp_avg"].dtype != torch.float32:
                            st["exp_avg"] = st["exp_avg"].float()
                        if st["exp_avg_sq"].dtype != torch.float32:
                            st["exp_avg_sq"] = st["exp_avg_sq"].float()
                    active_params.append(p)
                if active_params:
                    adamw_tasks.append((group, active_params))

        # Pass 2：Muon 分组批量化
        # 按规范形状 (device, min(m,n), max(m,n)) 合并转置等价桶（如 256×384 与 384×256），
        # CUDA FP32 走 NVRTC 单核融合 Momentum+Pack 与 RowVar+Renorm+CWD（零 ms/o_f/prod 落盘）。
        if canon_buckets:
            nvrtc_mom_pack = None
            nvrtc_rowvar_cwd = None
            if any(dev.type == "cuda" for (dev, _, _) in canon_buckets):
                from .fused_ops_nvrtc import (
                    normuon_mom_pack_nvrtc as _nv_mom_pack,
                    normuon_rowvar_renorm_cwd_nvrtc as _nv_rowvar_cwd,
                )
                nvrtc_mom_pack = _nv_mom_pack
                nvrtc_rowvar_cwd = _nv_rowvar_cwd

            def _finish_muon_half(
                dev: torch.device,
                o_half: torch.Tensor,
                half_items: list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, int, float, float, float, float, int]],
                half_counts: list[int],
                m_dim: int,
                n_dim: int,
            ) -> None:
                total_h = sum(half_counts)
                v_cat = torch.empty((total_h, m_dim, 1), dtype=torch.float32, device=dev)
                v_dst = torch.split(v_cat, half_counts, dim=0)
                v_src = [self.state[it[0]]["row_var"].view(-1, m_dim, 1) for it in half_items]
                torch._foreach_copy_(v_dst, v_src)

                aspect = math.sqrt(max(1.0, m_dim / max(1, n_dim)))
                can_nvrtc_cwd = (
                    nvrtc_rowvar_cwd is not None
                    and dev.type == "cuda"
                    and o_half.is_contiguous()
                    and o_half.dtype in (torch.bfloat16, torch.float32)
                    and all(it[0].dtype == torch.float32 and it[0].data.is_contiguous() for it in half_items)
                )
                if can_nvrtc_cwd:
                    slice_bytes = m_dim * n_dim * 4
                    p_ptrs_list: list[int] = []
                    gidx_list: list[int] = []
                    wds_list: list[float] = []
                    beta2s_list: list[float] = []
                    for it in half_items:
                        p_base = it[0].data.data_ptr()
                        g_idx_i, beta2_i, wd_i, k_mat_i = it[3], it[5], it[7], it[8]
                        for k in range(k_mat_i):
                            p_ptrs_list.append(p_base + k * slice_bytes)
                            gidx_list.append(g_idx_i)
                            wds_list.append(wd_i)
                            beta2s_list.append(beta2_i)
                    p_ptrs_t, gidx_t, wds_t, beta2s_t = self._get_rowvar_cwd_meta(
                        dev, m_dim, n_dim, p_ptrs_list, gidx_list, wds_list, beta2s_list
                    )
                    group_lrs_t = self._get_group_lrs_tensor(dev)
                    nvrtc_rowvar_cwd(
                        o_half, v_cat, p_ptrs_t, gidx_t, wds_t, beta2s_t, group_lrs_t,
                        m_dim, n_dim, aspect,
                    )
                    torch._foreach_copy_(v_src, v_dst)
                    torch._C._increment_version([it[0] for it in half_items])
                    del v_cat, v_dst, v_src
                    return

                o_f = o_half.float().contiguous()
                row_sq = (o_f * o_f).mean(dim=-1, keepdim=True)
                beta2_first = half_items[0][5]
                if all(it[5] == beta2_first for it in half_items):
                    v_cat.lerp_(row_sq, 1.0 - beta2_first)
                else:
                    w_list = [1.0 - it[5] for it in half_items for _ in range(it[8])]
                    w_t = torch.tensor(w_list, dtype=torch.float32, device=dev).view(total_h, 1, 1)
                    v_cat.lerp_(row_sq, w_t)
                del row_sq
                torch._foreach_copy_(v_src, v_dst)
                del v_dst, v_src

                raw_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                o_f.mul_(torch.rsqrt(v_cat + 1e-10))
                del v_cat
                cur_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                o_f.mul_((raw_norm / cur_norm.clamp_min(1e-8)) * aspect)
                del raw_norm, cur_norm

                upd_views = torch.split(o_f, half_counts, dim=0)
                subgroups: dict[
                    tuple[int, torch.dtype],
                    tuple[float, float, list[torch.nn.Parameter], list[torch.Tensor]],
                ] = {}
                for it, u_view in zip(half_items, upd_views):
                    p_i = it[0]
                    g_idx_i, lr_i, wd_i = it[3], it[6], it[7]
                    key = (g_idx_i, p_i.dtype)
                    entry = subgroups.get(key)
                    if entry is None:
                        subgroups[key] = (lr_i, wd_i, [p_i], [u_view.reshape(p_i.shape)])
                    else:
                        entry[2].append(p_i)
                        entry[3].append(u_view.reshape(p_i.shape))

                for (_, p_dtype), (lr_i, wd_i, sub_ps, sub_upds) in subgroups.items():
                    _apply_cwd_update_(sub_ps, sub_upds, lr=lr_i, wd=wd_i, p_dtype=p_dtype)
                del upd_views, subgroups, o_f

            for (device, r_dim, c_dim), (non_items, trans_items) in canon_buckets.items():
                non_counts = [it[8] for it in non_items]
                trans_counts = [it[8] for it in trans_items]
                n_non = sum(non_counts)
                n_trans = sum(trans_counts)
                n_total = n_non + n_trans
                work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
                m_cat = torch.empty((n_total, r_dim, c_dim), dtype=work_dtype, device=device)

                all_items = non_items + trans_items
                mom_first = all_items[0][4]
                can_nvrtc_mom = (
                    nvrtc_mom_pack is not None
                    and device.type == "cuda"
                    and all(it[4] == mom_first for it in all_items)
                )
                if can_nvrtc_mom:
                    slice_bytes = r_dim * c_dim * 4
                    g_ptrs_list: list[int] = []
                    buf_ptrs_list: list[int] = []
                    for it in all_items:
                        g_base = it[1].data_ptr()
                        b_base = it[2].data_ptr()
                        k_mat_i = it[8]
                        for k in range(k_mat_i):
                            off = k * slice_bytes
                            g_ptrs_list.append(g_base + off)
                            buf_ptrs_list.append(b_base + off)
                    g_ptrs_t, buf_ptrs_t = self._get_mom_pack_ptrs(
                        device, r_dim, c_dim, n_non, g_ptrs_list, buf_ptrs_list
                    )
                    gs_t = _grad_scale_on(device) if has_grad_scale else None
                    nvrtc_mom_pack(
                        g_ptrs_t, buf_ptrs_t, m_cat,
                        r_dim, c_dim, n_non, n_total, mom_first,
                        grad_scale=gs_t,
                    )
                else:
                    # CPU / 混合 momentum 回退路径：_foreach 动量 + 转置打包至 m_cat
                    ms_ordered: list[torch.Tensor | None] = [None] * len(all_items)
                    by_mom: dict[float, list[int]] = {}
                    for idx_i, it in enumerate(all_items):
                        by_mom.setdefault(it[4], []).append(idx_i)
                    gs_dev = _grad_scale_on(device) if has_grad_scale else None
                    for mom_val, idxs in by_mom.items():
                        gs = [all_items[i][1] for i in idxs]
                        if gs_dev is not None:
                            gs = list(torch._foreach_mul(gs, gs_dev))
                        bufs = [all_items[i][2] for i in idxs]
                        torch._foreach_lerp_(bufs, gs, 1.0 - mom_val)
                        ms = torch._foreach_lerp(gs, bufs, mom_val)
                        for i_pos, m_t in zip(idxs, ms):
                            ms_ordered[i_pos] = m_t
                        del gs, bufs, ms
                    if n_non > 0:
                        m_dst_non = torch.split(m_cat[:n_non], non_counts, dim=0)
                        m_src_non = [
                            ms_ordered[i].reshape(-1, r_dim, c_dim)  # type: ignore[union-attr]
                            for i in range(len(non_items))
                        ]
                        torch._foreach_copy_(m_dst_non, m_src_non)
                        del m_dst_non, m_src_non
                    if n_trans > 0:
                        base_off = len(non_items)
                        m_dst_tr = torch.split(m_cat[n_non:], trans_counts, dim=0)
                        m_src_tr = [
                            ms_ordered[base_off + i].reshape(-1, c_dim, r_dim).transpose(-2, -1)  # type: ignore[union-attr]
                            for i in range(len(trans_items))
                        ]
                        torch._foreach_copy_(m_dst_tr, m_src_tr)
                        del m_dst_tr, m_src_tr
                    del ms_ordered

                o_work = _polar_express_5_batched(m_cat, inplace=True)
                del m_cat

                if n_non > 0:
                    o_non = o_work[:n_non] if n_trans > 0 else o_work
                    _finish_muon_half(device, o_non, non_items, non_counts, r_dim, c_dim)
                    del o_non
                if n_trans > 0:
                    o_tr = o_work[n_non:].transpose(-2, -1).contiguous()
                    _finish_muon_half(device, o_tr, trans_items, trans_counts, c_dim, r_dim)
                    del o_tr
                del o_work

        # Pass 3：AdamW 组：CUDA fp32 统一走 torch._fused_adamw_(..., weight_decay=wd)
        #（保持 state["step"] 为 Python int；支持 grad_scale 原地折入），CPU/非 fp32/非连续回退 _foreach。
        has_fused_adamw = hasattr(torch, "_fused_adamw_")
        step_tensor_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

        for group, active_params in adamw_tasks:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            b1, b2 = group.get("adamw_betas", (0.9, 0.95))
            b1 = float(b1)
            b2 = float(b2)
            eps = float(group.get("adamw_eps", 1e-8))

            fused_by_dev: dict[
                torch.device,
                tuple[list[torch.nn.Parameter], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            foreach_buckets: dict[
                tuple[torch.device, int, torch.dtype],
                tuple[list[torch.nn.Parameter], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}

            for p in active_params:
                st = self.state[p]
                t = int(st["step"]) + 1
                st["step"] = t
                exp_avg = st["exp_avg"]
                exp_avg_sq = st["exp_avg_sq"]
                g = p.grad.detach()

                can_fuse = (
                    has_fused_adamw
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and g.dtype == torch.float32
                    and exp_avg.dtype == torch.float32
                    and exp_avg_sq.dtype == torch.float32
                    and not g.is_sparse
                    and not p.is_complex()
                    and p.data.is_contiguous()
                    and exp_avg.is_contiguous()
                    and exp_avg_sq.is_contiguous()
                )
                if can_fuse:
                    if not g.is_contiguous():
                        g = g.contiguous()
                    key_st = (p.device, t)
                    step_t = step_tensor_cache.get(key_st)
                    if step_t is None:
                        step_t = torch.full((), float(t), dtype=torch.float32, device=p.device)
                        step_tensor_cache[key_st] = step_t
                    entry = fused_by_dev.get(p.device)
                    if entry is None:
                        fused_by_dev[p.device] = ([p], [p.data], [g], [exp_avg], [exp_avg_sq], [step_t])
                    else:
                        entry[0].append(p)
                        entry[1].append(p.data)
                        entry[2].append(g)
                        entry[3].append(exp_avg)
                        entry[4].append(exp_avg_sq)
                        entry[5].append(step_t)
                else:
                    g_f = g if g.dtype == torch.float32 else g.float()
                    fkey = (p.device, t, p.dtype)
                    fentry = foreach_buckets.get(fkey)
                    if fentry is None:
                        foreach_buckets[fkey] = ([p], [g_f], [exp_avg], [exp_avg_sq])
                    else:
                        fentry[0].append(p)
                        fentry[1].append(g_f)
                        fentry[2].append(exp_avg)
                        fentry[3].append(exp_avg_sq)

            for dev, (orig_ps, ps, gs, eas, eass, steps) in fused_by_dev.items():
                if has_grad_scale:
                    adamw_gs = _inv_grad_scale_on(dev)
                    adamw_fi = self._get_zero_f32(dev)
                else:
                    adamw_gs = None
                    adamw_fi = None
                torch._fused_adamw_(
                    ps,
                    gs,
                    eas,
                    eass,
                    [],
                    steps,
                    amsgrad=False,
                    lr=lr,
                    beta1=b1,
                    beta2=b2,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                    grad_scale=adamw_gs,
                    found_inf=adamw_fi,
                )
                torch._C._increment_version(orig_ps)

            for (dev, t, p_dtype), (ps, gs, eas, eass) in foreach_buckets.items():
                if has_grad_scale:
                    gs = list(torch._foreach_mul(gs, _grad_scale_on(dev)))
                torch._foreach_lerp_(eas, gs, 1.0 - b1)
                g_sq = torch._foreach_mul(gs, gs)
                torch._foreach_lerp_(eass, g_sq, 1.0 - b2)
                del g_sq
                bc1 = 1.0 - (b1 ** t)
                bc2 = 1.0 - (b2 ** t)
                m_hat = torch._foreach_div(eas, bc1)
                v_hat = torch._foreach_div(eass, bc2)
                denom = torch._foreach_sqrt(v_hat)
                del v_hat
                torch._foreach_add_(denom, eps)
                upds = torch._foreach_div(m_hat, denom)
                del m_hat, denom
                if p_dtype == torch.float32:
                    p_fs = [p.data for p in ps]
                    if wd > 0.0:
                        torch._foreach_mul_(p_fs, 1.0 - lr * wd)
                    torch._foreach_add_(p_fs, upds, alpha=-lr)
                else:
                    p_datas = [p.data for p in ps]
                    p_fs = [d.float() for d in p_datas]
                    if wd > 0.0:
                        torch._foreach_mul_(p_fs, 1.0 - lr * wd)
                    torch._foreach_add_(p_fs, upds, alpha=-lr)
                    torch._foreach_copy_(p_datas, p_fs)
                torch._C._increment_version(ps)
                del upds
        return loss


def _param_leaf_name(full_name: str) -> str:
    parts = full_name.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _is_norm_module(m: nn.Module) -> bool:
    if isinstance(m, nn.LayerNorm):
        return True
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(m, rms_cls):
        return True
    cname = type(m).__name__.lower()
    return "rmsnorm" in cname or "layernorm" in cname


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """按配置装配 AdamW（默认）或五组白名单 NorMuon + C-AdamW 优化器。"""
    embed_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, torch.nn.Embedding)
        for p in m.parameters(recurse=False)
    }

    opt_kind = getattr(cfg, "optimizer", "adamw")
    if opt_kind == "adamw":
        groups: dict[str, list] = {"matrix": [], "embed": [], "scalar": []}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            if (id(p) in embed_param_ids
                    or "embed" in low or "lm_head" in low
                    or "wte" in low or "wpe" in low):
                groups["embed"].append(p)
            elif p.ndim >= 2:
                groups["matrix"].append(p)
            else:
                groups["scalar"].append(p)

        param_groups = [
            {"params": groups["matrix"], "lr": cfg.lr, "base_lr": cfg.lr,
             "weight_decay": cfg.weight_decay},
            {"params": groups["embed"], "lr": cfg.lr, "base_lr": cfg.lr,
             "weight_decay": 0.0},
            {"params": groups["scalar"], "lr": cfg.lr, "base_lr": cfg.lr,
             "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    if opt_kind != "normuon":
        raise ValueError(f"不支持的 optimizer={opt_kind!r}（仅支持 'adamw' 或 'normuon'）")

    m_cfg = getattr(model, "cfg", None)
    is_v4 = bool(
        getattr(model, "_is_loop_omni_v4", False)
        or (m_cfg is not None and getattr(m_cfg, "arch", None) == "loop_omni_v4")
    )
    is_v3 = (not is_v4) and bool(
        getattr(model, "_is_loop_omni_v3", False)
        or (m_cfg is not None and getattr(m_cfg, "arch", None) == "loop_omni_v3")
    )
    if is_v4:
        ctrl_segments = _V4_CTRL_EXACT_SEGMENTS
        muon_whitelist = V4_MUON_ALLOWED_LEAVES
    elif is_v3:
        ctrl_segments = _V3_CTRL_EXACT_SEGMENTS
        muon_whitelist = V3_MUON_ALLOWED_LEAVES
    else:
        ctrl_segments = _CTRL_EXACT_SEGMENTS
        muon_whitelist = MUON_ALLOWED_LEAVES

    core_scale = float(getattr(m_cfg, "core_lr_scale", 0.5)) if m_cfg is not None else 0.5
    adamw_lr_scale = float(getattr(m_cfg, "adamw_lr_scale", 0.125)) if m_cfg is not None else 0.125
    pkm_table_lr_scale = float(getattr(m_cfg, "pkm_table_lr_scale", 5.0)) if m_cfg is not None else 5.0
    adamw_eps = float(getattr(m_cfg, "adamw_eps", 1e-8)) if m_cfg is not None else 1e-8

    norm_param_ids = {
        id(p)
        for m in model.modules()
        if _is_norm_module(m)
        for p in m.parameters(recurse=False)
    }
    conv_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        for p in m.parameters(recurse=False)
    }

    muon_pc: list[torch.nn.Parameter] = []
    muon_core: list[torch.nn.Parameter] = []
    adamw_embed: list[torch.nn.Parameter] = []
    adamw_mem_table: list[torch.nn.Parameter] = []
    adamw_ctrl: list[torch.nn.Parameter] = []
    adamw_nodcy: list[torch.nn.Parameter] = []

    muon_assigned: list[tuple[str, torch.nn.Parameter]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        parts = low.split(".")
        last = parts[-1]

        # 0. DynPKM 稀疏记忆值表 → adamw_mem_table (5× adamw_lr, wd=0.0)
        if low == "dyn_pkm.values.weight":
            adamw_mem_table.append(p)
            continue

        # 1. 词嵌入与输出头 → adamw_embed (wd=0.0)
        if (id(p) in embed_param_ids
                or "embed" in low or "lm_head" in low
                or "wte" in low or "wpe" in low):
            adamw_embed.append(p)
            continue

        # 2. Norm / Bias / Conv / 0D-1D 黑名单 → adamw_nodcy (wd=0.0)
        #    必须先于 adamw_ctrl 判定，确保控制头自身的 bias / norm / scalar 归入无衰减组
        if (id(p) in norm_param_ids
                or id(p) in conv_param_ids
                or p.ndim < 2
                or last == "bias"
                or "bias" in last
                or last in _CONV_SEGMENTS
                or "conv" in last):
            adamw_nodcy.append(p)
            continue

        # 3. 2D 控制 / 门控 / 路由黑名单 → adamw_ctrl (wd=0.01)
        if any(seg in ctrl_segments for seg in parts):
            adamw_ctrl.append(p)
            continue

        # 4. 其余归入 NorMuon 骨干组（随后接受白名单硬断言）
        muon_assigned.append((name, p))
        if ".core." in low or low.startswith("core."):
            muon_core.append(p)
        else:
            muon_pc.append(p)

    # §5.2.1 NorMuon 强制白名单硬断言（彻底杜绝控制参数漏入 NorMuon）
    disallowed = [
        f"{n} (ndim={p.ndim}, leaf={_param_leaf_name(n)})"
        for n, p in muon_assigned
        if p.ndim not in (2, 3) or _param_leaf_name(n) not in muon_whitelist
    ]
    if disallowed:
        raise ValueError(
            "NorMuon 白名单硬断言失败：以下参数不在 MUON_ALLOWED_LEAVES 允许集合或维度非法："
            + ", ".join(disallowed)
        )

    if is_v4:
        leaked_v4 = [
            f"{n} (ndim={p.ndim})"
            for n, p in muon_assigned
            if (
                id(p) in norm_param_ids
                or id(p) in conv_param_ids
                or id(p) in embed_param_ids
                or p.ndim not in (2, 3)
                or any(seg in _V4_CTRL_EXACT_SEGMENTS for seg in n.lower().split("."))
                or any(seg in _V4_FORBIDDEN_MUON_SEGMENTS for seg in n.lower().split("."))
                or "bias" in n.lower().split(".")[-1]
                or "conv" in n.lower().split(".")[-1]
            )
        ]
        if leaked_v4:
            raise ValueError(
                "Loop-Omni v0.4.0 NorMuon 隔离硬断言失败：以下控制/偏置/归一/卷积参数禁止进入 NorMuon："
                + ", ".join(leaked_v4)
            )

    adamw_lr = cfg.lr * adamw_lr_scale
    param_groups = [
        {
            "name": "muon_pc",
            "params": muon_pc,
            "lr": cfg.lr,
            "base_lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "muon_core",
            "params": muon_core,
            "lr": cfg.lr * core_scale,
            "base_lr": cfg.lr * core_scale,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "adamw_embed",
            "params": adamw_embed,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": 0.0,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_ctrl",
            "params": adamw_ctrl,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": 0.01,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_nodcy",
            "params": adamw_nodcy,
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": 0.0,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
    ]
    if adamw_mem_table:
        mem_table_lr = adamw_lr * pkm_table_lr_scale
        param_groups.append({
            "name": "adamw_mem_table",
            "params": adamw_mem_table,
            "lr": mem_table_lr,
            "base_lr": mem_table_lr,
            "weight_decay": 0.0,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        })
    return NorMuon(
        param_groups,
        lr=cfg.lr,
        adamw_eps=adamw_eps,
        weight_decay=cfg.weight_decay,
    )


def optimizer_group_ledger(optimizer: torch.optim.Optimizer) -> list[dict]:
    """返回各参数组的张量数、参数量、学习率、衰减与优化器类型清账。"""
    rows: list[dict] = []
    for idx, g in enumerate(optimizer.param_groups):
        params = g.get("params", [])
        rows.append({
            "name": g.get("name", f"group_{idx}"),
            "kind": g.get("kind", type(optimizer).__name__.lower()),
            "tensors": len(params),
            "params": sum(int(p.numel()) for p in params),
            "base_lr": float(g.get("base_lr", g.get("lr", 0.0))),
            "weight_decay": float(g.get("weight_decay", 0.0)),
        })
    return rows


def format_optimizer_ledger(optimizer: torch.optim.Optimizer) -> str:
    """格式化优化器参数分组清账单行日志。"""
    rows = optimizer_group_ledger(optimizer)
    total_params = sum(r["params"] for r in rows)
    total_tensors = sum(r["tensors"] for r in rows)
    parts = [
        f"{r['name']}={r['tensors']}t/{r['params']:,}p(lr={r['base_lr']:.2e},wd={r['weight_decay']:g})"
        for r in rows
    ]
    return f"参数清账 total={total_tensors}t/{total_params:,}p | " + " | ".join(parts)


def _resolve_wsd_decay_steps(cfg: Any) -> int:
    """解析 WSD 退火段总步数（优先显式 wsd_decay_steps/decay_steps/wsd_decay_ratio，回退 warmdown_ratio）。"""
    num_steps = int(cfg.num_steps)
    for attr in ("wsd_decay_steps", "decay_steps"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return max(0, int(val))
    decay_ratio = getattr(cfg, "wsd_decay_ratio", None)
    if decay_ratio is not None:
        return max(0, int(round(num_steps * float(decay_ratio))))
    stable_ratio = getattr(cfg, "wsd_stable_ratio", None)
    if stable_ratio is not None:
        warmup = max(0, int(cfg.warmup_steps))
        stable_steps = int(round(num_steps * float(stable_ratio)))
        return max(0, num_steps - warmup - stable_steps)
    return max(0, int(round(num_steps * float(getattr(cfg, "warmdown_ratio", 0.0)))))


def wsd_decay_start_step(cfg: Any) -> int:
    """返回 WSD 恒定平台结束 / 余弦退火开始的步号（0 起；即平台期末步数 completed）。"""
    num_steps = int(cfg.num_steps)
    warmup_steps = max(0, int(cfg.warmup_steps))
    decay_steps = _resolve_wsd_decay_steps(cfg)
    if decay_steps <= 0:
        return num_steps
    return max(warmup_steps, min(num_steps, num_steps - decay_steps))


def lr_phase(step: int, cfg: Any) -> str:
    """返回第 step 步的学习率阶段标签：warmup / stable / decay。"""
    if step < int(cfg.warmup_steps):
        return "warmup"
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return "stable" if step < wsd_decay_start_step(cfg) else "decay"
    if sched == "cosine":
        return "decay"
    warmdown_steps = int(round(int(cfg.num_steps) * float(cfg.warmdown_ratio)))
    warmdown_start = int(cfg.num_steps) - warmdown_steps
    return "stable" if step < warmdown_start else "decay"


def wsd_lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """WSD（Warmup -> 恒定平台 Stable -> 余弦退火 Cosine Decay）学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t

    num_steps = int(cfg.num_steps)
    decay_start = wsd_decay_start_step(cfg)
    if step < decay_start or decay_start >= num_steps:
        return 1.0

    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - decay_start) / max(num_steps - 1 - decay_start, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def cosine_lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """标准 Warmup + 余弦退火学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t
    num_steps = int(cfg.num_steps)
    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - warmup_steps) / max(num_steps - 1 - warmup_steps, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def lr_multiplier(step: int, cfg: TrainConfig, start_frac: float = 0.0) -> float:
    """第 step 步（0 起）的学习率倍率（乘在每组 base_lr 上；单一真源）。

    支持 linear（默认 v0.2.1 梯形线性）/ cosine / wsd（Warmup -> Stable -> Cosine Decay）。
    start_frac：warmup 的起始倍率（默认 0——从零预热；训练延长的接管段传入
    旧段终点倍率，使新旧段落衔接连续）。
    """
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return wsd_lr_multiplier(step, cfg, start_frac=start_frac)
    if sched == "cosine":
        return cosine_lr_multiplier(step, cfg, start_frac=start_frac)

    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t

    num_steps = int(cfg.num_steps)
    warmdown_steps = int(round(num_steps * float(cfg.warmdown_ratio)))
    warmdown_start = num_steps - warmdown_steps
    if step < warmdown_start:
        return 1.0
    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - warmdown_start) / max(num_steps - 1 - warmdown_start, 1)
    return 1.0 - t * (1.0 - final_frac)


compute_lr_multiplier = lr_multiplier


def set_lr(optimizer: torch.optim.Optimizer, multiplier: float) -> float:
    """把倍率应用到各参数组，返回实际生效的峰值组学习率（供记录）。"""
    peak = 0.0
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * multiplier
        peak = max(peak, g["lr"])
    return peak
