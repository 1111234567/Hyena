"""NorMuon optimizer: 5-step Polar Express orthogonalization + row-variance norm + CWD + fused C-AdamW.

Migrated bit-for-bit from legacy ``src/optim.py`` for 100% numerical equivalence
(CPU/CUDA, FP32/BF16, NVRTC fused momentum+pack / rowvar+renorm+CWD, and ``torch._fused_adamw_``).
"""
from __future__ import annotations

from collections import defaultdict
import math

import torch

# Amsel et al. (2025/2026) "The Polar Express" 真 5 步 minimax 五阶正交化系数
# （前 4 步附 1.01 BF16 安全余量防谱半径过冲，第 5 步收口）
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563 / 1.01, -23.595886519098837 / (1.01 ** 3), 17.300387312530933 / (1.01 ** 5)),
    (4.107059111542203 / 1.01, -2.9478499167379106 / (1.01 ** 3), 0.5448431082926601 / (1.01 ** 5)),
    (3.9486908534822946 / 1.01, -2.908902115962949 / (1.01 ** 3), 0.5518191394370137 / (1.01 ** 5)),
    (3.3184196573706015 / 1.01, -2.488488024314874 / (1.01 ** 3), 0.51004894012372 / (1.01 ** 5)),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _load_normuon_nvrtc_kernels():
    """Dynamically resolve NorMuon NVRTC fused kernels (works before & after WP-1A)."""
    try:
        from ..kernels.fused_ops import (
            normuon_mom_pack_nvrtc,
            normuon_rowvar_renorm_cwd_nvrtc,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("src.loop_omni.kernels"):
            from src.fused_ops_nvrtc import (
                normuon_mom_pack_nvrtc,
                normuon_rowvar_renorm_cwd_nvrtc,
            )
        else:
            raise
    return normuon_mom_pack_nvrtc, normuon_rowvar_renorm_cwd_nvrtc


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
                nvrtc_mom_pack, nvrtc_rowvar_cwd = _load_normuon_nvrtc_kernels()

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


__all__ = [
    "NorMuon",
    "_POLAR_EXPRESS_COEFFS",
    "_apply_cwd_update_",
    "_polar_express_5",
    "_polar_express_5_batched",
]
