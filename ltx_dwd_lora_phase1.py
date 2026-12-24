"""
LTX-DWD Phase 1 (Option 1 — True pi-H3 / arXiv:2611.22287 Recipe):
  100% Decoder-Free (ZERO VAE Decoder, ZERO TAELTX2.3!)

Architecture:
  - Phase-1 LoRA adapters (rank=32, alpha=32) on the LAST 4 transformer blocks
    of LTX-2.5 22B (blocks[44, 45, 46, 47]) video stream:
      * attn1.{to_q, to_k, to_v, to_out.0}
      * ff.{net.0.proj, net.2}
      * + trainable delta on output scale_shift_table
    During inference, LoRA activates ONLY on the final DiT call (call 11, t_final),
    so calls 1..10 remain 100.000% untouched (zero drift in motion/coherence).
  - LTXDWDPureHead (~13.5M params):
    Takes ONLY h_lora [B, F'*H'*W', 4096] straight from the DiT's 48th block
    (no z_0, no TAELTX, no VAE weights at all) and reconstructs full-resolution
    RGB video [B, 3, F, H, W] via a checkerboard-free progressive 3D->2D pyramid.

Training fits in ~5-6 GB VRAM on RTX 3060 12 GB by caching the exact inputs
entering block 44 on the final DiT call and running ONLY blocks[44..47] (out-of-place,
bf16 un-rotated ConvRot weights + gradient checkpointing) + LTXDWDPureHead.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from config import FEYMAN_ENGINE_APP, LTX25_DISTILLED_CKPT

if str(FEYMAN_ENGINE_APP) not in sys.path:
    sys.path.insert(0, str(FEYMAN_ENGINE_APP))

PHASE1_START_BLOCK = 44
PHASE1_NUM_BLOCKS = 4
PHASE1_BLOCK_INDICES = tuple(range(PHASE1_START_BLOCK, PHASE1_START_BLOCK + PHASE1_NUM_BLOCKS))
PHASE1_LORA_TARGETS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)


# ---------------------------------------------------------------------------
# 1. Differentiable out-of-place RoPE for LTX RopeCache
# ---------------------------------------------------------------------------

def _negate_rope_cache(rope_cache):
    """Return a RopeCache with negated sin terms for exact orthogonal transpose R(-theta)."""
    from models.ltx2.ltx_core.model.transformer.rope import (
        RopeAxisCache,
        RopeCache,
        RopeLayoutCache,
    )

    if isinstance(rope_cache, (tuple, list)) and len(rope_cache) == 2:
        return (rope_cache[0], -rope_cache[1])
    if not isinstance(rope_cache, RopeCache):
        return rope_cache

    neg_axes = tuple(
        RopeAxisCache(values=a.values, cos=a.cos, sin=-a.sin)
        for a in rope_cache.axes
    )
    neg_layouts = tuple(
        RopeLayoutCache(
            token_start=l.token_start,
            token_stop=l.token_stop,
            grid_sizes=l.grid_sizes,
            axis_cos=l.axis_cos,
            axis_sin=tuple(-s for s in l.axis_sin),
            axis_token_indices=l.axis_token_indices,
        )
        for l in rope_cache.layouts
    )
    return replace(rope_cache, axes=neg_axes, layouts=neg_layouts)


def move_rope_cache(rope_cache, device: torch.device | str):
    """Move all tensors inside a RopeCache (or cos/sin tuple) to `device`."""
    from models.ltx2.ltx_core.model.transformer.rope import (
        RopeAxisCache,
        RopeCache,
        RopeLayoutCache,
    )

    if rope_cache is None:
        return None
    if isinstance(rope_cache, (tuple, list)) and len(rope_cache) == 2:
        return (rope_cache[0].to(device), rope_cache[1].to(device))
    if not isinstance(rope_cache, RopeCache):
        return rope_cache

    axes = tuple(
        RopeAxisCache(
            values=a.values.to(device),
            cos=a.cos.to(device),
            sin=a.sin.to(device),
        )
        for a in rope_cache.axes
    )
    layouts = tuple(
        RopeLayoutCache(
            token_start=l.token_start,
            token_stop=l.token_stop,
            grid_sizes=l.grid_sizes,
            axis_cos=tuple(c.to(device) for c in l.axis_cos),
            axis_sin=tuple(s.to(device) for s in l.axis_sin),
            axis_token_indices=tuple(idx.to(device) for idx in l.axis_token_indices),
        )
        for l in rope_cache.layouts
    )
    return replace(rope_cache, axes=axes, layouts=layouts)


class _DiffRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, pe, rope_type):
        from models.ltx2.ltx_core.model.transformer.rope import apply_rotary_emb_inplace

        ctx.pe = pe
        ctx.rope_type = rope_type
        out = x.clone()
        apply_rotary_emb_inplace(out, pe, rope_type)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from models.ltx2.ltx_core.model.transformer.rope import apply_rotary_emb_inplace

        neg_pe = _negate_rope_cache(ctx.pe)
        gx = grad_out.clone()
        apply_rotary_emb_inplace(gx, neg_pe, ctx.rope_type)
        return gx, None, None


def apply_rope_diff(x: torch.Tensor, pe, rope_type) -> torch.Tensor:
    if pe is None:
        return x
    return _DiffRoPEFn.apply(x, pe, rope_type)


def _rms_norm_diff(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv_rms).to(orig_dtype)
    if weight is not None:
        y = y * weight.to(device=x.device, dtype=orig_dtype)
    return y


def _scale_shift_diff(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    if scale.shape[1] == x.shape[1]:
        return x * (1 + scale) + shift
    b, _, c = x.shape
    f = scale.shape[1]
    xr = x.reshape(b, f, -1, c)
    yr = xr * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
    return yr.reshape(b, -1, c)


def _gate_diff(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if gate.shape[1] == x.shape[1]:
        return x * gate
    b, _, c = x.shape
    f = gate.shape[1]
    return (x.reshape(b, f, -1, c) * gate.unsqueeze(2)).reshape(b, -1, c)


# ---------------------------------------------------------------------------
# 2. LoRA Adapter Layer (Training + Zero-Overhead Inference Overlay)
# ---------------------------------------------------------------------------

class LoRAAdapter(nn.Module):
    """Low-rank bf16 adapter: scale * B(A(x)), zero-initialized at B=0."""

    def __init__(self, in_features: int, out_features: int, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(x)) * self.scale


class DWDLoRAOverlay(nn.Module):
    """
    Wraps an existing LTX-2.5 QLinearInt8ConvRot (or nn.Linear) during inference.
    When `enabled` is False (calls 1..10), forwards straight through `self.base(x)`.
    When `enabled` is True (final DiT call), adds `self.lora(x)` in bf16.
    """

    def __init__(self, base_linear: nn.Module, lora: LoRAAdapter):
        super().__init__()
        self.base = base_linear
        self.lora = lora
        self.enabled: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            lora_dev = self.lora.lora_A.weight.device
            if lora_dev != x.device:
                self.lora.to(device=x.device, dtype=x.dtype)
            out = out + self.lora(x.to(self.lora.lora_A.weight.dtype)).to(out.dtype)
        return out


# ---------------------------------------------------------------------------
# 3. Out-of-place Differentiable Video Tail (blocks[44..47] + norm_out)
# ---------------------------------------------------------------------------

def _load_convrot_linear_bf16(sf, prefix: str, device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Load an INT8 ConvRot (or bf16) linear weight from safetensors and un-rotate to bf16."""
    from shared.qtypes.int8_convrot import _rotate_activation

    w_key = f"{prefix}.weight"
    b_key = f"{prefix}.bias"
    s_key = f"{prefix}.weight_scale"
    cq_key = f"{prefix}.comfy_quant"

    keys = set(sf.keys())
    w = sf.get_tensor(w_key).to(device)
    if w.dtype == torch.int8 and s_key in keys:
        scale = sf.get_tensor(s_key).to(device=device, dtype=torch.float32)
        w_bf16 = (w.to(torch.float32) * scale).to(torch.bfloat16)
        g = 0
        if cq_key in keys:
            raw = bytes(sf.get_tensor(cq_key).tolist()).decode("utf-8", errors="ignore")
            try:
                cfg = json.loads(raw)
                if cfg.get("convrot"):
                    g = int(cfg.get("convrot_groupsize", 256))
            except Exception:
                g = 256
        if g > 0:
            w_bf16 = _rotate_activation(w_bf16, g)
    else:
        w_bf16 = w.to(torch.bfloat16)

    bias = sf.get_tensor(b_key).to(device=device, dtype=torch.bfloat16) if b_key in keys else None
    return w_bf16.contiguous(), bias


class _FrozenLinear(nn.Module):
    """Frozen bf16 linear (buffers only, zero optimizer state) + optional trainable LoRA."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], lora: Optional[LoRAAdapter] = None):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        self.lora = lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.lora is not None:
            out = out + self.lora(x)
        return out


class _TrainableLTXAttention(nn.Module):
    """Out-of-place differentiable clone of LTX-2.5 Attention (video stream)."""

    def __init__(
        self,
        sf,
        prefix: str,
        heads: int,
        dim_head: int,
        rope_type,
        device: torch.device,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.rope_type = rope_type
        self.norm_eps = norm_eps
        keys = set(sf.keys())

        self.register_buffer(
            "q_norm_w", sf.get_tensor(f"{prefix}.q_norm.weight").to(device=device, dtype=torch.bfloat16), persistent=False
        )
        self.register_buffer(
            "k_norm_w", sf.get_tensor(f"{prefix}.k_norm.weight").to(device=device, dtype=torch.bfloat16), persistent=False
        )

        def _mk(sub: str, with_lora: bool):
            w, b = _load_convrot_linear_bf16(sf, f"{prefix}.{sub}", device)
            lora = LoRAAdapter(w.shape[1], w.shape[0], rank=lora_rank, alpha=lora_alpha).to(device=device, dtype=torch.bfloat16) if with_lora else None
            return _FrozenLinear(w, b, lora=lora)

        self.to_q = _mk("to_q", lora_rank > 0)
        self.to_k = _mk("to_k", lora_rank > 0)
        self.to_v = _mk("to_v", lora_rank > 0)
        self.to_out = _mk("to_out.0", lora_rank > 0)
        self.dim_head = int(self.to_q.weight.shape[0]) // int(self.heads)

        if f"{prefix}.to_gate_logits.weight" in keys:
            gw, gb = _load_convrot_linear_bf16(sf, f"{prefix}.to_gate_logits", device)
            self.to_gate_logits = _FrozenLinear(gw, gb, lora=None)
        else:
            self.to_gate_logits = None

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pe=None,
        k_pe=None,
    ) -> torch.Tensor:
        ctx_in = x if context is None else context
        q = self.to_q(x)
        k = self.to_k(ctx_in)
        v = self.to_v(ctx_in)

        q = _rms_norm_diff(q, self.q_norm_w, eps=self.norm_eps)
        k = _rms_norm_diff(k, self.k_norm_w, eps=self.norm_eps)

        if pe is not None:
            q = apply_rope_diff(q, pe, self.rope_type)
            k = apply_rope_diff(k, pe if k_pe is None else k_pe, self.rope_type)

        b = q.shape[0]
        q = q.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, -1, self.heads, self.dim_head).transpose(1, 2)

        attn_mask = mask
        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(1)
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask.unsqueeze(1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2)  # [B, N, H, D]

        if self.to_gate_logits is not None:
            gate_logits = self.to_gate_logits(x)
            gates = (2.0 * torch.sigmoid(gate_logits.float())).to(out.dtype)
            out = out * gates.unsqueeze(-1)

        out = out.reshape(b, -1, self.heads * self.dim_head)
        return self.to_out(out)


class _TrainableLTXVideoBlock(nn.Module):
    """Out-of-place differentiable video stream of one LTX-2.5 BasicAVTransformerBlock."""

    def __init__(
        self,
        sf,
        block_idx: int,
        device: torch.device,
        lora_rank: int = 32,
        lora_alpha: float = 32.0,
        rope_type=None,
    ):
        super().__init__()
        from models.ltx2.ltx_core.model.transformer.rope import LTXRopeType

        self.block_idx = int(block_idx)
        self.norm_eps = 1e-6
        self.rope_type = LTXRopeType.SPLIT if rope_type is None else rope_type
        prefix = f"model.diffusion_model.transformer_blocks.{block_idx}"
        keys = set(sf.keys())

        self.attn1 = _TrainableLTXAttention(
            sf, f"{prefix}.attn1", heads=32, dim_head=128, rope_type=self.rope_type,
            device=device, lora_rank=lora_rank, lora_alpha=lora_alpha,
        )
        self.attn2 = _TrainableLTXAttention(
            sf, f"{prefix}.attn2", heads=32, dim_head=128, rope_type=self.rope_type,
            device=device, lora_rank=0,
        )
        self.has_a2v = f"{prefix}.audio_to_video_attn.to_q.weight" in keys
        if self.has_a2v:
            self.audio_to_video_attn = _TrainableLTXAttention(
                sf, f"{prefix}.audio_to_video_attn", heads=32, dim_head=128, rope_type=self.rope_type,
                device=device, lora_rank=0,
            )
            self.register_buffer(
                "scale_shift_table_a2v_ca_video",
                sf.get_tensor(f"{prefix}.scale_shift_table_a2v_ca_video").to(device=device, dtype=torch.bfloat16),
                persistent=False,
            )
            self.register_buffer(
                "scale_shift_table_a2v_ca_audio",
                sf.get_tensor(f"{prefix}.scale_shift_table_a2v_ca_audio").to(device=device, dtype=torch.bfloat16),
                persistent=False,
            )

        ff0_w, ff0_b = _load_convrot_linear_bf16(sf, f"{prefix}.ff.net.0.proj", device)
        ff2_w, ff2_b = _load_convrot_linear_bf16(sf, f"{prefix}.ff.net.2", device)
        self.ff0 = _FrozenLinear(
            ff0_w, ff0_b,
            lora=LoRAAdapter(ff0_w.shape[1], ff0_w.shape[0], rank=lora_rank, alpha=lora_alpha).to(device=device, dtype=torch.bfloat16),
        )
        self.ff2 = _FrozenLinear(
            ff2_w, ff2_b,
            lora=LoRAAdapter(ff2_w.shape[1], ff2_w.shape[0], rank=lora_rank, alpha=lora_alpha).to(device=device, dtype=torch.bfloat16),
        )

        self.register_buffer(
            "scale_shift_table",
            sf.get_tensor(f"{prefix}.scale_shift_table").to(device=device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.cross_attention_adaln = f"{prefix}.prompt_scale_shift_table" in keys
        if self.cross_attention_adaln:
            self.register_buffer(
                "prompt_scale_shift_table",
                sf.get_tensor(f"{prefix}.prompt_scale_shift_table").to(device=device, dtype=torch.bfloat16),
                persistent=False,
            )
        else:
            self.prompt_scale_shift_table = None

    def _get_ada(self, table: torch.Tensor, b: int, timestep: torch.Tensor, sl: slice):
        n = table.shape[0]
        vals = (
            table[sl].unsqueeze(0).unsqueeze(0).to(device=timestep.device, dtype=timestep.dtype)
            + timestep.reshape(b, timestep.shape[1], n, -1)[:, :, sl, :]
        ).unbind(dim=2)
        return vals

    def forward(
        self,
        vx: torch.Tensor,
        v_timesteps: torch.Tensor,
        v_context: torch.Tensor,
        v_context_mask: Optional[torch.Tensor],
        v_prompt_timestep: Optional[torch.Tensor],
        v_pe,
        ax_pre: Optional[torch.Tensor] = None,
        v_cross_pe=None,
        a_cross_pe=None,
        v_cross_ss_ts: Optional[torch.Tensor] = None,
        v_cross_gate_ts: Optional[torch.Tensor] = None,
        a_cross_ss_ts: Optional[torch.Tensor] = None,
        a_cross_gate_ts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = vx.shape[0]
        # 1. Self-attention (with trainable LoRA)
        vshift_msa, vscale_msa, vgate_msa = self._get_ada(self.scale_shift_table, b, v_timesteps, slice(0, 3))
        norm_vx = _scale_shift_diff(
            _rms_norm_diff(vx, eps=self.norm_eps),
            vscale_msa.to(vx.dtype),
            vshift_msa.to(vx.dtype),
        )
        attn1_out = self.attn1(norm_vx, context=None, pe=v_pe)
        vx = vx + _gate_diff(attn1_out, vgate_msa.to(vx.dtype))

        # 2. Text cross-attention (frozen)
        if self.cross_attention_adaln and v_prompt_timestep is not None:
            q_shift, q_scale, q_gate = self._get_ada(self.scale_shift_table, b, v_timesteps, slice(6, 9))
            shift_kv, scale_kv = (
                self.prompt_scale_shift_table[None, None].to(device=vx.device, dtype=vx.dtype)
                + v_prompt_timestep.reshape(b, v_prompt_timestep.shape[1], 2, -1).to(vx.dtype)
            ).unbind(dim=2)
            ctx_mod = _scale_shift_diff(v_context, scale_kv, shift_kv)
            q_in = _scale_shift_diff(
                _rms_norm_diff(vx, eps=self.norm_eps),
                q_scale.squeeze(2).to(vx.dtype),
                q_shift.squeeze(2).to(vx.dtype),
            )
            attn2_out = self.attn2(q_in, context=ctx_mod, mask=v_context_mask)
            vx = vx + _gate_diff(attn2_out, q_gate.squeeze(2).to(vx.dtype))
        else:
            attn2_out = self.attn2(_rms_norm_diff(vx, eps=self.norm_eps), context=v_context, mask=v_context_mask)
            vx = vx + attn2_out

        # 3. Audio-to-video cross-attention (frozen, using captured ax_pre)
        if self.has_a2v and ax_pre is not None and v_cross_ss_ts is not None and a_cross_ss_ts is not None:
            vx_n3 = _rms_norm_diff(vx, eps=self.norm_eps)
            ax_n3 = _rms_norm_diff(ax_pre, eps=self.norm_eps)

            v_ss = [t.squeeze(2).to(vx.dtype) for t in self._get_ada(self.scale_shift_table_a2v_ca_video[:4], b, v_cross_ss_ts, slice(None))]
            v_g = [t.squeeze(2).to(vx.dtype) for t in self._get_ada(self.scale_shift_table_a2v_ca_video[4:], b, v_cross_gate_ts, slice(None))][0]
            a_ss = [t.squeeze(2).to(ax_pre.dtype) for t in self._get_ada(self.scale_shift_table_a2v_ca_audio[:4], b, a_cross_ss_ts, slice(None))]

            vx_sc = _scale_shift_diff(vx_n3, v_ss[0], v_ss[1])
            ax_sc = _scale_shift_diff(ax_n3, a_ss[0], a_ss[1])
            a2v_out = self.audio_to_video_attn(vx_sc, context=ax_sc, pe=v_cross_pe, k_pe=a_cross_pe)
            vx = vx + _gate_diff(a2v_out, v_g)

        # 4. Feed-Forward (with trainable LoRA)
        vshift_mlp, vscale_mlp, vgate_mlp = self._get_ada(self.scale_shift_table, b, v_timesteps, slice(3, 6))
        vx_ff = _scale_shift_diff(
            _rms_norm_diff(vx, eps=self.norm_eps),
            vscale_mlp.to(vx.dtype),
            vshift_mlp.to(vx.dtype),
        )
        ff_h = F.gelu(self.ff0(vx_ff), approximate="tanh")
        ff_out = self.ff2(ff_h)
        vx = vx + _gate_diff(ff_out, vgate_mlp.to(vx.dtype))
        return vx


class Phase1DiTTail(nn.Module):
    """
    Trainable tail of LTX-2.5 DiT: blocks[44..47] (frozen bf16 base + trainable LoRA)
    + norm_out + scale_shift_table (+ trainable delta) + frozen proj_out (for anchoring).
    """

    def __init__(
        self,
        ckpt_path: Path = LTX25_DISTILLED_CKPT,
        block_indices: Sequence[int] = PHASE1_BLOCK_INDICES,
        lora_rank: int = 32,
        lora_alpha: float = 32.0,
        device: str | torch.device = "cuda",
        use_checkpointing: bool = True,
    ):
        super().__init__()
        self.block_indices = tuple(int(i) for i in block_indices)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.use_checkpointing = bool(use_checkpointing)
        dev = torch.device(device)

        with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
            self.blocks = nn.ModuleList([
                _TrainableLTXVideoBlock(
                    sf, idx, device=dev, lora_rank=lora_rank, lora_alpha=lora_alpha
                )
                for idx in self.block_indices
            ])
            self.register_buffer(
                "out_scale_shift_table",
                sf.get_tensor("model.diffusion_model.scale_shift_table").to(device=dev, dtype=torch.bfloat16),
                persistent=False,
            )
            pw, pb = _load_convrot_linear_bf16(sf, "model.diffusion_model.proj_out", dev)
            self.proj_out = _FrozenLinear(pw, pb, lora=None)

        # Tiny trainable output modulation delta (zero-init)
        self.out_ss_delta = nn.Parameter(torch.zeros(2, 4096, device=dev, dtype=torch.bfloat16))
        self.norm_out = nn.LayerNorm(4096, elementwise_affine=False, eps=1e-6)

    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def export_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export only the compact LoRA + out_ss_delta weights (~19 MB)."""
        sd: Dict[str, torch.Tensor] = {}
        for blk in self.blocks:
            bidx = blk.block_idx
            mapping = {
                "attn1.to_q": blk.attn1.to_q.lora,
                "attn1.to_k": blk.attn1.to_k.lora,
                "attn1.to_v": blk.attn1.to_v.lora,
                "attn1.to_out.0": blk.attn1.to_out.lora,
                "ff.net.0.proj": blk.ff0.lora,
                "ff.net.2": blk.ff2.lora,
            }
            for name, mod in mapping.items():
                sd[f"lora.blocks.{bidx}.{name}.lora_A.weight"] = mod.lora_A.weight.detach().to(torch.bfloat16).cpu()
                sd[f"lora.blocks.{bidx}.{name}.lora_B.weight"] = mod.lora_B.weight.detach().to(torch.bfloat16).cpu()
        sd["lora.out_ss_delta"] = self.out_ss_delta.detach().to(torch.bfloat16).cpu()
        return sd

    def load_lora_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        dev = self.out_ss_delta.device
        for blk in self.blocks:
            bidx = blk.block_idx
            mapping = {
                "attn1.to_q": blk.attn1.to_q.lora,
                "attn1.to_k": blk.attn1.to_k.lora,
                "attn1.to_v": blk.attn1.to_v.lora,
                "attn1.to_out.0": blk.attn1.to_out.lora,
                "ff.net.0.proj": blk.ff0.lora,
                "ff.net.2": blk.ff2.lora,
            }
            for name, mod in mapping.items():
                ka = f"lora.blocks.{bidx}.{name}.lora_A.weight"
                kb = f"lora.blocks.{bidx}.{name}.lora_B.weight"
                if ka in sd and kb in sd:
                    mod.lora_A.weight.data.copy_(sd[ka].to(device=dev, dtype=mod.lora_A.weight.dtype))
                    mod.lora_B.weight.data.copy_(sd[kb].to(device=dev, dtype=mod.lora_B.weight.dtype))
        if "lora.out_ss_delta" in sd:
            self.out_ss_delta.data.copy_(sd["lora.out_ss_delta"].to(device=dev, dtype=self.out_ss_delta.dtype))

    def forward(self, sample: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run blocks[44..47] + norm_out + scale_shift on cached block-44 entry sample.
        Returns:
          h_lora: [1, N, 4096] (direct input to Pure DWD Head!)
          v_pred: [1, N, 128]  (for Trajectory Anchoring loss)
        """
        dev = self.out_ss_delta.device
        vx = sample["vx_in"].to(device=dev, dtype=torch.bfloat16)
        v_ts = sample["v_timesteps"].to(device=dev, dtype=torch.bfloat16)
        v_ctx = sample["v_context"].to(device=dev, dtype=torch.bfloat16)
        v_cmask = sample.get("v_context_mask")
        if v_cmask is not None:
            v_cmask = v_cmask.to(device=dev)
        v_pts = sample.get("v_prompt_timestep")
        if v_pts is not None:
            v_pts = v_pts.to(device=dev, dtype=torch.bfloat16)
        v_emb_ts = sample["v_embedded_timestep"].to(device=dev, dtype=torch.bfloat16)
        v_pe = move_rope_cache(sample["v_pe"], dev)
        v_cross_pe = move_rope_cache(sample.get("v_cross_pe"), dev)
        a_cross_pe = move_rope_cache(sample.get("a_cross_pe"), dev)

        v_css = sample.get("v_cross_ss_ts")
        v_cg = sample.get("v_cross_gate_ts")
        a_css = sample.get("a_cross_ss_ts")
        a_cg = sample.get("a_cross_gate_ts")
        if v_css is not None:
            v_css = v_css.to(device=dev, dtype=torch.bfloat16)
        if v_cg is not None:
            v_cg = v_cg.to(device=dev, dtype=torch.bfloat16)
        if a_css is not None:
            a_css = a_css.to(device=dev, dtype=torch.bfloat16)
        if a_cg is not None:
            a_cg = a_cg.to(device=dev, dtype=torch.bfloat16)

        ax_pre_list = sample.get("ax_pre_list") or [None] * len(self.blocks)

        for i, blk in enumerate(self.blocks):
            ax_i = ax_pre_list[i]
            if ax_i is not None:
                ax_i = ax_i.to(device=dev, dtype=torch.bfloat16)
            if self.use_checkpointing and self.training:
                def _run_blk(x_in, _blk=blk, _ax=ax_i):
                    return _blk(
                        x_in, v_ts, v_ctx, v_cmask, v_pts, v_pe,
                        ax_pre=_ax, v_cross_pe=v_cross_pe, a_cross_pe=a_cross_pe,
                        v_cross_ss_ts=v_css, v_cross_gate_ts=v_cg,
                        a_cross_ss_ts=a_css, a_cross_gate_ts=a_cg,
                    )
                vx = torch.utils.checkpoint.checkpoint(_run_blk, vx, use_reentrant=False)
            else:
                vx = blk(
                    vx, v_ts, v_ctx, v_cmask, v_pts, v_pe,
                    ax_pre=ax_i, v_cross_pe=v_cross_pe, a_cross_pe=a_cross_pe,
                    v_cross_ss_ts=v_css, v_cross_gate_ts=v_cg,
                    a_cross_ss_ts=a_css, a_cross_gate_ts=a_cg,
                )

        ss_table = self.out_scale_shift_table + self.out_ss_delta
        ss_vals = ss_table[None, None].to(vx.dtype) + v_emb_ts[:, :, None]
        shift, scale = ss_vals[:, :, 0], ss_vals[:, :, 1]
        h_lora = _scale_shift_diff(self.norm_out(vx), scale, shift)
        v_pred = self.proj_out(h_lora)
        return h_lora, v_pred


# ---------------------------------------------------------------------------
# 4. 100% PURE DWD Head (ZERO VAE Decoder, ZERO TAELTX2.3!)
# ---------------------------------------------------------------------------

class _CausalConv3d(nn.Module):
    """Causal temporal + symmetric spatial 3D convolution (preserves F)."""

    def __init__(self, in_ch: int, out_ch: int, kt: int = 3, ks: int = 3):
        super().__init__()
        self.pad_t = kt - 1
        self.pad_s = ks // 2
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=(kt, ks, ks), padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_t > 0 or self.pad_s > 0:
            x = F.pad(x, (self.pad_s, self.pad_s, self.pad_s, self.pad_s, self.pad_t, 0), mode="replicate")
        return self.conv(x)


class _ResBlock3D(nn.Module):
    def __init__(self, ch: int, groups: int = 16):
        super().__init__()
        g = min(groups, ch)
        while ch % g != 0:
            g -= 1
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = _CausalConv3d(ch, ch, kt=3, ks=3)
        self.norm2 = nn.GroupNorm(g, ch)
        self.conv2 = _CausalConv3d(ch, ch, kt=3, ks=3)
        nn.init.zeros_(self.conv2.conv.weight)
        nn.init.zeros_(self.conv2.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _ResBlock2D(nn.Module):
    def __init__(self, ch: int, groups: int = 16):
        super().__init__()
        g = min(groups, ch)
        while ch % g != 0:
            g -= 1
        self.norm1 = nn.GroupNorm(g, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _CausalTemporalSpatialUp3D(nn.Module):
    """
    Checkerboard-free, residual-skip causal temporal ×2 + spatial ×2 upsampler.
    Input:  [B, C_in, T, H, W]
    Output: [B, C_out, 2*T - 1, 2*H, 2*W]  (4->7->13->25, 16->31->61->121)
    Includes GroupNorm + residual skip so gradients never vanish!
    """

    def __init__(self, in_ch: int, out_ch: int, groups: int = 16):
        super().__init__()
        g_in = min(groups, in_ch)
        while in_ch % g_in != 0:
            g_in -= 1
        g_out = min(groups, out_ch)
        while out_ch % g_out != 0:
            g_out -= 1
        self.norm_in = nn.GroupNorm(g_in, in_ch)
        self.t_expand = _CausalConv3d(in_ch, out_ch * 2, kt=3, ks=3)
        self.norm_mid = nn.GroupNorm(g_out, out_ch)
        self.s_conv = _CausalConv3d(out_ch, out_ch, kt=3, ks=3)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c_in, t, h, w = x.shape
        t_out = 2 * t - 1
        # Spatial upsample 2× (bilinear on each frame, zero checkerboard!)
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c_in, h, w)
        x2d = F.interpolate(x2d, scale_factor=2.0, mode="bilinear", align_corners=False)
        x_up = x2d.reshape(b, t, c_in, h * 2, w * 2).permute(0, 2, 1, 3, 4)

        # Clean residual skip path (trilinear temporal+spatial) for unimpeded gradient flow
        skip = F.interpolate(self.skip(x), size=(t_out, h * 2, w * 2), mode="trilinear", align_corners=False)

        y = self.t_expand(F.silu(self.norm_in(x_up)))  # [B, 2*C_out, T, 2H, 2W]
        c_out = y.shape[1] // 2
        y = y.view(b, 2, c_out, t, h * 2, w * 2).permute(0, 2, 3, 1, 4, 5).reshape(b, c_out, t * 2, h * 2, w * 2)
        y = y[:, :, 1:, :, :]  # exact causal T -> 2*T - 1
        y = self.s_conv(F.silu(self.norm_mid(y)))
        return skip + y


class _UpBlock2D(nn.Module):
    """Bilinear 2x spatial upsampler with GroupNorm + residual skip + 2x ResBlock2D."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g_in = min(groups, in_ch)
        while in_ch % g_in != 0:
            g_in -= 1
        self.norm = nn.GroupNorm(g_in, in_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1)
        self.res1 = _ResBlock2D(out_ch, groups=groups)
        self.res2 = _ResBlock2D(out_ch, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.skip(x_up) + self.conv(F.silu(self.norm(x_up)))
        return self.res2(self.res1(h))


class LTXDWDPureHead(nn.Module):
    """
    100% Pure DWD Decoder Head (ZERO VAE Decoder, ZERO TAELTX2.3!).
    Takes DiT hidden tokens h_lora [B, F'*H'*W', 4096] + DiT X0Model denoised
    token output z0 [B, 128, F', H', W'] and reconstructs RGB [B, 3, F, H, W] in [-1, 1]:
      - 384-param linear base skip `z0 -> RGB` (instant macro-color alignment at step 0!)
      - Residual skip + GroupNorm across EVERY upsampling stage (zero vanishing gradients!)
      - Progressive 3D->2D bilinear+conv pyramid (~11.5M params, fast & zero checkerboard!)
    """

    def __init__(self, hidden_dim: int = 4096, latent_dim: int = 128):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)

        # Tiny 384-param linear RGB skip from X0Model denoised latent (zero VAE!)
        self.z_rgb_skip = nn.Conv3d(latent_dim, 3, kernel_size=1)

        # Separate normalized stems for z0 (clean X0 signal) and h_lora (4096-d DiT features)
        self.z_proj = nn.Sequential(
            nn.Conv3d(latent_dim, 192, kernel_size=3, padding=1),
            nn.GroupNorm(16, 192),
            nn.SiLU(),
        )
        self.h_norm = nn.GroupNorm(32, hidden_dim)
        self.h_proj = nn.Sequential(
            nn.Conv3d(hidden_dim, 192, kernel_size=1),
            nn.GroupNorm(16, 192),
            nn.SiLU(),
        )
        # Fused stem at 1/32 spatial, 1/8 temporal
        self.stem = nn.Sequential(
            nn.Conv3d(384, 256, kernel_size=3, padding=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            _ResBlock3D(256, groups=16),
        )
        # Stage 1: 1/32 -> 1/16 spatial, 1/8 -> 1/4 temporal
        self.up1 = _CausalTemporalSpatialUp3D(256, 192, groups=16)
        self.res1 = _ResBlock3D(192, groups=16)

        # Stage 2: 1/16 -> 1/8 spatial, 1/4 -> 1/2 temporal
        self.up2 = _CausalTemporalSpatialUp3D(192, 128, groups=16)
        self.res2 = _ResBlock3D(128, groups=16)

        # Stage 3: 1/8 -> 1/4 spatial, 1/2 -> 1/1 temporal (exact F = 8*(F'-1)+1!)
        self.up3 = _CausalTemporalSpatialUp3D(128, 96, groups=16)
        self.res3 = nn.Sequential(_ResBlock2D(96, groups=16), _ResBlock2D(96, groups=16))

        # Stage 4: 1/4 -> 1/2 spatial (2D per-frame, residual skip)
        self.up4 = _UpBlock2D(96, 64, groups=8)

        # Stage 5: 1/2 -> 1/1 full res (2D per-frame, residual skip)
        self.up5 = _UpBlock2D(64, 32, groups=8)
        self.out_norm = nn.GroupNorm(8, 32)
        self.out_conv = nn.Conv2d(32, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _decode_2d_frames(self, x2d: torch.Tensor) -> torch.Tensor:
        x2d = self.res3(x2d)
        x2d = self.up4(x2d)
        x2d = self.up5(x2d)
        return self.out_conv(F.silu(self.out_norm(x2d)))

    def forward_grid(
        self,
        h_grid: torch.Tensor,
        z_grid: Optional[torch.Tensor] = None,
        frame_indices: Optional[torch.Tensor] = None,
        frame_microbatch: int = 4,
    ) -> torch.Tensor:
        """
        h_grid: [B, 4096, F', H', W'], z_grid: [B, 128, F', H', W']
        -> RGB [B, 3, F_out, 32*H', 32*W'] in [-1, 1].
        """
        b, _, f_lat, h_lat, w_lat = h_grid.shape
        if z_grid is None:
            z_grid = h_grid.new_zeros((b, self.latent_dim, f_lat, h_lat, w_lat))
        fh = self.h_proj(self.h_norm(h_grid))
        fz = self.z_proj(z_grid)
        x = self.stem(torch.cat([fz, fh], dim=1))
        x = self.res1(self.up1(x))
        x = self.res2(self.up2(x))
        x = self.up3(x)  # [B, 96, F, 8*H', 8*W']

        full_f = x.shape[2]
        out_h, out_w = h_lat * 32, w_lat * 32
        base_rgb = F.interpolate(self.z_rgb_skip(z_grid), size=(full_f, out_h, out_w), mode="trilinear", align_corners=False)

        if frame_indices is not None:
            idx = frame_indices.to(x.device)
            x = x.index_select(2, idx)
            base_rgb = base_rgb.index_select(2, idx)

        b, c, f, h4, w4 = x.shape
        x2d_all = x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h4, w4)

        if self.training:
            if b * f <= frame_microbatch:
                delta_flat = self._decode_2d_frames(x2d_all)
            else:
                outs = []
                for s in range(0, b * f, frame_microbatch):
                    chunk = x2d_all[s : s + frame_microbatch]
                    outs.append(torch.utils.checkpoint.checkpoint(self._decode_2d_frames, chunk, use_reentrant=False))
                delta_flat = torch.cat(outs, dim=0)
        else:
            outs = []
            for s in range(0, b * f, frame_microbatch):
                outs.append(self._decode_2d_frames(x2d_all[s : s + frame_microbatch]))
            delta_flat = torch.cat(outs, dim=0)

        delta_rgb = delta_flat.reshape(b, f, 3, out_h, out_w).permute(0, 2, 1, 3, 4).contiguous()
        return torch.tanh(base_rgb + delta_rgb)

    def forward(
        self,
        h_tokens: torch.Tensor,
        f_lat: int,
        h_lat: int,
        w_lat: int,
        z_grid: Optional[torch.Tensor] = None,
        frame_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """h_tokens: [B, F'*H'*W', 4096], z_grid: [B, 128, F', H', W'] -> RGB [B, 3, F_out, H, W]."""
        b, n, c = h_tokens.shape
        h_grid = h_tokens.view(b, f_lat, h_lat, w_lat, c).permute(0, 4, 1, 2, 3).contiguous()
        return self.forward_grid(h_grid, z_grid=z_grid, frame_indices=frame_indices)

    @torch.no_grad()
    def decode_chunked(
        self,
        h_tokens: torch.Tensor,
        f_lat: int,
        h_lat: int,
        w_lat: int,
        z_grid: Optional[torch.Tensor] = None,
        chunk_f_lat: int = 3,
        overlap_f_lat: int = 1,
        target_num_frames: Optional[int] = None,
        progress_cb=None,
    ) -> torch.Tensor:
        """
        Low-VRAM (<2.5 GB) streaming decode for 5s @ 720p/900p/1080p directly from (h_tokens, z_grid)!
        Returns CPU float32 [1, 3, F, H, W] in [-1, 1].
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        b, _, c = h_tokens.shape
        h_grid_cpu = h_tokens.detach().cpu().view(b, f_lat, h_lat, w_lat, c).permute(0, 4, 1, 2, 3).contiguous()
        z_grid_cpu = z_grid.detach().cpu() if z_grid is not None else None

        total_f = 8 * (f_lat - 1) + 1
        out_h, out_w = h_lat * 32, w_lat * 32
        if f_lat <= chunk_f_lat:
            z_in = z_grid_cpu.to(device=device, dtype=dtype) if z_grid_cpu is not None else None
            rgb = self.forward_grid(h_grid_cpu.to(device=device, dtype=dtype), z_grid=z_in).float().cpu()
            return rgb[:, :, :target_num_frames] if target_num_frames is not None else rgb

        accum = torch.zeros((b, 3, total_f, out_h, out_w), dtype=torch.float32, device="cpu")
        weight = torch.zeros((1, 1, total_f, 1, 1), dtype=torch.float32, device="cpu")
        step = max(1, chunk_f_lat - overlap_f_lat)
        starts = list(range(0, f_lat, step))
        if starts[-1] + chunk_f_lat < f_lat:
            starts.append(f_lat - chunk_f_lat)

        for idx, s in enumerate(starts):
            if progress_cb is not None:
                progress_cb(idx + 1, len(starts))
            e = min(f_lat, s + chunk_f_lat)
            if e - s < 2 and s > 0:
                s = max(0, e - 2)
            sub_h = h_grid_cpu[:, :, s:e].to(device=device, dtype=dtype)
            sub_z = z_grid_cpu[:, :, s:e].to(device=device, dtype=dtype) if z_grid_cpu is not None else None
            sub_rgb = self.forward_grid(sub_h, z_grid=sub_z).float().cpu()
            sub_f = sub_rgb.shape[2]  # 8*(e-s-1)+1

            dst_start = s * 8
            dst_end = min(total_f, dst_start + sub_f)
            valid = dst_end - dst_start

            w_chunk = torch.ones((1, 1, valid, 1, 1), dtype=torch.float32, device="cpu")
            if idx > 0:
                fade = min(8, valid)
                w_chunk[:, :, :fade] = torch.linspace(0.05, 1.0, fade, device="cpu").view(1, 1, fade, 1, 1)
            if e < f_lat:
                fade = min(8, valid)
                w_chunk[:, :, -fade:] = torch.linspace(1.0, 0.05, fade, device="cpu").view(1, 1, fade, 1, 1)

            accum[:, :, dst_start:dst_end] += sub_rgb[:, :, :valid] * w_chunk
            weight[:, :, dst_start:dst_end] += w_chunk

        out = accum / weight.clamp_min(1e-6)
        if target_num_frames is not None:
            out = out[:, :, :target_num_frames]
        return out


# ---------------------------------------------------------------------------
# 5. Capture Hook (block-44 inputs) & Runtime LoRA Attachment
# ---------------------------------------------------------------------------

def attach_phase1_block_capture(ltx_model: nn.Module, start_block: int = PHASE1_START_BLOCK) -> Dict[str, Any]:
    """
    Attach pre-hooks on `transformer_blocks[start_block..47]` so on the final DiT call
    we capture the exact tensors entering block 44 (and ax_pre for 44..47) to CPU!
    """
    target = getattr(ltx_model, "velocity_model", ltx_model)
    state: Dict[str, Any] = getattr(target, "_dwd_p1_capture", None)
    if state is not None:
        return state

    state = {"enabled": False, "start_block": int(start_block), "latest": None, "ax_pre": {}}
    handles = []

    def _make_pre_hook(bidx: int):
        def _pre_hook(module, args, kwargs):
            if not state["enabled"]:
                return
            video = kwargs.get("video") if "video" in kwargs else (args[0] if len(args) > 0 else None)
            audio = kwargs.get("audio") if "audio" in kwargs else (args[1] if len(args) > 1 else None)
            if video is None:
                return
            if bidx == state["start_block"]:
                state["ax_pre"] = {}
                state["raw_video_44"] = _move_targs(video, "cpu")
                state["raw_audio_44"] = _move_targs(audio, "cpu") if audio is not None else None
                state["latest"] = {
                    "vx_in": video.x.detach().to(device="cpu", dtype=torch.bfloat16),
                    "v_timesteps": video.timesteps.detach().to(device="cpu", dtype=torch.bfloat16),
                    "v_context": video.context.detach().to(device="cpu", dtype=torch.bfloat16),
                    "v_context_mask": video.context_mask.detach().cpu() if video.context_mask is not None else None,
                    "v_prompt_timestep": video.prompt_timestep.detach().to(device="cpu", dtype=torch.bfloat16) if video.prompt_timestep is not None else None,
                    "v_embedded_timestep": video.embedded_timestep.detach().to(device="cpu", dtype=torch.bfloat16),
                    "v_pe": move_rope_cache(video.positional_embeddings, "cpu"),
                    "v_cross_pe": move_rope_cache(video.cross_positional_embeddings, "cpu"),
                    "v_cross_ss_ts": video.cross_scale_shift_timestep.detach().to(device="cpu", dtype=torch.bfloat16) if video.cross_scale_shift_timestep is not None else None,
                    "v_cross_gate_ts": video.cross_gate_timestep.detach().to(device="cpu", dtype=torch.bfloat16) if video.cross_gate_timestep is not None else None,
                    "a_cross_pe": move_rope_cache(audio.cross_positional_embeddings, "cpu") if audio is not None else None,
                    "a_cross_ss_ts": audio.cross_scale_shift_timestep.detach().to(device="cpu", dtype=torch.bfloat16) if (audio is not None and audio.cross_scale_shift_timestep is not None) else None,
                    "a_cross_gate_ts": audio.cross_gate_timestep.detach().to(device="cpu", dtype=torch.bfloat16) if (audio is not None and audio.cross_gate_timestep is not None) else None,
                }
            if audio is not None and audio.x is not None and audio.x.numel() > 0:
                state["ax_pre"][bidx] = audio.x.detach().to(device="cpu", dtype=torch.bfloat16)
        return _pre_hook

    for bidx in range(start_block, start_block + PHASE1_NUM_BLOCKS):
        h = target.transformer_blocks[bidx].register_forward_pre_hook(_make_pre_hook(bidx), with_kwargs=True)
        handles.append(h)

    state["handles"] = handles
    target._dwd_p1_capture = state
    return state


def finalize_phase1_capture(ltx_model: nn.Module) -> Optional[Dict[str, Any]]:
    target = getattr(ltx_model, "velocity_model", ltx_model)
    state = getattr(target, "_dwd_p1_capture", None)
    if not state or not state.get("latest"):
        return None
    sample = dict(state["latest"])
    sb = state["start_block"]
    sample["ax_pre_list"] = [state["ax_pre"].get(i) for i in range(sb, sb + PHASE1_NUM_BLOCKS)]
    return sample


def set_phase1_capture_enabled(ltx_model: nn.Module, enabled: bool, clear: bool = False) -> None:
    target = getattr(ltx_model, "velocity_model", ltx_model)
    state = getattr(target, "_dwd_p1_capture", None)
    if state is not None:
        state["enabled"] = bool(enabled)
        if clear:
            state["latest"] = None
            state["ax_pre"] = {}
            state["raw_video_44"] = None
            state["raw_audio_44"] = None


def _move_targs(targs, device: str | torch.device):
    if targs is None:
        return None
    def _mv(t):
        if t is None:
            return None
        return t.detach().clone().to(device)
    return replace(
        targs,
        x=_mv(targs.x),
        context=_mv(targs.context),
        context_mask=_mv(targs.context_mask),
        timesteps=_mv(targs.timesteps),
        embedded_timestep=_mv(targs.embedded_timestep),
        positional_embeddings=move_rope_cache(targs.positional_embeddings, device),
        cross_positional_embeddings=move_rope_cache(targs.cross_positional_embeddings, device),
        cross_scale_shift_timestep=_mv(targs.cross_scale_shift_timestep),
        cross_gate_timestep=_mv(targs.cross_gate_timestep),
        prompt_timestep=_mv(targs.prompt_timestep),
        self_attention_mask=_mv(targs.self_attention_mask),
    )


@torch.no_grad()
def replay_phase1_lora_tail_live(ltx_model: nn.Module, device: str | torch.device = "cuda") -> Optional[torch.Tensor]:
    """
    Replay blocks[44..47] + norm_out + scale_shift on the live LTXModel with Phase-1 LoRA
    turned ON, using the CPU snapshot captured right before block 44 during call 11.
    Allows `ab_compare` to keep Native VAE 100% untouched while evaluating exact LoRA h_lora!
    """
    target = getattr(ltx_model, "velocity_model", ltx_model)
    state = getattr(target, "_dwd_p1_capture", None)
    if not state or state.get("raw_video_44") is None:
        return None
    v_args = _move_targs(state["raw_video_44"], device)
    a_args = _move_targs(state["raw_audio_44"], device) if state.get("raw_audio_44") is not None else None
    sb = int(state["start_block"])

    set_phase1_lora_active(ltx_model, True)
    try:
        for bidx in range(sb, sb + PHASE1_NUM_BLOCKS):
            v_args, a_args = target.transformer_blocks[bidx](video=v_args, audio=a_args, perturbations=None)
        ss_table = target.scale_shift_table.to(device=v_args.x.device, dtype=v_args.x.dtype)
        ss_vals = ss_table[None, None] + v_args.embedded_timestep[:, :, None]
        shift, scale = ss_vals[:, :, 0], ss_vals[:, :, 1]
        h_lora = _scale_shift_diff(target.norm_out(v_args.x), scale, shift)
        return h_lora.detach().cpu().to(torch.bfloat16)
    finally:
        set_phase1_lora_active(ltx_model, False)


def attach_phase1_lora_to_ltx(
    ltx_model: nn.Module,
    ckpt_path: str | Path,
) -> Dict[str, Any]:
    """
    Attach trained Phase-1 LoRA overlays to LTX-2.5 blocks[44..47] + out_ss_delta
    for inference. LoRA starts DISABLED and is toggled ON strictly for the final DiT call!
    """
    target = getattr(ltx_model, "velocity_model", ltx_model)
    sd = load_file(str(ckpt_path), device="cpu")
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})

    rank = int(meta.get("lora_rank", 32))
    alpha = float(meta.get("lora_alpha", 32.0))
    overlays: List[DWDLoRAOverlay] = []

    def _get_parent_and_attr(root: nn.Module, path: str):
        parts = path.split(".")
        cur = root
        for p in parts[:-1]:
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
        return cur, parts[-1]

    for bidx in PHASE1_BLOCK_INDICES:
        blk = target.transformer_blocks[bidx]
        for tname in PHASE1_LORA_TARGETS:
            ka = f"lora.blocks.{bidx}.{tname}.lora_A.weight"
            kb = f"lora.blocks.{bidx}.{tname}.lora_B.weight"
            if ka not in sd or kb not in sd:
                continue
            parent, attr = _get_parent_and_attr(blk, tname)
            existing = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
            base_mod = existing.base if isinstance(existing, DWDLoRAOverlay) else existing
            wA, wB = sd[ka], sd[kb]
            lora = LoRAAdapter(wA.shape[1], wB.shape[0], rank=rank, alpha=alpha).to(torch.bfloat16)
            lora.lora_A.weight.data.copy_(wA.to(torch.bfloat16))
            lora.lora_B.weight.data.copy_(wB.to(torch.bfloat16))
            ov = DWDLoRAOverlay(base_mod, lora)
            if attr.isdigit():
                parent[int(attr)] = ov
            else:
                setattr(parent, attr, ov)
            overlays.append(ov)

    out_ss_delta = sd.get("lora.out_ss_delta")
    ctrl = {
        "overlays": overlays,
        "out_ss_delta": out_ss_delta.to(torch.bfloat16) if out_ss_delta is not None else None,
        "enabled": False,
        "meta": meta,
        "ckpt_path": str(ckpt_path),
    }
    target._dwd_p1_lora_ctrl = ctrl
    return ctrl


def set_phase1_lora_active(ltx_model: nn.Module, active: bool) -> None:
    """Enable/disable Phase-1 LoRA overlays (and out_ss_delta on scale_shift_table)."""
    target = getattr(ltx_model, "velocity_model", ltx_model)
    ctrl = getattr(target, "_dwd_p1_lora_ctrl", None)
    if ctrl is None:
        return
    active = bool(active)
    if ctrl["enabled"] == active:
        return
    for ov in ctrl["overlays"]:
        ov.enabled = active
    delta = ctrl.get("out_ss_delta")
    if delta is not None:
        d = delta.to(device=target.scale_shift_table.device, dtype=target.scale_shift_table.dtype)
        with torch.no_grad():
            if active:
                target.scale_shift_table.data.add_(d)
            else:
                target.scale_shift_table.data.sub_(d)
    ctrl["enabled"] = active


def save_phase1_checkpoint(
    tail: Phase1DiTTail,
    pure_head: LTXDWDPureHead,
    path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    sd = tail.export_lora_state_dict()
    for k, v in pure_head.state_dict().items():
        sd[f"head.{k}"] = v.detach().to(torch.bfloat16).cpu().contiguous()
    meta = {
        "arch": "ltx_dwd_phase1_lora_pure",
        "lora_rank": str(tail.lora_rank),
        "lora_alpha": str(tail.lora_alpha),
        "start_block": str(tail.block_indices[0]),
        "num_blocks": str(len(tail.block_indices)),
        "hidden_dim": str(pure_head.hidden_dim),
        "uses_vae": "false",
        "uses_taeltx": "false",
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)
    save_file(sd, str(path), metadata=meta)


def load_phase1_pure_head(
    path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[LTXDWDPureHead, Dict[str, str]]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    sd = load_file(str(path), device="cpu")
    head_sd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    head = LTXDWDPureHead(hidden_dim=int(meta.get("hidden_dim", 4096)))
    head.load_state_dict(head_sd, strict=True)
    head.to(device=device, dtype=dtype).eval()
    return head, meta
