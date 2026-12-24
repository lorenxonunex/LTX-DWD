"""
LTX-DWD v2.5 Pixel Refiner — Pretrained Base Trunk (TAELTX2.3, 5.8M params)
+ Zero-Initialized DiT Token-h Residual Injection into BOTH Stage 0 (latent grid)
  AND Half-Res Pixel Refiner (direct 4096-dim -> 16H'x16W' texture bridge!)
+ Upgraded 4x48ch Half-Res DWD-conv Anti-Aliasing Pixel Refiner (arXiv:2611.22287).

Decode time at 5s 720p (121f x 704 x 1280) on RTX 3060: ~2.2-2.6s (<1.4 GB VRAM).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FEYMAN_ENGINE_APP, LTX25_TAELTX_CKPT

if str(FEYMAN_ENGINE_APP) not in sys.path:
    sys.path.insert(0, str(FEYMAN_ENGINE_APP))

from shared.tinyvae.taehv import MemBlock, TAEHV, TGrow  # noqa: E402


class HalfResResidualBlock(nn.Module):
    """Lightweight DWD-conv residual block running at half spatial resolution."""

    def __init__(self, channels: int = 48):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class LTXDWDv2Refiner(nn.Module):
    """
    Hybrid Pretrained-Trunk + Dual-Scale DiT-Token-Injected DWD Pixel Refiner (v2.5).

    Inputs:
      tokens : [B, F'*H'*W', 4096]   last-layer post-norm/modulated DiT video tokens `h`
      latent : [B, 128, F', H', W']  DiT denoised latent z_0 (from proj_out(h), ZERO VAE!)
    Returns:
      pixels : [B, 3, 8*(F'-1)+1, 32*H', 32*W'] in [-1, 1]
    """

    def __init__(
        self,
        inner_dim: int = 4096,
        latent_channels: int = 128,
        refiner_channels: int = 48,
        num_refiner_blocks: int = 4,
        direct_h_bridge: bool = True,
        pretrained_tae_path: Optional[str] = str(LTX25_TAELTX_CKPT),
    ):
        super().__init__()
        self.inner_dim = inner_dim
        self.latent_channels = latent_channels
        self.refiner_channels = refiner_channels
        self.num_refiner_blocks = num_refiner_blocks
        self.direct_h_bridge = direct_h_bridge

        # 1. Pretrained fast base trunk (TAELTX2.3 decoder, 5.8M params)
        self.tae = TAEHV(
            decoder_time_upscale=(True, True, True),
            patch_size=4,
            latent_channels=latent_channels,
        )
        if pretrained_tae_path and Path(pretrained_tae_path).is_file():
            from safetensors.torch import load_file

            sd = {k: v for k, v in load_file(str(pretrained_tae_path), device="cpu").items() if k.startswith("decoder.")}
            self.tae.patch_tgrow_layers(sd)
            self.tae.load_state_dict(sd, strict=False)

        # 2. DiT Token-h Injection into Stage 0 (256ch at latent grid F'xH'xW', ZERO-INIT)
        self.h_norm = nn.LayerNorm(inner_dim, eps=1e-6)
        self.h_to_stage0 = nn.Sequential(
            nn.Linear(inner_dim, 128, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(128, 256, bias=True),
        )
        nn.init.zeros_(self.h_to_stage0[-1].weight)
        nn.init.zeros_(self.h_to_stage0[-1].bias)

        # 2b. Direct DiT Token-h Bridge into Half-Res Refiner (4096 -> 64 -> refiner_channels)
        # Gives high-frequency refiner direct access to 4096-dim DiT semantics right before output!
        if direct_h_bridge:
            self.h_to_halfres = nn.Sequential(
                nn.Linear(inner_dim, 128, bias=False),
                nn.SiLU(inplace=True),
                nn.Linear(128, refiner_channels, bias=True),
            )
            nn.init.zeros_(self.h_to_halfres[-1].weight)
            nn.init.zeros_(self.h_to_halfres[-1].bias)
        else:
            self.h_to_halfres = None

        # 3. Half-Resolution DWD-conv Pixel Refiner (arXiv:2611.22287 Appendix A.1):
        # Packs 2x2 neighborhoods of base RGB (12ch at 16H'x16W') + Stage-3 64ch trunk features
        # + optional direct h-token context -> 4 residual 3x3 blocks (48ch) -> zero-init conv -> PixelShuffle(2)
        self.feat_to_halfres = nn.Conv2d(64, refiner_channels * 4, kernel_size=1)
        self.pixel_pack_proj = nn.Conv2d(12, refiner_channels, kernel_size=1)
        self.halfres_act = nn.SiLU(inplace=True)
        self.halfres_blocks = nn.ModuleList(
            [HalfResResidualBlock(refiner_channels) for _ in range(num_refiner_blocks)]
        )
        self.halfres_out = nn.Conv2d(refiner_channels, 12, kernel_size=3, padding=1)
        nn.init.zeros_(self.halfres_out.weight)
        nn.init.zeros_(self.halfres_out.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _run_tae_with_h(
        self,
        lat_bfchw: torch.Tensor,
        h_bfhwc: torch.Tensor,
        trim_first: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Differentiable parallel execution of TAELTX2.3 decoder with DiT h-token injection.
        Returns:
          - rgb_base_bfchw : [B, F_out, 3, 32*H', 32*W'] in [0, 1]
          - feat_s3_bfchw  : [B, F_out, 64, 8*H', 8*W']
          - h_ctx_bfchw    : [B, F_out, refiner_channels, H', W'] (aligned per pixel frame) or None
        """
        b, f_lat, c_lat, hp, wp = lat_bfchw.shape
        h_n = self.h_norm(h_bfhwc)
        h_res = self.h_to_stage0(h_n)  # [B, F', H', W', 256]
        h_res_flat = h_res.permute(0, 1, 4, 2, 3).reshape(b * f_lat, 256, hp, wp)

        h_ctx = None
        if self.h_to_halfres is not None:
            hc = self.h_to_halfres(h_n).permute(0, 1, 4, 2, 3).contiguous()  # [B, F', C_ref, H', W']
            # Repeat each latent frame x8 along time, then trim first 7 -> exact causal alignment!
            hc_exp = hc.repeat_interleave(8, dim=1)
            if trim_first:
                hc_exp = hc_exp[:, self.tae.frames_to_trim :]
            h_ctx = hc_exp

        flat = lat_bfchw.reshape(b * f_lat, c_lat, hp, wp)
        decoder = self.tae.decoder
        feat_s3 = None
        last_idx = len(decoder) - 1

        for idx, block in enumerate(decoder):
            if isinstance(block, MemBlock):
                cur_t = flat.shape[0] // b
                current = flat.reshape(b, cur_t, flat.shape[1], flat.shape[2], flat.shape[3])
                memory = F.pad(current, (0, 0, 0, 0, 0, 0, 1, 0))[:, :cur_t].reshape(flat.shape)
                flat = block(flat, memory)
            else:
                flat = block(flat)
            if idx == 2:
                flat = flat + h_res_flat
            if idx == last_idx - 1:
                feat_s3 = flat

        f_all = flat.shape[0] // b
        rgb_packed = flat.reshape(b, f_all, flat.shape[1], flat.shape[2], flat.shape[3])
        feat_s3 = feat_s3.reshape(b, f_all, feat_s3.shape[1], feat_s3.shape[2], feat_s3.shape[3])

        if trim_first:
            trim = self.tae.frames_to_trim  # 7 -> exact 8*(F'-1)+1
            rgb_packed = rgb_packed[:, trim:]
            feat_s3 = feat_s3[:, trim:]

        f_out = rgb_packed.shape[1]
        rgb_base = F.pixel_shuffle(rgb_packed.reshape(b * f_out, -1, rgb_packed.shape[3], rgb_packed.shape[4]), 4)
        rgb_base = rgb_base.clamp(0.0, 1.0).reshape(b, f_out, 3, rgb_base.shape[2], rgb_base.shape[3])
        if h_ctx is not None and h_ctx.shape[1] != f_out:
            h_ctx = h_ctx[:, :f_out]
        return rgb_base, feat_s3, h_ctx

    def _refine_frames(
        self,
        rgb_base_bfchw: torch.Tensor,
        feat_s3_bfchw: torch.Tensor,
        h_ctx_bfchw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply half-resolution DWD-conv residual refinement per frame."""
        b, f_out, _, h_full, w_full = rgb_base_bfchw.shape
        rgb_flat = rgb_base_bfchw.reshape(b * f_out, 3, h_full, w_full)
        feat_flat = feat_s3_bfchw.reshape(b * f_out, 64, feat_s3_bfchw.shape[3], feat_s3_bfchw.shape[4])

        # Pack 2x2 neighborhoods of base RGB -> [N, 12, H/2, W/2]
        packed_rgb = F.pixel_unshuffle(rgb_flat, 2)
        up_feat = F.pixel_shuffle(self.feat_to_halfres(feat_flat), 2)
        x = self.pixel_pack_proj(packed_rgb) + up_feat

        if h_ctx_bfchw is not None:
            hc_flat = h_ctx_bfchw.reshape(b * f_out, self.refiner_channels, h_ctx_bfchw.shape[3], h_ctx_bfchw.shape[4])
            hc_up = F.interpolate(hc_flat, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
            x = x + hc_up

        x = self.halfres_act(x)
        for blk in self.halfres_blocks:
            x = blk(x)
        delta_packed = self.halfres_out(x)
        delta_rgb = F.pixel_shuffle(delta_packed, 2)  # [N, 3, H, W]
        refined = (rgb_flat + delta_rgb).clamp(0.0, 1.0)
        refined = refined * 2.0 - 1.0
        return refined.reshape(b, f_out, 3, h_full, w_full).permute(0, 2, 1, 3, 4).contiguous()

    def forward_grid(
        self,
        h_grid: torch.Tensor,
        latent_grid: Optional[torch.Tensor] = None,
        trim_first: bool = True,
    ) -> torch.Tensor:
        if latent_grid is None:
            raise ValueError("LTXDWDv2Refiner requires latent_grid (DiT z_0 output, no VAE).")
        lat_bfchw = latent_grid.permute(0, 2, 1, 3, 4).contiguous()
        h_bfhwc = h_grid.permute(0, 2, 3, 4, 1).contiguous()
        rgb_base, feat_s3, h_ctx = self._run_tae_with_h(lat_bfchw, h_bfhwc, trim_first=trim_first)
        return self._refine_frames(rgb_base, feat_s3, h_ctx)

    @torch.inference_mode()
    def decode_chunked(
        self,
        tokens: torch.Tensor,
        grid_shape: Tuple[int, int, int],
        latent: Optional[torch.Tensor] = None,
        chunk_latent_frames: int = 4,
        overlap_latent_frames: int = 1,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> torch.Tensor:
        """
        Bounded streaming inference for 5s 720p (121f x 704 x 1280) on RTX 3060 12GB (<1.4 GB peak VRAM):
        Zero-seam persistent MemBlock state across ALL latent frames + dual-scale DiT h-token injection!
        """
        if latent is None:
            raise ValueError("LTXDWDv2Refiner requires DiT denoised latent z_0 alongside tokens h.")
        fp, hp, wp = grid_shape
        b = tokens.shape[0]
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        h_full = tokens.view(b, fp, hp, wp, self.inner_dim)
        lat_full = latent.permute(0, 2, 1, 3, 4).contiguous()

        decoder = self.tae.decoder
        last_idx = len(decoder) - 1
        memory = [None] * len(decoder)
        trim = self.tae.frames_to_trim  # 7
        emitted_idx = 0
        out_frames_cpu = []

        for t_i in range(fp):
            lat_f = lat_full[:, t_i].to(device=device, dtype=dtype)
            h_f = h_full[:, t_i].to(device=device, dtype=dtype)
            h_n = self.h_norm(h_f)
            h_res = self.h_to_stage0(h_n).permute(0, 3, 1, 2).contiguous()
            h_ctx_f = (
                self.h_to_halfres(h_n).permute(0, 3, 1, 2).contiguous()
                if self.h_to_halfres is not None
                else None
            )

            val = lat_f
            feat_s3 = None
            for idx, block in enumerate(decoder):
                if isinstance(block, MemBlock):
                    prev = torch.zeros_like(val[:b]) if memory[idx] is None else memory[idx]
                    n_cur = val.shape[0] // b
                    if n_cur == 1:
                        past = prev
                        memory[idx] = val.clone()
                    else:
                        cur_5d = val.reshape(b, n_cur, val.shape[1], val.shape[2], val.shape[3])
                        prev_5d = prev.unsqueeze(1)
                        past = torch.cat([prev_5d, cur_5d[:, :-1]], dim=1).reshape(val.shape)
                        memory[idx] = cur_5d[:, -1].clone()
                    val = block(val, past)
                else:
                    val = block(val)
                if idx == 2:
                    val = val + h_res
                if idx == last_idx - 1:
                    feat_s3 = val

            n_f = val.shape[0] // b
            rgb_packed = val.reshape(b, n_f, val.shape[1], val.shape[2], val.shape[3])
            f3 = feat_s3.reshape(b, n_f, feat_s3.shape[1], feat_s3.shape[2], feat_s3.shape[3])

            keep_start = max(0, trim - emitted_idx)
            emitted_idx += n_f
            if keep_start < n_f:
                rp = rgb_packed[:, keep_start:]
                fs = f3[:, keep_start:]
                k = rp.shape[1]
                rgb_b = F.pixel_shuffle(rp.reshape(b * k, -1, rp.shape[3], rp.shape[4]), 4).clamp(0.0, 1.0)
                rgb_b = rgb_b.reshape(b, k, 3, rgb_b.shape[2], rgb_b.shape[3])
                hc_k = h_ctx_f.unsqueeze(1).expand(b, k, -1, -1, -1).contiguous() if h_ctx_f is not None else None
                ref_bcthw = self._refine_frames(rgb_b, fs, hc_k)
                out_frames_cpu.append(ref_bcthw.float().cpu())

            if progress_cb:
                progress_cb(t_i + 1, fp)

        return torch.cat(out_frames_cpu, dim=2)


def save_dwd_v2(head: LTXDWDv2Refiner, path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
    from safetensors.torch import save_file

    state = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    str_meta = {
        "arch": "ltx_dwd_v2_tae_refiner",
        "inner_dim": str(head.inner_dim),
        "latent_channels": str(head.latent_channels),
        "refiner_channels": str(head.refiner_channels),
        "num_refiner_blocks": str(head.num_refiner_blocks),
        "direct_h_bridge": str(int(head.direct_h_bridge)),
    }
    if metadata:
        for k, v in metadata.items():
            str_meta[str(k)] = str(v)
    save_file(state, str(path), metadata=str_meta)


def load_dwd_v2(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> Tuple[LTXDWDv2Refiner, Dict[str, str]]:
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})

    head = LTXDWDv2Refiner(
        inner_dim=int(meta.get("inner_dim", "4096")),
        latent_channels=int(meta.get("latent_channels", "128")),
        refiner_channels=int(meta.get("refiner_channels", "48")),
        num_refiner_blocks=int(meta.get("num_refiner_blocks", "4")),
        direct_h_bridge=bool(int(meta.get("direct_h_bridge", "0"))),
        pretrained_tae_path=None,
    )
    state = load_file(str(path), device="cpu")
    head.load_state_dict(state, strict=True)
    head.to(device=device, dtype=dtype).eval()
    return head, meta


if __name__ == "__main__":
    head = LTXDWDv2Refiner().to("cuda", dtype=torch.bfloat16).eval()
    print(f"LTXDWDv2.5Refiner params: {head.num_parameters() / 1e6:.2f}M")
    blob = torch.load(
        "/home/lorenzo/ltx-dwd-lab/cache/sample_20261222_171855_d5e4ec_01_baseline_5s_720p_vae_fast.pt",
        map_location="cpu",
        weights_only=False,
    )
    # Warmup + timed pass
    _ = head.decode_chunked(blob["h_tokens"][:, :22*40], (1, 22, 40), latent=blob["latent"][:, :, :1])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = head.decode_chunked(blob["h_tokens"], tuple(blob["grid_shape"]), latent=blob["latent"])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"v2.5 5s 720p: shape={tuple(out.shape)} time={dt:.3f}s peak_vram={peak:.2f}GB")
