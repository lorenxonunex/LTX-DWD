"""
Phase-0 / v2.5 Deep Calibration & Training for LTXDWDv2Refiner.

Trains LTXDWDv2Refiner (pretrained TAELTX2.3 base + dual-scale DiT h-token injection
+ 4x48ch half-res DWD-conv refiner) on cached real (h_tokens, latent, target_rgb) pairs
using:
  - L1 pixel reconstruction loss
  - LPIPS perceptual loss (AlexNet)
  - Spatial Sobel edge L1 loss
  - High-Frequency 2D FFT magnitude loss (explicitly restores fine fur/chrome/text detail)
  - Temporal consistency L1 loss
  - Lightweight SpectralNorm PatchGAN Discriminator (0.00s inference cost — discarded after training!)
  - Exponential Moving Average (EMA, decay=0.995) of weights saved to checkpoint

Supports either fixed step count OR time-budgeted training (target_minutes, e.g. 22-25 min on RTX 3060).
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from config import CACHE_DIR, DEFAULT_DWD_CHECKPOINT, LOGS_DIR
from ltx_dwd_head import LTXDWDHead, load_dwd_head, save_dwd_head
from ltx_dwd_v2 import LTXDWDv2Refiner, load_dwd_v2, save_dwd_v2


class PatchGANDiscriminator(nn.Module):
    """Lightweight 2D PatchGAN discriminator (used ONLY during training -> 0.00s inference cost)."""

    def __init__(self, in_ch: int = 3, ndf: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, ndf, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, ndf * 4, 4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 4, 1, 4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _sobel_edges(img_bchw: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img_bchw.device, dtype=img_bchw.dtype)
    ky = kx.t()
    c = img_bchw.shape[1]
    wx = kx.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    wy = ky.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    gx = F.conv2d(img_bchw, wx, padding=1, groups=c)
    gy = F.conv2d(img_bchw, wy, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def _high_freq_fft_loss(pred_bchw: torch.Tensor, target_bchw: torch.Tensor) -> torch.Tensor:
    """High-frequency weighted 2D FFT amplitude loss to prevent L1 oversmoothing."""
    pf = torch.fft.rfft2(pred_bchw.float(), norm="ortho").abs()
    tf = torch.fft.rfft2(target_bchw.float(), norm="ortho").abs()
    h, w = pf.shape[-2], pf.shape[-1]
    fy = torch.fft.fftfreq(h, device=pf.device).abs().view(1, 1, h, 1)
    fx = torch.fft.rfftfreq((w - 1) * 2, device=pf.device).abs().view(1, 1, 1, w)
    # Emphasize mid-to-high spatial frequencies (fur, edges, specular detail)
    weight = (0.25 + 2.5 * torch.sqrt(fx * fx + fy * fy)).clamp(max=2.0)
    return (weight * (pf - tf).abs()).mean()


def list_cached_samples(cache_dir: Path = CACHE_DIR) -> List[Path]:
    return sorted(cache_dir.glob("sample_*.pt"))


def train_dwd_phase0(
    cache_files: Optional[List[Path]] = None,
    output_ckpt: Path = DEFAULT_DWD_CHECKPOINT,
    resume_ckpt: Optional[Path] = None,
    steps: int = 800,
    target_minutes: float = 0.0,   # If > 0, trains up to target_minutes (overrides steps cap smoothly)
    lr: float = 2.0e-4,
    crop_f_lat: int = 3,
    crop_h_lat: int = 10,
    crop_w_lat: int = 14,
    use_lpips: bool = True,
    use_gan: bool = True,
    gan_start_step: int = 400,
    lambda_lpips: float = 0.45,
    lambda_edge: float = 0.35,
    lambda_fft: float = 0.15,
    lambda_temp: float = 0.40,
    lambda_gan: float = 0.04,
    ema_decay: float = 0.995,
    use_latent_skip: bool = True,
    arch: str = "v2",
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train LTXDWDv2Refiner on cached real (h_tokens, latent, target_rgb) pairs on RTX 3060."""
    files = list(cache_files) if cache_files is not None else list_cached_samples()
    if not files:
        raise RuntimeError(f"No cached calibration samples found in {CACHE_DIR}. Generate baseline/teacher clips first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = []
    weights = []
    total_patches = 0
    for p in files:
        blob = torch.load(str(p), map_location="cpu", weights_only=False)
        h = blob["h_tokens"]
        fp, hp, wp = [int(x) for x in blob["grid_shape"]]
        h_grid = h.view(1, fp, hp, wp, h.shape[-1]).permute(0, 4, 1, 2, 3).contiguous()
        rgb = blob["target_rgb"]
        if rgb.dim() == 4:
            rgb = rgb.unsqueeze(0)
        lat = blob.get("latent")
        is_nad = ("nad_" in p.name.lower()) or (str(blob.get("vae_variant", "")).lower() == "nad")
        samples.append({
            "name": p.name,
            "prompt": blob.get("prompt", ""),
            "is_nad": is_nad,
            "h_grid": h_grid,
            "rgb": rgb.to(torch.float16),
            "latent": lat,
            "grid_shape": (fp, hp, wp),
        })
        # Prefer ultra-sharp NAD Diffusion VAE teacher clips 3x over Fast Conv VAE clips when present
        weights.append(3.0 if is_nad else 1.0)
        total_patches += fp * hp * wp

    if arch == "v2":
        if resume_ckpt and Path(resume_ckpt).is_file():
            head, _ = load_dwd_v2(str(resume_ckpt), device=str(device), dtype=torch.float32)
            head.train()
        else:
            head = LTXDWDv2Refiner(
                inner_dim=4096,
                latent_channels=128,
                refiner_channels=48,
                num_refiner_blocks=4,
                direct_h_bridge=True,
            ).to(device=device, dtype=torch.float32).train()
        # Keep early pretrained TAELTX trunk frozen (protects universal color/structure);
        # train DiT h-injections + 4x48ch half-res refiner at full LR, final TAELTX tail at 0.08x LR
        for p in head.tae.parameters():
            p.requires_grad_(False)
        tae_tail_params = []
        for idx in range(len(head.tae.decoder) - 4, len(head.tae.decoder)):
            for p in head.tae.decoder[idx].parameters():
                p.requires_grad_(True)
                tae_tail_params.append(p)
        new_params = [
            p for n, p in head.named_parameters()
            if not n.startswith("tae.") and p.requires_grad
        ]
        param_groups = [
            {"params": new_params, "lr": lr},
            {"params": tae_tail_params, "lr": lr * 0.08},
        ]
    else:
        if resume_ckpt and Path(resume_ckpt).is_file():
            head, _ = load_dwd_head(str(resume_ckpt), device=str(device), dtype=torch.float32)
            head.train()
        else:
            head = LTXDWDHead(
                inner_dim=4096,
                hidden_dims=(256, 128, 96, 64),
                use_latent_skip=use_latent_skip,
            ).to(device=device, dtype=torch.float32).train()
        param_groups = [{"params": head.parameters(), "lr": lr}]

    # EMA copy on CPU (zero extra VRAM, smoothed weights for clean inference)
    ema_state = {k: v.detach().float().cpu().clone() for k, v in head.state_dict().items()}

    lpips_fn = None
    if use_lpips:
        try:
            import lpips as lpips_lib
            lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device).eval()
            for param in lpips_fn.parameters():
                param.requires_grad_(False)
        except Exception:
            lpips_fn = None

    disc = None
    opt_d = None
    if use_gan:
        disc = PatchGANDiscriminator(in_ch=3, ndf=48).to(device=device, dtype=torch.float32).train()
        opt_d = torch.optim.AdamW(disc.parameters(), lr=lr * 0.5, betas=(0.5, 0.9))

    # Determine step count budget
    max_steps = int(steps)
    target_secs = float(target_minutes) * 60.0 if target_minutes and target_minutes > 0 else 0.0
    if target_secs > 0:
        # Estimate ~0.12s/step -> generous cap so cosine LR decays smoothly across the full time budget
        max_steps = max(max_steps, int(target_secs / 0.09))

    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    history: List[Dict[str, float]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    actual_steps = 0
    for step in range(1, max_steps + 1):
        elapsed_now = time.perf_counter() - t0
        if target_secs > 0 and step > 100 and elapsed_now >= target_secs:
            break
        actual_steps = step

        s = random.choices(samples, weights=weights, k=1)[0]
        fp, hp, wp = s["grid_shape"]

        cf = min(crop_f_lat, fp)
        ch = min(crop_h_lat, hp)
        cw = min(crop_w_lat, wp)

        if arch == "v2" or fp == cf or random.random() < 0.35:
            f0 = 0
            trim_first = True
        else:
            f0 = random.randint(1, fp - cf)
            trim_first = False

        h0 = random.randint(0, hp - ch) if hp > ch else 0
        w0 = random.randint(0, wp - cw) if wp > cw else 0

        h_crop = s["h_grid"][:, :, f0 : f0 + cf, h0 : h0 + ch, w0 : w0 + cw].to(device=device, dtype=torch.bfloat16)
        lat_crop = None
        if (arch == "v2" or use_latent_skip) and s["latent"] is not None:
            lat_crop = s["latent"][:, :, f0 : f0 + cf, h0 : h0 + ch, w0 : w0 + cw].to(device=device, dtype=torch.bfloat16)

        if trim_first:
            px_f0 = 0
            px_f1 = 8 * (cf - 1) + 1
        else:
            px_f0 = 8 * (f0 - 1) + 1
            px_f1 = px_f0 + 8 * cf

        px_h0, px_h1 = h0 * 32, (h0 + ch) * 32
        px_w0, px_w1 = w0 * 32, (w0 + cw) * 32
        target = s["rgb"][:, :, px_f0:px_f1, px_h0:px_h1, px_w0:px_w1].to(device=device, dtype=torch.bfloat16)

        # ---- 1) Generator step ----
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred = head.forward_grid(h_crop, latent_grid=lat_crop, trim_first=trim_first)
            min_f = min(pred.shape[2], target.shape[2])
            pred = pred[:, :, :min_f]
            target = target[:, :, :min_f]

            loss_l1 = F.l1_loss(pred, target)
            loss_total = loss_l1

            # Spatial edge + FFT high-frequency loss on up to 6 sampled frames
            f_idx = torch.linspace(0, min_f - 1, min(min_f, 6), device=device).long()
            pred_2d = pred[0, :, f_idx].permute(1, 0, 2, 3).contiguous()
            targ_2d = target[0, :, f_idx].permute(1, 0, 2, 3).contiguous()
            loss_edge = F.l1_loss(_sobel_edges(pred_2d.float()), _sobel_edges(targ_2d.float()))
            loss_fft = _high_freq_fft_loss(pred_2d, targ_2d)
            loss_total = loss_total + lambda_edge * loss_edge + lambda_fft * loss_fft

            if min_f > 1:
                loss_temp = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
                loss_total = loss_total + lambda_temp * loss_temp
            else:
                loss_temp = torch.tensor(0.0, device=device)

            if lpips_fn is not None and step > 20 and lambda_lpips > 0:
                lp_idx = torch.linspace(0, min_f - 1, min(min_f, 4), device=device).long()
                p_lp = pred[0, :, lp_idx].permute(1, 0, 2, 3).float().contiguous()
                t_lp = target[0, :, lp_idx].permute(1, 0, 2, 3).float().contiguous()
                loss_lpips = lpips_fn(p_lp, t_lp).mean()
                loss_total = loss_total + lambda_lpips * loss_lpips
            else:
                loss_lpips = torch.tensor(0.0, device=device)

            # Generator adversarial hinge loss (after discriminator warmup)
            loss_g_adv = torch.tensor(0.0, device=device)
            if disc is not None and step >= gan_start_step:
                for p in disc.parameters():
                    p.requires_grad_(False)
                gan_idx = torch.linspace(0, min_f - 1, min(min_f, 4), device=device).long()
                p_gan = pred[0, :, gan_idx].permute(1, 0, 2, 3).float().contiguous()
                logits_fake = disc(p_gan)
                loss_g_adv = -logits_fake.mean()
                # Smooth ramp-up over 200 steps after gan_start_step
                ramp = min(1.0, (step - gan_start_step + 1) / 200.0)
                loss_total = loss_total + (lambda_gan * ramp) * loss_g_adv

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # ---- 2) Discriminator step (starts warming up 200 steps before gan_start_step) ----
        loss_d_val = 0.0
        if disc is not None and opt_d is not None and step >= max(1, gan_start_step - 200):
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            gan_idx = torch.linspace(0, min_f - 1, min(min_f, 4), device=device).long()
            p_fake = pred[0, :, gan_idx].detach().permute(1, 0, 2, 3).float().contiguous()
            p_real = target[0, :, gan_idx].detach().permute(1, 0, 2, 3).float().contiguous()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                d_real = disc(p_real)
                d_fake = disc(p_fake)
                loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # ---- 3) EMA update every 4 steps (fast, zero VRAM) ----
        if step % 4 == 0:
            with torch.no_grad():
                for k, v in head.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - ema_decay)

        if step == 1 or step % 25 == 0 or step == max_steps or (target_secs > 0 and (time.perf_counter() - t0) >= target_secs):
            elapsed = time.perf_counter() - t0
            pct_target = min(100, int(100 * elapsed / target_secs)) if target_secs > 0 else int(100 * step / max(max_steps, 1))
            entry = {
                "step": step,
                "total_steps": max_steps if target_secs <= 0 else step,
                "pct_override": pct_target,
                "loss": round(float(loss_total.item()), 5),
                "l1": round(float(loss_l1.item()), 5),
                "lpips": round(float(loss_lpips.item()), 5),
                "edge": round(float(loss_edge.item()), 5),
                "fft": round(float(loss_fft.item()), 5),
                "temp": round(float(loss_temp.item()), 5),
                "g_adv": round(float(loss_g_adv.item()), 4),
                "d_loss": round(loss_d_val, 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
                "elapsed_s": round(elapsed, 2),
                "target_s": round(target_secs, 1),
            }
            history.append(entry)
            if progress_cb:
                progress_cb(entry)

    train_s = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    # Load smoothed EMA weights into head before saving!
    head.load_state_dict({k: v.to(device=device) for k, v in ema_state.items()}, strict=True)
    head.eval()

    meta = {
        "trained_steps": str(actual_steps),
        "num_samples": str(len(samples)),
        "num_nad_samples": str(sum(1 for s in samples if s["is_nad"])),
        "total_token_patches": str(total_patches),
        "train_seconds": f"{train_s:.2f}",
        "final_l1": f"{history[-1]['l1']:.5f}" if history else "0",
        "final_lpips": f"{history[-1]['lpips']:.5f}" if history else "0",
        "used_gan": str(int(use_gan)),
        "used_ema": "1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    if arch == "v2":
        save_dwd_v2(head, str(output_ckpt), metadata=meta)
    else:
        save_dwd_head(head, str(output_ckpt), metadata=meta)

    if lpips_fn is not None:
        del lpips_fn
    if disc is not None:
        del disc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result = {
        "checkpoint": str(output_ckpt),
        "params_m": round(head.num_parameters() / 1e6, 2),
        "num_samples": len(samples),
        "num_nad_samples": sum(1 for s in samples if s["is_nad"]),
        "sample_names": [s["name"] for s in samples],
        "total_token_patches": total_patches,
        "steps": actual_steps,
        "train_seconds": round(train_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_metrics": history[-1] if history else {},
        "history": history[-60:],
    }
    with open(LOGS_DIR / "calibration_last.json", "w") as f:
        json.dump(result, f, indent=2)
    return result
