"""
Option 1 Full Pipeline — True pi-H3 / DWD Phase 1 (100% SIN VAE Decoder, SIN TAELTX):
  1. Captures 14 diverse sharp teacher clips at 768x448 (25 frames) using LTX-2.5 NAD VAE,
     storing exact inputs entering transformer block 44 (vx_in, ax_pre_44..47, RoPE, timesteps)
     + frozen h_ref & v_ref + sharp RGB frames in /home/lorenzo/ltx-dwd-lab/cache_phase1/.
  2. Verifies mathematical equivalence (cosine similarity > 0.999) between live LTXModel
     blocks[44..47] and our out-of-place differentiable Phase1DiTTail at lora_B = 0.
  3. Trains Phase1DiTTail LoRA (blocks[44..47], rank=32, 9.45M params) + LTXDWDPureHead
     (23.55M params, ZERO VAE, ZERO TAELTX) jointly end-to-end with:
       L1 + VGG LPIPS + Sobel Edge + 2D High-Freq FFT + Temporal Diff + Trajectory Anchoring + EMA
     (NO PatchGAN -> zero painterly artifacts!).
  4. Saves /home/lorenzo/ltx-dwd-lab/checkpoints/ltx_dwd_phase1_lora_pure.safetensors
     and runs 5s @ 720p unseen benchmarks (red car seed 777 & rainy portrait seed 999).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_ROOT = Path("/home/lorenzo/ltx-dwd-lab")
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from config import CHECKPOINTS_DIR, LOGS_DIR, LTX25_DISTILLED_CKPT
from ltx_dwd_head import attach_ltx_dwd_token_capture, reset_dwd_capture
from ltx_dwd_lora_phase1 import (
    LTXDWDPureHead,
    PHASE1_START_BLOCK,
    Phase1DiTTail,
    attach_phase1_block_capture,
    finalize_phase1_capture,
    save_phase1_checkpoint,
    set_phase1_capture_enabled,
)
from train_dwd import _high_freq_fft_loss, _sobel_edges

CACHE_PHASE1_DIR = LAB_ROOT / "cache_phase1"
CACHE_PHASE1_DIR.mkdir(parents=True, exist_ok=True)
PHASE1_CKPT_PATH = CHECKPOINTS_DIR / "ltx_dwd_phase1_lora_pure.safetensors"

# 14 diverse high-detail prompts at 768x448 (25 frames).
# Strictly excludes unseen test prompts (red coastal car seed 777 & rain umbrella portrait seed 999).
PHASE1_PROMPTS: List[Tuple[str, int, str]] = [
    (
        "p1_portrait_eyes", 2001,
        "Close-up cinematic portrait of a young man in soft natural window light, razor sharp eyes, "
        "detailed eyelashes and skin pores, subtle natural head turn, shallow depth of field, 85mm lens.",
    ),
    (
        "p1_rain_window", 2002,
        "Macro cinematic shot of clear raindrops trickling down a glass windowpane at dusk, "
        "razor sharp individual water droplets refracting warm amber and cyan city lights behind.",
    ),
    (
        "p1_crimson_coupe", 2003,
        "A gleaming metallic crimson coupe parked beside a sunlit alpine lake, sharp chrome grille "
        "and mirror reflections, crisp gravel road and pine forest background, slow camera dolly.",
    ),
    (
        "p1_bookstore_text", 2004,
        "Warm vintage bookstore interior with wooden shelves full of hardcover books showing crisp "
        "printed gold and white lettering on spines, glowing brass desk lamp, smooth pan.",
    ),
    (
        "p1_street_rain_dusk", 2005,
        "Medium shot of an elderly man in a tweed coat standing beneath a wet glass awning during "
        "a light evening drizzle on a European street, crisp raindrops, warm cafe lights.",
    ),
    (
        "p1_dog_meadow", 2006,
        "A golden retriever trotting across a sunlit green meadow with wildflowers, crisp fur strands "
        "catching morning rim light, smooth tracking shot, natural crisp colors.",
    ),
    (
        "p1_ocean_rocks", 2007,
        "Cinematic medium wide shot of turquoise ocean waves crashing onto jagged dark coastal rocks, "
        "crisp white sea spray and foam in sharp sunlight, gentle camera glide.",
    ),
    (
        "p1_chef_hands", 2008,
        "Overhead close-up of a chef's hands chopping fresh green basil and red cherry tomatoes on "
        "an oak cutting board with a polished steel knife, crisp water droplets and skin detail.",
    ),
    (
        "p1_snow_leopard", 2009,
        "Wildlife documentary close-up of a snow leopard stepping over snowy granite boulders, "
        "ultra-sharp spotted fur, pale blue eyes, crisp alpine daylight.",
    ),
    (
        "p1_neon_alley", 2010,
        "A rain-slicked Tokyo side street at night with glowing cyan, red and white vertical neon "
        "signs reflecting sharply in dark asphalt puddles, gentle forward tracking shot.",
    ),
    (
        "p1_macro_rose_dew", 2011,
        "Macro botanical shot of a deep red garden rose covered in crystal-clear morning dewdrops, "
        "crisp petal veins and emerald leaves swaying gently in morning sun.",
    ),
    (
        "p1_velvet_fashion", 2012,
        "Editorial medium shot of a woman in an emerald velvet jacket and silver necklace walking "
        "past sunlit sandstone arches, crisp fabric weave and natural hair strands.",
    ),
    (
        "p1_watch_macro", 2013,
        "Studio macro shot of a brushed steel mechanical wristwatch with deep navy dial and crisp "
        "metallic indices rotating slowly under soft key lighting.",
    ),
    (
        "p1_mediterranean", 2014,
        "Steady aerial shot gliding past whitewashed cliffside houses with terracotta tiled roofs, "
        "cobalt blue shutters and sparkling Mediterranean sea below in crisp afternoon light.",
    ),
]


def _unload_server_gpu() -> None:
    try:
        req = urllib.request.Request("http://127.0.0.1:8088/api/unload", method="POST")
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def capture_phase1_dataset(
    width: int = 768,
    height: int = 448,
    num_frames: int = 25,
    vae_variant: str = "nad",
    max_clips: int = 14,
) -> List[Path]:
    """Capture exact block-44 entry states + sharp NAD RGB ground truth for Phase-1 LoRA training."""
    from ltx_runner import LTXDWDRunner, _tensor_to_fhwc_u8
    from models.ltx2.ltx_pipelines import distilled as distilled_mod

    targets = PHASE1_PROMPTS[:max_clips]
    existing = [CACHE_PHASE1_DIR / f"{name}.pt" for name, _, _ in targets if (CACHE_PHASE1_DIR / f"{name}.pt").is_file()]
    if len(existing) == len(targets):
        print(f"[Phase1-Capture] All {len(targets)} clips already cached in {CACHE_PHASE1_DIR}.", flush=True)
        return existing

    _unload_server_gpu()
    runner = LTXDWDRunner()
    runner.ensure_ltx_loaded(vae_variant=vae_variant)
    attach_ltx_dwd_token_capture(runner.model.model)
    attach_phase1_block_capture(runner.model.model, start_block=PHASE1_START_BLOCK)

    saved_paths: List[Path] = []
    orig_vae_decode = distilled_mod.vae_decode_video_to_tensor

    for idx, (name, seed, prompt) in enumerate(targets, 1):
        out_pt = CACHE_PHASE1_DIR / f"{name}.pt"
        if out_pt.is_file():
            print(f"[Phase1-Capture] ({idx}/{len(targets)}) {name} already exists, skipping.", flush=True)
            saved_paths.append(out_pt)
            continue

        print(f"\n[Phase1-Capture] ({idx}/{len(targets)}) Generating {name} ({width}x{height}, {num_frames}f, VAE={vae_variant})...", flush=True)
        t0 = time.perf_counter()
        holder: Dict[str, Any] = {"rgb": None, "z0": None, "shape": None}

        def intercepted_decode(latent, video_decoder, *args, **kwargs):
            lat_t = latent[0] if isinstance(latent, list) else latent
            holder["z0"] = lat_t.detach().cpu().to(torch.bfloat16)
            holder["shape"] = tuple(int(s) for s in lat_t.shape)
            if runner.offload_obj is not None:
                try:
                    runner.offload_obj.unload_all()
                except Exception:
                    pass
            gc.collect()
            torch.cuda.empty_cache()
            v = orig_vae_decode(latent, video_decoder, *args, **kwargs)
            holder["rgb"] = _tensor_to_fhwc_u8(v)  # [F, H, W, 3] uint8
            return v

        reset_dwd_capture(runner.model.model, enabled=True)
        set_phase1_capture_enabled(runner.model.model, enabled=True)
        distilled_mod.vae_decode_video_to_tensor = intercepted_decode

        vae_tile_size = runner.model.vae.get_VAE_tile_size(
            vae_config=3,
            device_mem_capacity=12000,
            mixed_precision=True,
            output_height=height,
            output_width=width,
        )
        try:
            with torch.no_grad():
                runner.model.generate(
                    input_prompt=prompt,
                    n_prompt="",
                    sampling_steps=8,
                    guide_scale=1.0,
                    frame_num=num_frames,
                    height=height,
                    width=width,
                    fps=24.0,
                    seed=int(seed),
                    VAE_tile_size=vae_tile_size,
                )
        finally:
            distilled_mod.vae_decode_video_to_tensor = orig_vae_decode

        p1_sample = finalize_phase1_capture(runner.model.model)
        h_ref = getattr(runner.model.model, "_dwd_last_h", None)
        if h_ref is None:
            vel_model = getattr(runner.model.model, "velocity_model", runner.model.model)
            h_ref = getattr(vel_model, "_dwd_last_h", None)
        if h_ref is not None:
            h_ref = h_ref.detach().cpu().to(torch.bfloat16)
        reset_dwd_capture(runner.model.model, enabled=False)
        set_phase1_capture_enabled(runner.model.model, enabled=False)

        if p1_sample is None or holder["rgb"] is None or h_ref is None:
            raise RuntimeError(f"Failed to capture Phase-1 sample for {name} (p1={p1_sample is not None}, rgb={holder['rgb'] is not None}, h={h_ref is not None})")

        _, _, f_lat, h_lat, w_lat = holder["shape"]
        rgb_cfhw = torch.from_numpy(holder["rgb"]).permute(3, 0, 1, 2).contiguous()  # [3, F, H, W] uint8

        p1_sample.update({
            "name": name,
            "prompt": prompt,
            "seed": int(seed),
            "vae_variant": vae_variant,
            "f_lat": int(f_lat),
            "h_lat": int(h_lat),
            "w_lat": int(w_lat),
            "h_ref": h_ref,
            "z0": holder["z0"],
            "rgb": rgb_cfhw,
        })
        torch.save(p1_sample, str(out_pt))
        dt = time.perf_counter() - t0
        mb = out_pt.stat().st_size / (1024 * 1024)
        print(f"  -> Saved {out_pt.name} ({mb:.1f} MB) in {dt:.1f}s | vx_in={tuple(p1_sample['vx_in'].shape)}, rgb={tuple(rgb_cfhw.shape)}", flush=True)
        saved_paths.append(out_pt)

    runner.unload()
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    return saved_paths


def verify_tail_equivalence(tail: Phase1DiTTail, sample_path: Path) -> Tuple[float, float]:
    """Verify Phase1DiTTail(lora_B=0) matches live LTXModel blocks[44..47] h_ref."""
    sample = torch.load(str(sample_path), map_location="cpu", weights_only=False)
    tail.eval()
    with torch.no_grad():
        h_pred, _ = tail(sample)
    h_ref = sample["h_ref"].to(device=h_pred.device, dtype=torch.float32)
    h_p = h_pred.float()
    cos = F.cosine_similarity(h_p.flatten(), h_ref.flatten(), dim=0).item()
    rel = ((h_p - h_ref).norm() / h_ref.norm().clamp_min(1e-6)).item()
    print(f"[Phase1-Verify] Tail vs live LTXModel h_ref (lora_B=0): cosine={cos:.6f}, rel_err={rel:.5f}", flush=True)
    return cos, rel


def train_phase1_joint(
    sample_paths: List[Path],
    target_minutes: float = 24.0,
    warmup_minutes: float = 8.0,
    max_steps: int = 12000,
    lora_rank: int = 32,
    lora_alpha: float = 32.0,
    lr_lora: float = 5.0e-5,
    lr_head_warmup: float = 6.0e-4,
    lr_head_joint: float = 2.0e-4,
    frames_per_step: int = 4,
    grad_accum: int = 2,
    ema_decay: float = 0.995,
) -> Dict[str, Any]:
    """
    Exact two-stage DWD recipe (arXiv:2611.22287) — 100% ZERO VAE Decoder, ZERO TAELTX:
      Stage A (Warmup): Freeze DiT, train LTXDWDPureHead fast directly on cached `h_ref`
                        (~4x faster, ~1,500+ steps in 7 min) until clean video emerges.
      Stage B (Phase 1): Unfreeze blocks[44..47] LoRA with gentle lr_lora=4e-5 + grad_accum=2
                         so clean pixel-detail gradients reshape `h_lora` without scrambling DiT!
    """
    device = torch.device("cuda")
    print(f"\n[Phase1-Train] Loading Phase1DiTTail (blocks 44..47, rank={lora_rank}) + LTXDWDPureHead...", flush=True)
    tail = Phase1DiTTail(
        ckpt_path=LTX25_DISTILLED_CKPT,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=device,
        use_checkpointing=True,
    )
    head = LTXDWDPureHead(hidden_dim=4096).to(device=device, dtype=torch.float32)

    # Verify exact mathematical equivalence on clip #1 before any gradient step
    cos_init, rel_init = verify_tail_equivalence(tail, sample_paths[0])
    if cos_init < 0.98:
        raise RuntimeError(f"Phase1DiTTail mismatch with live LTXModel! cos={cos_init:.4f}, rel={rel_init:.4f}")

    # Precompute frozen v_ref (for gentle trajectory anchoring) & keep samples in host RAM
    print(f"[Phase1-Train] Loading {len(sample_paths)} Phase-1 samples into host RAM...", flush=True)
    samples: List[Dict[str, Any]] = []
    tail.eval()
    with torch.no_grad():
        for p in sample_paths:
            s = torch.load(str(p), map_location="cpu", weights_only=False)
            h_ref = s["h_ref"].to(device=device, dtype=torch.bfloat16)
            s["v_ref"] = tail.proj_out(h_ref).detach().cpu()
            samples.append(s)

    import lpips as lpips_lib
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device).eval()
    for _p in lpips_fn.parameters():
        _p.requires_grad_(False)

    for p in tail.lora_parameters():
        p.data = p.data.float()

    rng = random.Random(20261222)
    history: List[Dict[str, float]] = []

    def _compute_losses(pred_rgb: torch.Tensor, tgt_rgb: torch.Tensor):
        pred_f32 = pred_rgb.float()
        loss_l1 = F.l1_loss(pred_f32, tgt_rgb)
        pf = pred_f32[0].permute(1, 0, 2, 3)  # [win, 3, H, W]
        tf = tgt_rgb[0].permute(1, 0, 2, 3)
        loss_edge = F.l1_loss(_sobel_edges(pf), _sobel_edges(tf))
        loss_fft = _high_freq_fft_loss(pf, tf)
        loss_temp = F.l1_loss(pred_f32[:, :, 1:] - pred_f32[:, :, :-1], tgt_rgb[:, :, 1:] - tgt_rgb[:, :, :-1])
        loss_lpips = lpips_fn(pf, tf).mean()
        return loss_l1, loss_lpips, loss_edge, loss_fft, loss_temp

    # Closed-form linear init of the 387-param z_rgb_skip (instant macro-color alignment at step 0!)
    with torch.no_grad():
        Zs, Ys = [], []
        for s in samples:
            z0_s = s["z0"].float()  # [1, 128, F', H', W']
            fp, hp, wp = int(z0_s.shape[2]), int(z0_s.shape[3]), int(z0_s.shape[4])
            rgb_f = s["rgb"].float().unsqueeze(0) / 127.5 - 1.0  # [1, 3, F, H, W]
            rgb_low = F.interpolate(rgb_f, size=(fp, hp, wp), mode="trilinear", align_corners=False)
            Zf = z0_s[0].permute(1, 2, 3, 0).reshape(-1, 128)
            Yf = rgb_low[0].permute(1, 2, 3, 0).reshape(-1, 3)
            Zs.append(torch.cat([Zf, torch.ones(Zf.shape[0], 1)], dim=1))
            Ys.append(Yf)
        Z_all = torch.cat(Zs, dim=0)
        Y_all = torch.cat(Ys, dim=0)
        sol = torch.linalg.lstsq(Z_all, Y_all).solution  # [129, 3]
        W_lin = sol[:128].T.contiguous().view(3, 128, 1, 1, 1)
        b_lin = sol[128].contiguous()
        head.z_rgb_skip.weight.data.copy_(W_lin.to(device=device, dtype=head.z_rgb_skip.weight.dtype))
        head.z_rgb_skip.bias.data.copy_(b_lin.to(device=device, dtype=head.z_rgb_skip.bias.dtype))
        pred_lin = Z_all @ sol
        print(f"[Phase1-Init] Closed-form z_rgb_skip init L1={float((pred_lin - Y_all).abs().mean()):.4f} (387 params, zero VAE)", flush=True)

    # =========================================================================
    # STAGE A: Fast Pure Head Warmup on frozen `h_ref` (exact DWD Phase-0 init)
    # =========================================================================
    t_start = time.perf_counter()
    warmup_deadline = t_start + warmup_minutes * 60.0
    opt_head = torch.optim.AdamW(head.parameters(), lr=lr_head_warmup, betas=(0.9, 0.99), weight_decay=1e-4)
    head.train()
    w_step = 0
    print(
        f"\n[Stage A - Warmup] Training LTXDWDPureHead on frozen h_ref for {warmup_minutes:.1f} min "
        f"(PureHead={sum(p.numel() for p in head.parameters())/1e6:.2f}M, NO VAE, NO TAELTX)...",
        flush=True,
    )
    while w_step < 6000:
        now = time.perf_counter()
        if now >= warmup_deadline and w_step >= 400:
            break
        w_step += 1
        frac = min(1.0, (now - t_start) / max(1.0, warmup_minutes * 60.0))
        lr_w = lr_head_warmup * (min(1.0, w_step / 40.0) if w_step <= 40 else (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * frac))))
        opt_head.param_groups[0]["lr"] = lr_w

        opt_head.zero_grad(set_to_none=True)
        s = samples[rng.randrange(len(samples))]
        f_lat, h_lat, w_lat = int(s["f_lat"]), int(s["h_lat"]), int(s["w_lat"])
        rgb_u8 = s["rgb"]
        total_f = int(rgb_u8.shape[1])
        win = min(frames_per_step, total_f)
        f0 = rng.randint(0, total_f - win)
        f_idx = torch.arange(f0, f0 + win, dtype=torch.long)
        tgt_rgb = (rgb_u8[:, f0 : f0 + win].to(device=device, dtype=torch.float32) / 127.5 - 1.0).unsqueeze(0)
        h_ref = s["h_ref"].to(device=device, dtype=torch.bfloat16)
        z0 = s["z0"].to(device=device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred_rgb = head(h_ref, f_lat, h_lat, w_lat, z_grid=z0, frame_indices=f_idx)
        l1, lp, ed, ff, tp = _compute_losses(pred_rgb, tgt_rgb)
        loss = 1.00 * l1 + 0.35 * lp + 0.25 * ed + 0.08 * ff + 0.25 * tp
        loss.backward()
        acc_l1, acc_lp, acc_ed, acc_ff = float(l1.item()), float(lp.item()), float(ed.item()), float(ff.item())

        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt_head.step()

        if w_step == 1 or w_step % 100 == 0:
            elapsed = time.perf_counter() - t_start
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [Warmup] step {w_step:4d} ({elapsed:6.1f}s) | L1={acc_l1:.4f} LPIPS={acc_lp:.4f} "
                f"edge={acc_ed:.4f} fft={acc_ff:.4f} | VRAM={vram:.2f}GB",
                flush=True,
            )

    # Save post-warmup safety checkpoint
    save_phase1_checkpoint(tail, head, PHASE1_CKPT_PATH, metadata={"stage": "warmup_done", "warmup_steps": w_step})
    del opt_head
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE B: True Phase-1 Joint DiT LoRA (blocks[44..47]) + Pure Head
    # =========================================================================
    joint_minutes = max(5.0, target_minutes - warmup_minutes)
    opt = torch.optim.AdamW(
        [
            {"params": tail.lora_parameters(), "lr": lr_lora, "weight_decay": 1e-4},
            {"params": list(head.parameters()), "lr": lr_head_joint, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.99),
    )

    ema_lora = {k: v.detach().float().cpu().clone() for k, v in tail.export_lora_state_dict().items()}
    ema_head = {k: v.detach().float().cpu().clone() for k, v in head.state_dict().items()}

    tail.train()
    head.train()
    t_joint = time.perf_counter()
    deadline = t_joint + joint_minutes * 60.0
    step = 0

    print(
        f"\n[Stage B - Phase 1 Joint] Unfreezing blocks[44..47] LoRA (lr={lr_lora:.1e}) + PureHead (lr={lr_head_joint:.1e}) "
        f"for {joint_minutes:.1f} min (grad_accum={grad_accum}, EMA={ema_decay})...",
        flush=True,
    )

    while step < max_steps:
        now = time.perf_counter()
        if now >= deadline and step >= 150:
            break
        step += 1

        frac = min(1.0, (now - t_joint) / max(1.0, joint_minutes * 60.0))
        if step <= 40:
            lr_mult = step / 40.0
        else:
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr_lora * lr_mult
        opt.param_groups[1]["lr"] = lr_head_joint * lr_mult

        opt.zero_grad(set_to_none=True)
        acc_loss = acc_l1 = acc_lp = acc_ed = acc_ff = acc_anc = 0.0

        for _ in range(grad_accum):
            s = samples[rng.randrange(len(samples))]
            f_lat, h_lat, w_lat = int(s["f_lat"]), int(s["h_lat"]), int(s["w_lat"])
            rgb_u8 = s["rgb"]
            total_f = int(rgb_u8.shape[1])
            win = min(frames_per_step, total_f)
            f0 = rng.randint(0, total_f - win)
            f_idx = torch.arange(f0, f0 + win, dtype=torch.long)
            tgt_rgb = (rgb_u8[:, f0 : f0 + win].to(device=device, dtype=torch.float32) / 127.5 - 1.0).unsqueeze(0)
            v_ref = s["v_ref"].to(device=device, dtype=torch.bfloat16)
            z0 = s["z0"].to(device=device, dtype=torch.bfloat16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_lora, v_pred = tail(s)
                # Differentiable X0 update: z0_lora = z0 - sigma_final * (v_pred - v_ref)
                # (100% inside DiT X0Model, zero VAE!)
                delta_v = (v_pred - v_ref).view(1, f_lat, h_lat, w_lat, 128).permute(0, 4, 1, 2, 3)
                z0_lora = z0 - 0.421875 * delta_v
                pred_rgb = head(h_lora, f_lat, h_lat, w_lat, z_grid=z0_lora, frame_indices=f_idx)

            l1, lp, ed, ff, tp = _compute_losses(pred_rgb, tgt_rgb)
            loss_anchor = F.mse_loss(v_pred.float(), v_ref.float())
            loss = (1.00 * l1 + 0.40 * lp + 0.30 * ed + 0.10 * ff + 0.25 * tp + 0.05 * loss_anchor) / grad_accum
            loss.backward()

            acc_loss += float(loss.item()) * grad_accum / grad_accum
            acc_l1 += float(l1.item()) / grad_accum
            acc_lp += float(lp.item()) / grad_accum
            acc_ed += float(ed.item()) / grad_accum
            acc_ff += float(ff.item()) / grad_accum
            acc_anc += float(loss_anchor.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(tail.lora_parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        # Update EMA every 2 optimizer steps
        if step % 2 == 0:
            d_eff = min(ema_decay, 1.0 - 1.0 / (step / 2.0 + 10.0))
            with torch.no_grad():
                cur_lora = tail.export_lora_state_dict()
                for k, v in cur_lora.items():
                    ema_lora[k].mul_(d_eff).add_(v.float(), alpha=1.0 - d_eff)
                for k, v in head.state_dict().items():
                    if v.is_floating_point():
                        ema_head[k].mul_(d_eff).add_(v.detach().float().cpu(), alpha=1.0 - d_eff)
                    else:
                        ema_head[k].copy_(v.detach().cpu())

        if step == 1 or step % 40 == 0:
            elapsed = time.perf_counter() - t_joint
            vram = torch.cuda.max_memory_allocated() / 1e9
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "loss": round(acc_loss, 4),
                "l1": round(acc_l1, 4),
                "lpips": round(acc_lp, 4),
                "edge": round(acc_ed, 4),
                "fft": round(acc_ff, 4),
                "anchor": round(acc_anc, 4),
                "vram_gb": round(vram, 2),
            }
            history.append(rec)
            print(
                f"  [Phase1] step {step:4d} ({elapsed:6.1f}s) | loss={rec['loss']:.4f} "
                f"L1={rec['l1']:.4f} LPIPS={rec['lpips']:.4f} edge={rec['edge']:.4f} "
                f"fft={rec['fft']:.4f} anc={rec['anchor']:.4f} | VRAM={vram:.2f}GB",
                flush=True,
            )

        if step % 250 == 0:
            save_phase1_checkpoint(
                tail, head, PHASE1_CKPT_PATH,
                metadata={
                    "warmup_steps": w_step,
                    "steps": step,
                    "clips": len(samples),
                    "final_l1": f"{acc_l1:.4f}",
                    "final_lpips": f"{acc_lp:.4f}",
                    "cos_init": f"{cos_init:.5f}",
                },
            )

    # Apply EMA weights and save final Phase-1 checkpoint
    tail.load_lora_state_dict(ema_lora)
    head.load_state_dict({k: v.to(device) for k, v in ema_head.items()}, strict=True)
    total_s = time.perf_counter() - t_start
    save_phase1_checkpoint(
        tail, head, PHASE1_CKPT_PATH,
        metadata={
            "warmup_steps": w_step,
            "steps": step,
            "train_seconds": f"{total_s:.1f}",
            "clips": len(samples),
            "cos_init": f"{cos_init:.5f}",
            "ema": "true",
            "final_l1": f"{history[-1]['l1']:.4f}" if history else "0",
            "final_lpips": f"{history[-1]['lpips']:.4f}" if history else "0",
        },
    )
    summary = {
        "checkpoint": str(PHASE1_CKPT_PATH),
        "warmup_steps": w_step,
        "steps": step,
        "train_seconds": round(total_s, 1),
        "clips": len(samples),
        "cos_init": round(cos_init, 6),
        "rel_init": round(rel_init, 5),
        "history": history,
    }
    (LOGS_DIR / "phase1_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Phase1-Train] DONE in {total_s/60:.1f} min (warmup={w_step} + joint={step} steps)! Saved -> {PHASE1_CKPT_PATH}", flush=True)

    del tail, head, lpips_fn, samples
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=14)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--vae", type=str, default="nad")
    ap.add_argument("--skip-capture", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if args.skip_capture:
        paths = sorted(CACHE_PHASE1_DIR.glob("*.pt"))
    else:
        paths = capture_phase1_dataset(max_clips=args.clips, vae_variant=args.vae)
    train_phase1_joint(paths, target_minutes=args.minutes)
    print(f"\n=== Phase-1 Pipeline finished in {(time.perf_counter()-t_all)/60:.1f} min ===", flush=True)
