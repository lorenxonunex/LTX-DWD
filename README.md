# LTX-DWD: Decoding Without a Decoder for LTX-2.3 & LTX-2.5 (22B)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](requirements.txt)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_3060_12GB-76b900.svg)](#benchmarks)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF-red.svg)](docs/LTX_DWD_Technical_Report.pdf)

An open-source research codebase, interactive step-by-step web laboratory, and full empirical study investigating **Decoding Without a Decoder (DWD)**—inspired by `pi-H3` ([arXiv:2611.22287](https://arxiv.org/abs/2611.22287), LakonLab)—applied to **Lightricks LTX-2.3 and LTX-2.5 (22B Distilled INT8 ConvRot)** on a single consumer **RTX 3060 12 GB**.

> **Full Technical Report:** Read the complete multi-page report with mathematical derivations, all 30 timed benchmarks, training curves, visual post-mortems, and community roadmap in **[docs/LTX_DWD_Technical_Report.pdf](docs/LTX_DWD_Technical_Report.pdf)**.

---

## Why This Project Exists

On a 12 GB consumer GPU, generating a **5.0-second 720p video** (`1280×704`, 121 frames @ 24 fps) with LTX-2.5 takes ~96–110 s for the two-stage DiT, but decoding with LTX-2.5's high-detail **NAD Diffusion Video VAE** takes **5.5–7.0+ minutes** (~70% of total runtime), and even the **Fast Conv VAE** takes **~34.6 s** (54.9 s at 900p).

We built and benchmarked **four decoder-free architectures** directly on top of LTX-2.5's 48-layer DiT (`4096-d` video tokens `h`):

1. **v1 (`ltx_dwd_head.py`)** — 13.90M scratch 3D causal conv + `PixelShuffle(4)` head (0% VAE / 0% TAELTX, frozen DiT).
2. **v2 (`ltx_dwd_v2.py`)** — 10.81M pretrained `TAELTX2.3` trunk + zero-init DiT `h`-token injection + half-res residual refiner (no GAN, frozen DiT).
3. **v2.5 (`ltx_dwd_v2.py` + `train_dwd.py`)** — 11.47M direct `h→half-res` bridge + 10 NAD teacher clips (3× weighted) + SpectralNorm PatchGAN + 2D FFT + EMA + optional NVIDIA RTX VSR (`1.25× / 1.5× / 2.0×`).
4. **Option 1 (`ltx_dwd_lora_phase1.py` + `train_phase1_pipeline.py`)** — True Phase-1 `arXiv:2611.22287` **LoRA (rank 32, 9.45M params) on LTX-2.5's last 4 INT8 ConvRot blocks (`blocks[44..47]`)** (activated strictly on the final DiT call so calls 1..10 are 100% untouched!) + **17.56M `LTXDWDPureHead` (0% VAE / 0% TAELTX)** with exact Hadamard ConvRot un-rotation (`cosine = 0.999685`), orthogonal differentiable `DiffRoPE`, and differentiable `X0Model` velocity-noise cancellation.

---

## Key Results (5.0 s @ 720p · 1280×704 · 121f · RTX 3060 12 GB)

![Decode Speedup and Unseen Quality](assets/fig1_decode_speedup_and_quality.png)

| Method | Decode (5s 720p) | Speedup vs Fast VAE (vs 7m NAD) | Seed 777 Unseen (PSNR / SSIM / LPIPS ↓) | Seed 999 Unseen (PSNR / SSIM / LPIPS ↓) | Peak VRAM |
|---|---:|---:|---|---|---:|
| **LTX-2.5 NAD Diffusion VAE** | ~331–420 s | 0.08× (1×) | Teacher Reference | Teacher Reference | ~6–9 GB |
| **LTX-2.5 Fast Conv VAE** | 34.60 s | 1.00× (12×) | Reference | Reference | 4.25 GB |
| **LTX-DWD v1** (Scratch, 0% VAE/TAE) | 4.22 s | 8.40× (~100×) | 22.01 dB / 0.7415 / 0.4645 | — | 2.59 GB |
| **LTX-DWD v2** (`TAE + h`, No GAN) | **1.75 s** | **19.98× (~240×)** | **27.82 dB** / 0.8694 / **0.2092** | — | **2.33 GB** |
| **LTX-DWD v2.5** (`TAE + h + GAN`) | **2.50 s** | **13.73× (~168×)** | 27.69 dB / **0.8718** / 0.2106 | **25.80 dB / 0.7829 / 0.2876** | 4.26 GB |
| **Option 1** (`blocks[44..47]` LoRA + Pure Head, **0% VAE/TAE**) | 10.76 s | 3.26× (~39×) | 23.20 dB / 0.8220 / 0.3367 | 22.44 dB / 0.6346 / 0.4475 | 4.27 GB |

### Honest Visual Comparison (Held-Out Unseen Prompts)

![Unseen Red Car Visual Comparison](assets/fig3_visual_red_car_seed777.png)

![Unseen Rain Portrait Visual Comparison](assets/fig4_visual_rain_portrait_seed999.png)

**Why we are open-sourcing this right now:**
- The core engineering—INT8 ConvRot Hadamard un-rotation, exact `cosine = 0.999685` differentiable `Phase1DiTTail` (`blocks[44..47]` in `2.38 GB VRAM`), `DiffRoPE`, `X0Model` velocity-noise cancellation (`z0_lora = z0 - 0.421875*(v_pred - v_ref)`), zero-overhead call-11-only LoRA activation, and the live FastAPI + SSE benchmarking lab—is **complete and verified**.
- The remaining quality gap (painterly PatchGAN blobs on 14 clips in v2.5; wavy frequency ripples from 14-clip random initialization in Option 1) is a **data-scale and head-capacity bottleneck** on a single 12 GB GPU. Contributions from the community with 24–80 GB GPUs or larger datasets can immediately build on this exact codebase!

---

## Quickstart (No Model Weights Included)

> **Note:** Per repository policy, **no model checkpoints (`*.safetensors`, `*.pt`) or large video outputs (`*.mp4`) are included in this repo.** You must provide your own LTX-2.5 22B weights and runtime environment.

### Model weights used

The benchmark and training runs used these pretrained LTX files from the shared checkpoint directory:

| Component | Exact checkpoint | Use in this project |
|---|---|---|
| LTX-2.5 Distilled DiT | `ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors` | Main video transformer used for generation and hidden-state capture. |
| Gemma 4 text encoder | `gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors` | Prompt encoding for the LTX-2.5 runtime. |
| Fast Conv Video VAE | `ltx-2.5-22b_video_vae_bf16.safetensors` | Native VAE baseline and Fast VAE calibration samples. |
| NAD Diffusion Video VAE | `ltx-2.5-22b_diffusion_video_vae_bf16.safetensors` | High-detail teacher clips used for v2.5 and Phase-1 training. |
| TAELTX 2.3 | `preview_decoders/taeltx2_3.safetensors` | Pretrained decoder trunk used by v2/v2.5; not used by v1 or Option 1. |

The project-trained decoder checkpoints were `ltx_dwd_head_v1.safetensors` (legacy v1), `ltx_dwd_v2_refiner.safetensors` (v2/v2.5, the lab's default), and `ltx_dwd_phase1_lora_pure.safetensors` (Option 1). These files are generated locally and are excluded from Git; they are not bundled here.

### 1. Configure Paths via Environment Variables
```bash
export LTX_DWD_ENGINE_APP="/path/to/ltx25-engine/app"
export LTX_DWD_PYTHON="/path/to/ltx25-engine/app/env/bin/python"
export LTX_DWD_CKPTS_DIR="/path/to/ltx25/checkpoints"
# Optional: NVIDIA RTX Video Super Resolution worker
export LTX_DWD_RTX_VSR_PYTHON="/path/to/rtx-vsr/.venv/bin/python"
export LTX_DWD_RTX_VSR_WORKER="/path/to/rtx_vsr_worker.py"
```

### 2. Install Extra Lab Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Interactive Step-by-Step Web Lab
```bash
./start.sh
# Open http://127.0.0.1:8088
```

### 4. Train / Reproduce Pipelines
```bash
# Reproduce Option 1 (Phase-1 DiT blocks[44..47] LoRA + 100% Pure DWD Head, 0% VAE / 0% TAELTX)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_phase1_pipeline.py --clips 14 --minutes 24 --vae nad

# Reproduce v2.5 (TAELTX2.3 + h-token injection + NAD distillation + PatchGAN + EMA)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_v25_pipeline.py
```

---

## Community Call: 4 High-Impact Next Experiments

See **Section 10** of [docs/LTX_DWD_Technical_Report.pdf](docs/LTX_DWD_Technical_Report.pdf) for full details:
1. **1-Step DiT Teacher-Forcing Dataset Factory:** Encode 500–5,000 real 720p/1080p videos with the fast LTX VAE Encoder (~1 s), inject `σ = 0.421875`, and run **1 single DiT pass** (~3 s) to scale training diversity 100× without ever running a VAE Decoder.
2. **Multi-Tap DiT Layers (`32, 40, 44, 48`) + Exact 3D Haar Wavelet (IDWT) Head:** Matches LTX's `2³ × 2⁵ × 2⁵` compression cleanly in frequency bands without standing-wave ripples.
3. **Transformer Pixel Refiner (like `pi-H3`'s `SolH3DWDHead`) + Deeper Phase-1 LoRA (`blocks[36..47]` or all 48 blocks)** on 24–80 GB GPUs.
4. **One-Step Pixel-Flow Refiner Head:** Lightweight 1–2 step Rectified Flow pixel head conditioned on `h_lora` for crisp stochastic micro-details (raindrops, hair, skin pores) without L1 blur or PatchGAN artifacts.

## License
MIT License — see [LICENSE](LICENSE).
