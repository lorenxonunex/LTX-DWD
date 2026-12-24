"""
Real LTX-2.5 22B Distilled INT8 Runner with:
  - Step-by-step live telemetry & RGB latent previews (Stage 1, Upscaler x2, Stage 2, Decode)
  - Exact millisecond timing per stage (Text Encode, DiT Stage 1, Upscale, DiT Stage 2, VAE Decode vs DWD Decode, Total)
  - True hook on LTXModel._process_output capturing 4096-dim last-layer tokens `h` at t_final > 0
  - Four decode modes:
      * vae_fast   : Native LTX-2.5 Fast Conv VAE Decoder
      * vae_nad    : Native LTX-2.5 NAD Diffusion Video Decoder
      * dwd_only   : 100% WITHOUT VAE Video Decoder (direct pixel prediction from DiT tokens `h`)
      * ab_compare : Single DiT run, decodes BOTH Native VAE and LTX-DWD, measures PSNR/SSIM/LPIPS & Speedup
  - Automatic structured logging to logs/benchmarks.jsonl and logs/runs.log
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image
import torch

from config import (
    BENCHMARKS_JSONL,
    CACHE_DIR,
    DEFAULT_DWD_CHECKPOINT,
    FEYMAN_ENGINE_APP,
    FFMPEG_WRAPPER,
    FFPROBE_WRAPPER,
    LTX25_DEFAULTS_JSON,
    LTX25_DISTILLED_CKPT,
    LTX25_GEMMA_INT8,
    OUTPUTS_DIR,
    PREVIEWS_DIR,
    RTX_VSR_PYTHON,
    RTX_VSR_WORKER,
    RUNS_LOG,
    SHARED_CKPTS_DIR,
)
from ltx_dwd_head import (
    LTXDWDHead,
    attach_ltx_dwd_token_capture,
    compute_video_metrics,
    load_dwd_head,
    reset_dwd_capture,
)
from ltx_dwd_v2 import load_dwd_v2
from ltx_dwd_lora_phase1 import (
    attach_phase1_block_capture,
    attach_phase1_lora_to_ltx,
    load_phase1_pure_head,
    replay_phase1_lora_tail_live,
    set_phase1_capture_enabled,
    set_phase1_lora_active,
)

# Make feyman-engine importable (read-only reuse of MMGP + LTX2.5 runtime)
if str(FEYMAN_ENGINE_APP) not in sys.path:
    sys.path.insert(0, str(FEYMAN_ENGINE_APP))


def _append_run_log(line: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] {line}"
    print(msg, flush=True)
    with open(RUNS_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _append_benchmark(record: Dict[str, Any]) -> None:
    with open(BENCHMARKS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _gpu_stats() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"vram_used_gb": 0.0, "vram_peak_gb": 0.0, "vram_total_gb": 0.0}
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return {
        "vram_used_gb": round(max(alloc, reserved), 2),
        "vram_peak_gb": round(peak, 2),
        "vram_total_gb": round(total, 2),
    }


def _load_rgb_factors() -> tuple[torch.Tensor, torch.Tensor]:
    path = FEYMAN_ENGINE_APP / "models/ltx2/configs/ltx2_rgb_factors.json"
    data = json.load(open(path, "r", encoding="utf-8"))["ltx2_22B"]
    mat = torch.tensor(data["latent_rgb_factors"], dtype=torch.float32)  # [128, 3]
    bias = torch.tensor(data["latent_rgb_factors_bias"], dtype=torch.float32)  # [3]
    return mat, bias


def _latent_to_preview_png(latent: torch.Tensor, mat: torch.Tensor, bias: torch.Tensor, out_path: Path) -> Optional[str]:
    """Render a 4-frame filmstrip preview PNG from raw 128-ch LTX latent in ~2ms."""
    try:
        x = latent.detach().float().cpu()
        if x.dim() == 5:
            x = x[0]  # [128, F', H', W']
        if x.dim() != 4 or x.shape[0] != 128:
            return None
        f_p = x.shape[1]
        # Pick 4 evenly spaced frames for a filmstrip
        idxs = torch.linspace(0, max(f_p - 1, 0), min(4, max(f_p, 1))).long().tolist()
        frames = []
        for idx in idxs:
            sl = x[:, idx]  # [128, H', W']
            rgb = torch.einsum("chw,cd->dhw", sl, mat) + bias[:, None, None]
            rgb = ((rgb + 1.0) * 0.5).clamp(0.0, 1.0)
            arr = (rgb.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            img = Image.fromarray(arr).resize((320, 180), Image.Resampling.BILINEAR)
            frames.append(img)
        strip = Image.new("RGB", (320 * len(frames), 180))
        for i, im in enumerate(frames):
            strip.paste(im, (i * 320, 0))
        strip.save(str(out_path))
        return out_path.name
    except Exception:
        return None


def _save_mp4(
    video_fhwc_u8: np.ndarray,
    out_path: Path,
    fps: float = 24.0,
    audio_np: Optional[np.ndarray] = None,
    audio_sr: int = 24000,
) -> Path:
    """Encode [F, H, W, 3] uint8 frames (+ optional audio) to browser-playable H.264 MP4."""
    f, h, w, c = video_fhwc_u8.shape
    assert c == 3
    # Ensure even dimensions for yuv420p
    h2 = h - (h % 2)
    w2 = w - (w % 2)
    if h2 != h or w2 != w:
        video_fhwc_u8 = video_fhwc_u8[:, :h2, :w2, :]
        h, w = h2, w2

    tmp_wav = None
    if audio_np is not None and audio_np.size > 0:
        import wave

        tmp_wav = out_path.with_suffix(".tmp.wav")
        a = np.asarray(audio_np, dtype=np.float32)
        if a.ndim == 1:
            a = a[:, None]
        a = np.clip(a, -1.0, 1.0)
        pcm = (a * 32767.0).astype(np.int16)
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(pcm.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(int(audio_sr))
            wf.writeframes(pcm.tobytes())

    import shutil
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}",
        "-i", "-",
    ]
    if tmp_wav is not None and tmp_wav.is_file():
        cmd += ["-i", str(tmp_wav), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    raw_bytes = np.ascontiguousarray(video_fhwc_u8).tobytes()
    _, err = proc.communicate(input=raw_bytes)
    if tmp_wav is not None and tmp_wav.is_file():
        tmp_wav.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed: {err.decode(errors='replace')}")
    return out_path


def _save_side_by_side_mp4(
    left_fhwc_u8: np.ndarray,
    right_fhwc_u8: np.ndarray,
    out_path: Path,
    fps: float = 24.0,
    left_label: str = "VAE Decoder Nativo",
    right_label: str = "LTX-DWD (Sin VAE)",
    audio_np: Optional[np.ndarray] = None,
    audio_sr: int = 24000,
) -> Path:
    from PIL import ImageDraw

    n = min(left_fhwc_u8.shape[0], right_fhwc_u8.shape[0])
    h = min(left_fhwc_u8.shape[1], right_fhwc_u8.shape[1])
    w = min(left_fhwc_u8.shape[2], right_fhwc_u8.shape[2])
    # Scale each half to max 640px wide for smooth side-by-side playback
    scale = min(1.0, 640.0 / max(w, 1))
    sw = max(2, int(round(w * scale)) // 2 * 2)
    sh = max(2, int(round(h * scale)) // 2 * 2)

    out_frames = np.empty((n, sh, sw * 2 + 4, 3), dtype=np.uint8)
    for i in range(n):
        im_l = Image.fromarray(left_fhwc_u8[i, :h, :w]).resize((sw, sh), Image.Resampling.BILINEAR)
        im_r = Image.fromarray(right_fhwc_u8[i, :h, :w]).resize((sw, sh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (sw * 2 + 4, sh), (15, 23, 42))
        canvas.paste(im_l, (0, 0))
        canvas.paste(im_r, (sw + 4, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([8, 8, 220, 30], fill=(15, 23, 42))
        draw.text((14, 13), left_label, fill=(248, 250, 252))
        draw.rectangle([sw + 12, 8, sw + 240, 30], fill=(6, 95, 70))
        draw.text((sw + 18, 13), right_label, fill=(236, 253, 245))
        out_frames[i] = np.asarray(canvas, dtype=np.uint8)

    return _save_mp4(out_frames, out_path, fps=fps, audio_np=audio_np, audio_sr=audio_sr)


def _tensor_to_fhwc_u8(video_tensor: torch.Tensor) -> np.ndarray:
    """Normalize [3,F,H,W] or [F,H,W,3] or [1,3,F,H,W] tensor to [F,H,W,3] uint8."""
    v = video_tensor.detach().cpu()
    if v.dim() == 5:
        v = v[0]
    if v.dim() == 4 and v.shape[0] == 3 and v.shape[-1] != 3:
        v = v.permute(1, 2, 3, 0).contiguous()
    if v.dtype == torch.uint8:
        return v.numpy()
    vf = v.float()
    if vf.min() < -0.05:
        vf = (vf + 1.0) * 0.5
    return (vf.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)


class LTXDWDRunner:
    """Manages the LTX-2.5 22B Distilled INT8 runtime and LTX-DWD decoder head."""

    def __init__(self) -> None:
        self.model = None
        self.pipe = None
        self.offload_obj = None
        self.loaded_vae_variant: Optional[str] = None
        self.dwd_head: Optional[LTXDWDHead] = None
        self.dwd_meta: Dict[str, Any] = {}
        self.dwd_arch: str = ""
        self.dwd_ckpt_path: Optional[Path] = None
        self._rgb_mat, self._rgb_bias = _load_rgb_factors()

    def unload(self) -> None:
        if self.offload_obj is not None:
            try:
                self.offload_obj.release()
            except Exception:
                pass
            self.offload_obj = None
        self.model = None
        self.pipe = None
        self.loaded_vae_variant = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_dwd_head_loaded(self, ckpt_path: Path = DEFAULT_DWD_CHECKPOINT) -> bool:
        ckpt_path = Path(ckpt_path)
        if ckpt_path.is_file():
            from safetensors import safe_open
            with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {})
            arch = meta.get("arch", "v1")
            if arch == "ltx_dwd_phase1_lora_pure":
                self.dwd_head, self.dwd_meta = load_phase1_pure_head(
                    str(ckpt_path),
                    device="cpu",
                    dtype=torch.bfloat16,
                )
            elif arch == "ltx_dwd_v2_tae_refiner":
                self.dwd_head, self.dwd_meta = load_dwd_v2(
                    str(ckpt_path),
                    device="cpu",
                    dtype=torch.bfloat16,
                )
            else:
                self.dwd_head, self.dwd_meta = load_dwd_head(
                    str(ckpt_path),
                    device="cpu",
                    dtype=torch.bfloat16,
                )
            self.dwd_arch = arch
            self.dwd_ckpt_path = ckpt_path
            return True
        return False

    def ensure_ltx_loaded(
        self,
        vae_variant: str = "fast",
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> float:
        """Load LTX-2.5 22B Distilled INT8 ConvRot with MMGP profile 4 (12GB RTX 3060)."""
        vae_variant = "nad" if str(vae_variant).lower() == "nad" else "fast"
        if self.model is not None and self.loaded_vae_variant == vae_variant:
            return 0.0

        if self.model is not None:
            if emit:
                emit({"stage": "loading", "message": f"Cambiando VAE nativo a '{vae_variant}'..."})
            self.unload()

        t0 = time.perf_counter()
        if emit:
            emit({
                "stage": "loading",
                "step": 0,
                "total_steps": 1,
                "message": f"Cargando LTX-2.5 22B Distilled INT8 + MMGP Profile 4 (VAE={vae_variant})...",
            })
        _append_run_log(f"Loading LTX-2.5 22B Distilled INT8 (vae_variant={vae_variant}) with MMGP profile 4...")

        from shared.utils import files_locator as fl
        from shared.kernels import int8_backend
        from mmgp import offload, quant_router
        from models.ltx25.ltx25_handler import family_handler as ltx25_handler

        if not getattr(self, "_quant_registered", False):
            try:
                quant_router.unregister_handler(".fp8_quanto_bridge")
            except Exception:
                pass
            for _qh in (
                "shared.qtypes.scaled_fp8",
                "shared.qtypes.nvfp4",
                "shared.qtypes.nunchaku_int4",
                "shared.qtypes.nunchaku_fp4",
                "shared.qtypes.int8_convrot",
                "shared.qtypes.asym_w4a8_int8",
                "shared.qtypes.gguf",
            ):
                try:
                    quant_router.register_handler(_qh)
                except Exception:
                    pass
            int8_backend.configure("triton", 1)
            self._quant_registered = True

        fl.set_checkpoints_paths([str(SHARED_CKPTS_DIR)])

        model_def = json.load(open(LTX25_DEFAULTS_JSON, "r", encoding="utf-8"))["model"]
        model_def = dict(model_def)
        model_def["ltx2_pipeline"] = "distilled"
        model_def["ltx25_video_vae_default"] = vae_variant

        with torch.no_grad():
            if emit:
                emit({
                    "stage": "loading",
                    "progress_pct": 2,
                    "message": "Leyendo checkpoints LTX-2.5 22B INT8 + Gemma-4 12B + VAE desde Storage2...",
                    **_gpu_stats(),
                })
            model, pipe = ltx25_handler.load_model(
                model_filename=str(LTX25_DISTILLED_CKPT),
                model_type="ltx2_25",
                base_model_type="ltx2_25",
                model_def=model_def,
                dtype=torch.bfloat16,
                VAE_dtype=torch.bfloat16,
                text_encoder_filename=str(LTX25_GEMMA_INT8),
                ltx25_video_vae=vae_variant,
            )

            if emit:
                emit({
                    "stage": "loading",
                    "progress_pct": 4,
                    "message": "Configurando MMGP Profile 4 (offload 12GB VRAM, sin pin RAM)...",
                    **_gpu_stats(),
                })
            # Configure MMGP Profile 4 (LowRAM_LowVRAM) tuned for RTX 3060 12GB
            # pinnedMemory=False avoids locking 19GB in pinned host RAM (prevents desktop freezes)
            offload_obj = offload.profile(
                pipe,
                profile_no=4,
                compile="",
                quantizeTransformer=False,
                pinnedMemory=False,
                budgets={"transformer": 1200, "text_encoder": 100, "*": 3000},
            )

        # Install exact LTXModel._process_output hook for DWD last-layer token capture
        attach_ltx_dwd_token_capture(model.model)

        self.model = model
        self.pipe = pipe
        self.offload_obj = offload_obj
        self.loaded_vae_variant = vae_variant

        load_s = time.perf_counter() - t0
        _append_run_log(f"LTX-2.5 loaded in {load_s:.2f}s ({_gpu_stats()})")
        if emit:
            emit({
                "stage": "loading",
                "step": 1,
                "total_steps": 1,
                "elapsed_s": round(load_s, 2),
                "message": f"LTX-2.5 22B Distilled listo en {load_s:.1f}s.",
                **_gpu_stats(),
            })
        return load_s

    def generate(
        self,
        prompt: str,
        decode_mode: str = "vae_fast",  # vae_fast | vae_nad | dwd_only | ab_compare
        ab_vae_variant: str = "fast",   # fast | nad (used when decode_mode == ab_compare)
        width: int = 1280,
        height: int = 704,
        num_frames: int = 121,
        fps: float = 24.0,
        seed: int = 42,
        save_for_calibration: bool = False,
        rtx_vsr_scale: float = 0.0,     # 0.0=off, 1.5=1080p, 2.0=1440p
        rtx_vsr_quality: str = "ULTRA", # HIGH | ULTRA
        tag: str = "",
        dwd_ckpt: Path = DEFAULT_DWD_CHECKPOINT,
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a full LTX-2.5 video generation run with exact per-stage timing,
        step-by-step UI events + latent previews, and optional DWD decoding without VAE.
        """
        # Align dimensions to LTX-2.5 two-stage requirements (divisible by 64, frames = 8n+1)
        width = max(128, (int(width) // 64) * 64)
        height = max(128, (int(height) // 64) * 64)
        num_frames = max(9, int(round((int(num_frames) - 1) / 8.0)) * 8 + 1)
        duration_s = round((num_frames - 1) / float(fps), 2)

        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        if tag:
            safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:36]
            run_id = f"{run_id}_{safe_tag}"

        def send(ev: Dict[str, Any]) -> None:
            ev.setdefault("run_id", run_id)
            ev.setdefault("ts", time.time())
            if emit:
                emit(ev)

        if decode_mode in ("dwd_only", "ab_compare"):
            if not self.ensure_dwd_head_loaded(dwd_ckpt):
                raise RuntimeError(
                    f"No existe checkpoint DWD calibrado en {dwd_ckpt}. "
                    "Ejecuta primero la Fase 0 de calibración DWD."
                )

        vae_variant = "nad" if (decode_mode == "vae_nad" or (decode_mode == "ab_compare" and ab_vae_variant == "nad")) else "fast"
        load_s = self.ensure_ltx_loaded(vae_variant=vae_variant, emit=send)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_run_start = time.perf_counter()
        stage_times: Dict[str, float] = {"model_load_s": round(load_s, 3)}
        step_trace: List[Dict[str, Any]] = []

        # Enable exact token capture on LTXModel._process_output
        reset_dwd_capture(self.model.model, enabled=True)
        use_phase1_lora = (
            decode_mode in ("dwd_only", "ab_compare")
            and self.dwd_arch == "ltx_dwd_phase1_lora_pure"
            and self.dwd_ckpt_path is not None
        )
        if use_phase1_lora:
            attach_phase1_lora_to_ltx(self.model.model, self.dwd_ckpt_path)
            set_phase1_lora_active(self.model.model, False)
            attach_phase1_block_capture(self.model.model)
            set_phase1_capture_enabled(self.model.model, False)
        else:
            set_phase1_lora_active(self.model.model, False)
            set_phase1_capture_enabled(self.model.model, False)

        # Track live denoising passes & step timings
        tracker: Dict[str, Any] = {
            "pass_no": 0,
            "pass_steps": 8,
            "last_step_ts": time.perf_counter(),
            "stage1_start": None,
            "stage1_end": None,
            "stage2_start": None,
            "stage2_end": None,
            "decode_start": None,
            "vae_decode_s": 0.0,
            "dwd_decode_s": 0.0,
            "dwd_video_fhwc": None,
            "vae_video_fhwc": None,
            "captured_latent": None,
            "captured_h": None,
            "captured_grid": None,
        }

        send({
            "stage": "text_encode",
            "progress_pct": 4,
            "message": f"Codificando prompt con Gemma-4 12B INT8 ({width}x{height}, {num_frames}f = {duration_s}s)...",
            **_gpu_stats(),
        })
        _append_run_log(
            f"[{run_id}] START mode={decode_mode} res={width}x{height} frames={num_frames} ({duration_s}s) seed={seed}"
        )

        def step_callback(step_idx, preview_latents, is_reset=False, override_num_inference_steps=None, pass_no=1, **kw):
            now = time.perf_counter()
            if is_reset or step_idx < 0:
                tracker["pass_no"] = int(pass_no)
                if override_num_inference_steps is not None:
                    tracker["pass_steps"] = int(override_num_inference_steps)
                if int(pass_no) <= 1:
                    stage_times["text_encode_s"] = round(now - t_run_start, 3)
                    tracker["stage1_start"] = now
                    send({
                        "stage": "stage1",
                        "step": 0,
                        "total_steps": tracker["pass_steps"],
                        "progress_pct": 10,
                        "stage_times": dict(stage_times),
                        "message": f"Texto listo ({stage_times['text_encode_s']:.1f}s). Iniciando DiT Etapa 1 (half-res {width//2}x{height//2}, {tracker['pass_steps']} pasos)...",
                        **_gpu_stats(),
                    })
                else:
                    if tracker["stage1_end"] is not None:
                        stage_times["upscale_x2_s"] = round(now - tracker["stage1_end"], 3)
                    tracker["stage2_start"] = now
                    send({
                        "stage": "stage2",
                        "step": 0,
                        "total_steps": tracker["pass_steps"],
                        "progress_pct": 62,
                        "stage_times": dict(stage_times),
                        "message": f"Latent Upscaler x2 listo. Iniciando DiT Etapa 2 (full-res {width}x{height}, {tracker['pass_steps']} pasos, captura DWD en último paso)...",
                        **_gpu_stats(),
                    })
                tracker["last_step_ts"] = now
                return

            dt_step = now - tracker["last_step_ts"]
            tracker["last_step_ts"] = now
            cur_step = int(step_idx) + 1
            tot_steps = max(int(tracker["pass_steps"]), cur_step)
            pno = int(pass_no)

            preview_url = None
            if preview_latents is not None and torch.is_tensor(preview_latents):
                prev_file = PREVIEWS_DIR / f"{run_id}_p{pno}_s{cur_step}.png"
                fname = _latent_to_preview_png(preview_latents, self._rgb_mat, self._rgb_bias, prev_file)
                if fname:
                    preview_url = f"/previews/{fname}"

            if pno <= 1:
                pct = 10 + int(48 * (cur_step / tot_steps))
                stage_name = "stage1"
                if cur_step >= tot_steps:
                    tracker["stage1_end"] = now
                    stage_times["dit_stage1_s"] = round(now - (tracker["stage1_start"] or now), 3)
            else:
                pct = 62 + int(22 * (cur_step / tot_steps))
                stage_name = "stage2"
                if use_phase1_lora and cur_step == tot_steps - 1:
                    # Next DiT call is the FINAL Stage-2 call (t_final)!
                    if decode_mode == "dwd_only":
                        set_phase1_lora_active(self.model.model, True)
                    elif decode_mode == "ab_compare":
                        set_phase1_capture_enabled(self.model.model, True)
                if cur_step >= tot_steps:
                    if use_phase1_lora:
                        set_phase1_lora_active(self.model.model, False)
                        set_phase1_capture_enabled(self.model.model, False)
                    tracker["stage2_end"] = now
                    stage_times["dit_stage2_s"] = round(now - (tracker["stage2_start"] or now), 3)

            step_info = {
                "stage": stage_name,
                "pass_no": pno,
                "step": cur_step,
                "total_steps": tot_steps,
                "step_s": round(dt_step, 3),
                "elapsed_s": round(now - t_run_start, 2),
                "progress_pct": pct,
                "preview_url": preview_url,
                "stage_times": dict(stage_times),
                "message": (
                    f"{'DiT Etapa 1 (half-res)' if pno <= 1 else 'DiT Etapa 2 (full-res)'} "
                    f"paso {cur_step}/{tot_steps} ({dt_step:.2f}s/paso)"
                ),
                **_gpu_stats(),
            }
            step_trace.append({
                "stage": stage_name,
                "step": cur_step,
                "total_steps": tot_steps,
                "step_s": round(dt_step, 3),
                "elapsed_s": round(now - t_run_start, 2),
                "preview_url": preview_url,
            })
            send(step_info)

        # Intercept distilled.vae_decode_video_to_tensor cleanly (restored in finally)
        from models.ltx2.ltx_pipelines import distilled as distilled_mod

        orig_vae_decode = distilled_mod.vae_decode_video_to_tensor

        def intercepted_decode(
            latent,
            video_decoder,
            tiling_config=None,
            expected_frames=None,
            expected_height=None,
            expected_width=None,
            interrupt_check=None,
            generator=None,
        ):
            # Extract latent tensor [1, 128, F', H', W']
            lat_t = latent[0] if isinstance(latent, list) else latent
            lat_cpu = lat_t.detach().to(device="cpu", dtype=torch.bfloat16)
            fp, hp, wp = int(lat_cpu.shape[2]), int(lat_cpu.shape[3]), int(lat_cpu.shape[4])
            tracker["captured_latent"] = lat_cpu
            tracker["captured_grid"] = (fp, hp, wp)

            h_tokens = getattr(self.model.model, "_dwd_last_h", None)
            expected_t = fp * hp * wp
            if h_tokens is not None and h_tokens.shape[1] != expected_t:
                if h_tokens.shape[1] > expected_t:
                    h_tokens = h_tokens[:, :expected_t]
                else:
                    pad = expected_t - h_tokens.shape[1]
                    h_tokens = torch.cat([h_tokens, h_tokens[:, -1:].expand(-1, pad, -1)], dim=1)
                self.model.model._dwd_last_h = h_tokens
            tracker["captured_h"] = h_tokens

            dit_total = (
                stage_times.get("dit_stage1_s", 0.0)
                + stage_times.get("upscale_x2_s", 0.0)
                + stage_times.get("dit_stage2_s", 0.0)
            )
            stage_times["dit_total_s"] = round(dit_total, 3)

            send({
                "stage": "capture_tokens",
                "progress_pct": 85,
                "stage_times": dict(stage_times),
                "message": (
                    f"Tokens h de última capa capturados: {tuple(h_tokens.shape) if h_tokens is not None else None} "
                    f"(grid {fp}x{hp}x{wp}, {getattr(self.model.model, '_dwd_capture_count', 0)} llamadas DiT)."
                ),
                **_gpu_stats(),
            })

            # Clear GPU before decode (unload cached DiT blocks via MMGP so VAE/DWD gets full 12GB)
            if self.offload_obj is not None:
                try:
                    self.offload_obj.unload_all()
                except Exception:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # ---- PATH A: DWD ONLY (100% WITHOUT VAE DECODER) ----
            if decode_mode == "dwd_only":
                if h_tokens is None:
                    raise RuntimeError("No se capturaron tokens h de LTXModel._process_output.")
                send({
                    "stage": "decode_dwd",
                    "progress_pct": 88,
                    "message": "Decodificando SIN VAE Decoder con LTX-DWD Head directo desde tokens h...",
                    **_gpu_stats(),
                })
                t_dec = time.perf_counter()
                self.dwd_head.to(device="cuda", dtype=torch.bfloat16).eval()

                def _dwd_cb(ci, cn):
                    send({
                        "stage": "decode_dwd",
                        "progress_pct": 88 + int(8 * ci / max(cn, 1)),
                        "message": f"LTX-DWD (sin VAE) chunk temporal {ci}/{cn}...",
                        **_gpu_stats(),
                    })

                if self.dwd_arch == "ltx_dwd_phase1_lora_pure":
                    rgb_bcthw = self.dwd_head.decode_chunked(
                        h_tokens,
                        fp, hp, wp,
                        z_grid=lat_cpu,
                        chunk_f_lat=3,
                        overlap_f_lat=1,
                        target_num_frames=num_frames,
                        progress_cb=_dwd_cb,
                    )
                else:
                    rgb_bcthw = self.dwd_head.decode_chunked(
                        h_tokens,
                        (fp, hp, wp),
                        latent=lat_cpu,
                        chunk_latent_frames=4,
                        overlap_latent_frames=1,
                        progress_cb=_dwd_cb,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dwd_s = time.perf_counter() - t_dec
                self.dwd_head.to(device="cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                tracker["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["vae_decode_s"] = 0.0

                rgb_fhwc_u8 = _tensor_to_fhwc_u8(rgb_bcthw)
                tracker["dwd_video_fhwc"] = rgb_fhwc_u8
                # Return CPU uint8 [F, H, W, 3] outside inference_mode matching native contract
                with torch.inference_mode(False):
                    return torch.from_numpy(rgb_fhwc_u8.copy())

            # ---- PATH B: NATIVE VAE DECODER (vae_fast / vae_nad / ab_compare) ----
            send({
                "stage": "decode_vae",
                "progress_pct": 86,
                "message": f"Decodificando con VAE Video Decoder nativo ({vae_variant})...",
                **_gpu_stats(),
            })
            t_vae = time.perf_counter()
            vae_out = orig_vae_decode(
                latent,
                video_decoder,
                tiling_config=tiling_config,
                expected_frames=expected_frames,
                expected_height=expected_height,
                expected_width=expected_width,
                interrupt_check=interrupt_check,
                generator=generator,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vae_s = time.perf_counter() - t_vae
            tracker["vae_decode_s"] = round(vae_s, 3)
            stage_times["vae_decode_s"] = round(vae_s, 3)
            tracker["vae_video_fhwc"] = _tensor_to_fhwc_u8(vae_out)
            _append_run_log(f"[{run_id}] Native VAE ({vae_variant}) decode finished in {vae_s:.2f}s")

            # In ab_compare mode, ALSO decode the exact same tokens with LTX-DWD!
            if decode_mode == "ab_compare" and h_tokens is not None and self.dwd_head is not None:
                send({
                    "stage": "decode_dwd",
                    "progress_pct": 93,
                    "stage_times": dict(stage_times),
                    "message": f"VAE nativo terminó en {vae_s:.2f}s. Ejecutando LTX-DWD (sin VAE) sobre los mismos tokens h...",
                    **_gpu_stats(),
                })
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                t_dwd = time.perf_counter()
                h_for_dwd = h_tokens
                if self.dwd_arch == "ltx_dwd_phase1_lora_pure":
                    h_lora = replay_phase1_lora_tail_live(self.model.model, device="cuda")
                    if h_lora is not None:
                        h_for_dwd = h_lora
                    if self.offload_obj is not None:
                        try:
                            self.offload_obj.unload_all()
                        except Exception:
                            pass
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.dwd_head.to(device="cuda", dtype=torch.bfloat16).eval()
                    rgb_bcthw = self.dwd_head.decode_chunked(
                        h_for_dwd,
                        fp, hp, wp,
                        z_grid=lat_cpu,
                        chunk_f_lat=3,
                        overlap_f_lat=1,
                        target_num_frames=num_frames,
                    )
                else:
                    self.dwd_head.to(device="cuda", dtype=torch.bfloat16).eval()
                    rgb_bcthw = self.dwd_head.decode_chunked(
                        h_tokens,
                        (fp, hp, wp),
                        latent=lat_cpu,
                        chunk_latent_frames=4,
                        overlap_latent_frames=1,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dwd_s = time.perf_counter() - t_dwd
                self.dwd_head.to(device="cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                tracker["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["dwd_decode_s"] = round(dwd_s, 3)
                tracker["dwd_video_fhwc"] = _tensor_to_fhwc_u8(rgb_bcthw)
                _append_run_log(f"[{run_id}] LTX-DWD (sin VAE) decode finished in {dwd_s:.2f}s")

            return vae_out

        distilled_mod.vae_decode_video_to_tensor = intercepted_decode
        vae_tile_size = self.model.vae.get_VAE_tile_size(
            vae_config=3,
            device_mem_capacity=12000,
            mixed_precision=True,
            output_height=height,
            output_width=width,
        )
        try:
            with torch.no_grad():
                gen_result = self.model.generate(
                    input_prompt=prompt,
                    n_prompt="",
                    sampling_steps=8,
                    guide_scale=1.0,
                    frame_num=num_frames,
                    height=height,
                    width=width,
                    fps=fps,
                    seed=int(seed),
                    callback=step_callback,
                    VAE_tile_size=vae_tile_size,
                )
        finally:
            distilled_mod.vae_decode_video_to_tensor = orig_vae_decode
            reset_dwd_capture(self.model.model, enabled=False)
            set_phase1_lora_active(self.model.model, False)
            set_phase1_capture_enabled(self.model.model, False, clear=True)

        audio_np = gen_result.get("audio")
        audio_sr = int(gen_result.get("audio_sampling_rate", 24000))
        total_gen_s = time.perf_counter() - t_run_start
        stage_times["total_s"] = round(total_gen_s, 3)

        # Save outputs + compute quality metrics if both VAE & DWD exist
        send({
            "stage": "encoding",
            "progress_pct": 97,
            "stage_times": dict(stage_times),
            "message": "Codificando MP4 y calculando métricas...",
            **_gpu_stats(),
        })

        outputs_meta: Dict[str, Any] = {}
        metrics: Dict[str, Any] = {}

        if tracker["vae_video_fhwc"] is not None:
            vae_mp4 = OUTPUTS_DIR / f"{run_id}_vae_{vae_variant}.mp4"
            _save_mp4(tracker["vae_video_fhwc"], vae_mp4, fps=fps, audio_np=audio_np, audio_sr=audio_sr)
            outputs_meta["vae_video_url"] = f"/outputs/{vae_mp4.name}"
            outputs_meta["vae_video_path"] = str(vae_mp4)
            # Save middle keyframe PNG
            mid_f = tracker["vae_video_fhwc"].shape[0] // 2
            kf_path = OUTPUTS_DIR / f"{run_id}_vae_mid.png"
            Image.fromarray(tracker["vae_video_fhwc"][mid_f]).save(str(kf_path))
            outputs_meta["vae_mid_png"] = f"/outputs/{kf_path.name}"

        if tracker["dwd_video_fhwc"] is not None:
            dwd_mp4 = OUTPUTS_DIR / f"{run_id}_dwd_novae.mp4"
            _save_mp4(tracker["dwd_video_fhwc"], dwd_mp4, fps=fps, audio_np=audio_np, audio_sr=audio_sr)
            outputs_meta["dwd_video_url"] = f"/outputs/{dwd_mp4.name}"
            outputs_meta["dwd_video_path"] = str(dwd_mp4)
            mid_f = tracker["dwd_video_fhwc"].shape[0] // 2
            kf_path = OUTPUTS_DIR / f"{run_id}_dwd_mid.png"
            Image.fromarray(tracker["dwd_video_fhwc"][mid_f]).save(str(kf_path))
            outputs_meta["dwd_mid_png"] = f"/outputs/{kf_path.name}"

            # Optional NVIDIA RTX Video Super Resolution post-polish (Tensor Cores)
            if rtx_vsr_scale and float(rtx_vsr_scale) >= 1.1 and RTX_VSR_PYTHON.is_file() and RTX_VSR_WORKER.is_file():
                send({
                    "stage": "encoding",
                    "progress_pct": 98,
                    "stage_times": dict(stage_times),
                    "message": f"Aplicando RTX VSR {rtx_vsr_scale}x ({rtx_vsr_quality}) sobre salida LTX-DWD...",
                    **_gpu_stats(),
                })
                vsr_mp4 = OUTPUTS_DIR / f"{run_id}_dwd_rtxvsr_{rtx_vsr_scale}x.mp4"
                env = os.environ.copy()
                if FFMPEG_WRAPPER.is_file():
                    env["FFMPEG_BINARY"] = str(FFMPEG_WRAPPER)
                if FFPROBE_WRAPPER.is_file():
                    env["FFPROBE_BINARY"] = str(FFPROBE_WRAPPER)
                t_vsr = time.perf_counter()
                proc = subprocess.run(
                    [
                        str(RTX_VSR_PYTHON), str(RTX_VSR_WORKER),
                        "--input", str(dwd_mp4),
                        "--output", str(vsr_mp4),
                        "--scale", str(float(rtx_vsr_scale)),
                        "--quality", str(rtx_vsr_quality),
                    ],
                    env=env, capture_output=True, text=True,
                )
                vsr_s = time.perf_counter() - t_vsr
                if proc.returncode == 0 and vsr_mp4.is_file():
                    stage_times["rtx_vsr_s"] = round(vsr_s, 3)
                    stage_times["total_with_vsr_s"] = round(time.perf_counter() - t_run_start, 3)
                    outputs_meta["vsr_video_url"] = f"/outputs/{vsr_mp4.name}"
                    outputs_meta["vsr_video_path"] = str(vsr_mp4)
                    _append_run_log(f"[{run_id}] RTX VSR {rtx_vsr_scale}x ({rtx_vsr_quality}) finished in {vsr_s:.2f}s")
                else:
                    _append_run_log(f"[{run_id}] RTX VSR warning: {proc.stderr[-300:]}")

        if tracker["vae_video_fhwc"] is not None and tracker["dwd_video_fhwc"] is not None:
            cmp_mp4 = OUTPUTS_DIR / f"{run_id}_compare_vae_vs_dwd.mp4"
            _save_side_by_side_mp4(
                tracker["vae_video_fhwc"],
                tracker["dwd_video_fhwc"],
                cmp_mp4,
                fps=fps,
                left_label=f"VAE {vae_variant} ({tracker['vae_decode_s']:.2f}s)",
                right_label=f"LTX-DWD sin VAE ({tracker['dwd_decode_s']:.2f}s)",
                audio_np=audio_np,
                audio_sr=audio_sr,
            )
            outputs_meta["compare_video_url"] = f"/outputs/{cmp_mp4.name}"
            outputs_meta["compare_video_path"] = str(cmp_mp4)

            p_cthw = torch.from_numpy(tracker["dwd_video_fhwc"]).permute(3, 0, 1, 2).float() / 255.0
            r_cthw = torch.from_numpy(tracker["vae_video_fhwc"]).permute(3, 0, 1, 2).float() / 255.0
            metrics = compute_video_metrics(p_cthw, r_cthw, device="cuda")
            if tracker["dwd_decode_s"] > 0 and tracker["vae_decode_s"] > 0:
                metrics["decode_speedup_x"] = round(tracker["vae_decode_s"] / tracker["dwd_decode_s"], 2)
                # Compute hypothetical end-to-end totals for clean A/B timing comparison
                base_e2e = total_gen_s - tracker["dwd_decode_s"]
                dwd_e2e = total_gen_s - tracker["vae_decode_s"]
                stage_times["e2e_vae_s"] = round(base_e2e, 3)
                stage_times["e2e_dwd_s"] = round(dwd_e2e, 3)
                metrics["e2e_speedup_x"] = round(base_e2e / max(dwd_e2e, 0.001), 2)

        # Save calibration sample (h_tokens, latent, target_rgb in [-1,1]) if requested
        cache_file = None
        h_final = tracker.get("captured_h")
        if save_for_calibration and h_final is not None and tracker["vae_video_fhwc"] is not None:
            rgb_cthw = (torch.from_numpy(tracker["vae_video_fhwc"]).permute(3, 0, 1, 2).float() / 127.5 - 1.0).to(
                torch.float16
            )
            cache_path = CACHE_DIR / f"sample_{run_id}.pt"
            torch.save(
                {
                    "run_id": run_id,
                    "prompt": prompt,
                    "vae_variant": vae_variant,
                    "seed": int(seed),
                    "width": width,
                    "height": height,
                    "num_frames": num_frames,
                    "grid_shape": tracker["captured_grid"],
                    "h_tokens": h_final.cpu(),
                    "latent": tracker["captured_latent"].cpu() if tracker["captured_latent"] is not None else None,
                    "target_rgb": rgb_cthw,
                },
                str(cache_path),
            )
            cache_file = str(cache_path)
            _append_run_log(f"[{run_id}] Saved calibration cache -> {cache_path.name}")

        record = {
            "run_id": run_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tag": tag,
            "decode_mode": decode_mode,
            "vae_variant": vae_variant if decode_mode != "dwd_only" else "none",
            "prompt": prompt,
            "seed": int(seed),
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "duration_s": duration_s,
            "token_grid": list(tracker["captured_grid"]) if tracker["captured_grid"] else None,
            "stage_times": stage_times,
            "metrics": metrics,
            "gpu": _gpu_stats(),
            "outputs": outputs_meta,
            "cache_file": cache_file,
            "step_trace": step_trace,
        }

        _append_benchmark(record)
        _append_run_log(
            f"[{run_id}] DONE mode={decode_mode} total={stage_times['total_s']:.2f}s "
            f"dit={stage_times.get('dit_total_s', 0):.2f}s vae={stage_times.get('vae_decode_s', 0):.2f}s "
            f"dwd={stage_times.get('dwd_decode_s', 0):.2f}s metrics={metrics}"
        )

        send({
            "stage": "done",
            "progress_pct": 100,
            "stage_times": stage_times,
            "metrics": metrics,
            "outputs": outputs_meta,
            "record": record,
            "message": f"Completado en {stage_times['total_s']:.2f}s.",
            **_gpu_stats(),
        })
        return record
