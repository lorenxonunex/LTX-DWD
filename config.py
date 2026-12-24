"""Configuration for LTX-DWD Lab (Decoding Without a Decoder for LTX-2.3 / LTX-2.5)."""

from pathlib import Path

LAB_ROOT = Path("/home/lorenzo/ltx-dwd-lab")
STATIC_DIR = LAB_ROOT / "static"
CHECKPOINTS_DIR = LAB_ROOT / "checkpoints"
CACHE_DIR = LAB_ROOT / "cache"
OUTPUTS_DIR = LAB_ROOT / "outputs"
PREVIEWS_DIR = LAB_ROOT / "previews"
LOGS_DIR = LAB_ROOT / "logs"

for _d in (STATIC_DIR, CHECKPOINTS_DIR, CACHE_DIR, OUTPUTS_DIR, PREVIEWS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Read-only shared engine & checkpoint paths (never mutated or restarted)
FEYMAN_ENGINE_APP = Path(
    "/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/vendor/feyman-engine/app"
)
FEYMAN_PYTHON = FEYMAN_ENGINE_APP / "env/bin/python"
SHARED_CKPTS_DIR = Path("/run/media/lorenzo/Storage2 480GB/Compartido/Maestro/ckpts")

LTX25_DISTILLED_CKPT = SHARED_CKPTS_DIR / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"
LTX25_DEV_CKPT = SHARED_CKPTS_DIR / "ltx-2.5-22b-dev_diffusion_model_int8_convrot.safetensors"
LTX25_GEMMA_INT8 = SHARED_CKPTS_DIR / "gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors"
LTX25_FAST_VAE = SHARED_CKPTS_DIR / "ltx-2.5-22b_video_vae_bf16.safetensors"
LTX25_NAD_VAE = SHARED_CKPTS_DIR / "ltx-2.5-22b_diffusion_video_vae_bf16.safetensors"
LTX25_TAELTX_CKPT = SHARED_CKPTS_DIR / "preview_decoders/taeltx2_3.safetensors"
LTX25_DEFAULTS_JSON = FEYMAN_ENGINE_APP / "defaults/ltx2_25.json"

DEFAULT_DWD_CHECKPOINT = CHECKPOINTS_DIR / "ltx_dwd_v2_refiner.safetensors"
BENCHMARKS_JSONL = LOGS_DIR / "benchmarks.jsonl"
RUNS_LOG = LOGS_DIR / "runs.log"

# Optional NVIDIA RTX Video Super Resolution (read-only reuse from Storage4)
RTX_VSR_PYTHON = Path("/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/vendor/rtx-vsr/.venv/bin/python")
RTX_VSR_WORKER = Path("/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/app/rtx_vsr_worker.py")
FFMPEG_WRAPPER = Path("/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/vendor/feyman-engine/app/ffmpeg_wrappers/ffmpeg")
FFPROBE_WRAPPER = Path("/run/media/lorenzo/Storage4 500GB/FeymanField-standalone/vendor/feyman-engine/app/ffmpeg_wrappers/ffprobe")

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8088
