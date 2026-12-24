"""
LTX-DWD Lab Web Server (FastAPI, port 8088).

Endpoints:
  GET  /                    -> Interactive Step-by-Step LTX-DWD Web UI
  GET  /api/status          -> GPU status, model state, DWD checkpoint info, active job state
  GET  /api/stream          -> SSE real-time stream of step-by-step generation & calibration events
  POST /api/generate        -> Start a generation run (vae_fast | vae_nad | dwd_only | ab_compare)
  POST /api/calibrate       -> Start Phase-0 DWD Head calibration on cached (h, RGB) samples
  GET  /api/benchmarks      -> All timed benchmark records (logs/benchmarks.jsonl)
  GET  /api/logs            -> Tail of logs/runs.log
  GET  /api/files           -> Inventory of lab files (checkpoints, cache, outputs, logs)
  POST /api/unload          -> Unload LTX model from VRAM/RAM
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    BENCHMARKS_JSONL,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_DWD_CHECKPOINT,
    LAB_ROOT,
    LOGS_DIR,
    OUTPUTS_DIR,
    PREVIEWS_DIR,
    RUNS_LOG,
    SERVER_HOST,
    SERVER_PORT,
    STATIC_DIR,
)
from ltx_runner import LTXDWDRunner, _append_run_log, _gpu_stats
from train_dwd import list_cached_samples, train_dwd_phase0

app = FastAPI(title="LTX-DWD Lab (Decoding Without a Decoder)", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/previews", StaticFiles(directory=str(PREVIEWS_DIR)), name="previews")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

runner = LTXDWDRunner()
job_lock = threading.Lock()
state_lock = threading.Lock()

active_job: Dict[str, Any] = {
    "running": False,
    "kind": None,
    "stage": "idle",
    "progress_pct": 0,
    "message": "Listo para generar o calibrar.",
    "started_at": None,
    "last_event": None,
    "events": [],
    "error": None,
}

sse_subscribers: List[queue.Queue] = []


def _broadcast(event: Dict[str, Any]) -> None:
    with state_lock:
        active_job["stage"] = event.get("stage", active_job["stage"])
        if "progress_pct" in event:
            active_job["progress_pct"] = event["progress_pct"]
        if "message" in event:
            active_job["message"] = event["message"]
        active_job["last_event"] = event
        active_job["events"].append(event)
        if len(active_job["events"]) > 120:
            active_job["events"] = active_job["events"][-120:]
        dead = []
        for q in sse_subscribers:
            try:
                q.put_nowait(event)
            except Exception:
                dead.append(q)
        for q in dead:
            if q in sse_subscribers:
                sse_subscribers.remove(q)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        default=(
            "A cinematic medium shot of a golden retriever running along a sunlit Pacific beach at sunset, "
            "ocean waves splashing in slow motion, warm golden light reflecting on wet sand, crisp film grain."
        )
    )
    decode_mode: str = Field(default="ab_compare", description="vae_fast | vae_nad | dwd_only | ab_compare")
    ab_vae_variant: str = Field(default="fast", description="fast | nad (when decode_mode == ab_compare)")
    width: int = Field(default=1280, ge=256, le=1920)
    height: int = Field(default=704, ge=256, le=1088)
    num_frames: int = Field(default=121, ge=9, le=241)
    fps: float = Field(default=24.0, ge=8.0, le=30.0)
    seed: int = Field(default=42)
    save_for_calibration: bool = Field(default=True)
    rtx_vsr_scale: float = Field(default=1.5, ge=0.0, le=3.0)
    rtx_vsr_quality: str = Field(default="ULTRA")
    dwd_ckpt: str = Field(default="", description="Optional checkpoint filename inside checkpoints/")
    tag: str = Field(default="")


class CalibrateRequest(BaseModel):
    steps: int = Field(default=800, ge=20, le=50000)
    target_minutes: float = Field(default=0.0, ge=0.0, le=180.0)
    lr: float = Field(default=2.0e-4, gt=0.0, lt=0.1)
    use_lpips: bool = Field(default=True)
    use_gan: bool = Field(default=True)
    resume: bool = Field(default=False)


def _read_benchmarks() -> List[Dict[str, Any]]:
    if not BENCHMARKS_JSONL.is_file():
        return []
    out = []
    with open(BENCHMARKS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return list(reversed(out))


@app.get("/", response_class=HTMLResponse)
def index():
    html_file = STATIC_DIR / "index.html"
    if not html_file.is_file():
        return HTMLResponse("<h1>LTX-DWD Lab</h1><p>UI not found.</p>", status_code=500)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/status")
def get_status():
    dwd_exists = DEFAULT_DWD_CHECKPOINT.is_file()
    dwd_meta = {}
    if dwd_exists:
        try:
            from safetensors import safe_open
            with safe_open(str(DEFAULT_DWD_CHECKPOINT), framework="pt", device="cpu") as f:
                dwd_meta = dict(f.metadata() or {})
        except Exception:
            pass
    cal_file = LOGS_DIR / "calibration_last.json"
    cal_summary = None
    if cal_file.is_file():
        try:
            cal_summary = json.loads(cal_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    with state_lock:
        job_copy = {
            "running": active_job["running"],
            "kind": active_job["kind"],
            "stage": active_job["stage"],
            "progress_pct": active_job["progress_pct"],
            "message": active_job["message"],
            "started_at": active_job["started_at"],
            "error": active_job["error"],
            "last_event": active_job["last_event"],
            "recent_events": active_job["events"][-30:],
        }

    return {
        "gpu": _gpu_stats(),
        "ltx_loaded": runner.model is not None,
        "loaded_vae_variant": runner.loaded_vae_variant,
        "dwd_ready": dwd_exists,
        "dwd_checkpoint": str(DEFAULT_DWD_CHECKPOINT),
        "dwd_meta": dwd_meta,
        "cached_samples": [p.name for p in list_cached_samples()],
        "calibration_last": cal_summary,
        "job": job_copy,
        "port": SERVER_PORT,
    }


@app.get("/api/stream")
async def stream_events():
    q: queue.Queue = queue.Queue(maxsize=200)
    with state_lock:
        sse_subscribers.append(q)
        snapshot = active_job["last_event"]

    async def gen():
        try:
            if snapshot is not None:
                yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            while True:
                try:
                    ev = await asyncio.get_event_loop().run_in_executor(None, q.get, True, 15.0)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    yield f"data: {json.dumps({'stage': 'heartbeat', 'gpu': _gpu_stats(), 'ts': time.time()})}\n\n"
        finally:
            with state_lock:
                if q in sse_subscribers:
                    sse_subscribers.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/generate")
def start_generate(req: GenerateRequest):
    if not job_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay una tarea corriendo en GPU. Espera a que termine.")

    with state_lock:
        active_job.update({
            "running": True,
            "kind": "generate",
            "stage": "starting",
            "progress_pct": 1,
            "message": f"Iniciando generación ({req.decode_mode}, {req.width}x{req.height}, {req.num_frames}f)...",
            "started_at": time.time(),
            "error": None,
            "events": [],
        })

    def _worker():
        try:
            ckpt_path = DEFAULT_DWD_CHECKPOINT
            if req.dwd_ckpt:
                cand = CHECKPOINTS_DIR / Path(req.dwd_ckpt).name
                if cand.is_file():
                    ckpt_path = cand
            runner.generate(
                prompt=req.prompt,
                decode_mode=req.decode_mode,
                ab_vae_variant=req.ab_vae_variant,
                width=req.width,
                height=req.height,
                num_frames=req.num_frames,
                fps=req.fps,
                seed=req.seed,
                save_for_calibration=req.save_for_calibration,
                rtx_vsr_scale=req.rtx_vsr_scale,
                rtx_vsr_quality=req.rtx_vsr_quality,
                tag=req.tag,
                dwd_ckpt=ckpt_path,
                emit=_broadcast,
            )
        except Exception as e:
            import traceback
            err_msg = f"Error en generación: {e}"
            _append_run_log(err_msg + "\n" + traceback.format_exc())
            with state_lock:
                active_job["error"] = str(e)
            _broadcast({"stage": "error", "progress_pct": 0, "message": err_msg, "error": str(e)})
        finally:
            with state_lock:
                active_job["running"] = False
            job_lock.release()

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "decode_mode": req.decode_mode}


@app.post("/api/calibrate")
def start_calibrate(req: CalibrateRequest):
    if not job_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay una tarea corriendo en GPU.")

    with state_lock:
        active_job.update({
            "running": True,
            "kind": "calibrate",
            "stage": "calibrating",
            "progress_pct": 1,
            "message": f"Iniciando calibración Fase 0 de LTX-DWD ({req.steps} pasos)...",
            "started_at": time.time(),
            "error": None,
            "events": [],
        })

    def _worker():
        try:
            # Release LTX DiT VRAM temporarily so calibration has full 12GB headroom
            if runner.model is not None:
                _broadcast({"stage": "calibrating", "progress_pct": 2, "message": "Liberando VRAM del DiT antes de entrenar LTX-DWD..."})
                runner.unload()

            def _cb(entry: Dict[str, Any]):
                pct = 5 + int(93 * (entry.get("pct_override", 0) / 100.0)) if entry.get("target_s", 0) > 0 else 5 + int(93 * entry["step"] / max(entry["total_steps"], 1))
                _broadcast({
                    "stage": "calibrating",
                    "progress_pct": min(99, pct),
                    "step": entry["step"],
                    "total_steps": entry["total_steps"],
                    "train_metrics": entry,
                    "message": (
                        f"Entrenando LTX-DWD v2.5 paso {entry['step']} ({entry['elapsed_s']:.0f}s) · "
                        f"L1={entry['l1']:.4f} · LPIPS={entry['lpips']:.4f} · FFT={entry.get('fft', 0):.4f} · D={entry.get('d_loss', 0):.3f}"
                    ),
                    **_gpu_stats(),
                })

            res = train_dwd_phase0(
                steps=req.steps,
                target_minutes=req.target_minutes,
                lr=req.lr,
                use_lpips=req.use_lpips,
                use_gan=req.use_gan,
                resume_ckpt=DEFAULT_DWD_CHECKPOINT if req.resume else None,
                progress_cb=_cb,
            )
            _append_run_log(
                f"Calibration Phase 0 DONE: steps={res['steps']} time={res['train_seconds']}s "
                f"samples={res['num_samples']} final={res['final_metrics']}"
            )
            _broadcast({
                "stage": "calibration_done",
                "progress_pct": 100,
                "calibration": res,
                "message": f"LTX-DWD calibrado en {res['train_seconds']:.1f}s (L1={res['final_metrics'].get('l1')}, LPIPS={res['final_metrics'].get('lpips')}).",
                **_gpu_stats(),
            })
        except Exception as e:
            err_msg = f"Error en calibración DWD: {e}"
            _append_run_log(err_msg)
            with state_lock:
                active_job["error"] = str(e)
            _broadcast({"stage": "error", "progress_pct": 0, "message": err_msg, "error": str(e)})
        finally:
            with state_lock:
                active_job["running"] = False
            job_lock.release()

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "steps": req.steps}


@app.post("/api/unload")
def unload_models():
    if not job_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="No se puede descargar mientras corre un job.")
    try:
        runner.unload()
        return {"ok": True, "gpu": _gpu_stats()}
    finally:
        job_lock.release()


@app.get("/api/benchmarks")
def get_benchmarks():
    return {"benchmarks": _read_benchmarks()}


@app.get("/api/logs")
def get_logs(lines: int = 120):
    if not RUNS_LOG.is_file():
        return {"lines": []}
    all_lines = RUNS_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"lines": all_lines[-max(1, min(lines, 1000)) :]}


@app.get("/api/files")
def get_files():
    def _scan(folder: Path, url_prefix: Optional[str] = None):
        items = []
        if folder.is_dir():
            for p in sorted(folder.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_file():
                    items.append({
                        "name": p.name,
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
                        "url": f"{url_prefix}/{p.name}" if url_prefix else None,
                    })
        return items

    return {
        "lab_root": str(LAB_ROOT),
        "code_files": [p.name for p in sorted(LAB_ROOT.glob("*.py"))] + ["static/index.html", "start.sh", "README.md"],
        "checkpoints": _scan(CHECKPOINTS_DIR),
        "cache": _scan(CACHE_DIR),
        "outputs": _scan(OUTPUTS_DIR, "/outputs"),
        "logs": _scan(LOGS_DIR),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")
