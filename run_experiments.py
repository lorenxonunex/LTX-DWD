"""
Automated experiment runner for LTX-DWD Lab (drives the live FastAPI server on :8088).

Usage:
  python run_experiments.py --phase baseline     # 1) 5s 720p baseline with native VAE
  python run_experiments.py --phase calib_clips  # 2) Diverse calibration clips (640x384 41f)
  python run_experiments.py --phase train        # 3) Phase-0 calibration of LTXDWDHead
  python run_experiments.py --phase test_dwd     # 4) 5s 720p tests WITHOUT VAE Decoder (same seed + unseen prompt)
  python run_experiments.py --phase all          # Run full suite end-to-end
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8088"


def api_get(path: str):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def api_post(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_job(label: str, poll_s: float = 5.0) -> dict:
    last_msg = ""
    t0 = time.time()
    while True:
        st = api_get("/api/status")
        job = st["job"]
        msg = f"[{label}] {job['progress_pct']:3d}% | {job['stage']} | {job['message']}"
        if msg != last_msg:
            print(f"({time.time() - t0:6.1f}s) {msg}", flush=True)
            last_msg = msg
        if not job["running"]:
            if job.get("error"):
                raise RuntimeError(f"{label} failed: {job['error']}")
            return st
        time.sleep(poll_s)


BASELINE_PROMPT = (
    "A cinematic medium shot of a golden retriever running along a sunlit Pacific beach at sunset, "
    "ocean waves splashing in slow motion, warm golden light reflecting on wet sand, crisp natural detail."
)

CALIB_PROMPTS = [
    (
        "calib_city_neon",
        101,
        "A rainy cyberpunk street in Tokyo at night, colorful neon signs reflecting on wet asphalt, "
        "pedestrians with clear umbrellas walking slowly, cinematic bokeh.",
    ),
    (
        "calib_portrait",
        202,
        "Close-up cinematic portrait of an artisan barista pouring latte art in a sunlit coffee shop, "
        "soft morning light through glass windows, rising steam, sharp facial detail.",
    ),
    (
        "calib_forest_drone",
        303,
        "Smooth aerial drone shot gliding over a lush emerald pine forest and a crystal-clear mountain river, "
        "sunbeams piercing morning mist, vibrant foliage texture.",
    ),
]

UNSEEN_TEST_PROMPT = (
    "A cinematic tracking shot of a red vintage sports car driving along a coastal mountain highway at golden hour, "
    "dramatic ocean cliffs on the left, sunlight glinting off the metallic hood and windshield, crisp motion."
)


def run_baseline():
    print("\n=== PHASE 1: Baseline 5s 720p CON VAE Nativo (Fast Conv VAE) ===", flush=True)
    api_post("/api/generate", {
        "prompt": BASELINE_PROMPT,
        "decode_mode": "vae_fast",
        "width": 1280,
        "height": 704,
        "num_frames": 121,
        "fps": 24.0,
        "seed": 42,
        "save_for_calibration": True,
        "tag": "01_baseline_5s_720p_vae_fast",
    })
    wait_job("baseline_5s_720p_vae_fast")


def run_calib_clips():
    print("\n=== PHASE 2: Diverse Calibration Clips (640x384, 41f) ===", flush=True)
    for tag, seed, prompt in CALIB_PROMPTS:
        api_post("/api/generate", {
            "prompt": prompt,
            "decode_mode": "vae_fast",
            "width": 640,
            "height": 384,
            "num_frames": 41,
            "fps": 24.0,
            "seed": seed,
            "save_for_calibration": True,
            "tag": tag,
        })
        wait_job(tag)


def run_train(steps: int = 350):
    print(f"\n=== PHASE 3: Phase-0 Calibration of LTXDWDHead ({steps} steps) ===", flush=True)
    api_post("/api/calibrate", {
        "steps": steps,
        "lr": 3e-4,
        "use_lpips": True,
        "resume": False,
    })
    wait_job("calibrate_dwd")


def run_test_dwd():
    print("\n=== PHASE 4A: 5s 720p A/B Same Seed (VAE Fast vs LTX-DWD sin VAE) ===", flush=True)
    api_post("/api/generate", {
        "prompt": BASELINE_PROMPT,
        "decode_mode": "ab_compare",
        "ab_vae_variant": "fast",
        "width": 1280,
        "height": 704,
        "num_frames": 121,
        "fps": 24.0,
        "seed": 42,
        "save_for_calibration": False,
        "tag": "02_ab_5s_720p_same_seed",
    })
    wait_job("ab_5s_720p_same_seed")

    print("\n=== PHASE 4B: 5s 720p PURE DWD ONLY (100% SIN VAE Decoder, cronometraje E2E real) ===", flush=True)
    api_post("/api/generate", {
        "prompt": UNSEEN_TEST_PROMPT,
        "decode_mode": "dwd_only",
        "width": 1280,
        "height": 704,
        "num_frames": 121,
        "fps": 24.0,
        "seed": 777,
        "save_for_calibration": False,
        "tag": "03_dwd_only_5s_720p_unseen_novae",
    })
    wait_job("dwd_only_5s_720p_unseen")

    print("\n=== PHASE 4C: 5s 720p A/B UNSEEN PROMPT (Calidad OOD honesta: VAE Fast vs LTX-DWD) ===", flush=True)
    api_post("/api/generate", {
        "prompt": UNSEEN_TEST_PROMPT,
        "decode_mode": "ab_compare",
        "ab_vae_variant": "fast",
        "width": 1280,
        "height": 704,
        "num_frames": 121,
        "fps": 24.0,
        "seed": 777,
        "save_for_calibration": False,
        "tag": "04_ab_5s_720p_unseen_ood",
    })
    wait_job("ab_5s_720p_unseen_ood")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["baseline", "calib_clips", "train", "test_dwd", "all"], default="all")
    parser.add_argument("--train-steps", type=int, default=350)
    args = parser.parse_args()

    if args.phase == "baseline":
        run_baseline()
    elif args.phase == "calib_clips":
        run_calib_clips()
    elif args.phase == "train":
        run_train(args.train_steps)
    elif args.phase == "test_dwd":
        run_test_dwd()
    elif args.phase == "all":
        run_baseline()
        run_calib_clips()
        run_train(args.train_steps)
        run_test_dwd()
    print("\nALL REQUESTED PHASES COMPLETED SUCCESSFULLY!", flush=True)
