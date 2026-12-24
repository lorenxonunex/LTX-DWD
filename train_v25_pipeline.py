"""
Full ~30-minute LTX-DWD v2.5 Training & Verification Pipeline:
  1. Generate 10 diverse teacher clips (640x384, 33f) decoded with LTX-2.5's ultra-sharp
     NAD Diffusion Video Decoder (~7-9 min total).
  2. Train LTXDWDv2Refiner (4x48ch + direct h->half-res bridge + PatchGAN + FFT + LPIPS + EMA)
     for 22 minutes on RTX 3060 (~8,000-12,000 steps!).
  3. Run final 5s @ 720p A/B verification (both same unseen red car seed 777 AND brand-new
     unseen cinematic portrait seed 999) + NVIDIA RTX VSR 1.5x ULTRA (1080p)!
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, "/home/lorenzo/ltx-dwd-lab")
from run_experiments import api_post, wait_job, UNSEEN_TEST_PROMPT

NAD_TEACHER_CLIPS = [
    ("nad_face_closeup", 1001, "Extreme close-up cinematic portrait of a young woman in warm golden sunlight, sharp eyes with catchlights, fine skin texture, individual hair strands blowing gently, shallow depth of field."),
    ("nad_red_ferrari", 1002, "Sleek glossy crimson red sports car parked on rain-slicked city asphalt at night, vibrant neon reflections on wet paint and chrome trim, crisp sharp focus."),
    ("nad_text_bookstore", 1003, "Vintage cozy bookstore storefront in daylight with crisp legible gold lettering reading OPEN 24 HOURS on a dark green wooden sign, red brick wall, glass window reflections."),
    ("nad_hands_cooking", 1004, "Close-up overhead shot of a chef slicing fresh bright red tomatoes and green basil leaves with a shiny steel knife on a rustic oak cutting board, crisp droplets of juice."),
    ("nad_snow_leopard", 1005, "Documentary wildlife close-up of a snow leopard walking slowly through fresh white snow, ultra-detailed spotted fur, crisp whiskers, icy blue mountains behind."),
    ("nad_water_splash", 1006, "High-speed slow motion shot of crystal clear water pouring and splashing into a cobalt blue glass bowl on a bright kitchen counter, razor-sharp water droplets and caustics."),
    ("nad_mediterranean", 1007, "Bright sunny aerial shot of whitewashed Santorini houses with vivid blue domes overlooking a deep turquoise Aegean sea, crisp shadows and sharp architectural edges."),
    ("nad_fashion_velvet", 1008, "Editorial fashion medium shot of a model wearing an emerald green velvet jacket and patterned wool scarf walking down a studio runway, crisp fabric weave and studio lighting."),
    ("nad_night_highway", 1009, "Cinematic tracking shot along a wet dark highway at night with glowing red brake lights, crisp white headlights, reflective lane markings and streetlights."),
    ("nad_macro_flowers", 1010, "Macro nature shot of vibrant purple lavender, bright yellow sunflowers, and deep red poppies swaying gently in sunlit morning breeze, crisp petals and dewdrops."),
]

NEW_UNSEEN_PORTRAIT = (
    "A cinematic medium close-up of a woman with dark wind-blown hair holding a transparent umbrella "
    "on a rainy twilight street, raindrops glistening on the clear umbrella, soft neon reflections on her "
    "leather jacket and wet pavement, natural realistic skin and crisp eye detail."
)


def main():
    t_all = time.time()
    print("=== STAGE 1: Generating 10 diverse NAD Diffusion VAE teacher clips (640x384, 33f) ===", flush=True)
    for tag, seed, prompt in NAD_TEACHER_CLIPS:
        t0 = time.time()
        api_post("/api/generate", {
            "prompt": prompt,
            "decode_mode": "vae_nad",
            "width": 640,
            "height": 384,
            "num_frames": 33,
            "fps": 24.0,
            "seed": seed,
            "save_for_calibration": True,
            "rtx_vsr_scale": 0.0,
            "tag": tag,
        })
        wait_job(tag)
        print(f"  -> {tag} done in {time.time() - t0:.1f}s (total elapsed {(time.time()-t_all)/60:.1f}m)", flush=True)

    print("\n=== STAGE 2: Deep 22-Minute Training of LTX-DWD v2.5 (PatchGAN + FFT + LPIPS + EMA) ===", flush=True)
    api_post("/api/calibrate", {
        "steps": 18000,
        "target_minutes": 22.0,
        "lr": 2.0e-4,
        "use_lpips": True,
        "use_gan": True,
        "resume": False,
    })
    wait_job("train_dwd_v25_22min", poll_s=10.0)

    print("\n=== STAGE 3A: 5s 720p A/B Verification — Unseen Red Car (seed 777) + RTX VSR 1.5x ===", flush=True)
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
        "rtx_vsr_scale": 1.5,
        "rtx_vsr_quality": "ULTRA",
        "tag": "07_v25_ab_5s_720p_red_car_rtxvsr",
    })
    wait_job("v25_ab_red_car")

    print("\n=== STAGE 3B: 5s 720p A/B Verification — Brand-New Unseen Rain Portrait (seed 999) + RTX VSR 1.5x ===", flush=True)
    api_post("/api/generate", {
        "prompt": NEW_UNSEEN_PORTRAIT,
        "decode_mode": "ab_compare",
        "ab_vae_variant": "fast",
        "width": 1280,
        "height": 704,
        "num_frames": 121,
        "fps": 24.0,
        "seed": 999,
        "save_for_calibration": False,
        "rtx_vsr_scale": 1.5,
        "rtx_vsr_quality": "ULTRA",
        "tag": "08_v25_ab_5s_720p_unseen_portrait_rtxvsr",
    })
    wait_job("v25_ab_unseen_portrait")

    print(f"\nALL v2.5 STAGES COMPLETE in {(time.time()-t_all)/60:.1f} minutes!", flush=True)


if __name__ == "__main__":
    main()
