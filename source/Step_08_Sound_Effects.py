#!/usr/bin/env python3
"""Step 08: generate sparse, scene-aware sound effects with Stable Audio Open."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from diffusers import StableAudioPipeline
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN_DATA_DIR = Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
SCRIPT_PATH = RUN_DATA_DIR / "Step_03_Script_Generation.json"
SUBTITLES_PATH = RUN_DATA_DIR / "Step_04_Subtitle_Builder.json"
VOICE_PATH = RUN_DATA_DIR / "Step_05_Voiceover_Generator.mp3"
BACKGROUNDS_PATH = RUN_DATA_DIR / "Step_06_Background_Images.json"
MUSIC_MANIFEST_PATH = RUN_DATA_DIR / "Step_07_Music_Generator.json"
# Embedded Step configuration: keep this as the single source of truth.
SOUND_EFFECTS_SETTINGS = json.loads(r'''{
  "schema_version": 1,
  "step": "08",
  "name": "Sound Effects",
  "model": {
    "id": "stabilityai/stable-audio-open-1.0",
    "provider": "stabilityai",
    "torch_dtype": "float16",
    "generation_seconds": 3,
    "num_inference_steps": 40,
    "guidance_scale": 7,
    "negative_prompt": "speech, talking, singing, music, melody, song, vocals, distortion, clipping, harsh noise"
  },
  "generation": {
    "max_cues": 2,
    "max_effect_seconds": 3
  },
  "audio": {
    "peak_limit": 0.85,
    "mix_volume": 0.22,
    "format": "wav",
    "sample_rate": "model_native"
  },
  "inputs": {
    "script": "Step_03_Script_Generation.json",
    "subtitles": "Step_04_Subtitle_Builder.json",
    "voiceover": "Step_05_Voiceover_Generator.mp3",
    "backgrounds": "Step_06_Background_Images.json",
    "music_manifest": "Step_07_Music_Generator.json"
  },
  "outputs": {
    "manifest": "Step_08_Sound_Effects.json",
    "audio_pattern": "Step_08_sfx_NN.wav"
  },
  "review": {
    "required": false,
    "mode": "automatic_after_generation_and_audio_validation",
    "initial_status": "approved",
    "approval_status": "approved"
  }
}''')
OUTPUT_MANIFEST = RUN_DATA_DIR / "Step_08_Sound_Effects.json"
MODEL_ID = "stabilityai/stable-audio-open-1.0"
WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)

CUE_RULES = (
    ("impact", ("impact", "crash", "collision", "explode", "explosion", "strike", "smash", "break"),
     "A short cinematic impact, tight low thump, crisp transient, brief natural decay"),
    ("whoosh", ("launch", "rush", "sweep", "reveal", "fly", "fall", "accelerate", "transition"),
     "A short airy cinematic whoosh, fast rise and clean finish"),
    ("water", ("ocean", "wave", "water", "rain", "splash", "underwater", "flood"),
     "A realistic close water splash or small wave accent"),
    ("mechanical", ("machine", "clock", "gear", "engine", "robot", "mechanical", "metal", "device"),
     "A precise mechanical movement with subtle metallic clicks and a short clank"),
    ("footsteps", ("footstep", "footsteps", "walk", "walking", "run", "running", "approach"),
     "A brief sequence of grounded footsteps matching the visible surface"),
    ("weather", ("thunder", "lightning", "storm", "wind", "tornado"),
     "A restrained realistic gust of wind with a distant thunder accent"),
    ("heartbeat", ("heartbeat", "heart", "pulse", "nervous", "panic", "fear"),
     "A subtle isolated heartbeat pulse, intimate low thump"),
)

def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required Step input is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc

def audio_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to read the approved voiceover duration.")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or not 0 < duration <= 180:
        raise ValueError("Voiceover duration must be between 0 and 180 seconds.")
    return duration

def require_approved(name: str, payload: dict[str, Any]) -> None:
    if payload.get("status") != "approved" or payload.get("approval", {}).get("status") != "approved":
        raise ValueError(f"{name} must have an approved status before Step 08.")

def scene_inputs() -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    script = read_json(SCRIPT_PATH)
    subtitles = read_json(SUBTITLES_PATH)
    backgrounds = read_json(BACKGROUNDS_PATH)
    music = read_json(MUSIC_MANIFEST_PATH)
    if not isinstance(script, list) or len(script) < 7 or any(not isinstance(x, str) or not x.strip() for x in script):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(subtitles, list) or not subtitles:
        raise ValueError("Step 04 must contain ordered [scene_id, subtitle_text] rows.")
    require_approved("Step 07 music manifest", music)
    if backgrounds.get("status") not in {"PASS", "BEST_EFFORT", "approved"}:
        raise ValueError("Step 06 background image manifest is not complete.")
    image_rows = backgrounds.get("images")
    if not isinstance(image_rows, list):
        raise ValueError("Step 06 manifest must contain an images list.")
    image_map = {str(row[0]): str(row[1]) for row in image_rows if isinstance(row, list) and len(row) == 2}
    scene_ids = ["hook"] + [f"scene_{i:02d}" for i in range(1, len(script) - 1)] + ["ending"]
    if set(image_map) != set(scene_ids):
        raise ValueError("Step 06 image manifest must cover every Step 03 scene exactly once.")
    for filename in image_map.values():
        path = RUN_DATA_DIR / filename
        if path.parent != RUN_DATA_DIR or not path.is_file() or path.stat().st_size < 500:
            raise FileNotFoundError(f"Invalid Step 06 image: {filename}")
    subtitle_map: dict[str, list[str]] = {}
    for row in subtitles:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Step 04 rows must be [scene_id, subtitle_text].")
        scene_id, caption = str(row[0]).strip(), str(row[1]).strip()
        if scene_id not in scene_ids or not caption:
            raise ValueError(f"Invalid Step 04 scene or subtitle: {scene_id!r}")
        subtitle_map.setdefault(scene_id, []).append(caption)
    if list(dict.fromkeys(row[0] for row in subtitles)) != scene_ids:
        raise ValueError("Step 04 scene order must match Step 03 exactly.")
    if not VOICE_PATH.is_file() or VOICE_PATH.stat().st_size < 1024:
        raise FileNotFoundError("Approved Step 05 voiceover is missing or incomplete.")
    duration = audio_duration(VOICE_PATH)
    weights = []
    for index, scene_id in enumerate(scene_ids):
        narration = script[index].strip()
        caption = " ".join(subtitle_map.get(scene_id, []))
        weight = max(1, len(WORD_RE.findall(narration)) + 0.2 * len(WORD_RE.findall(caption)))
        weights.append((scene_id, narration, caption, weight))
    total_weight = sum(item[3] for item in weights)
    cursor = 0.0
    scenes = []
    for index, (scene_id, narration, caption, weight) in enumerate(weights):
        end = duration if index == len(weights) - 1 else cursor + duration * weight / total_weight
        scenes.append({
            "scene_id": scene_id, "narration": narration, "subtitle": caption,
            "image_file": image_map[scene_id],
            "start_seconds": round(cursor, 3), "end_seconds": round(end, 3),
        })
        cursor = end
    return scenes, duration, music

def plan_sfx_cues(scenes: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    cues = []
    max_cues = int(settings["generation"]["max_cues"])
    for scene in scenes:
        text = " ".join((scene["narration"], scene["subtitle"])).casefold()
        best = None
        for category, keywords, description in CUE_RULES:
            score = sum(len(re.findall(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text)) for word in keywords)
            if score and (best is None or score > best["score"]):
                best = {"category": category, "description": description, "score": score}
        if not best:
            continue
        scene_duration = scene["end_seconds"] - scene["start_seconds"]
        if scene_duration < 0.6:
            continue
        cue_duration = min(float(settings["generation"]["max_effect_seconds"]), max(0.8, min(3.0, scene_duration * 0.35)))
        start = scene["start_seconds"] + min(0.12, scene_duration * 0.08)
        cues.append({
            "scene_id": scene["scene_id"], "start_seconds": round(start, 3),
            "duration_seconds": round(cue_duration, 2), "category": best["category"],
            "description": best["description"], "match_score": best["score"],
        })
    cues.sort(key=lambda cue: (-cue["match_score"], cue["start_seconds"]))
    return sorted(cues[:max_cues], key=lambda cue: cue["start_seconds"])

def build_prompt(cue: dict[str, Any], scene: dict[str, Any]) -> str:
    context = " ".join((scene["narration"], scene["subtitle"]))[:450]
    return (
        f"{cue['description']}. Scene context: {context}. "
        "Isolated sound effect only, no speech, no voice, no music, no melody, "
        "clean transient, realistic texture, controlled short decay."
    )

def load_pipeline(settings: dict[str, Any]) -> StableAudioPipeline:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    dtype_name = settings["model"].get("torch_dtype", "float16")
    dtype = torch.float16 if dtype_name == "float16" and torch.cuda.is_available() else torch.float32
    model_dir = Path(os.environ.get("STABLE_AUDIO_MODEL_DIR", "")).expanduser()
    model_source = str(model_dir) if model_dir.is_dir() and any(model_dir.iterdir()) else MODEL_ID
    pipe = StableAudioPipeline.from_pretrained(
        model_source, dtype=dtype, token=token or None,
    )
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    else:
        pipe = pipe.to("cpu")
    return pipe

def generate_audio(pipe: StableAudioPipeline, prompt: str, seconds: float,
                   settings: dict[str, Any], output_path: Path) -> dict[str, Any]:
    params = settings["model"]
    generation_seconds = min(47.0, max(seconds, float(params["generation_seconds"])))
    result = pipe(
        prompt=prompt,
        negative_prompt=params["negative_prompt"],
        audio_start_in_s=0.0,
        audio_end_in_s=generation_seconds,
        num_inference_steps=int(params["num_inference_steps"]),
        guidance_scale=float(params["guidance_scale"]),
    )
    audio = result.audios[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2 and audio.shape[0] <= 2:
        audio = audio.T
    if audio.ndim == 1:
        audio = np.column_stack((audio, audio))
    if audio.ndim != 2 or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise RuntimeError("Stable Audio returned an invalid audio tensor.")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    vae_config = getattr(getattr(pipe, "vae", None), "config", {})
    sample_rate = int(
        getattr(vae_config, "sampling_rate", None)
        or getattr(vae_config, "sample_rate", None)
        or 44100
    )
    target_frames = int(round(seconds * sample_rate))
    audio = audio[:target_frames]
    fade_frames = min(int(0.025 * sample_rate), len(audio) // 2)
    if len(audio) < int(0.25 * sample_rate):
        raise RuntimeError("Generated sound effect is too short.")
    if fade_frames:
        audio[:fade_frames] *= np.linspace(0.0, 1.0, fade_frames, dtype=np.float32)[:, None]
        audio[-fade_frames:] *= np.linspace(1.0, 0.0, fade_frames, dtype=np.float32)[:, None]
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        raise RuntimeError("Generated sound effect is silent.")
    target_peak = float(settings["audio"]["peak_limit"])
    if peak > target_peak:
        audio *= target_peak / peak
    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16", format="WAV")
    check, check_rate = sf.read(str(output_path), always_2d=True)
    if check_rate != sample_rate or len(check) < int(0.25 * sample_rate):
        raise RuntimeError("Generated WAV failed post-write validation.")
    return {"sample_rate": sample_rate, "channels": int(check.shape[1]),
            "duration_seconds": round(len(check) / sample_rate, 3),
            "peak": round(float(np.max(np.abs(check))), 5), "format": "wav"}

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scene-aware SFX with Stable Audio Open 1.0.")
    parser.add_argument("--force", action="store_true", help="Replace existing Step 08 outputs.")
    args = parser.parse_args()
    settings = copy.deepcopy(SOUND_EFFECTS_SETTINGS)
    if settings.get("schema_version") != 1:
        raise ValueError("Embedded Step 08 settings must have schema_version=1.")
    model_settings = settings.get("model", {})
    if model_settings.get("id") != MODEL_ID:
        raise ValueError("Step 08 embedded model ID must match Stable Audio Open 1.0.")
    if model_settings.get("generation_seconds") != 3 or model_settings.get("num_inference_steps") != 40:
        raise ValueError("Step 08 Stable Audio generation settings must remain 3 seconds and 40 inference steps.")
    if settings.get("review", {}).get("initial_status") != "approved" or settings.get("review", {}).get("approval_status") != "approved":
        raise ValueError("Step 08 automatic approval settings are invalid.")
    scenes, total_duration, music = scene_inputs()
    cues = plan_sfx_cues(scenes, settings)
    if OUTPUT_MANIFEST.exists() and not args.force:
        raise FileExistsError("Step 08 manifest already exists. Use --force only for intentional regeneration.")
    existing = list(RUN_DATA_DIR.glob("Step_08_sfx_*.wav"))
    if existing and not args.force:
        raise FileExistsError("Step 08 SFX files already exist. Use --force only for intentional regeneration.")
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    enabled = os.getenv("ENABLE_AI_SFX", "true").strip().lower() in {"1", "true", "yes", "on"}
    generated = []
    model_loaded = False
    with tempfile.TemporaryDirectory(prefix=".step08-sfx-", dir=RUN_DATA_DIR) as temp:
        staging = Path(temp)
        pipe = load_pipeline(settings) if enabled and cues else None
        model_loaded = pipe is not None
        for index, cue in enumerate(cues, 1):
            if pipe is None:
                break
            scene = next(item for item in scenes if item["scene_id"] == cue["scene_id"])
            prompt = build_prompt(cue, scene)
            staged = staging / f"Step_08_sfx_{index:02d}.wav"
            metadata = generate_audio(pipe, prompt, cue["duration_seconds"], settings, staged)
            final_name = staged.name
            generated.append({
                **cue, "prompt": prompt, "audio_file": final_name,
                "provider": "Stability AI", "model_id": MODEL_ID,
                "audio": metadata, "volume": float(settings["audio"]["mix_volume"]),
            })
        result = {
            "schema_version": 1,
            "status": "approved",
            "approval": {"status": "approved", "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reviewer_note": "Automatically approved after successful generation and audio validation."},
            "source": {
                "script_file": SCRIPT_PATH.name, "subtitles_file": SUBTITLES_PATH.name,
                "voiceover_file": VOICE_PATH.name, "background_images_file": BACKGROUNDS_PATH.name,
                "background_music_manifest": MUSIC_MANIFEST_PATH.name,
            },
            "generation": {
                "enabled": enabled, "provider": "Stability AI" if model_loaded else None,
                "model_id": MODEL_ID if model_loaded else None,
                "total_video_duration_seconds": round(total_duration, 3),
                "planned_count": len(cues), "generated_count": len(generated),
                "max_cues": int(settings["generation"]["max_cues"]),
            },
            "planned_cues": cues, "cues": generated,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "instructions": "Automatically approved after successful generation and technical audio validation. Listen manually if desired. An empty cue list is valid when no effect is needed.",
        }
        staged_manifest = staging / OUTPUT_MANIFEST.name
        staged_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        destinations = [(staging / row["audio_file"], RUN_DATA_DIR / row["audio_file"]) for row in generated]
        destinations.append((staged_manifest, OUTPUT_MANIFEST))
        backups = []
        installed = []
        obsolete = existing if args.force else []
        try:
            for _, destination in destinations:
                if destination.exists():
                    if not args.force:
                        raise FileExistsError(f"Refusing to overwrite {destination.name}.")
                    backup = staging / (destination.name + ".bak")
                    destination.replace(backup)
                    backups.append((backup, destination))
            for path in obsolete:
                backup = staging / (path.name + ".obsolete")
                path.replace(backup)
                backups.append((backup, path))
            for staged, destination in destinations:
                staged.replace(destination)
                installed.append(destination)
        except Exception:
            for destination in reversed(installed):
                destination.unlink(missing_ok=True)
            for backup, destination in reversed(backups):
                if backup.exists():
                    backup.replace(destination)
            raise
    print(f"Step 08 complete: {len(generated)} SFX generated; automatic approval enabled.")

if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("08", "Sound_Effects", main)

