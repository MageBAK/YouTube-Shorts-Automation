#!/usr/bin/env python3
"""Step 07: compose an original, scene-aware score from Steps 03–06."""
from __future__ import annotations

import argparse
import copy
import bisect
import hashlib
import json
import os
import math
import re
import shutil
import subprocess
import tempfile
import wave
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

REPO_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "source" else Path(__file__).resolve().parent
ROOT = REPO_ROOT
RUN_DATA_DIR = Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
SCRIPT_PATH = RUN_DATA_DIR / "Step_03_Script_Generation.json"
SUBTITLES_PATH = RUN_DATA_DIR / "Step_04_Subtitle_Builder.json"
VOICE_PATH = RUN_DATA_DIR / "Step_05_Voiceover_Generator.mp3"
VOICE_PLAN_PATH = RUN_DATA_DIR / "Step_05_Expression_Plan.json"
BACKGROUNDS_PATH = RUN_DATA_DIR / "Step_06_Background_Images.json"
# Embedded Step configuration: keep this as the single source of truth.
MUSIC_GENERATOR_SETTINGS = json.loads(r'''{
  "schema_version": 1,
  "generator": "dynamic_story_derived_procedural",
  "inputs": {
    "script": "Step_03_Script_Generation.json",
    "subtitles": "Step_04_Subtitle_Builder.json",
    "voiceover": "Step_05_Voiceover_Generator.mp3",
    "voice_direction": "Step_05_Expression_Plan.json",
    "background_images": "Step_06_Background_Images.json"
  },
  "outputs": {
    "audio": "Step_07_Music_Generator.wav",
    "manifest": "Step_07_Music_Generator.json"
  },
  "composition": {
    "derive_key_and_mode_from_story": true,
    "derive_tempo_from_scene_energy_and_voice_delivery": true,
    "derive_scene_energy_from_narration_voice_direction_and_image_features": true,
    "derive_mood_arc_from_script_voice_and_visual_sequence": true,
    "use_scene_specific_harmony": true,
    "max_duration_seconds": 180,
    "sample_rate": 22050
  }
}''')
OUTPUT_AUDIO = RUN_DATA_DIR / "Step_07_Music_Generator.wav"
OUTPUT_MANIFEST = RUN_DATA_DIR / "Step_07_Music_Generator.json"
SAMPLE_RATE = 22050
WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)
POSITIVE_WORDS = {
    "win", "won", "victory", "success", "hope", "bright", "rise", "hero",
    "breakthrough", "discover", "wonder", "beautiful", "incredible",
}
TENSION_WORDS = {
    "danger", "fear", "risk", "threat", "fight", "crash", "attack", "secret",
    "mystery", "dark", "unknown", "strange", "suddenly", "shock", "survive",
    "challenge", "pressure", "tension", "disaster", "fail", "lost",
}
ACTION_WORDS = {
    "run", "race", "fast", "hit", "strike", "chase", "explode", "jump",
    "fight", "clash", "impact", "speed", "sprint", "battle",
}
CURIOUS_WORDS = {
    "why", "how", "discover", "reveal", "hidden", "secret", "mystery",
    "wonder", "unusual", "unknown", "question", "surprising",
}
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MODE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required Step input is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def words(text: str) -> list[str]:
    return [item.lower().replace("’", "'") for item in WORD_RE.findall(text)]


def audio_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to match the music duration to the approved voiceover.")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0 or duration > 180:
        raise ValueError("Approved voiceover duration must be between 0 and 180 seconds.")
    return duration


def validate_inputs() -> tuple[list[str], list[tuple[str, str]], dict[str, Any], dict[str, Any], float]:
    script = read_json(SCRIPT_PATH)
    subtitles = read_json(SUBTITLES_PATH)
    plan = read_json(VOICE_PLAN_PATH)
    backgrounds = read_json(BACKGROUNDS_PATH)
    settings = copy.deepcopy(MUSIC_GENERATOR_SETTINGS)

    if not isinstance(script, list) or len(script) < 7 or any(
        not isinstance(item, str) or not item.strip() for item in script
    ):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(subtitles, list) or not subtitles:
        raise ValueError("Step 04 must contain ordered [scene_id, subtitle_text] rows.")
    rows: list[tuple[str, str]] = []
    allowed_ids = {"hook", "ending"} | {f"scene_{i:02d}" for i in range(1, len(script) - 1)}
    for index, row in enumerate(subtitles, 1):
        if not isinstance(row, list) or len(row) != 2 or not all(
            isinstance(value, str) and value.strip() for value in row
        ):
            raise ValueError(f"Step 04 row {index} must contain a scene ID and subtitle text.")
        scene_id, caption = row[0].strip(), " ".join(row[1].split())
        if scene_id not in allowed_ids:
            raise ValueError(f"Step 04 row {index} references unknown scene {scene_id!r}.")
        rows.append((scene_id, caption))

    segments = {"hook": script[0].strip()}
    for index, narration in enumerate(script[1:-1], 1):
        segments[f"scene_{index:02d}"] = narration.strip()
    segments["ending"] = script[-1].strip()
    row_scene_order = list(dict.fromkeys(scene_id for scene_id, _ in rows))
    expected_scene_order = list(segments)
    if row_scene_order != expected_scene_order:
        raise ValueError("Step 04 scene order must match the Step 03 narration order exactly.")
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("Step_05_Expression_Plan.json must contain the approved Gemma voice plan.")
    planned_scenes = plan.get("scenes")
    if not isinstance(planned_scenes, dict) or set(planned_scenes) != set(segments):
        raise ValueError("Step 05 expression plan must cover every Step 03 scene exactly once.")
    if not str(plan.get("speaker") or "").strip() or not str(plan.get("voice_profile") or "").strip():
        raise ValueError("Step 05 expression plan is missing its selected speaker or voice profile.")

    image_rows = backgrounds.get("images") if isinstance(backgrounds, dict) else None
    if backgrounds.get("status") not in {"PASS", "BEST_EFFORT"} or not isinstance(image_rows, list):
        raise ValueError("Step 06 image manifest must be a completed PASS or BEST_EFFORT result.")
    image_map: dict[str, str] = {}
    for row in image_rows:
        if isinstance(row, list) and len(row) == 2:
            image_map[str(row[0])] = str(row[1])
    if set(image_map) != set(segments):
        raise ValueError("Step 06 image manifest must contain one image for every Step 03 scene.")
    for filename in image_map.values():
        image_path = RUN_DATA_DIR / filename
        if image_path.parent != RUN_DATA_DIR or not image_path.is_file() or image_path.stat().st_size < 500:
            raise FileNotFoundError(f"Step 06 background image is missing or invalid: {filename}")

    if settings.get("schema_version") != 1:
        raise ValueError("Embedded Step 07 settings must have schema_version=1.")
    if not VOICE_PATH.is_file() or VOICE_PATH.stat().st_size < 1024:
        raise FileNotFoundError("Approved Step 05 voiceover MP3 is missing or incomplete.")
    duration = audio_duration(VOICE_PATH)
    return script, rows, plan, backgrounds, duration


def image_features(filename: str) -> dict[str, float]:
    path = RUN_DATA_DIR / filename
    with Image.open(path) as source:
        image = source.convert("RGB").resize((96, 160))
        stats = ImageStat.Stat(image)
        red, green, blue = stats.mean
        brightness = (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255.0
        saturation = (max(red, green, blue) - min(red, green, blue)) / max(1.0, max(red, green, blue))
        contrast = sum(stats.stddev) / (3.0 * 128.0)
    return {
        "brightness": max(0.0, min(1.0, brightness)),
        "saturation": max(0.0, min(1.0, saturation)),
        "contrast": max(0.0, min(1.0, contrast)),
    }


def scene_emotion(narration: str, direction: dict[str, Any], visual: dict[str, float], subtitle_text: str) -> dict[str, Any]:
    tokens = words(narration)
    subtitle_tokens = words(subtitle_text)
    subtitle_emphasis = min(1.0, (subtitle_text.count("!") * 0.20) + (subtitle_text.count("?") * 0.08) + (sum(1 for token in subtitle_text.split() if token.isupper() and len(token) > 2) * 0.06))
    positives = sum(token in POSITIVE_WORDS for token in tokens)
    tensions = sum(token in TENSION_WORDS for token in tokens)
    actions = sum(token in ACTION_WORDS for token in tokens)
    curiosities = sum(token in CURIOUS_WORDS for token in tokens)
    emotion = str(direction.get("emotion", "")).lower()
    delivery = str(direction.get("delivery", "")).lower()
    pace = str(direction.get("pace", "")).lower()
    emphasis = str(direction.get("emphasis", "")).lower()
    direction_text = " ".join((emotion, delivery, pace, emphasis))
    positive_bias = positives + sum(word in direction_text for word in ("hopeful", "warm", "joy", "triumph", "inspiring", "uplifting"))
    tension_bias = tensions + sum(word in direction_text for word in ("tense", "suspense", "ominous", "serious", "urgent", "dramatic"))
    action_bias = actions + sum(word in direction_text for word in ("energetic", "dynamic", "forceful", "driving", "fast", "intense"))
    curiosity_bias = curiosities + sum(word in direction_text for word in ("curious", "wonder", "intrigue", "playful", "mysterious"))
    visual_energy = 0.22 * visual["contrast"] + 0.12 * visual["saturation"] + 0.08 * (1.0 - visual["brightness"])
    semantic_energy = min(1.0, 0.16 + 0.11 * tension_bias + 0.10 * action_bias + 0.07 * curiosity_bias)
    energy = max(0.12, min(0.96, 0.58 * semantic_energy + 0.34 * visual_energy + 0.08 * subtitle_emphasis))
    mood = "uplifting" if positive_bias > tension_bias + 1 else (
        "tense" if tension_bias >= positive_bias and tension_bias >= curiosity_bias else
        "curious" if curiosity_bias > 0 else "reflective"
    )
    if any(word in pace for word in ("slow", "measured", "deliberate", "calm")):
        energy *= 0.88
    elif any(word in pace for word in ("fast", "brisk", "quick", "urgent")):
        energy = min(1.0, energy + 0.10)
    return {
        "energy": round(max(0.10, min(0.98, energy)), 3),
        "mood": mood,
        "visual": visual,
        "emotion": str(direction.get("emotion", "neutral"))[:120],
        "delivery": str(direction.get("delivery", "natural"))[:160],
        "pace": str(direction.get("pace", "moderate"))[:120],
        "subtitle_word_count": len(subtitle_tokens),
        "subtitle_emphasis": round(subtitle_emphasis, 3),
        "subtitle_text": subtitle_text[:1200],
    }


def build_composition(script: list[str], subtitles: list[tuple[str, str]], plan: dict[str, Any],
                      backgrounds: dict[str, Any], duration: float, settings: dict[str, Any]) -> dict[str, Any]:
    segments = {"hook": script[0].strip()}
    for index, narration in enumerate(script[1:-1], 1):
        segments[f"scene_{index:02d}"] = narration.strip()
    segments["ending"] = script[-1].strip()
    image_map = {str(row[0]): str(row[1]) for row in backgrounds["images"] if isinstance(row, list) and len(row) == 2}
    subtitle_map: dict[str, list[str]] = {}
    for scene_id, caption in subtitles:
        subtitle_map.setdefault(scene_id, []).append(caption)
    analyses: list[dict[str, Any]] = []
    for scene_id, narration in segments.items():
        visual = image_features(image_map[scene_id])
        subtitle_text = " ".join(subtitle_map.get(scene_id, []))
        analysis = scene_emotion(narration, plan["scenes"][scene_id], visual, subtitle_text)
        analysis.update({
            "scene_id": scene_id,
            "narration_word_count": len(words(narration)),
            "image_file": image_map[scene_id],
        })
        analyses.append(analysis)

    positive_count = sum(item["mood"] == "uplifting" for item in analyses)
    tense_count = sum(item["mood"] == "tense" for item in analyses)
    curious_count = sum(item["mood"] == "curious" for item in analyses)
    average_energy = sum(item["energy"] for item in analyses) / len(analyses)
    if positive_count > tense_count and positive_count >= curious_count:
        mode = "major"
    elif curious_count > tense_count:
        mode = "dorian"
    elif average_energy > 0.72 and tense_count == 0:
        mode = "mixolydian"
    else:
        mode = "natural_minor"

    topic = " ".join((script[0], script[-1]))
    root_note = hashlib.sha256(topic.encode("utf-8")).digest()[0] % 12
    pace_text = " ".join(
        str(value).lower()
        for scene in plan["scenes"].values() if isinstance(scene, dict)
        for value in (scene.get("pace", ""), scene.get("delivery", ""))
    )
    pace_adjustment = 8 if any(word in pace_text for word in ("fast", "brisk", "urgent", "quick")) else (
        -6 if any(word in pace_text for word in ("slow", "measured", "calm", "deliberate")) else 0
    )
    bpm = int(max(82, min(142, round(88 + average_energy * 43 + pace_adjustment))))
    intervals = MODE_INTERVALS[mode]
    if mode == "major":
        progression = (0, 4, 5, 3)
    elif mode == "dorian":
        progression = (0, 3, 4, 0)
    elif mode == "mixolydian":
        progression = (0, 6, 3, 0)
    else:
        progression = (0, 5, 2, 6)

    total_words = sum(max(1.0, item["narration_word_count"] + item["subtitle_word_count"] * 0.20) for item in analyses)
    cursor = 0.0
    timeline = []
    for index, item in enumerate(analyses):
        scene_weight = max(1.0, item["narration_word_count"] + item["subtitle_word_count"] * 0.20)
        scene_duration = duration * scene_weight / total_words
        start = cursor
        cursor = duration if index == len(analyses) - 1 else cursor + scene_duration
        degree_offset = (0 if item["mood"] == "uplifting" else
                         2 if item["mood"] == "curious" else
                         1 if item["mood"] == "tense" else 3)
        degrees = [progression[(bar + degree_offset) % len(progression)] for bar in range(4)]
        chords = []
        for degree in degrees:
            root_semitone = (root_note + intervals[degree]) % 12
            third = intervals[(degree + 2) % 7]
            fifth = intervals[(degree + 4) % 7]
            base_octave = 48 + (2 if item["energy"] > 0.78 else 0)
            chord_notes = [
                440.0 * (2.0 ** ((base_octave + root_semitone - 69) / 12.0)),
                440.0 * (2.0 ** ((base_octave + third - 69) / 12.0)),
                440.0 * (2.0 ** ((base_octave + fifth - 69) / 12.0)),
            ]
            chords.append(chord_notes)
        timeline.append({
            "scene_id": item["scene_id"],
            "start_seconds": round(start, 3),
            "end_seconds": round(cursor, 3),
            "energy": item["energy"],
            "mood": item["mood"],
            "chords_hz": chords,
        })
    dominant_mood = max(
        ("uplifting", "tense", "curious", "reflective"),
        key=lambda mood: sum(1 for item in analyses if item["mood"] == mood),
    )
    visual_profile = {
        key: round(sum(item["visual"][key] for item in analyses) / len(analyses), 3)
        for key in ("brightness", "saturation", "contrast")
    }
    voice_profile = str(plan.get("voice_profile", ""))[:500]
    speaker = str(plan.get("speaker", "")).strip()
    music_profile = {
        "profile_type": "dynamic_story_derived",
        "topic_context": " ".join(script).strip()[:1200],
        "dominant_mood": dominant_mood,
        "mood_progression": [item["mood"] for item in analyses],
        "energy_progression": [item["energy"] for item in analyses],
        "voice": {
            "speaker": speaker,
            "profile": voice_profile,
            "scene_directions": [
                {
                    "scene_id": scene_id,
                    "emotion": str(direction.get("emotion", ""))[:120],
                    "delivery": str(direction.get("delivery", ""))[:160],
                    "pace": str(direction.get("pace", ""))[:120],
                    "emphasis": str(direction.get("emphasis", ""))[:160],
                }
                for scene_id, direction in plan["scenes"].items()
            ],
        },
        "visual_profile": visual_profile,
        "tempo_bpm": bpm,
        "key": NOTE_NAMES[root_note],
        "mode": mode,
        "design": "Original score derived per video; no fixed genre/profile presets.",
    }
    return {
        "root_note": NOTE_NAMES[root_note],
        "mode": mode,
        "bpm": bpm,
        "average_energy": round(average_energy, 3),
        "voice_profile": voice_profile,
        "speaker": speaker,
        "music_profile": music_profile,
        "scenes": analyses,
        "timeline": timeline,
    }


def synthesize(duration: float, arrangement: dict[str, Any], output_path: Path) -> dict[str, Any]:
    frame_count = max(1, int(round(duration * SAMPLE_RATE)))
    bpm = arrangement["bpm"]
    beat_seconds = 60.0 / bpm
    beat_frames = max(1, int(round(beat_seconds * SAMPLE_RATE)))
    bar_frames = beat_frames * 4
    starts = [item["start_seconds"] for item in arrangement["timeline"]]
    scene_rows = arrangement["timeline"]
    samples = array("h")
    arp_pattern = (0, 2, 1, 2, 0, 1, 2, 1)
    for frame in range(frame_count):
        time_seconds = frame / SAMPLE_RATE
        progress = frame / max(1, frame_count - 1)
        scene_index = max(0, min(len(scene_rows) - 1, bisect.bisect_right(starts, time_seconds) - 1))
        scene = scene_rows[scene_index]
        chord_index = int((time_seconds - scene["start_seconds"]) / (beat_seconds * 4)) % 4
        chord = scene["chords_hz"][chord_index]
        beat_position = (frame % beat_frames) / beat_frames
        bar_position = (frame % bar_frames) / bar_frames
        beat_number = (frame // beat_frames) % 4
        energy = scene["energy"]
        envelope = 0.72 + 0.28 * math.sin(math.pi * bar_position)
        fade_in = min(1.0, time_seconds / 1.6)
        fade_out = min(1.0, max(0.0, (duration - time_seconds) / 2.2))
        arc = 0.76 + 0.24 * math.sin(math.pi * progress)
        pluck_phase = (frame % max(1, beat_frames // 2)) / max(1, beat_frames // 2)
        arp_index = arp_pattern[(frame // max(1, beat_frames // 2)) % len(arp_pattern)]
        bass_root = chord[0] / 2.0
        bass = (0.24 * math.sin(2 * math.pi * bass_root * time_seconds)
                + 0.075 * math.sin(2 * math.pi * bass_root * 2 * time_seconds))
        pad = sum(
            amplitude * math.sin(2 * math.pi * frequency * time_seconds)
            for amplitude, frequency in zip((0.064, 0.056, 0.048), chord)
        ) * envelope
        arp_frequency = chord[arp_index]
        pluck = (0.075 * math.sin(2 * math.pi * arp_frequency * time_seconds)
                 + 0.018 * math.sin(2 * math.pi * arp_frequency * 2 * time_seconds)) * math.exp(-5.5 * pluck_phase)
        kick = 0.0
        if beat_number in (0, 2):
            kick = 0.10 * math.sin(2 * math.pi * (48 + 32 * math.exp(-18 * beat_position)) * time_seconds) * math.exp(-10 * beat_position)
        snare = 0.0
        if beat_number in (1, 3):
            snare = 0.025 * math.sin(2 * math.pi * 180 * time_seconds) * math.exp(-18 * beat_position)
        mix = (bass * (0.48 + energy * 0.22) + pad + pluck * (0.45 + energy * 0.50)
               + (kick + snare) * energy) * arc * fade_in * fade_out
        sample = int(max(-1.0, min(1.0, math.tanh(mix * 1.55))) * 32767 * 0.58)
        samples.append(sample)

    if __import__("sys").byteorder != "little":
        samples.byteswap()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(samples.tobytes())
    if not output_path.is_file() or output_path.stat().st_size < frame_count:
        raise RuntimeError("Music WAV was not written completely.")
    return {
        "duration_seconds": round(frame_count / SAMPLE_RATE, 3),
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "bit_depth": 16,
        "format": "wav",
        "bpm": arrangement["bpm"],
        "key": arrangement["root_note"],
        "mode": arrangement["mode"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scene-aware original music from approved Steps 03–06.")
    parser.add_argument("--force", action="store_true", help="Replace existing Step 07 outputs.")
    args = parser.parse_args()
    script, subtitles, plan, backgrounds, duration = validate_inputs()
    if not args.force and (OUTPUT_AUDIO.exists() or OUTPUT_MANIFEST.exists()):
        raise FileExistsError("Step 07 output already exists. Use --force only for intentional regeneration.")
    settings = copy.deepcopy(MUSIC_GENERATOR_SETTINGS)
    arrangement = build_composition(script, subtitles, plan, backgrounds, duration, settings)
    OUTPUT_AUDIO.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".step07-music-", dir=ROOT) as temp_dir:
        staged_audio = Path(temp_dir) / OUTPUT_AUDIO.name
        metadata = synthesize(duration, arrangement, staged_audio)
        manifest = {
            "schema_version": 1,
            "status": "approved",
            "approval": {"status": "approved", "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reviewer_note": "Automatically approved after successful generation and workflow validation."},
            "source": {
                "script_file": SCRIPT_PATH.name,
                "subtitles_file": SUBTITLES_PATH.name,
                "voiceover_file": VOICE_PATH.name,
                "voice_direction_file": VOICE_PLAN_PATH.name,
                "background_images_file": BACKGROUNDS_PATH.name,
            },
            "music_file": OUTPUT_AUDIO.name,
            "music": {
                **metadata,
                "composition": "Original procedural composition dynamically arranged from the approved narration, Gemma voice direction, and generated scene imagery.",
                "voice_profile": arrangement["voice_profile"],
                "selected_speaker": arrangement["speaker"],
                "average_energy": arrangement["average_energy"],
                "dynamic_profile": arrangement["music_profile"],
                "scene_arrangement": [
                    {key: value for key, value in item.items() if key != "chords_hz"}
                    for item in arrangement["timeline"]
                ],
                "scene_analysis": arrangement["scenes"],
                "visual_source": "Step 06 background images; per-image brightness, saturation, and contrast measurements.",
            },
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "instructions": "Automatically approved after successful music generation and workflow validation. Listening manually is optional.",
        }
        staged_manifest = Path(temp_dir) / OUTPUT_MANIFEST.name
        staged_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        backups: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        destinations = [(staged_audio, OUTPUT_AUDIO), (staged_manifest, OUTPUT_MANIFEST)]
        try:
            for _, destination in destinations:
                if destination.exists():
                    if not args.force:
                        raise FileExistsError(f"Refusing to overwrite {destination.name}.")
                    backup = Path(temp_dir) / (destination.name + ".bak")
                    destination.replace(backup)
                    backups.append((backup, destination))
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
    print(
        f"Step 07 generated {metadata['duration_seconds']:.2f}s; "
        f"{metadata['key']} {metadata['mode']}, {metadata['bpm']} BPM, "
        f"{len(arrangement['scenes'])} scene arrangements."
    )
    print(f"Audio: {OUTPUT_AUDIO.name}")
    print(f"Manifest: {OUTPUT_MANIFEST.name}")


if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("07", "Music_Generator", main)

