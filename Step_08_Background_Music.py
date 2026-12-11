#!/usr/bin/env python3
"""Step 08: compose an original, narration-length procedural background music track."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import wave
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Inlined run-folder helpers.
import re as _run_re
from datetime import datetime as _RunDateTime
from zoneinfo import ZoneInfo as _RunZoneInfo, ZoneInfoNotFoundError as _RunZoneInfoNotFoundError
_RUN_NAME_RE=_run_re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{3,})$")
_STEP01_OUTPUT_NAME="Step_01_YT_Most_Population.json"
def current_run_dir(data_root):
    candidates=[p for p in data_root.iterdir() if p.is_dir() and _RUN_NAME_RE.fullmatch(p.name) and (p/_STEP01_OUTPUT_NAME).is_file()] if data_root.exists() else []
    if not candidates: raise FileNotFoundError("No active data run was found. Run Step 01 first to create a YYYY-MM-DD_NNN run folder.")
    return max(candidates,key=lambda item:(item.name[:10],int(item.name.rsplit('_',1)[1])))
def step_output(data_root,filename):
    if Path(filename).name!=filename or not filename.startswith("Step_"): raise ValueError("Run artifact filenames must be simple Step_-prefixed names.")
    return current_run_dir(data_root)/filename
\n# Inlined transactional output helpers.\nimport os as _atomic_os\nimport tempfile as _atomic_tempfile\nimport json as _atomic_json\nfrom pathlib import Path\nfrom typing import Any\n#!/usr/bin/env python3
"""Transactional installation of generated assets and their review manifests."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def stage_json(destination: Path, payload: dict[str, Any]) -> Path:
    """Serialize a complete JSON manifest to a temporary file beside its destination."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        staged = Path(handle.name)
        _atomic_json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        _atomic_os.fsync(handle.fileno())
    return staged


def commit_staged_outputs(
    staged_outputs: list[tuple[Path, Path]],
    remove_paths: list[Path] | None = None,
) -> None:
    """Atomically replace a related output set, restoring every prior file on failure.

    Files are staged on the same filesystem as their destinations. Existing destinations
    and requested removals are first moved to private backups. If any install fails, all
    previous files are restored and newly installed files are removed.
    """
    staged_outputs = [(Path(staged), Path(destination)) for staged, destination in staged_outputs]
    removals = [Path(path) for path in (remove_paths or [])]
    destinations = [destination for _, destination in staged_outputs]
    if len(set(destinations)) != len(destinations):
        raise ValueError("A transactional output destination was specified more than once.")
    if set(destinations) & set(removals):
        raise ValueError("A path cannot be both installed and removed in one transaction.")
    for staged, destination in staged_outputs:
        if not staged.is_file():
            raise FileNotFoundError(f"Staged output is missing: {staged}")
        destination.parent.mkdir(parents=True, exist_ok=True)

    affected = destinations + removals
    backups: dict[Path, Path] = {}
    installed: set[Path] = set()
    committed = False
    try:
        for destination in affected:
            if not destination.exists():
                continue
            fd, backup_name = _atomic_tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".bak", dir=destination.parent
            )
            _atomic_os.close(fd)
            backup = Path(backup_name)
            backup.unlink()
            _atomic_os.replace(destination, backup)
            backups[destination] = backup

        for staged, destination in staged_outputs:
            _atomic_os.replace(staged, destination)
            installed.add(destination)

        for parent in {path.parent for path in affected}:
            try:
                directory_fd = _atomic_os.open(parent, _atomic_os.O_RDONLY)
                try:
                    _atomic_os.fsync(directory_fd)
                finally:
                    _atomic_os.close(directory_fd)
            except OSError:
                pass
        committed = True
    except Exception:
        for destination in reversed(affected):
            backup = backups.get(destination)
            if backup is not None and backup.exists():
                destination.unlink(missing_ok=True)
                _atomic_os.replace(backup, destination)
            elif destination in installed:
                destination.unlink(missing_ok=True)
        raise
    finally:
        if committed:
            for backup in backups.values():
                backup.unlink(missing_ok=True)
        for staged, _ in staged_outputs:
            staged.unlink(missing_ok=True)
\nROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = current_run_dir(ROOT / "data")
SCRIPT_PATH = RUN_DIR / "Step_03_Script.json"
SUBTITLES_PATH = RUN_DIR / "Step_04_Subtitles.json"
IMAGES_PATH = RUN_DIR / "Step_06_Images.json"
BACKGROUNDS_PATH = RUN_DIR / "Step_07_Background_Images.json"
AUDIO_PATH = RUN_DIR / "Step_05_voiceover.mp3"
OUTPUT_PATH = RUN_DIR / "Step_08_Background_Music.json"
OUTPUT_DIR = RUN_DIR
OUTPUT_AUDIO = OUTPUT_DIR / "Step_08_background_music.wav"
SAMPLE_RATE = 22050

PROFILES = {
    "mystery": {
        "name": "Dark Mystery",
        "key": "D minor",
        "bpm": 112,
        "chords": [
            (146.83, 174.61, 220.00),
            (116.54, 146.83, 174.61),
            (174.61, 220.00, 261.63),
            (130.81, 164.81, 196.00),
        ],
        "bass": (73.42, 58.27, 87.31, 65.41),
        "arp": (293.66, 349.23, 440.00, 523.25, 440.00, 349.23, 329.63, 261.63),
    },
    "cyber": {
        "name": "Cyber Tension",
        "key": "F minor",
        "bpm": 118,
        "chords": [
            (174.61, 207.65, 261.63),
            (138.59, 174.61, 207.65),
            (207.65, 261.63, 311.13),
            (155.56, 196.00, 233.08),
        ],
        "bass": (87.31, 69.30, 103.83, 77.78),
        "arp": (349.23, 415.30, 523.25, 622.25, 523.25, 415.30, 392.00, 311.13),
    },
    "cosmic": {
        "name": "Epic Cosmos",
        "key": "A minor",
        "bpm": 108,
        "chords": [
            (110.00, 130.81, 164.81),
            (87.31, 110.00, 130.81),
            (130.81, 164.81, 196.00),
            (98.00, 123.47, 146.83),
        ],
        "bass": (55.00, 43.65, 65.41, 49.00),
        "arp": (220.00, 261.63, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66),
    },
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path.relative_to(ROOT)}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def validate_approved_inputs(
    script: dict[str, Any],
    subtitles: dict[str, Any],
    images: dict[str, Any],
    backgrounds: dict[str, Any],
    audio_path: Path,
) -> tuple[float, list[str]]:
    for name, payload in (
        ("Script.json", script),
        ("Subtitles.json", subtitles),
        ("Images.json", images),
        ("Background_Images.json", backgrounds),
    ):
        if payload.get("status") != "approved":
            raise ValueError(f"{name} status must be approved before Step 08.")
        if payload.get("approval", {}).get("status") != "approved":
            raise ValueError(f"{name} approval.status must be approved before Step 08.")
    duration = subtitles.get("tts", {}).get("total_duration_seconds")
    try:
        duration = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("Subtitles.json must contain the approved TTS total duration.") from exc
    if not math.isfinite(duration) or duration <= 0 or duration > 180:
        raise ValueError("TTS duration must be greater than 0 and no more than 180 seconds.")
    if not audio_path.is_file() or audio_path.stat().st_size < 500:
        raise FileNotFoundError("Approved Step_05_voiceover.mp3 is missing or incomplete in the active run folder.")
    script_content = script.get("script")
    if not isinstance(script_content, dict):
        raise ValueError("Approved Script.json must contain the Step 03 script object.")
    scenes = script_content.get("scenes")
    bg_records = backgrounds.get("backgrounds")
    if not isinstance(scenes, list) or not isinstance(bg_records, list) or len(scenes) != len(bg_records):
        raise ValueError("Background_Images.json must contain one background for every script scene.")
    scene_ids = []
    for scene, record in zip(scenes, bg_records):
        if not isinstance(scene, dict) or not isinstance(record, dict):
            raise ValueError("Scene and background records must be objects.")
        scene_id = str(scene.get("scene_id") or "")
        if not scene_id or record.get("scene_id") != scene_id:
            raise ValueError("Background image scene order does not match Script.json.")
        scene_ids.append(scene_id)
    return duration, scene_ids


def choose_profile(script: dict[str, Any]) -> str:
    script_content = script.get("script")
    if not isinstance(script_content, dict):
        raise ValueError("Approved Script.json must contain the Step 03 script object.")
    scenes = script_content.get("scenes", [])
    text = " ".join([
        str(script_content.get("title") or ""),
        str(script_content.get("narration") or ""),
        " ".join(str(scene.get("narration") or "") for scene in scenes if isinstance(scene, dict)),
    ]).casefold()
    scores = {
        "mystery": sum(word in text for word in ("mystery", "secret", "strange", "unexplained", "hidden", "fear", "dark")),
        "cyber": sum(word in text for word in ("technology", "digital", "robot", "computer", "ai ", "future", "cyber", "data")),
        "cosmic": sum(word in text for word in ("space", "planet", "universe", "cosmic", "star", "galaxy", "ocean", "earth")),
    }
    return max(("mystery", "cyber", "cosmic"), key=lambda name: (scores[name], -("mystery", "cyber", "cosmic").index(name)))


def synthesize_music(duration: float, output_path: Path, profile_name: str) -> dict[str, Any]:
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown background music profile: {profile_name}")
    profile = PROFILES[profile_name]
    frame_count = max(1, int(round(duration * SAMPLE_RATE)))
    beat_seconds = 60.0 / profile["bpm"]
    bar_seconds = beat_seconds * 4
    step_seconds = beat_seconds / 2
    bar_frames = max(1, int(round(bar_seconds * SAMPLE_RATE)))
    beat_frames = max(1, int(round(beat_seconds * SAMPLE_RATE)))
    step_frames = max(1, int(round(step_seconds * SAMPLE_RATE)))
    samples = array("h")

    for frame in range(frame_count):
        time_seconds = frame / SAMPLE_RATE
        progress = frame / max(1, frame_count - 1)
        bar_index = (frame // bar_frames) % 4
        beat_position = (frame % beat_frames) / beat_frames
        step_position = (frame % step_frames) / step_frames
        chord = profile["chords"][bar_index]
        bass_frequency = profile["bass"][bar_index]
        arp_frequency = profile["arp"][(frame // step_frames) % 8]

        if progress < 0.20:
            stage_gain = 0.42
        elif progress < 0.55:
            stage_gain = 0.68
        elif progress < 0.85:
            stage_gain = 0.86
        else:
            stage_gain = 0.50

        bar_position = (frame % bar_frames) / bar_frames
        pad_envelope = 0.62 + 0.38 * math.sin(math.pi * bar_position)
        pulse = 0.76 + 0.24 * math.sin(2 * math.pi * beat_position)
        pluck_envelope = math.exp(-5.0 * step_position)
        fade_in = min(1.0, time_seconds / 1.4)
        fade_out = min(1.0, max(0.0, (duration - time_seconds) / 1.8))

        bass = (
            0.25 * math.sin(2 * math.pi * bass_frequency * time_seconds)
            + 0.10 * math.sin(2 * math.pi * bass_frequency * 2 * time_seconds)
        ) * pulse
        pad = (
            0.075 * math.sin(2 * math.pi * chord[0] * time_seconds)
            + 0.065 * math.sin(2 * math.pi * chord[1] * time_seconds)
            + 0.055 * math.sin(2 * math.pi * chord[2] * time_seconds)
        ) * pad_envelope
        pluck = (
            0.10 * math.sin(2 * math.pi * arp_frequency * time_seconds)
            + 0.035 * math.sin(2 * math.pi * arp_frequency * 2 * time_seconds)
        ) * pluck_envelope
        mixed = (bass + pad + pluck) * stage_gain * fade_in * fade_out
        sample = int(max(-1.0, min(1.0, math.tanh(mixed * 1.8))) * 32767 * 0.72)
        samples.append(sample)

    if sys.byteorder != "little":
        samples.byteswap()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.tobytes())

    return {
        "profile": profile_name,
        "profile_name": profile["name"],
        "key": profile["key"],
        "bpm": profile["bpm"],
        "duration_seconds": round(frame_count / SAMPLE_RATE, 3),
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "bit_depth": 16,
        "format": "wav",
    }


def generate(force: bool = False) -> None:
    script = load_json(SCRIPT_PATH)
    subtitles = load_json(SUBTITLES_PATH)
    images = load_json(IMAGES_PATH)
    backgrounds = load_json(BACKGROUNDS_PATH)
    duration, scene_ids = validate_approved_inputs(
        script, subtitles, images, backgrounds, AUDIO_PATH
    )
    if OUTPUT_PATH.exists() and not force:
        raise RuntimeError("Step_08_Background_Music.json already exists in the active run folder. Use --force only for intentional regeneration.")
    if OUTPUT_AUDIO.exists() and not force:
        raise RuntimeError("Background music already exists. Use --force only for intentional regeneration.")

    profile_name = choose_profile(script)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    staged_manifest = None
    try:
        with tempfile.TemporaryDirectory(prefix="step08_bgm_", dir=str(OUTPUT_DIR)) as temporary:
            staged_audio = Path(temporary) / "background_music.wav"
            audio_metadata = synthesize_music(duration, staged_audio, profile_name)
            result = {
                "status": "awaiting_manual_review",
                "approval": {"status": "pending", "reviewed_at": None, "reviewer_note": ""},
                "source": {
                    "script_file": str(SCRIPT_PATH.relative_to(ROOT)),
                    "subtitles_file": str(SUBTITLES_PATH.relative_to(ROOT)),
                    "audio_file": str(AUDIO_PATH.relative_to(ROOT)),
                    "background_images_file": str(BACKGROUNDS_PATH.relative_to(ROOT)),
                },
                "music_file": OUTPUT_AUDIO.relative_to(ROOT).as_posix(),
                "music": {
                    **audio_metadata,
                    "composition": "Original procedural synth score; no third-party music recording or downloaded track.",
                    "structure": [
                        {"section": "intro", "start_ratio": 0.0, "end_ratio": 0.20, "intensity": "low"},
                        {"section": "build", "start_ratio": 0.20, "end_ratio": 0.55, "intensity": "medium"},
                        {"section": "climax", "start_ratio": 0.55, "end_ratio": 0.85, "intensity": "high"},
                        {"section": "outro", "start_ratio": 0.85, "end_ratio": 1.0, "intensity": "low"},
                    ],
                },
                "scene_ids": scene_ids,
                "generated_at": timestamp(),
                "instructions": "Review the background music against the approved narration. Set status and approval.status to approved before Step 09.",
            }
            staged_manifest = stage_json(OUTPUT_PATH, result)
            commit_staged_outputs([
                (staged_audio, OUTPUT_AUDIO),
                (staged_manifest, OUTPUT_PATH),
            ])
    finally:
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
    print(f"Generated {audio_metadata['duration_seconds']:.2f}s of {audio_metadata['profile_name']} background music.")
    print(f"Audio: {OUTPUT_AUDIO.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate original background music for the approved Shorts audio.")
    parser.add_argument("--force", action="store_true", help="Replace existing background music and manifest.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
