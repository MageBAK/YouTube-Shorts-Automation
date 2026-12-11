#!/usr/bin/env python3
"""Step 05: synthesize approved subtitle blocks and write their audio timeline."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import sys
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
\n\nROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = current_run_dir(ROOT / "data")
INPUT_PATH = RUN_DIR / "Step_04_Subtitles.json"
OUTPUT_AUDIO = RUN_DIR / "Step_05_voiceover.mp3"
PROJECT_SETTINGS_FILE = ROOT / "config" / "Common.json"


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


def validate_approved_subtitles(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("status") != "approved":
        raise ValueError("Subtitles.json status must be approved before Step 05.")
    if payload.get("approval", {}).get("status") != "approved":
        raise ValueError("Subtitles.json approval.status must be approved before Step 05.")
    blocks = payload.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Approved Subtitles.json must contain at least one block.")
    seen: set[str] = set()
    for index, block in enumerate(blocks, 1):
        if not isinstance(block, dict):
            raise ValueError(f"Subtitle block {index} must be an object.")
        block_id = str(block.get("block_id") or "").strip()
        text = " ".join(str(block.get("text") or "").split())
        if not block_id or block_id in seen:
            raise ValueError(f"Subtitle block {index} has a missing or duplicate block_id.")
        if not text:
            raise ValueError(f"Subtitle block {index} has empty text.")
        seen.add(block_id)
    return blocks



def commit_staged_outputs(staged_outputs: list[tuple[Path, Path]]) -> None:
    """Replace related outputs as one recoverable operation, restoring originals on failure."""
    backups: dict[Path, Path] = {}
    installed: set[Path] = set()
    try:
        for staged_path, destination in staged_outputs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                handle = tempfile.NamedTemporaryFile(
                    prefix=f".{destination.name}.", suffix=".bak",
                    dir=destination.parent, delete=False,
                )
                backup = Path(handle.name)
                handle.close()
                backup.unlink()
                os.replace(destination, backup)
                backups[destination] = backup
            os.replace(staged_path, destination)
            installed.add(destination)
    except Exception:
        for _, destination in reversed(staged_outputs):
            backup = backups.get(destination)
            if backup and backup.exists():
                destination.unlink(missing_ok=True)
                os.replace(backup, destination)
            elif destination in installed:
                destination.unlink(missing_ok=True)
        raise
    finally:
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def stage_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write complete JSON to a sibling temporary file without touching the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as handle:
        staged_path = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return staged_path


def build_timeline(blocks: list[dict[str, Any]], durations: list[float]) -> list[dict[str, Any]]:
    if len(blocks) != len(durations):
        raise ValueError("Each subtitle block must have exactly one audio duration.")
    cursor = 0.0
    timeline: list[dict[str, Any]] = []
    for block, duration in zip(blocks, durations):
        if duration <= 0:
            raise ValueError(f"Invalid audio duration for {block.get('block_id')}.")
        start = cursor
        cursor += float(duration)
        timeline.append({
            "block_id": block["block_id"],
            "scene_id": block.get("scene_id"),
            "start_seconds": round(start, 3),
            "end_seconds": round(cursor, 3),
            "duration_seconds": round(float(duration), 3),
        })
    return timeline


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    duration = float(result.stdout.strip())
    if duration <= 0:
        raise RuntimeError(f"Audio duration is invalid: {path.name}")
    return duration


async def synthesize_block(text: str, output_path: Path, voice: str, rate: str, pitch: str) -> None:
    import edge_tts

    communicator = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await communicator.save(str(output_path))
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError("TTS provider returned an empty or incomplete audio segment.")


def concatenate_audio(segment_paths: list[Path], output_path: Path, work_dir: Path) -> None:
    manifest = work_dir / "concat.txt"
    lines = []
    for path in segment_paths:
        escaped = str(path.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
         "-safe", "0", "-i", str(manifest), "-c:a", "libmp3lame", "-q:a", "2",
         str(output_path)],
        check=True, capture_output=True, text=True,
    )
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError("Combined TTS audio was not created correctly.")


async def generate(force: bool = False) -> None:
    payload = load_json(INPUT_PATH)
    blocks = validate_approved_subtitles(payload)
    has_existing_timeline = bool(payload.get("tts")) or any(
        isinstance(block.get("timing"), dict)
        and (block["timing"].get("start_seconds") is not None
             or block["timing"].get("end_seconds") is not None)
        for block in blocks
    )
    if (OUTPUT_AUDIO.exists() or has_existing_timeline) and not force:
        raise RuntimeError(
            "Existing TTS audio or timeline data was found. Archive it first; "
            "use --force only for intentional regeneration."
        )

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required for Step 05.")
    project_settings = load_json(PROJECT_SETTINGS_FILE)
    step_settings = project_settings.get("steps", {}).get("step_05")
    tts_settings = step_settings.get("tts") if isinstance(step_settings, dict) else None
    if not isinstance(tts_settings, dict):
        raise ValueError("config/Common.json is missing steps.step_05.tts.")
    voice = str(tts_settings.get("voice") or "").strip()
    rate = str(tts_settings.get("rate") or "").strip()
    pitch = str(tts_settings.get("pitch") or "").strip()
    if not voice or not rate or not pitch:
        raise ValueError("steps.step_05.tts must define non-empty voice, rate, and pitch values.")
    OUTPUT_AUDIO.parent.mkdir(parents=True, exist_ok=True)

    staged_handle = tempfile.NamedTemporaryFile(
        prefix=".voiceover.", suffix=".staged.mp3",
        dir=OUTPUT_AUDIO.parent, delete=False,
    )
    staged_audio = Path(staged_handle.name)
    staged_handle.close()
    staged_audio.unlink()
    try:
        with tempfile.TemporaryDirectory(prefix="step05_tts_") as temporary:
            work_dir = Path(temporary)
            segment_paths: list[Path] = []
            durations: list[float] = []
            for index, block in enumerate(blocks, 1):
                segment_path = work_dir / f"segment_{index:03d}.mp3"
                text = " ".join(str(block["text"]).split())
                await synthesize_block(text, segment_path, voice, rate, pitch)
                wav_path = work_dir / f"segment_{index:03d}.wav"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(segment_path),
                     "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(wav_path)],
                    check=True, capture_output=True, text=True,
                )
                durations.append(probe_duration(wav_path))
                segment_paths.append(wav_path)
                print(f"Synthesized {index}/{len(blocks)}: {block['block_id']}")
            concatenate_audio(segment_paths, staged_audio, work_dir)
            total_duration = probe_duration(staged_audio)
            timeline = build_timeline(blocks, durations)
    except Exception:
        staged_audio.unlink(missing_ok=True)
        raise

    payload["status"] = "awaiting_manual_review"
    payload["approval"] = {
        "status": "pending",
        "reviewed_at": None,
        "reviewer_note": "",
    }
    payload["tts"] = {
        "provider": "Microsoft Edge TTS",
        "voice": voice,
        "rate": rate,
        "pitch": pitch,
        "audio_file": str(OUTPUT_AUDIO.relative_to(ROOT)),
        "audio_format": "mp3",
        "total_duration_seconds": round(total_duration, 3),
        "block_timeline": timeline,
        "generated_at": timestamp(),
    }
    for block, item in zip(payload["blocks"], timeline):
        block["timing"] = {
            "start_seconds": item["start_seconds"],
            "end_seconds": item["end_seconds"],
        }
    payload["instructions"] = (
        "Review the voiceover file at the recorded audio_file path and the block timing. After review, set status "
        "and approval.status to approved before Step 06."
    )
    try:
        staged_subtitles = stage_json(INPUT_PATH, payload)
    except Exception:
        staged_audio.unlink(missing_ok=True)
        raise
    try:
        commit_staged_outputs([
            (staged_audio, OUTPUT_AUDIO),
            (staged_subtitles, INPUT_PATH),
        ])
    finally:
        staged_subtitles.unlink(missing_ok=True)
        staged_audio.unlink(missing_ok=True)
    print(f"Created {len(blocks)} voice segments; total audio duration {total_duration:.2f}s.")
    print(f"Audio: {OUTPUT_AUDIO.relative_to(ROOT)}")
    print(f"Timeline updated: {INPUT_PATH.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audio for approved subtitle blocks.")
    parser.add_argument("--force", action="store_true", help="Replace existing voiceover audio.")
    args = parser.parse_args()
    asyncio.run(generate(force=args.force))


if __name__ == "__main__":
    main()
