#!/usr/bin/env python3
"""Step 09: plan sparse scene-timed SFX and optionally generate them with ElevenLabs."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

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
PROJECT_SETTINGS_FILE = ROOT / "config" / "Common.json"
SCRIPT_PATH = RUN_DIR / "Step_03_Script.json"
SUBTITLES_PATH = RUN_DIR / "Step_04_Subtitles.json"
IMAGES_PATH = RUN_DIR / "Step_06_Images.json"
BACKGROUNDS_PATH = RUN_DIR / "Step_07_Background_Images.json"
MUSIC_PATH = RUN_DIR / "Step_08_Background_Music.json"
VOICE_AUDIO_PATH = RUN_DIR / "Step_05_voiceover.mp3"
MUSIC_AUDIO_PATH = RUN_DIR / "Step_08_background_music.wav"
OUTPUT_PATH = RUN_DIR / "Step_09_SFX.json"
OUTPUT_DIR = RUN_DIR
ROLE_PATH = ("AI_SFX",)
SFX_ENABLED_ENV = "ENABLE_AI_SFX"
ELEVENLABS_ENDPOINT = "https://api.elevenlabs.io/v1/sound-generation"
MAX_CUES = 2
CUE_DURATION_SECONDS = 1.2
CUE_VOLUME = 0.22

CUE_RULES = (
    ("impact", ("impact", "crash", "collision", "explode", "explosion", "strike", "smash", "break"),
     "A single short cinematic impact with a tight low thump and brief natural decay"),
    ("whoosh", ("launch", "rush", "sweep", "reveal", "fly", "fall", "accelerate", "transition"),
     "A short airy cinematic whoosh that rises quickly and ends cleanly"),
    ("water", ("ocean", "wave", "water", "rain", "splash", "underwater", "flood"),
     "A brief realistic water splash or wave accent with a soft natural tail"),
    ("mechanical", ("machine", "clock", "gear", "engine", "robot", "mechanical", "metal", "device"),
     "A short precise mechanical movement with a subtle metallic click and clank"),
    ("footsteps", ("footstep", "footsteps", "walk", "walking", "run", "running", "approach"),
     "A brief pair of grounded footsteps on a surface matching the scene"),
    ("weather", ("thunder", "lightning", "storm", "wind", "tornado"),
     "A short distant thunder and wind accent, restrained and realistic"),
    ("heartbeat", ("heartbeat", "heart", "pulse", "nervous", "panic", "fear"),
     "A subtle single heartbeat thump, intimate and low, without music"),
)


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


def approved(name: str, payload: dict[str, Any]) -> None:
    if payload.get("status") != "approved":
        raise ValueError(f"{name} status must be approved before Step 09.")
    if payload.get("approval", {}).get("status") != "approved":
        raise ValueError(f"{name} approval.status must be approved before Step 09.")


def validate_approved_inputs(
    script: dict[str, Any],
    subtitles: dict[str, Any],
    images: dict[str, Any],
    backgrounds: dict[str, Any],
    music: dict[str, Any],
    voice_audio: Path,
    music_audio: Path,
) -> tuple[float, list[dict[str, Any]]]:
    for name, payload in (
        ("Script.json", script),
        ("Subtitles.json", subtitles),
        ("Images.json", images),
        ("Background_Images.json", backgrounds),
        ("Background_Music.json", music),
    ):
        approved(name, payload)
    try:
        total_duration = float(subtitles.get("tts", {}).get("total_duration_seconds"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Subtitles.json must contain the approved TTS duration.") from exc
    if not 0 < total_duration <= 180:
        raise ValueError("TTS duration must be greater than 0 and no more than 180 seconds.")
    for path, label in ((voice_audio, "TTS voiceover"), (music_audio, "BGM")):
        if not path.is_file() or path.stat().st_size < 500:
            raise FileNotFoundError(f"Approved {label} audio is missing or incomplete.")

    script_content = script.get("script")
    if not isinstance(script_content, dict):
        raise ValueError("Approved Script.json must contain the Step 03 script object.")
    scenes = script_content.get("scenes")
    blocks = subtitles.get("blocks")
    timeline = subtitles.get("tts", {}).get("block_timeline")
    if not isinstance(scenes, list) or not scenes or not isinstance(blocks, list) or not blocks:
        raise ValueError("Approved script scenes and subtitle blocks are required.")
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("Approved TTS block timeline is required.")
    block_map = {}
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Subtitle blocks must be objects.")
        block_id = str(block.get("block_id") or "")
        scene_id = str(block.get("scene_id") or "")
        if not block_id or not scene_id or block_id in block_map:
            raise ValueError("Subtitle blocks must have unique IDs and scene IDs.")
        block_map[block_id] = scene_id

    scene_ranges: dict[str, dict[str, float]] = {}
    seen_timeline = set()
    for item in timeline:
        if not isinstance(item, dict):
            raise ValueError("TTS timeline entries must be objects.")
        block_id = str(item.get("block_id") or "")
        if block_id not in block_map or block_id in seen_timeline:
            raise ValueError("TTS timeline has a missing, unknown, or duplicate block ID.")
        seen_timeline.add(block_id)
        try:
            start = float(item["start_seconds"])
            end = float(item["end_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"TTS timing is invalid for block {block_id}.") from exc
        if start < 0 or end <= start or end > total_duration + 1.0:
            raise ValueError(f"TTS timing range is invalid for block {block_id}.")
        scene_id = block_map[block_id]
        current = scene_ranges.setdefault(scene_id, {"start_seconds": start, "end_seconds": end})
        current["start_seconds"] = min(current["start_seconds"], start)
        current["end_seconds"] = max(current["end_seconds"], end)
    if seen_timeline != set(block_map):
        raise ValueError("TTS timeline must contain exactly one entry for every subtitle block.")

    scene_ids = {str(scene.get("scene_id") or "") for scene in scenes if isinstance(scene, dict)}
    if not scene_ids or not set(scene_ranges).issubset(scene_ids):
        raise ValueError("Subtitle timing references a scene not found in Script.json.")
    if len(images.get("images", [])) != len(scenes) or len(backgrounds.get("backgrounds", [])) != len(scenes):
        raise ValueError("Approved image manifests must each contain one asset per script scene.")
    if len(music.get("scene_ids", [])) != len(scenes):
        raise ValueError("Background_Music.json scene list does not match Script.json.")
    return total_duration, [
        {"scene": scene, "timing": scene_ranges.get(str(scene.get("scene_id") or ""))}
        for scene in scenes
    ]


def plan_sfx_cues(scene_timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    planned = []
    for item in scene_timeline:
        scene = item.get("scene") or {}
        timing = item.get("timing")
        if not isinstance(timing, dict):
            continue
        text = " ".join([
            str(scene.get("narration") or ""),
            str(scene.get("visual_prompt") or ""),
        ]).casefold()
        best = None
        for category, keywords, prompt in CUE_RULES:
            score = sum(
                len(re.findall(r"(?<![a-z])" + re.escape(keyword) + r"(?![a-z])", text))
                for keyword in keywords
            )
            if score and (best is None or score > best["score"]):
                best = {"category": category, "prompt": prompt, "score": score}
        if best is None:
            continue
        start = float(timing["start_seconds"])
        end = float(timing["end_seconds"])
        if end - start < 0.5:
            continue
        duration = min(CUE_DURATION_SECONDS, end - start)
        planned.append({
            "scene_id": str(scene.get("scene_id") or ""),
            "start_seconds": round(start + min(0.08, (end - start) * 0.08), 3),
            "duration_seconds": round(max(0.5, duration), 2),
            "category": best["category"],
            "prompt": best["prompt"] + ", isolated one-shot sound effect, no speech, no music",
            "match_score": best["score"],
        })
    planned.sort(key=lambda cue: (-cue["match_score"], cue["start_seconds"]))
    return sorted(planned[:MAX_CUES], key=lambda cue: cue["start_seconds"])


def get_sfx_model(config: dict[str, Any]) -> tuple[str, str]:
    role: Any = config
    for key in ROLE_PATH:
        role = role.get(key, {}) if isinstance(role, dict) else {}
    if not isinstance(role, dict):
        raise ValueError("Step 09 settings file must contain an object.AI_SFX.")
    for item in role.get("API", []):
        if not isinstance(item, dict):
            continue
        manufacturer = str(item.get("manufacturer") or "").strip()
        model_id = str(item.get("model_id") or "").strip()
        if manufacturer.casefold() == "elevenlabs" and model_id:
            return manufacturer, model_id
    raise RuntimeError("No supported ElevenLabs API model is configured for Step 09.")


def generate_elevenlabs_sfx(
    prompt: str,
    output_path: Path,
    model_id: str,
    duration_seconds: float,
) -> None:
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is required when ENABLE_AI_SFX=true.")
    query = urllib.parse.urlencode({"output_format": "mp3_44100_128"})
    request_body = json.dumps({
        "text": prompt[:1000],
        "model_id": model_id,
        "duration_seconds": min(30.0, max(0.5, float(duration_seconds))),
        "prompt_influence": 0.65,
        "loop": False,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{ELEVENLABS_ENDPOINT}?{query}",
        data=request_body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            audio_bytes = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"ElevenLabs SFX API HTTP {exc.code}: {detail}") from exc
    if len(audio_bytes) < 2048:
        raise RuntimeError("ElevenLabs returned an empty or incomplete sound effect.")
    output_path.write_bytes(audio_bytes)


def generate(force: bool = False) -> None:
    script = load_json(SCRIPT_PATH)
    subtitles = load_json(SUBTITLES_PATH)
    images = load_json(IMAGES_PATH)
    backgrounds = load_json(BACKGROUNDS_PATH)
    music = load_json(MUSIC_PATH)
    total_duration, scene_timeline = validate_approved_inputs(
        script, subtitles, images, backgrounds, music, VOICE_AUDIO_PATH, MUSIC_AUDIO_PATH
    )
    if OUTPUT_PATH.exists() and not force:
        raise RuntimeError("Step_09_SFX.json already exists in the active run folder. Use --force only for intentional regeneration.")
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.glob("Step_09_sfx_*.mp3")) and not force:
        raise RuntimeError("SFX files already exist. Use --force only for intentional regeneration.")

    planned = plan_sfx_cues(scene_timeline)
    enabled = os.environ.get(SFX_ENABLED_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    model = None
    generated_records = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    staged_manifest = None
    try:
        with tempfile.TemporaryDirectory(prefix="step09_sfx_", dir=str(OUTPUT_DIR)) as temporary:
            staging = Path(temporary)
            staged_outputs = []
            if enabled and planned:
                if not os.environ.get("ELEVENLABS_API_KEY", "").strip():
                    raise RuntimeError("ENABLE_AI_SFX=true but ELEVENLABS_API_KEY is missing.")
                project_settings = load_json(PROJECT_SETTINGS_FILE)
                steps = project_settings.get("steps")
                step_settings = steps.get("step_09") if isinstance(steps, dict) else None
                if not isinstance(step_settings, dict):
                    raise ValueError("config/Common.json is missing steps.step_09.")
                manufacturer, model_id = get_sfx_model(step_settings)
                for index, cue in enumerate(planned, 1):
                    staged_path = staging / f"Step_09_sfx_{index:02d}.mp3"
                    generate_elevenlabs_sfx(
                        cue["prompt"], staged_path, model_id, cue["duration_seconds"]
                    )
                    final_path = OUTPUT_DIR / staged_path.name
                    staged_outputs.append((staged_path, final_path))
                    generated_records.append({
                        **cue,
                        "audio_file": final_path.relative_to(ROOT).as_posix(),
                        "provider": manufacturer,
                        "model_id": model_id,
                        "volume": CUE_VOLUME,
                        "format": "mp3",
                    })
                model = {"manufacturer": manufacturer, "model_id": model_id}

            result = {
                "status": "awaiting_manual_review",
                "approval": {"status": "pending", "reviewed_at": None, "reviewer_note": ""},
                "source": {
                    "script_file": str(SCRIPT_PATH.relative_to(ROOT)),
                    "subtitles_file": str(SUBTITLES_PATH.relative_to(ROOT)),
                    "voice_audio": str(VOICE_AUDIO_PATH.relative_to(ROOT)),
                    "background_music": str(MUSIC_AUDIO_PATH.relative_to(ROOT)),
                    "background_images": str(BACKGROUNDS_PATH.relative_to(ROOT)),
                },
                "generation": {
                    "enabled": enabled,
                    "status": "generated" if generated_records else ("no_matching_cues" if enabled else "disabled"),
                    "provider_model": model,
                    "max_cues": MAX_CUES,
                    "total_video_duration_seconds": round(total_duration, 3),
                    "volume": CUE_VOLUME,
                    "generated_count": len(generated_records),
                },
                "planned_cues": planned,
                "cues": generated_records,
                "generated_at": timestamp(),
                "instructions": "Review each generated effect and its timing. If AI SFX is disabled or no cue matched, approve the empty SFX set. Set status and approval.status to approved before Step 10.",
            }
            staged_manifest = stage_json(OUTPUT_PATH, result)
            staged_outputs.append((staged_manifest, OUTPUT_PATH))
            obsolete = []
            if force:
                keep = {destination.name for _, destination in staged_outputs}
                obsolete = [
                    path for path in OUTPUT_DIR.glob("Step_09_sfx_*.mp3")
                    if path.name not in keep
                ]
            commit_staged_outputs(staged_outputs, remove_paths=obsolete)
    finally:
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
    print(f"Step 09 complete: {len(generated_records)} SFX generated; enabled={enabled}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan and optionally generate scene-timed sound effects.")
    parser.add_argument("--force", action="store_true", help="Replace existing SFX and manifest.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
