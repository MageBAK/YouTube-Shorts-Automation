#!/usr/bin/env python3
"""Step 05: generate context-aware Qwen3-TTS voiceover and subtitle timing."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STEP02_PATH = ROOT / "Step_02_Title_Generator.json"
STEP03_PATH = ROOT / "Step_03_Script_Generation.json"
STEP04_PATH = ROOT / "Step_04_Subtitle_Builder.json"
SETTINGS_PATH = ROOT / "Step_05_Voiceover_Generator.json"
DEFAULT_AUDIO_PATH = ROOT / "Step_05_Voiceover_Generator.mp3"
DEFAULT_SUBTITLE_PATH = ROOT / "Step_05_Voiceover_Generator.srt"


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path.relative_to(ROOT)}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def load_settings() -> dict[str, Any]:
    settings = load_json(SETTINGS_PATH)
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("Step_05_Voiceover_Generator.json must be an object with schema_version=1.")
    if settings.get("provider") != "Qwen3-TTS":
        raise ValueError("Step 05 currently supports provider='Qwen3-TTS' only.")
    model_id = str(settings.get("model_id") or "").strip()
    language = str(settings.get("language") or "").strip()
    speaker = str(settings.get("speaker") or "").strip()
    if not model_id or not language or not speaker:
        raise ValueError("Step 05 settings must define model_id, language, and speaker.")
    audio_name = str(settings.get("audio", {}).get("output_file") or DEFAULT_AUDIO_PATH.name)
    subtitle_name = str(settings.get("subtitles", {}).get("output_file") or DEFAULT_SUBTITLE_PATH.name)
    for field, filename in (("audio.output_file", audio_name), ("subtitles.output_file", subtitle_name)):
        output_path = Path(filename)
        if output_path.is_absolute() or ".." in output_path.parts or len(output_path.parts) != 1:
            raise ValueError(f"{field} must be a filename located in the repository root.")
    return settings


def validate_approved_subtitles(payload: Any) -> list[dict[str, Any]]:
    """Consume Step 04's actual ordered [[scene_id, text], ...] output contract."""
    if not isinstance(payload, list) or not payload:
        raise ValueError("Step_04_Subtitle_Builder.json must be a non-empty [scene_id, text] array.")
    blocks: list[dict[str, Any]] = []
    allowed_scene_ids = {"hook", "ending"}
    for scene_index in range(1, 10):
        allowed_scene_ids.add(f"scene_{scene_index:02d}")
    for index, row in enumerate(payload, 1):
        if (
            not isinstance(row, list) or len(row) != 2
            or not isinstance(row[0], str) or not row[0].strip()
            or not isinstance(row[1], str) or not row[1].strip()
        ):
            raise ValueError(
                f"Step 04 row {index} must be a [non-empty scene_id, non-empty subtitle_text] pair."
            )
        scene_id = row[0].strip()
        text = " ".join(row[1].split())
        if scene_id not in allowed_scene_ids:
            raise ValueError(f"Step 04 row {index} has an unknown scene_id: {scene_id!r}.")
        blocks.append({
            "block_id": f"subtitle_{index:03d}",
            "scene_id": scene_id,
            "text": text,
        })
    return blocks


def load_story_context(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Join Step 02 title/copy, Step 03 story order, and Step 04 subtitle blocks."""
    title_data = load_json(STEP02_PATH)
    script_data = load_json(STEP03_PATH)
    if not isinstance(title_data, list) or len(title_data) < 2:
        raise ValueError("Step_02_Title_Generator.json must contain [title, thumbnail_text].")
    if not isinstance(script_data, list) or len(script_data) < 7:
        raise ValueError("Step_03_Script_Generation.json must contain hook, 5–9 scenes, and ending.")
    if any(not isinstance(item, str) or not item.strip() for item in script_data):
        raise ValueError("Every Step 03 narration item must be a non-empty string.")

    title = str(title_data[0]).strip()
    thumbnail_text = str(title_data[1]).strip()
    if not title or not thumbnail_text:
        raise ValueError("Step 02 title and thumbnail text must both be non-empty.")

    segments: dict[str, str] = {"hook": script_data[0].strip(), "ending": script_data[-1].strip()}
    scene_narrations = [item.strip() for item in script_data[1:-1]]
    for index, narration in enumerate(scene_narrations, 1):
        segments[f"scene_{index:02d}"] = narration

    missing = sorted({str(block.get("scene_id")) for block in blocks} - set(segments))
    if missing:
        raise ValueError("Step 04 contains scene IDs not found in Step 03: " + ", ".join(missing))

    story_order = [script_data[0].strip(), *scene_narrations, script_data[-1].strip()]
    stop_words = {"about", "after", "again", "also", "from", "into", "just", "that", "their", "there", "these", "they", "this", "those", "with", "your"}
    title_tokens = {word for word in re.findall(r"[a-z]{4,}", f"{title} {thumbnail_text}".lower()) if word not in stop_words}
    script_tokens = {word for word in re.findall(r"[a-z]{4,}", " ".join(story_order).lower()) if word not in stop_words}
    title_context_relevant = bool(title_tokens & script_tokens)
    context_warning = "" if title_context_relevant else (
        "Step 02 title/thumbnail has no meaningful word overlap with the Step 03 narration; "
        "title metadata was excluded from expression instructions. Step 03 narration is authoritative."
    )
    return {
        "title": title,
        "thumbnail_text": thumbnail_text,
        "segments": segments,
        "story_order": story_order,
        "title_context_relevant": title_context_relevant,
        "context_warning": context_warning,
    }


def classify_expression(scene_id: str, narration: str, settings: dict[str, Any]) -> tuple[str, str]:
    """Choose one stable acting direction per script scene, not per subtitle fragment."""
    rules = settings.get("expression", {}).get("scene_rules", {})
    text = narration.lower()

    if scene_id == "hook":
        key = "hook"
    elif scene_id == "ending":
        key = "ending"
    elif any(word in text for word in ("victorious", "victory", "crowd", "stands", "never over", "winner")):
        key = "triumph"
    elif any(word in text for word in ("knockout", "impact", "strike", "clash", "fight", "hits", "blow")):
        key = "action"
    elif any(word in text for word in ("signal", "instant", "begun", "suddenly", "moment", "reveal", "secret")):
        key = "suspense"
    elif any(word in text for word in ("lead", "edge", "opponent", "gap", "challenge")):
        key = "tension"
    else:
        key = "story"

    label = str(rules.get(key, {}).get("label") or key.replace("_", " ").title())
    direction = str(rules.get(key, {}).get("instruction") or "Use engaging, natural documentary narration with clear emphasis.")
    return label, direction


def build_expression_instruction(
    scene_id: str,
    scene_narration: str,
    context: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, str]:
    label, direction = classify_expression(scene_id, scene_narration, settings)
    segments = context["story_order"]
    segment_ids = ["hook", *[f"scene_{index:02d}" for index in range(1, len(context["segments"]) - 1)], "ending"]
    current_index = segment_ids.index(scene_id)
    previous_context = segments[current_index - 1] if current_index > 0 else "Opening of the story."
    next_context = segments[current_index + 1] if current_index + 1 < len(segments) else "End of the story."
    instruction = (
        "Narrate in English for a US YouTube Shorts audience. Keep the same speaker identity and "
        "consistent vocal character throughout the video. "
        (f"Video title: {context['title']}. Thumbnail angle: {context['thumbnail_text']}. "
         if context["title_context_relevant"] else
         "Ignore Step 02 title/thumbnail metadata because it does not match the actual narration. ") +
        f"Current story moment: {scene_narration}. "
        f"Previous context: {previous_context}. Next context: {next_context}. "
        f"Acting direction: {direction} "
        "Use natural emphasis, pacing, and emotional intensity appropriate to this moment. "
        "Do not sound robotic, do not overact, and do not add or omit words."
    )
    return {"label": label, "instruction": instruction}


def build_scene_expressions(
    context: dict[str, Any],
    settings: dict[str, Any],
    expression_plan: dict[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    if expression_plan is None:
        return {
            scene_id: build_expression_instruction(scene_id, narration, context, settings)
            for scene_id, narration in context["segments"].items()
        }

    voice_profile = str(expression_plan["voice_profile"]).strip()
    expressions: dict[str, dict[str, str]] = {}
    for scene_id in context["segments"]:
        item = expression_plan["scenes"][scene_id]
        instruction = (
            "Keep the selected speaker identity consistent across the entire video. "
            f"Voice profile: {voice_profile}. Emotion: {item['emotion']}. "
            f"Delivery: {item['delivery']}. Pace: {item['pace']}. "
            f"Emphasis: {item['emphasis']}. Acting direction: {item['instruction']} "
            "Speak only the supplied narration. Do not add, omit, or paraphrase words."
        )
        expressions[scene_id] = {
            "label": str(item["label"]),
            "instruction": instruction,
        }
    return expressions


def validate_model_settings(settings: dict[str, Any], model: Any) -> None:
    speakers = model.get_supported_speakers()
    languages = model.get_supported_languages()
    if settings["speaker"] not in speakers:
        raise ValueError(f"Unsupported Qwen3-TTS speaker {settings['speaker']!r}. Available: {speakers}")
    if settings["language"] not in languages:
        raise ValueError(f"Unsupported Qwen3-TTS language {settings['language']!r}. Available: {languages}")


def load_tts_model(settings: dict[str, Any]) -> Any:
    try:
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError as exc:
        raise RuntimeError("Install Step 05 dependencies with: pip install 'qwen-tts' soundfile") from exc

    requested_device = str(settings.get("runtime", {}).get("device") or "auto").lower()
    if requested_device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif requested_device in {"cpu", "cuda", "cuda:0"}:
        device = "cuda:0" if requested_device == "cuda" else requested_device
    else:
        raise ValueError("runtime.device must be auto, cpu, cuda, or cuda:0.")
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen3-TTS was configured for CUDA, but CUDA is unavailable.")
        dtype_name = str(settings.get("runtime", {}).get("gpu_dtype") or "bfloat16")
        dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    else:
        dtype = torch.float32

    print(f"Loading {settings['model_id']} on {device}.")
    model = Qwen3TTSModel.from_pretrained(
        settings["model_id"],
        device_map=device,
        dtype=dtype,
    )
    validate_model_settings(settings, model)
    return model


def synthesize_block(
    model: Any,
    text: str,
    output_path: Path,
    settings: dict[str, Any],
    expression: dict[str, str],
) -> float:
    import soundfile as sf

    wavs, sample_rate = model.generate_custom_voice(
        text=text,
        language=settings["language"],
        speaker=settings["speaker"],
        instruct=expression["instruction"],
    )
    if not wavs:
        raise RuntimeError("Qwen3-TTS returned no audio samples.")
    audio = wavs[0]
    if len(audio) == 0 or sample_rate <= 0:
        raise RuntimeError("Qwen3-TTS returned an empty or invalid audio segment.")
    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError("Qwen3-TTS returned an empty or incomplete audio segment.")
    return len(audio) / float(sample_rate)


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


def stage_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as handle:
        staged_path = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return staged_path


def format_srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{millis:03d}"


def build_srt(blocks: list[dict[str, Any]], timeline: list[dict[str, Any]]) -> str:
    if len(blocks) != len(timeline):
        raise ValueError("Subtitle block count does not match the generated audio timeline.")
    entries: list[str] = []
    for index, (block, timing) in enumerate(zip(blocks, timeline), 1):
        start = float(timing["start_seconds"])
        end = float(timing["end_seconds"])
        if end <= start:
            raise ValueError(f"Invalid SRT timing for {block['block_id']}.")
        layout = block.get("layout")
        lines = layout.get("lines") if isinstance(layout, dict) else None
        caption = "\n".join(lines) if isinstance(lines, list) and lines else str(block["text"]).strip()
        entries.append(f"{index}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{caption}")
    return "\n\n".join(entries) + "\n"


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
        raise RuntimeError("Combined voiceover audio was not created correctly.")


def preview_expressions(
    blocks: list[dict[str, Any]],
    context: dict[str, Any],
    settings: dict[str, Any],
) -> None:
    expressions = build_scene_expressions(context, settings)
    used = []
    seen = set()
    for block in blocks:
        scene_id = block["scene_id"]
        if scene_id not in seen:
            item = expressions[scene_id]
            used.append({
                "scene_id": scene_id,
                "expression": item["label"],
                "instruction": item["instruction"],
            })
            seen.add(scene_id)
    print(json.dumps({
        "title": context["title"],
        "thumbnail_text": context["thumbnail_text"],
        "title_context_used_for_expression": context["title_context_relevant"],
        "context_warning": context["context_warning"],
        "scene_expressions": used,
    }, ensure_ascii=False, indent=2))


async def generate(
    force: bool = False,
    preview_only: bool = False,
    subtitle_path: Path = STEP04_PATH,
    audio_path: Path | None = None,
    srt_path: Path | None = None,
    approve_subtitles: bool = False,
    expression_plan_path: Path | None = None,
) -> None:
    settings = load_settings()
    payload = load_json(subtitle_path)
    if not preview_only and not approve_subtitles:
        raise ValueError(
            "Review Step 04 scene/text pairs, then pass --approve-subtitles to continue."
        )
    blocks = validate_approved_subtitles(payload)
    context = load_story_context(blocks)
    if preview_only:
        preview_expressions(blocks, context, settings)
        return

    from Step_05_Expression_Director import create_plan

    if expression_plan_path is not None:
        expression_plan = load_json(expression_plan_path)
    else:
        expression_plan = create_plan()
    if not isinstance(expression_plan, dict) or not isinstance(expression_plan.get("scenes"), dict):
        raise ValueError("Step 05 Gemma expression plan is invalid.")
    if expression_plan.get("schema_version") != 1:
        raise ValueError("Step 05 Gemma expression plan schema_version must be 1.")
    settings["speaker"] = str(expression_plan.get("speaker") or "").strip()
    if not settings["speaker"] or set(expression_plan["scenes"]) != set(context["segments"]):
        raise ValueError("Step 05 Gemma plan speaker or scene IDs are invalid.")
    expressions = build_scene_expressions(context, settings, expression_plan)

    destination = audio_path or (ROOT / settings.get("audio", {}).get("output_file", DEFAULT_AUDIO_PATH.name))
    subtitle_destination = srt_path or (ROOT / settings.get("subtitles", {}).get("output_file", DEFAULT_SUBTITLE_PATH.name))
    if (destination.exists() or subtitle_destination.exists()) and not force:
        raise RuntimeError("Existing Step 05 audio or subtitle output was found. Use --force only for intentional regeneration.")

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required for Step 05.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Gemma selected Qwen3-TTS speaker: {settings['speaker']} "
        f"({expression_plan.get('speaker_reason') or 'best fit for this narration'})."
    )
    model = load_tts_model(settings)

    staged_handle = tempfile.NamedTemporaryFile(
        prefix=".step05_voiceover.", suffix=".staged.mp3",
        dir=destination.parent, delete=False,
    )
    staged_audio = Path(staged_handle.name)
    staged_handle.close()
    staged_audio.unlink()
    try:
        with tempfile.TemporaryDirectory(prefix="step05_qwen_tts_") as temporary:
            work_dir = Path(temporary)
            segment_paths: list[Path] = []
            timeline: list[dict[str, Any]] = []
            cursor = 0.0
            for index, block in enumerate(blocks, 1):
                segment_path = work_dir / f"segment_{index:03d}.wav"
                scene_id = block["scene_id"]
                expression = expressions[scene_id]
                text = " ".join(str(block["text"]).split())
                duration = synthesize_block(model, text, segment_path, settings, expression)
                start = cursor
                cursor += duration
                segment_paths.append(segment_path)
                timeline.append({
                    "block_id": block["block_id"],
                    "scene_id": scene_id,
                    "start_seconds": round(start, 3),
                    "end_seconds": round(cursor, 3),
                    "duration_seconds": round(duration, 3),
                    "speaker": settings["speaker"],
                    "expression": expression["label"],
                    "expression_instruction": expression["instruction"],
                })
            concatenate_audio(segment_paths, staged_audio, work_dir)
            total_duration = probe_duration(staged_audio)
    except Exception:
        staged_audio.unlink(missing_ok=True)
        raise

    srt_content = build_srt(blocks, timeline)
    staged_srt = stage_text(subtitle_destination, srt_content)
    try:
        commit_staged_outputs([
            (staged_audio, destination),
            (staged_srt, subtitle_destination),
        ])
    finally:
        staged_srt.unlink(missing_ok=True)
        staged_audio.unlink(missing_ok=True)

    print(f"Created {len(blocks)} Qwen3-TTS voice segments; total duration {total_duration:.2f}s.")
    print(f"Audio: {destination}")
    print(f"Subtitles: {subtitle_destination}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate context-aware Qwen3-TTS audio from Step 04 [scene_id, text] subtitle pairs."
    )
    parser.add_argument("--subtitle", type=Path, default=STEP04_PATH, help="Step 04 subtitle JSON.")
    parser.add_argument("--audio", type=Path, help="Override the MP3 output path.")
    parser.add_argument("--srt", type=Path, help="Override the SRT output path.")
    parser.add_argument("--force", action="store_true", help="Replace existing audio and SRT outputs.")
    parser.add_argument(
        "--preview-expressions",
        action="store_true",
        help="Print the Step 02–04 context-aware expression plan without loading the TTS model.",
    )
    parser.add_argument(
        "--approve-subtitles",
        action="store_true",
        help="Confirm that the Step 04 scene/text pairs were reviewed.",
    )
    parser.add_argument(
        "--expression-plan",
        type=Path,
        help="Previously generated Gemma pre-generation voice and expression plan.",
    )
    args = parser.parse_args()
    asyncio.run(generate(
        force=args.force,
        preview_only=args.preview_expressions,
        subtitle_path=args.subtitle.resolve(),
        audio_path=args.audio.resolve() if args.audio else None,
        srt_path=args.srt.resolve() if args.srt else None,
        approve_subtitles=args.approve_subtitles,
        expression_plan_path=args.expression_plan.resolve() if args.expression_plan else None,
    ))


if __name__ == "__main__":
    main()
