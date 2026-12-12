#!/usr/bin/env python3
"""Step 05: plan voice direction, generate voiceover, and review audio."""
from __future__ import annotations

import argparse
import copy
import asyncio
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "source" else Path(__file__).resolve().parent
ROOT = REPO_ROOT
RUN_DATA_DIR = Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
# Step 05 configuration is embedded here; no separate Step 05 config files are required.
VOICEOVER_SETTINGS = json.loads(r'''{
  "schema_version": 1,
  "provider": "Qwen3-TTS",
  "model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
  "language": "English",
  "speaker": "ryan",
  "runtime": {
    "device": "auto",
    "gpu_dtype": "bfloat16"
  },
  "audio": {
    "output_file": "Step_05_Voiceover_Generator.mp3",
    "format": "mp3",
    "quality": 2
  },
  "expression": {
    "mode": "scene_context",
    "scene_rules": {
      "hook": {
        "label": "Attention Hook",
        "instruction": "Open with immediate attention-grabbing energy, confident emphasis, and a strong but natural pace."
      },
      "story": {
        "label": "Engaging Storytelling",
        "instruction": "Use clear, engaging documentary storytelling with natural rhythm and varied emphasis."
      },
      "suspense": {
        "label": "Suspense",
        "instruction": "Build controlled suspense with a slightly measured pace, focused emphasis, and anticipation."
      },
      "action": {
        "label": "Dynamic Action",
        "instruction": "Deliver with energetic, punchy action-commentary intensity and crisp emphasis without shouting."
      },
      "tension": {
        "label": "Rising Tension",
        "instruction": "Create a sense of competition and rising tension, emphasizing the turning point while keeping the delivery controlled."
      },
      "triumph": {
        "label": "Triumphant Ending",
        "instruction": "Sound triumphant and satisfying, with confident emphasis and a memorable closing cadence."
      },
      "ending": {
        "label": "Strong Closing",
        "instruction": "Close with confident, memorable documentary narration and a natural final emphasis."
      }
    }
  },
  "subtitles": {
    "output_file": "Step_05_Voiceover_Generator.srt",
    "format": "srt"
  },
  "speaker_selection": {
    "mode": "gemma_pre_generation",
    "candidates": [
      {
        "id": "ryan",
        "native_language": "English",
        "voice_description": "Dynamic male voice with strong rhythmic drive.",
        "best_for": "High-energy documentary narration, decisive emphasis, and action-driven storytelling."
      },
      {
        "id": "aiden",
        "native_language": "English",
        "voice_description": "Sunny American male voice with a clear midrange.",
        "best_for": "Clear, approachable American narration, explanatory storytelling, and warm delivery."
      }
    ],
    "consistency": "Select one speaker for the entire video; do not switch speakers between scenes."
  }
}''')
AUDIO_REVIEW_SETTINGS = json.loads(r'''{
  "schema_version": 1,
  "models": {
    "asr": "Qwen/Qwen3-ASR-1.7B",
    "forced_aligner": "Qwen/Qwen3-ForcedAligner-0.6B",
    "execution": "sequential_subprocesses",
    "release_after_each_model": true,
    "gemma": "bartowski/google_gemma-4-E4B-it-GGUF:google_gemma-4-E4B-it-Q4_K_M.gguf",
    "gemma_mmproj": "bartowski/google_gemma-4-E4B-it-GGUF:mmproj-google_gemma-4-E4B-it-bf16.gguf"
  },
  "max_asr_wer": 0.18,
  "review_asr_wer": 0.1,
  "max_timing_delta_seconds": 0.8,
  "long_silence_warning_seconds": 1.5,
  "silence_min_duration_seconds": 1,
  "silence_noise_db": -45,
  "clip_peak_warning_dbfs": -0.1,
  "low_mean_warning_dbfs": -30,
  "inputs": {
    "script": "Step_03_Script_Generation.json",
    "subtitles": "Step_04_Subtitle_Builder.json",
    "audio": "Step_05_Voiceover_Generator.mp3",
    "srt": "Step_05_Voiceover_Generator.srt"
  },
  "outputs": {
    "review_report": "GitHub Actions step summary only",
    "write_step04_json": false,
    "write_step05_outputs": false,
    "create_timing_json": false
  },
  "gemma_min_score": 3.5,
  "gemma_fail_score": 2.5,
  "scene_edge_trim_enabled": true,
  "scene_edge_silence_min_duration_seconds": 0.12,
  "scene_edge_silence_threshold_db": -45,
  "scene_edge_preserve_internal_pauses": true
}''')
STEP02 = RUN_DATA_DIR / "Step_02_Title_Generator.json"
STEP03 = RUN_DATA_DIR / "Step_03_Script_Generation.json"
STEP04 = RUN_DATA_DIR / "Step_04_Subtitle_Builder.json"
STEP02_PATH = STEP02
STEP03_PATH = STEP03
STEP04_PATH = STEP04
SETTINGS_PATH = None
DEFAULT_AUDIO_PATH = RUN_DATA_DIR / "Step_05_Voiceover_Generator.mp3"
DEFAULT_SUBTITLE_PATH = RUN_DATA_DIR / "Step_05_Voiceover_Generator.srt"
SCRIPT = STEP03
SUBS = STEP04
AUDIO = DEFAULT_AUDIO_PATH
SRT = DEFAULT_SUBTITLE_PATH
WORD = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.I)
TIME = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")
MAX_REVIEW_EXECUTION_ATTEMPTS = 2

def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required Step 05 input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_context() -> dict[str, Any]:
    title_data = read_json(STEP02)
    script = read_json(STEP03)
    subtitles = read_json(STEP04)
    if isinstance(title_data, dict):
        selection = title_data.get("final_selection")
        if title_data.get("status") != "selected" or not isinstance(selection, dict):
            raise ValueError("Step 02 report must contain a selected final_selection.")
        title_data = [selection.get("title"), selection.get("thumbnail_text")]
    if not isinstance(title_data, list) or len(title_data) < 2:
        raise ValueError("Step 02 must contain a selected report or [title, thumbnail_text].")
    if not all(isinstance(value, str) and value.strip() for value in title_data[:2]):
        raise ValueError("Step 02 title and thumbnail_text must be non-empty strings.")
    if not isinstance(script, list) or len(script) < 7 or any(not isinstance(x, str) or not x.strip() for x in script):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(subtitles, list) or not subtitles:
        raise ValueError("Step 04 must contain ordered [scene_id, text] pairs.")
    segments = {"hook": script[0].strip()}
    for index, narration in enumerate(script[1:-1], 1):
        segments[f"scene_{index:02d}"] = narration.strip()
    segments["ending"] = script[-1].strip()
    allowed = set(segments)
    subtitle_scene_order: list[str] = []
    for index, row in enumerate(subtitles, 1):
        if not isinstance(row, list) or len(row) != 2 or not all(isinstance(x, str) and x.strip() for x in row):
            raise ValueError(f"Invalid Step 04 row {index}.")
        scene_id = row[0].strip()
        if scene_id not in allowed:
            raise ValueError(f"Step 04 row {index} references unknown scene {row[0]!r}.")
        if not subtitle_scene_order or subtitle_scene_order[-1] != scene_id:
            subtitle_scene_order.append(scene_id)
    if subtitle_scene_order != list(segments):
        raise ValueError(
            "Step 04 scene coverage/order must exactly match Step 03 "
            f"(hook → every scene → ending). Expected={list(segments)}; "
            f"actual={subtitle_scene_order}."
        )
    return {
        "title": str(title_data[0]).strip(),
        "thumbnail_text": str(title_data[1]).strip(),
        "segments": segments,
    }


def run_gemma(prompt: str) -> dict[str, Any]:
    model = os.environ.get("STEP05_GEMMA_MODEL_FILE", "").strip()
    binary = os.environ.get("LLAMA_CLI", "").strip() or shutil.which("llama-cli")
    if not binary or not Path(binary).is_file() or not model or not Path(model).is_file():
        raise RuntimeError("Text-only llama-cli or Gemma 4 E4B-it GGUF is unavailable.")
    command = [
        binary, "-m", model, "--jinja", "--ctx-size", "8192",
        "--reasoning", "off", "--reasoning-budget", "0",
        "--threads", str(max(2, min(os.cpu_count() or 2, 8))), "-ngl", "0",
        "--temp", "0.1", "--top-p", "0.8", "--top-k", "40",
        "-n", "2048", "--prompt", prompt,
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=2400)
    if result.returncode != 0:
        raise RuntimeError(
            f"Gemma voice-direction planning failed (exit {result.returncode}).\n"
            + (result.stdout or "")[-4000:] + (result.stderr or "")[-4000:]
        )
    output = result.stdout or ""
    for marker in ("<channel|>", "<|channel>final", "<|channel>"):
        if marker in output:
            output = output.rsplit(marker, 1)[-1]
            break
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", output):
        try:
            candidate, _ = decoder.raw_decode(output[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "speaker" in candidate and "scenes" in candidate:
            return candidate
    raise RuntimeError("Gemma did not return valid JSON: " + output[-3000:] + (result.stderr or "")[-1000:])
def create_plan() -> dict[str, Any]:
    settings = copy.deepcopy(VOICEOVER_SETTINGS)
    context = build_context()
    selection = settings.get("speaker_selection", {})
    candidates = selection.get("candidates", [])
    if not candidates:
        raise ValueError("speaker_selection.candidates must contain approved Qwen3-TTS speakers.")
    prompt = (
        "You are the voice director for a US English YouTube Shorts documentary. "
        "This is a PRE-GENERATION planning task: no audio exists yet. Analyze the complete narration, "
        "select exactly one speaker for the entire video from this exact Qwen3-TTS supported list: "
        + json.dumps(candidates, ensure_ascii=False)
        + ". Prefer an English-native speaker. Keep the same speaker across all scenes. "
        "Then create one expressive but controlled acting direction for every scene. "
        "Directions will be passed as natural-language instruct text to Qwen3-TTS CustomVoice. "
        "Specify emotion, delivery, pace, and emphasis. Do not invent numeric pitch/rate controls, "
        "do not overact, and do not rewrite the narration. "
        "Story title: " + context["title"] + ". Thumbnail: " + context["thumbnail_text"] + ". "
        "Scene narration JSON: " + json.dumps(context["segments"], ensure_ascii=False) + ". "
        "Return ONLY JSON with this schema: "
        '{"speaker":"exact candidate id","speaker_reason":"brief reason",'
        '"voice_profile":"overall vocal identity to maintain",'
        '"scenes":{"exact_scene_id":{"label":"short label","emotion":"emotion",'
        '"delivery":"delivery style","pace":"natural language pace","emphasis":"key emphasis",'
        '"instruction":"concise natural language acting direction"}}}. '
        "Include every scene ID exactly once."
    )
    raw = run_gemma(prompt)
    allowed_speakers = {str(item.get("id", "")).strip() for item in candidates if isinstance(item, dict)}
    speaker = str(raw.get("speaker", "")).strip()
    if speaker not in allowed_speakers:
        raise ValueError(f"Gemma selected unapproved speaker {speaker!r}; allowed: {sorted(allowed_speakers)}")
    voice_profile = str(raw.get("voice_profile", "")).strip()
    scenes = raw.get("scenes")
    if not voice_profile or not isinstance(scenes, dict) or set(scenes) != set(context["segments"]):
        raise ValueError("Gemma plan must include a voice_profile and exactly one entry for every script scene.")
    fields = ("label", "emotion", "delivery", "pace", "emphasis", "instruction")
    clean_scenes = {}
    for scene_id in context["segments"]:
        item = scenes[scene_id]
        if not isinstance(item, dict):
            raise ValueError(f"Gemma scene {scene_id} must be a JSON object.")
        clean_scenes[scene_id] = {}
        for field in fields:
            value = str(item.get(field, "")).strip()
            if not value:
                raise ValueError(f"Gemma scene {scene_id} is missing {field}.")
            clean_scenes[scene_id][field] = value[:1200]
    return {
        "schema_version": 1,
        "speaker": speaker,
        "speaker_reason": str(raw.get("speaker_reason", "")).strip()[:1000],
        "voice_profile": voice_profile[:1000],
        "speaker_candidates": [str(item.get("id", "")).strip() for item in candidates if isinstance(item, dict)],
        "scenes": clean_scenes,
    }

def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path.relative_to(ROOT)}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def load_settings() -> dict[str, Any]:
    settings = copy.deepcopy(VOICEOVER_SETTINGS)
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("Embedded Step 05 voiceover settings must be an object with schema_version=1.")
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
            raise ValueError(f"{field} must be a simple output filename.")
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
    scene_rank = {"hook": 0, **{f"scene_{i:02d}": i for i in range(1, 10)}, "ending": 10}
    ranks = [scene_rank[block["scene_id"]] for block in blocks]
    if ranks != sorted(ranks):
        raise ValueError("Step 04 subtitle rows must follow hook → scenes → ending order.")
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

    scene_narrations = [item.strip() for item in script_data[1:-1]]
    segments: dict[str, str] = {"hook": script_data[0].strip()}
    for index, narration in enumerate(scene_narrations, 1):
        segments[f"scene_{index:02d}"] = narration
    segments["ending"] = script_data[-1].strip()

    expected_scene_order = list(segments)
    actual_scene_order = list(dict.fromkeys(block["scene_id"] for block in blocks))
    if actual_scene_order != expected_scene_order:
        missing = [scene_id for scene_id in expected_scene_order if scene_id not in actual_scene_order]
        unexpected = [scene_id for scene_id in actual_scene_order if scene_id not in expected_scene_order]
        raise ValueError(
            "Step 04 scene coverage/order must exactly match Step 03 "
            "(hook → every scene → ending). "
            f"Expected={expected_scene_order}; actual={actual_scene_order}; "
            f"missing={missing}; unexpected={unexpected}."
        )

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
        + (f"Video title: {context['title']}. Thumbnail angle: {context['thumbnail_text']}. "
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

    # Match case-insensitively, then use the exact ID returned by Qwen3-TTS.
    speaker_map = {str(speaker).strip().casefold(): str(speaker) for speaker in speakers}
    requested_speaker = str(settings["speaker"]).strip()
    canonical_speaker = speaker_map.get(requested_speaker.casefold())
    if canonical_speaker is None:
        raise ValueError(
            f"Unsupported Qwen3-TTS speaker {requested_speaker!r}. Available: {speakers}"
        )
    settings["speaker"] = canonical_speaker

    requested_language = str(settings["language"]).strip()
    language_map = {str(language).strip().casefold(): str(language) for language in languages}
    canonical_language = language_map.get(requested_language.casefold())
    if canonical_language is None:
        raise ValueError(
            f"Unsupported Qwen3-TTS language {requested_language!r}. Available: {languages}"
        )
    settings["language"] = canonical_language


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


def detect_silence_edges(path: Path, threshold_db: float = -45.0, min_silence: float = 0.12) -> tuple[float, float]:
    """Return leading and trailing silence durations without removing natural pauses inside a scene."""
    duration = probe_duration(path)
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af",
         f"silencedetect=noise={threshold_db}dB:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError("FFmpeg silence detection failed: " + result.stderr[-1500:])
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", result.stderr)]
    leading = ends[0] if starts and starts[0] <= 0.03 and ends else 0.0
    trailing = max(0.0, duration - starts[-1]) if len(starts) > len(ends) and starts[-1] > leading else 0.0
    if duration - leading - trailing < 0.15:
        return 0.0, 0.0
    return min(leading, duration * 0.25), min(trailing, duration * 0.25)


def trim_scene_silence(source: Path, destination: Path, threshold_db: float = -45.0, min_silence: float = 0.12) -> tuple[float, float, float]:
    duration = probe_duration(source)
    leading, trailing = detect_silence_edges(source, threshold_db, min_silence)
    start = leading
    end = max(start + 0.1, duration - trailing)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-af", f"atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS,apad=pad_dur=0.06",
         "-c:a", "pcm_s16le", str(destination)],
        check=True, capture_output=True, text=True,
    )
    return leading, trailing, probe_duration(destination)


def concatenate_wav(segment_paths: list[Path], output_path: Path, work_dir: Path) -> None:
    manifest = work_dir / f"{output_path.stem}_concat.txt"
    lines = [f"file '{str(path.resolve()).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'" for path in segment_paths]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
         "-safe", "0", "-i", str(manifest), "-c:a", "pcm_s16le", str(output_path)],
        check=True, capture_output=True, text=True,
    )


async def generate(
    force: bool = False,
    preview_only: bool = False,
    subtitle_path: Path = STEP04_PATH,
    audio_path: Path | None = None,
    srt_path: Path | None = None,
    approve_subtitles: bool = False,
    expression_plan_path: Path | None = None,
    only_scene_ids: set[str] | None = None,
) -> None:
    settings = load_settings()
    payload = load_json(subtitle_path)
    if not preview_only and not approve_subtitles:
        raise ValueError("Review Step 04 scene/text pairs, then pass --approve-subtitles.")
    blocks = validate_approved_subtitles(payload)
    context = load_story_context(blocks)
    if preview_only:
        preview_expressions(blocks, context, settings)
        return
    expression_plan = load_json(expression_plan_path) if expression_plan_path else create_plan()
    if not isinstance(expression_plan, dict) or not isinstance(expression_plan.get("scenes"), dict):
        raise ValueError("Step 05 Gemma expression plan is invalid.")
    if expression_plan.get("schema_version") != 1:
        raise ValueError("Step 05 Gemma plan schema_version must be 1.")
    settings["speaker"] = str(expression_plan.get("speaker") or "").strip()
    if not settings["speaker"] or set(expression_plan["scenes"]) != set(context["segments"]):
        raise ValueError("Gemma plan speaker or scene IDs are invalid.")
    expressions = build_scene_expressions(context, settings, expression_plan)
    destination = audio_path or (RUN_DATA_DIR / Path(settings.get("audio", {}).get("output_file", DEFAULT_AUDIO_PATH.name)).name)
    subtitle_destination = srt_path or (RUN_DATA_DIR / Path(settings.get("subtitles", {}).get("output_file", DEFAULT_SUBTITLE_PATH.name)).name)
    scene_dir = RUN_DATA_DIR / "Step_05_Scene_Audio"
    if (destination.exists() or subtitle_destination.exists() or scene_dir.exists()) and not force:
        raise RuntimeError("Existing Step 05 outputs were found. Use --force only for intentional regeneration.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required for Step 05.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Gemma selected Qwen3-TTS speaker: {settings['speaker']}.", flush=True)
    model = load_tts_model(settings)
    stage_root = Path(tempfile.mkdtemp(prefix="step05_scene_build_", dir=destination.parent))
    staged_audio = stage_root / "final.mp3"
    staged_srt = stage_root / "final.srt"
    staged_scene_dir = stage_root / "Step_05_Scene_Audio"
    staged_scene_dir.mkdir()
    try:
        block_paths: dict[str, list[Path]] = {}
        block_meta: dict[str, list[tuple[dict[str, Any], float]]] = {}
        for index, block in enumerate(blocks, 1):
            scene_id = block["scene_id"]
            if only_scene_ids is not None and scene_id not in only_scene_ids:
                continue
            segment_path = stage_root / f"block_{index:03d}.wav"
            text_value = " ".join(str(block["text"]).split())
            duration = synthesize_block(model, text_value, segment_path, settings, expressions[scene_id])
            block_paths.setdefault(scene_id, []).append(segment_path)
            block_meta.setdefault(scene_id, []).append((block, duration))
        scene_audio_paths: list[Path] = []
        timeline: list[dict[str, Any]] = []
        cursor = 0.0
        silence_cfg = copy.deepcopy(AUDIO_REVIEW_SETTINGS)
        threshold_db = float(silence_cfg.get("scene_edge_silence_threshold_db", -45))
        min_silence = float(silence_cfg.get("scene_edge_silence_min_duration_seconds", 0.12))
        if not silence_cfg.get("scene_edge_trim_enabled", True):
            threshold_db, min_silence = -120.0, 9999.0
        for scene_id in context["segments"]:
            scene_mp3 = staged_scene_dir / f"{scene_id}.mp3"
            timing_path = staged_scene_dir / f"{scene_id}.timing.json"
            if scene_id not in block_paths:
                if only_scene_ids is None:
                    continue
                existing_audio = scene_dir / f"{scene_id}.mp3"
                existing_timing = scene_dir / f"{scene_id}.timing.json"
                if not existing_audio.is_file() or not existing_timing.is_file():
                    raise RuntimeError(f"Cannot reuse previously passing scene {scene_id}; audio/timing metadata is missing.")
                shutil.copy2(existing_audio, scene_mp3)
                timing_data = load_json(existing_timing)
                scene_audio_paths.append(scene_mp3)
                for item in timing_data.get("blocks", []):
                    timeline.append({
                        "block_id": item["block_id"], "scene_id": scene_id,
                        "start_seconds": round(cursor + float(item["start_seconds"]), 3),
                        "end_seconds": round(cursor + float(item["end_seconds"]), 3),
                        "duration_seconds": round(float(item["end_seconds"]) - float(item["start_seconds"]), 3),
                        "speaker": settings["speaker"],
                        "expression": expressions[scene_id]["label"],
                        "expression_instruction": expressions[scene_id]["instruction"],
                    })
                cursor += probe_duration(scene_mp3)
                continue
            raw_scene = stage_root / f"{scene_id}.raw.wav"
            trimmed_scene = stage_root / f"{scene_id}.trimmed.wav"
            concatenate_wav(block_paths[scene_id], raw_scene, stage_root)
            leading, trailing, trimmed_duration = trim_scene_silence(raw_scene, trimmed_scene, threshold_db, min_silence)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(trimmed_scene),
                 "-codec:a", "libmp3lame", "-q:a", "2", str(scene_mp3)],
                check=True, capture_output=True, text=True,
            )
            scene_audio_paths.append(scene_mp3)
            original_cursor = 0.0
            scene_block_timings = []
            for block, block_duration in block_meta[scene_id]:
                raw_start, raw_end = original_cursor, original_cursor + block_duration
                adjusted_start = max(0.0, raw_start - leading)
                adjusted_end = min(trimmed_duration, max(adjusted_start + 0.02, raw_end - leading))
                if adjusted_end > adjusted_start:
                    scene_block_timings.append({
                        "block_id": block["block_id"],
                        "start_seconds": round(adjusted_start, 3),
                        "end_seconds": round(adjusted_end, 3),
                    })
                    timeline.append({
                        "block_id": block["block_id"], "scene_id": scene_id,
                        "start_seconds": round(cursor + adjusted_start, 3),
                        "end_seconds": round(cursor + adjusted_end, 3),
                        "duration_seconds": round(adjusted_end - adjusted_start, 3),
                        "speaker": settings["speaker"], "expression": expressions[scene_id]["label"],
                        "expression_instruction": expressions[scene_id]["instruction"],
                    })
                original_cursor = raw_end
            timing_path.write_text(
                json.dumps({"duration_seconds": probe_duration(scene_mp3), "blocks": scene_block_timings}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[Step 05][Silence] {scene_id}: removed {leading:.2f}s leading / {trailing:.2f}s trailing silence.", flush=True)
            cursor += probe_duration(scene_mp3)
        concatenate_audio(scene_audio_paths, staged_audio, stage_root)
        total_duration = probe_duration(staged_audio)
        ordered_blocks = [b for b in blocks if any(t["block_id"] == b["block_id"] for t in timeline)]
        timing_by_id = {t["block_id"]: t for t in timeline}
        ordered_timeline = [timing_by_id[b["block_id"]] for b in ordered_blocks]
        staged_srt.write_text(build_srt(ordered_blocks, ordered_timeline), encoding="utf-8")
        destination.parent.mkdir(parents=True, exist_ok=True)
        scene_dir_backup = None
        if scene_dir.exists():
            scene_dir_backup = stage_root / "old_scene_audio"
            os.replace(scene_dir, scene_dir_backup)
        try:
            commit_staged_outputs([(staged_audio, destination), (staged_srt, subtitle_destination)])
            os.replace(staged_scene_dir, scene_dir)
        except Exception:
            if scene_dir.exists():
                shutil.rmtree(scene_dir)
            if scene_dir_backup and scene_dir_backup.exists():
                os.replace(scene_dir_backup, scene_dir)
            raise
        if scene_dir_backup and scene_dir_backup.exists():
            shutil.rmtree(scene_dir_backup)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    print(f"Created {len(scene_audio_paths)} scene audio files; final duration {total_duration:.2f}s.", flush=True)
    print(f"Scene files: {scene_dir}")
    print(f"Audio: {destination}")
    print(f"Subtitles: {subtitle_destination}")


def load(path):
    if not path.is_file(): raise FileNotFoundError(f"Required input missing: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))

def words(text): return [m.group().lower().replace("’","'") for m in WORD.finditer(text)]

def wer(ref,hyp):
    prev=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        cur=[i]+[0]*len(hyp)
        for j,b in enumerate(hyp,1):
            cur[j]=min(prev[j-1]+(a!=b),prev[j]+1,cur[j-1]+1)
        prev=cur
    return round(prev[-1]/max(1,len(ref)),4)

def inputs():
    script=load(SCRIPT); rows=load(SUBS)
    if not isinstance(script,list) or len(script)<7 or any(not isinstance(x,str) or not x.strip() for x in script):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(rows,list) or not rows: raise ValueError("Step 04 must remain an ordered [scene_id, text] array.")
    texts=[]
    for n,row in enumerate(rows,1):
        if not isinstance(row,list) or len(row)!=2 or not all(isinstance(x,str) and x.strip() for x in row):
            raise ValueError(f"Invalid Step 04 row {n}.")
        texts.append(row[1].strip())
    return " ".join(x.strip() for x in script)," ".join(texts),len(rows)

def seconds(m,k=0):
    h,mi,s,ms=(int(m.group(k+i)) for i in range(1,5))
    return h*3600+mi*60+s+ms/1000

def parse_srt(duration):
    raw=SRT.read_text(encoding="utf-8-sig").strip()
    if not raw: raise ValueError("Step 05 SRT is empty.")
    cues=[]; prior=0.0
    for n,entry in enumerate(re.split(r"\r?\n\s*\r?\n",raw),1):
        lines=entry.splitlines()
        if len(lines)<3 or lines[0].strip()!=str(n): raise ValueError(f"Invalid SRT structure at cue {n}.")
        m=TIME.match(lines[1].strip())
        if not m: raise ValueError(f"Invalid SRT timestamp at cue {n}.")
        start,end=seconds(m),seconds(m,4); caption=[x.strip() for x in lines[2:] if x.strip()]
        if not caption or len(caption)>2 or end<=start or start<prior-0.01 or end>duration+0.05:
            raise ValueError(f"Invalid SRT text or timing at cue {n}.")
        text=" ".join(caption); cues.append({"index":n,"start":start,"end":end,"tokens":words(text)})
        prior=end
    return cues

def probe():
    p=subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(AUDIO)],check=True,capture_output=True,text=True)
    data=json.loads(p.stdout); streams=[x for x in data.get("streams",[]) if x.get("codec_type")=="audio"]
    if not streams: raise ValueError("MP3 has no audio stream.")
    duration=float(data.get("format",{}).get("duration") or streams[0].get("duration") or 0)
    if duration<=0 or streams[0].get("codec_name")!="mp3": raise ValueError("MP3 codec or duration is invalid.")
    return {"duration_seconds":round(duration,3),"codec":streams[0]["codec_name"],"sample_rate":streams[0].get("sample_rate"),"channels":streams[0].get("channels"),"size_bytes":AUDIO.stat().st_size}

def audio_checks(cfg):
    warnings=[]
    p=subprocess.run(["ffmpeg","-hide_banner","-i",str(AUDIO),"-af",f"silencedetect=noise={cfg['silence_noise_db']}dB:d={cfg['silence_min_duration_seconds']}","-f","null","-"],capture_output=True,text=True)
    if p.returncode: raise RuntimeError("FFmpeg silence analysis failed: "+p.stderr[-1500:])
    starts=re.findall(r"silence_start:\s*([0-9.]+)",p.stderr)
    ends=re.findall(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)",p.stderr)
    silences=[{"start":float(a),"end":float(b),"duration":float(d)} for a,(b,d) in zip(starts,ends) if float(d)>=cfg["long_silence_warning_seconds"]]
    if silences: warnings.append(f"{len(silences)} silence interval(s) exceed {cfg['long_silence_warning_seconds']} seconds.")
    v=subprocess.run(["ffmpeg","-hide_banner","-i",str(AUDIO),"-af","volumedetect","-f","null","-"],capture_output=True,text=True)
    if v.returncode: raise RuntimeError("FFmpeg volume analysis failed: "+v.stderr[-1500:])
    a=re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB",v.stderr); b=re.search(r"max_volume:\s*(-?[\d.]+)\s*dB",v.stderr)
    mean=float(a.group(1)) if a else None; peak=float(b.group(1)) if b else None
    if peak is not None and peak>=cfg["clip_peak_warning_dbfs"]: warnings.append(f"Peak level near clipping: {peak:.1f} dBFS.")
    if mean is not None and mean<cfg["low_mean_warning_dbfs"]: warnings.append(f"Average audio level is low: {mean:.1f} dBFS.")
    return warnings,{"long_silences":silences,"mean_volume_dbfs":mean,"peak_volume_dbfs":peak}

def runtime(torch):
    if torch.cuda.is_available(): return "cuda:0",torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu",torch.float32

def gemma_phase(work):
    """Listen to the generated MP3 with Gemma 4 E4B-it through llama.cpp GGUF."""
    binary = shutil.which("llama-mtmd-cli")
    model_path = os.environ.get("STEP05_GEMMA_MODEL_FILE", "").strip()
    mmproj_path = os.environ.get("STEP05_GEMMA_MMPROJ_FILE", "").strip()
    if not binary or not model_path or not Path(model_path).is_file():
        raise RuntimeError("llama-mtmd-cli or Gemma 4 E4B-it GGUF model is missing.")
    if not mmproj_path or not Path(mmproj_path).is_file():
        raise RuntimeError("Gemma 4 E4B-it multimodal projector is missing.")
    script, step04, _ = inputs()
    scene_id = os.environ.get("STEP05_REVIEW_SCENE_ID", "").strip()
    audio_input = Path(os.environ.get("STEP05_REVIEW_AUDIO_FILE", str(AUDIO))).resolve()
    script = os.environ.get("STEP05_REVIEW_SCRIPT_TEXT", script)
    step04 = os.environ.get("STEP05_REVIEW_SUBTITLE_TEXT", step04)
    prompt = (
        "Listen to the attached voiceover audio. Evaluate intelligibility, pronunciation, "
        "naturalness, pacing, emotional delivery, abrupt cuts, and audible artifacts. "
        "Compare spoken content with the reference script and subtitles. Be conservative. "
        "Return ONLY JSON with numeric scores from 1 to 5 for intelligibility, pronunciation, "
        "naturalness, pacing, emotional_fit, cutoff_and_artifacts, overall_score; also include "
        "critical_issues and observations arrays. "
        "Also return speaker_change_recommended (boolean), recommended_speaker (one supported speaker ID or current speaker), "
        "revised_voice_profile (concise global voice profile), revised_instruction (specific corrective direction), "
        "and review_notes. No markdown. "
        "REFERENCE SCRIPT: " + script + " REFERENCE SUBTITLES: " + step04
    )
    plan_path = os.environ.get("STEP05_EXPRESSION_PLAN_FILE", "").strip()
    if plan_path and Path(plan_path).is_file():
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        target_scene = plan.get("scenes", {}).get(scene_id) if scene_id else None
        target = {
            "selected_speaker": plan.get("speaker"),
            "speaker_candidates": plan.get("speaker_candidates", []),
            "speaker_reason": plan.get("speaker_reason"),
            "voice_profile": plan.get("voice_profile"),
            "scene_directions": {scene_id: target_scene} if scene_id and target_scene else plan.get("scenes", {}),
        }
        prompt += (
            " PRE-GENERATION VOICE DIRECTION TO VERIFY: "
            + json.dumps(target, ensure_ascii=False)
            + " Judge emotional_fit against these intended directions, while allowing natural "
            "variation and preserving intelligibility. Confirm the selected speaker remains "
            "consistent throughout the recording. "
            + ("This is an individual scene-file review. If the selected speaker itself is unsuitable, "
               "recommend a different ID only from speaker_candidates; otherwise keep the current speaker. "
               "Provide a revised_instruction that directly addresses audible problems. "
               if scene_id else
               "This is the final full-video review. Recommend speaker changes only if the voice identity "
               "is consistently unsuitable across the complete recording.")
        )
    wav_path = work / "review_input.wav"
    conversion = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(audio_input), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(wav_path),
        ],
        capture_output=True, text=True, timeout=300,
    )
    if conversion.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1000:
        raise RuntimeError(
            "Could not prepare 16 kHz mono WAV for Gemma review. "
            + (conversion.stderr or conversion.stdout or "")[-2000:]
        )

    prompt = "<__media__>\n" + prompt
    review_schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "intelligibility": {"type": "number", "minimum": 1, "maximum": 5},
                "pronunciation": {"type": "number", "minimum": 1, "maximum": 5},
                "naturalness": {"type": "number", "minimum": 1, "maximum": 5},
                "pacing": {"type": "number", "minimum": 1, "maximum": 5},
                "emotional_fit": {"type": "number", "minimum": 1, "maximum": 5},
                "cutoff_and_artifacts": {"type": "number", "minimum": 1, "maximum": 5},
                "overall_score": {"type": "number", "minimum": 1, "maximum": 5},
                "critical_issues": {"type": "array", "items": {"type": "string"}},
                "observations": {"type": "array", "items": {"type": "string"}},
                "speaker_change_recommended": {"type": "boolean"},
                "recommended_speaker": {"type": "string"},
                "revised_voice_profile": {"type": "string"},
                "revised_instruction": {"type": "string"},
                "review_notes": {"type": "string"},
            },
            "required": [
                "intelligibility", "pronunciation", "naturalness", "pacing",
                "emotional_fit", "cutoff_and_artifacts", "overall_score",
                "critical_issues", "observations", "speaker_change_recommended",
                "recommended_speaker", "revised_voice_profile", "revised_instruction", "review_notes",
            ],
            "additionalProperties": False,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    command = [
        binary, "-m", model_path, "--mmproj", mmproj_path, "--jinja",
        "--json-schema", review_schema, "--ctx-size", "8192",
        "--threads", str(max(2, min(os.cpu_count() or 2, 8))), "-ngl", "0",
        "--no-mmproj-offload",
        "--temp", "0.1", "--top-p", "0.8", "--top-k", "40",
        "-n", "2048", "--audio", str(wav_path), "--prompt", prompt,
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=2400)
    if result.returncode != 0:
        raise RuntimeError(
            f"llama-mtmd-cli failed (exit {result.returncode}).\n"
            f"STDERR: {(result.stderr or '')[-3000:]}\n"
            f"STDOUT: {(result.stdout or '')[-1500:]}"
        )
    output = result.stdout or ""
    for marker in ("<channel|>", "<|channel>final", "<|channel>"):
        if marker in output:
            output = output.rsplit(marker, 1)[-1]
            break
    parsed = None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", output):
        try:
            candidate, _ = decoder.raw_decode(output[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "overall_score" in candidate:
            parsed = candidate
            break
    if parsed is None:
        raise RuntimeError("Gemma 4 E4B-it did not return valid review JSON. " + output[-2500:] + (result.stderr or "")[-1000:])
    score = float(parsed.get("overall_score", 0))
    review_cfg = copy.deepcopy(AUDIO_REVIEW_SETTINGS)
    min_score = float(review_cfg.get("gemma_min_score", 3.5))
    fail_score = float(review_cfg.get("gemma_fail_score", 2.5))
    if not 1 <= fail_score < min_score <= 5:
        raise RuntimeError("Embedded Step 05 Gemma score thresholds are invalid.")
    if not 1 <= score <= 5:
        raise RuntimeError("Gemma 4 E4B-it overall_score must be between 1 and 5.")
    for key in ("intelligibility", "pronunciation", "naturalness", "pacing", "emotional_fit", "cutoff_and_artifacts"):
        value = float(parsed.get(key, 0))
        if not 1 <= value <= 5:
            raise RuntimeError(f"Gemma 4 E4B-it {key} score must be between 1 and 5.")
        parsed[key] = round(value, 2)
    parsed["overall_score"] = round(score, 2)
    parsed["critical_issues"] = [str(x).strip() for x in parsed.get("critical_issues", []) if str(x).strip()]
    parsed["observations"] = [str(x).strip() for x in parsed.get("observations", []) if str(x).strip()]
    parsed["speaker_change_recommended"] = bool(parsed.get("speaker_change_recommended", False))
    parsed["recommended_speaker"] = str(parsed.get("recommended_speaker", "")).strip()
    parsed["revised_voice_profile"] = str(parsed.get("revised_voice_profile", "")).strip()[:1000]
    parsed["revised_instruction"] = str(parsed.get("revised_instruction", "")).strip()[:1200]
    parsed["review_notes"] = str(parsed.get("review_notes", "")).strip()[:1200]
    parsed["verdict"] = "failed" if score < fail_score else ("needs_review" if score < min_score else "passed")
    (work / "gemma.json").write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")


def asr_phase(work):
    import torch
    from qwen_asr import Qwen3ASRModel
    model=None
    try:
        cfg=copy.deepcopy(AUDIO_REVIEW_SETTINGS); device,dtype=runtime(torch)
        model=Qwen3ASRModel.from_pretrained(cfg["models"]["asr"],dtype=dtype,device_map=device,max_inference_batch_size=1,max_new_tokens=2048)
        result=model.transcribe(audio=str(AUDIO),language="English")[0]; text=str(result.text or "").strip()
        if not text: raise RuntimeError("Qwen3-ASR returned an empty transcript.")
        (work/"asr.json").write_text(json.dumps({"language":result.language,"text":text},ensure_ascii=False),encoding="utf-8")
    finally:
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def align_phase(work):
    import torch
    from qwen_asr import Qwen3ForcedAligner
    model=None
    try:
        cfg=copy.deepcopy(AUDIO_REVIEW_SETTINGS); transcript=load(work/"asr.json"); device,dtype=runtime(torch)
        model=Qwen3ForcedAligner.from_pretrained(cfg["models"]["forced_aligner"],dtype=dtype,device_map=device)
        result=model.align(audio=str(AUDIO),text=transcript["text"],language="English")[0]
        items=[{"text":str(x.text),"start":float(x.start_time),"end":float(x.end_time)} for x in result]
        if not items: raise RuntimeError("ForcedAligner returned no word timestamps.")
        (work/"alignment.json").write_text(json.dumps(items,ensure_ascii=False),encoding="utf-8")
    finally:
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def timing_check(cues,items,cfg):
    aligned=[]
    for item in items:
        for token in words(item["text"]): aligned.append({"word":token,"start":item["start"],"end":item["end"]})
    expected=[w for cue in cues for w in cue["tokens"]]; actual=[x["word"] for x in aligned]
    matcher=difflib.SequenceMatcher(a=expected,b=actual,autojunk=False); mapping={}
    for block in matcher.get_matching_blocks():
        for j in range(block.size): mapping[block.a+j]=block.b+j
    cursor=checked=0; deviations=[]
    for cue in cues:
        n=len(cue["tokens"]); indexes=[mapping[i] for i in range(cursor,cursor+n) if i in mapping]; cursor+=n
        if not indexes or len(indexes)/max(1,n)<0.75: continue
        first,last=aligned[indexes[0]],aligned[indexes[-1]]
        ds=abs(cue["start"]-first["start"]); de=abs(cue["end"]-last["end"]); checked+=1
        if max(ds,de)>cfg["max_timing_delta_seconds"]: deviations.append({"cue":cue["index"],"start_delta":round(ds,3),"end_delta":round(de,3)})
    warnings=[]
    if checked==0: warnings.append("Subtitle cues could not be mapped confidently to aligned speech.")
    elif deviations: warnings.append(f"{len(deviations)} subtitle cue(s) exceed the {cfg['max_timing_delta_seconds']}s timing tolerance.")
    return warnings,{"aligned_words":len(aligned),"cues_checked":checked,"deviations":deviations}

def report(cfg,work):
    if not AUDIO.is_file() or AUDIO.stat().st_size<1024: raise FileNotFoundError("Step 05 MP3 missing or too small.")
    if not SRT.is_file() or SRT.stat().st_size<20: raise FileNotFoundError("Step 05 SRT missing or too small.")
    script,step04,count=inputs(); audio=probe(); cues=parse_srt(audio["duration_seconds"])
    gemma=load(work/"gemma.json"); asr=load(work/"asr.json"); alignment=load(work/"alignment.json")
    sw,tw,aw,cw=words(script),words(step04),words(asr["text"]),[x for c in cues for x in c["tokens"]]
    s4,ar,sr=wer(sw,tw),wer(sw,aw),wer(tw,cw); errors=[]; warnings=[]
    if gemma["verdict"]=="failed": errors.append(f"Gemma 4 E4B-it audio quality score {gemma['overall_score']:.1f}/5 is below the failure threshold.")
    elif gemma["verdict"]=="needs_review": warnings.append(f"Gemma 4 E4B-it audio quality score {gemma['overall_score']:.1f}/5 requires review.")
    if gemma["critical_issues"]: errors.extend("Gemma: "+item for item in gemma["critical_issues"])
    if s4>0.02: errors.append("Step 04 wording differs from Step 03 narration.")
    if sr>0.02: errors.append("Step 05 SRT wording differs from Step 04 subtitles.")
    if ar>cfg["max_asr_wer"]: errors.append(f"ASR WER {ar:.1%} exceeds {cfg['max_asr_wer']:.1%}.")
    elif ar>cfg["review_asr_wer"]: warnings.append(f"ASR WER {ar:.1%}; listen to confirm the narration.")
    awarn,ad=audio_checks(cfg); warnings+=awarn
    twarn,td=timing_check(cues,alignment,cfg); warnings+=twarn
    quality_score=float(gemma["overall_score"])*20.0-min(20.0,ar*20.0)-min(60.0,len(errors)*15.0)-min(20.0,len(warnings)*3.0)
    return {"status":"PASS" if not errors and gemma["verdict"]=="passed" else "FAIL", "score":round(max(0.0,min(100.0,quality_score)),2),
        "audio":{**audio,**ad},"gemma":gemma,"counts":{"script_words":len(sw),"subtitle_blocks":count,"srt_cues":len(cues)},
        "wer":{"step03_vs_step04":s4,"step03_vs_asr":ar,"step04_vs_srt":sr},
        "timing":td,"errors":errors,"warnings":warnings,"transcript":asr["text"]}

def run_child(phase, work):
    python = os.environ.get("STEP05_REVIEW_PYTHON", "").strip() or sys.executable
    child_env = os.environ.copy()
    child_env["HF_HOME"] = os.environ.get("STEP05_REVIEW_HF_HOME", child_env.get("HF_HOME", ""))
    child_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    p = subprocess.run(
        [python, str(Path(__file__).resolve()), "--phase", phase, "--work-dir", str(work)],
        capture_output=True, text=True, env=child_env,
    )
    if p.returncode:
        raise RuntimeError(f"{phase} model process failed:\n{(p.stdout + p.stderr)[-8000:]}")

def run_audio_review(expression_plan: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(AUDIO_REVIEW_SETTINGS)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} required.")
    previous_plan = os.environ.get("STEP05_EXPRESSION_PLAN_FILE")
    os.environ["STEP05_EXPRESSION_PLAN_FILE"] = str(expression_plan)
    try:
        with tempfile.TemporaryDirectory(prefix="step05_review_") as temp:
            work = Path(temp)
            run_child("gemma", work)
            run_child("asr", work)
            run_child("align", work)
            result = report(cfg, work)
    finally:
        if previous_plan is None:
            os.environ.pop("STEP05_EXPRESSION_PLAN_FILE", None)
        else:
            os.environ["STEP05_EXPRESSION_PLAN_FILE"] = previous_plan
    return result


def run_scene_gemma_review(
    audio_path: Path,
    scene_id: str,
    script_text: str,
    subtitle_text: str,
    expression_plan: Path,
) -> dict[str, Any]:
    previous = {key: os.environ.get(key) for key in (
        "STEP05_REVIEW_AUDIO_FILE", "STEP05_REVIEW_SCENE_ID",
        "STEP05_REVIEW_SCRIPT_TEXT", "STEP05_REVIEW_SUBTITLE_TEXT",
        "STEP05_EXPRESSION_PLAN_FILE",
    )}
    os.environ.update({
        "STEP05_REVIEW_AUDIO_FILE": str(audio_path.resolve()),
        "STEP05_REVIEW_SCENE_ID": scene_id,
        "STEP05_REVIEW_SCRIPT_TEXT": script_text,
        "STEP05_REVIEW_SUBTITLE_TEXT": subtitle_text,
        "STEP05_EXPRESSION_PLAN_FILE": str(expression_plan.resolve()),
    })
    try:
        with tempfile.TemporaryDirectory(prefix=f"step05_{scene_id}_review_") as temp:
            work = Path(temp)
            run_child("gemma", work)
            return load(work / "gemma.json")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def persist_expression_plan(path: Path, plan: dict[str, Any]) -> None:
    temporary = stage_text(path, json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_review_feedback(
    plan: dict[str, Any],
    scene_id: str,
    review: dict[str, Any],
    allow_speaker_change: bool = False,
) -> bool:
    """Apply Gemma's corrective prompt; only the first scene may change the global speaker."""
    changed = False
    candidates = set(plan.get("speaker_candidates", []))
    recommended = str(review.get("recommended_speaker", "")).strip()
    if allow_speaker_change and review.get("speaker_change_recommended") and recommended in candidates and recommended != plan.get("speaker"):
        plan["speaker"] = recommended
        plan["speaker_reason"] = "Changed after first-scene audio review: " + str(review.get("review_notes") or "Gemma recommended a better voice match.")
        revised_profile = str(review.get("revised_voice_profile", "")).strip()
        if revised_profile:
            plan["voice_profile"] = revised_profile
        changed = True
        print(f"[Step 05][Voice Direction] Gemma changed the global speaker to {recommended}.", flush=True)
    item = plan["scenes"][scene_id]
    revised = str(review.get("revised_instruction", "")).strip()
    issues = review.get("critical_issues", [])
    if revised:
        item["instruction"] = revised
        changed = True
    elif issues:
        item["instruction"] = str(item["instruction"]) + " Corrective review feedback: " + "; ".join(str(x) for x in issues)[:1000]
        changed = True
    return changed


async def run_pipeline(force: bool = False, approve_subtitles: bool = False) -> None:
    if not approve_subtitles:
        raise ValueError("Review Step 04 scene/text pairs, then pass --approve-subtitles.")
    context_blocks = validate_approved_subtitles(load_json(STEP04_PATH))
    context = load_story_context(context_blocks)
    plan_path = RUN_DATA_DIR / "Step_05_Expression_Plan.json"
    review_dir = RUN_DATA_DIR / "Step_05_Scene_Reviews"
    shutil.rmtree(review_dir, ignore_errors=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    plan = create_plan()
    persist_expression_plan(plan_path, plan)
    scene_order = list(context["segments"])
    subtitles_by_scene: dict[str, list[str]] = {}
    for block in context_blocks:
        subtitles_by_scene.setdefault(block["scene_id"], []).append(block["text"])
    pass_number = 0
    failed_scene_ids: set[str] | None = None
    while True:
        pass_number += 1
        print(f"[Step 05][Voiceover] generation/review cycle {pass_number}.", flush=True)
        await generate(
            force=True,
            subtitle_path=STEP04_PATH,
            approve_subtitles=True,
            expression_plan_path=plan_path,
            only_scene_ids=failed_scene_ids,
        )
        scene_dir = RUN_DATA_DIR / "Step_05_Scene_Audio"
        restart_generation = False
        scene_results: dict[str, dict[str, Any]] = {}
        for index, scene_id in enumerate(scene_order):
            audio_file = scene_dir / f"{scene_id}.mp3"
            if not audio_file.is_file() or audio_file.stat().st_size < 500:
                raise RuntimeError(f"Scene audio is missing or invalid: {scene_id}")
            try:
                review = run_scene_gemma_review(
                    audio_file, scene_id, context["segments"][scene_id],
                    " ".join(subtitles_by_scene.get(scene_id, [])), plan_path,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Scene review execution failed for {scene_id}; stopping without regenerating audio: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            scene_results[scene_id] = review
            (review_dir / f"{scene_id}.json").write_text(
                json.dumps(review, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            status = review.get("verdict")
            score = float(review.get("overall_score", 0))
            print(f"[Step 05][Scene Review] {scene_id}: {status} ({score:.1f}/5).", flush=True)
            if status != "passed":
                original_speaker = plan.get("speaker")
                changed = apply_review_feedback(plan, scene_id, review, allow_speaker_change=(index == 0))
                speaker_changed = plan.get("speaker") != original_speaker
                failed_scene_ids = None if speaker_changed else {scene_id}
                if not changed:
                    item = plan["scenes"][scene_id]
                    item["instruction"] += (
                        " Further corrective direction: improve clarity, naturalness, pacing and emotional fit. "
                        "Avoid artifacts, abrupt cuts, and unnatural pauses."
                    )
                persist_expression_plan(plan_path, plan)
                restart_generation = True
                break
            # The very first scene is the first voice identity checkpoint. If Gemma suggests a
            # different approved speaker even on PASS, apply it before proceeding to the other files.
            if index == 0 and review.get("speaker_change_recommended"):
                original_speaker = plan.get("speaker")
                apply_review_feedback(plan, scene_id, review, allow_speaker_change=True)
                if plan.get("speaker") != original_speaker:
                    failed_scene_ids = None
                    persist_expression_plan(plan_path, plan)
                    restart_generation = True
                    break
        if restart_generation:
            continue

        try:
            final_review = run_audio_review(plan_path)
        except Exception as exc:
            raise RuntimeError(
                "Final combined-audio review execution failed; outputs are retained for diagnosis, "
                "but the workflow will not publish them as PASS."
            ) from exc
        print(
            f"[Step 05][Final Review] {final_review.get('status')} "
            f"({float(final_review.get('score', 0)):.1f}/100).",
            flush=True,
        )
        (review_dir / "final_review.json").write_text(
            json.dumps(final_review, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if final_review.get("status") != "PASS":
            failed_scene_ids = None
            feedback = "; ".join(final_review.get("errors", []) + final_review.get("warnings", []))
            for scene_id in scene_order:
                plan["scenes"][scene_id]["instruction"] += (
                    " Final combined-audio corrective feedback: " + feedback[:800]
                )
            persist_expression_plan(plan_path, plan)
            continue

        summary_lines = [
            "# Step 05 — Voiceover Pipeline", "",
            "**Status:** PASS",
            f"**Generation/review cycles:** {pass_number}",
            f"**Speaker:** {plan['speaker']}",
            f"**Scene files reviewed:** {len(scene_results)}",
            f"**Final score:** {float(final_review.get('score', 0)):.1f}/100",
            "",
        ]
        summary_lines += ["## Scene scores", *[
            f"- {scene_id}: {float(result.get('overall_score', 0)):.1f}/5"
            for scene_id, result in scene_results.items()
        ], ""]
        summary_lines += ["## Warnings", *[f"- {item}" for item in final_review.get("warnings", [])], ""] if final_review.get("warnings") else []
        summary = os.getenv("GITHUB_STEP_SUMMARY")
        if summary:
            with Path(summary).open("a", encoding="utf-8") as handle:
                handle.write("\n".join(summary_lines) + "\n")
        print("[Step 05] PASS: every scene file and the combined voiceover passed review.", flush=True)
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 05 voice direction, voiceover generation, and audio review.")
    parser.add_argument("--phase", choices=("gemma", "asr", "align"))
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--force", action="store_true", help="Replace existing voiceover outputs.")
    parser.add_argument("--approve-subtitles", action="store_true")
    args = parser.parse_args()
    if args.phase:
        if args.work_dir is None:
            raise SystemExit("--work-dir is required for an internal review phase.")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        if args.phase == "gemma":
            gemma_phase(args.work_dir)
        elif args.phase == "asr":
            asr_phase(args.work_dir)
        else:
            align_phase(args.work_dir)
        return
    asyncio.run(run_pipeline(force=args.force, approve_subtitles=args.approve_subtitles))


if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("05", "Voiceover_Generator", main)

