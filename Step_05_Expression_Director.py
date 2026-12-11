#!/usr/bin/env python3
"""Gemma pre-generation voice casting and scene-expression planning for Step 05."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / "Step_05_Voiceover_Generator.json"
STEP02 = ROOT / "Step_02_Title_Generator.json"
STEP03 = ROOT / "Step_03_Script_Generation.json"
STEP04 = ROOT / "Step_04_Subtitle_Builder.json"


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required Step 05 input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_context() -> dict[str, Any]:
    title_data = read_json(STEP02)
    script = read_json(STEP03)
    subtitles = read_json(STEP04)
    if not isinstance(title_data, list) or len(title_data) < 2:
        raise ValueError("Step 02 must contain [title, thumbnail_text].")
    if not isinstance(script, list) or len(script) < 7 or any(not isinstance(x, str) or not x.strip() for x in script):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(subtitles, list) or not subtitles:
        raise ValueError("Step 04 must contain ordered [scene_id, text] pairs.")
    segments = {"hook": script[0].strip()}
    for index, narration in enumerate(script[1:-1], 1):
        segments[f"scene_{index:02d}"] = narration.strip()
    segments["ending"] = script[-1].strip()
    allowed = set(segments)
    for index, row in enumerate(subtitles, 1):
        if not isinstance(row, list) or len(row) != 2 or not all(isinstance(x, str) and x.strip() for x in row):
            raise ValueError(f"Invalid Step 04 row {index}.")
        if row[0].strip() not in allowed:
            raise ValueError(f"Step 04 row {index} references unknown scene {row[0]!r}.")
    return {
        "title": str(title_data[0]).strip(),
        "thumbnail_text": str(title_data[1]).strip(),
        "segments": segments,
    }


def run_gemma(prompt: str) -> dict[str, Any]:
    binary = shutil.which("llama-mtmd-cli")
    model = os.environ.get("STEP05_GEMMA_MODEL_FILE", "").strip()
    mmproj = os.environ.get("STEP05_GEMMA_MMPROJ_FILE", "").strip()
    if not binary or not model or not Path(model).is_file():
        raise RuntimeError("Gemma 4 E4B-it GGUF or llama-mtmd-cli is unavailable.")
    if not mmproj or not Path(mmproj).is_file():
        raise RuntimeError("Gemma 4 multimodal projector is unavailable.")
    command = [
        binary, "-m", model, "--mmproj", mmproj, "--ctx-size", "8192",
        "--threads", str(max(2, min(os.cpu_count() or 2, 8))), "-ngl", "0",
        "--no-mmproj-offload", "--temp", "0.1", "--top-p", "0.8", "--top-k", "40",
        "-n", "2048", "--prompt", prompt,
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=2400)
    decoder = json.JSONDecoder()
    output = result.stdout or ""
    for match in re.finditer(r"\{", output):
        try:
            candidate, _ = decoder.raw_decode(output[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "speaker" in candidate and "scenes" in candidate:
            return candidate
    raise RuntimeError("Gemma did not return valid JSON: " + output[-3000:] + (result.stderr or "")[-1000:])


def create_plan() -> dict[str, Any]:
    settings = read_json(SETTINGS)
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
        "scenes": clean_scenes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Use Gemma to select the Step 05 TTS speaker and plan scene expressions before audio generation.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve-subtitles", action="store_true")
    args = parser.parse_args()
    if not args.approve_subtitles:
        parser.error("Review Step 04 scene/text pairs and pass --approve-subtitles.")
    plan = create_plan()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Gemma pre-generation plan saved: speaker={plan['speaker']}, scenes={len(plan['scenes'])}.")


if __name__ == "__main__":
    main()
