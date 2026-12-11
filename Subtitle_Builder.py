#!/usr/bin/env python3
"""Step 04: build reviewable subtitle blocks from the Step 03 script."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "Step_03_Script_Generation.json"
OUTPUT_PATH = ROOT / "Step_04_Subtitles.json"

EXPECTED_LANGUAGE = "en"
MIN_SCENES = 5
MAX_SCENES = 9
MIN_DURATION_SECONDS = 35
MAX_DURATION_SECONDS = 55
MAX_LINE_CHARS = 22
MAX_LINES = 2
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "vs.", "u.s.", "u.k."}
CLOSING_QUOTES = "\\\"'”’)]}"


def configure_paths() -> tuple[Path, Path]:
    """Resolve optional paths without changing the repository-root defaults."""
    input_value = os.getenv("STEP04_INPUT_PATH", "").strip()
    output_value = os.getenv("STEP04_OUTPUT_PATH", "").strip()
    input_path = Path(input_value).expanduser().resolve() if input_value else INPUT_PATH
    output_path = Path(output_value).expanduser().resolve() if output_value else OUTPUT_PATH
    return input_path, output_path


def load_script(path: Path) -> dict[str, Any]:
    """Read the script-only JSON written by Step 03."""
    if not path.is_file():
        raise FileNotFoundError(f"Step 03 script was not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Step 03 script contains invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Step 03 output must be a JSON object.")
    return payload


def validate_script(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the exact script-only schema produced by Step 03."""
    title = payload.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Step 03 script title must be a non-empty string.")

    language = str(payload.get("language") or "").strip().lower()
    if language != EXPECTED_LANGUAGE:
        raise ValueError("Step 04 accepts English scripts only (language='en').")

    duration = payload.get("target_duration_seconds")
    if type(duration) is not int or not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS:
        raise ValueError(
            f"target_duration_seconds must be an integer from "
            f"{MIN_DURATION_SECONDS} to {MAX_DURATION_SECONDS}."
        )

    for field in ("hook", "ending"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Step 03 script {field} must be a non-empty string.")

    scenes = payload.get("scenes")
    if not isinstance(scenes, list) or not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        raise ValueError(f"Step 03 script must contain {MIN_SCENES}–{MAX_SCENES} scenes.")

    normalized_scenes: list[dict[str, str]] = []
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be an object.")
        narration = scene.get("narration")
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError(f"Scene {index} narration must be a non-empty string.")
        normalized_scenes.append({
            "scene_id": f"scene_{index:02d}",
            "narration": re.sub(r"\s+", " ", narration).strip(),
        })

    return {
        "title": title.strip(),
        "language": EXPECTED_LANGUAGE,
        "target_duration_seconds": duration,
        "hook": re.sub(r"\s+", " ", payload["hook"]).strip(),
        "ending": re.sub(r"\s+", " ", payload["ending"]).strip(),
        "scenes": normalized_scenes,
    }


def wrap_words(words: list[str]) -> list[str]:
    """Balance display words into one or two lines without changing narration."""
    if not words:
        return []

    tokens: list[str] = []
    for word in words:
        remaining = word
        while len(remaining) > MAX_LINE_CHARS:
            tokens.append(remaining[: MAX_LINE_CHARS - 1] + "-")
            remaining = remaining[MAX_LINE_CHARS - 1 :]
        tokens.append(remaining)

    def join(items: list[str]) -> str:
        return " ".join(items)

    full_line = join(tokens)
    if len(full_line) <= MAX_LINE_CHARS:
        return [full_line]

    best: tuple[int, int, list[str]] | None = None
    for split_at in range(1, len(tokens)):
        first = join(tokens[:split_at])
        second = join(tokens[split_at:])
        if len(first) <= MAX_LINE_CHARS and len(second) <= MAX_LINE_CHARS:
            score = (abs(len(first) - len(second)), max(len(first), len(second)))
            if best is None or score < best[:2]:
                best = (score[0], score[1], [first, second])

    if best is not None:
        return best[2]

    lines: list[str] = []
    current = ""
    for token in tokens:
        candidate = f"{current} {token}".strip()
        if current and len(candidate) > MAX_LINE_CHARS:
            lines.append(current)
            current = token
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def is_sentence_end(word: str) -> bool:
    """Recognize sentence punctuation while excluding common abbreviations."""
    core = word.rstrip(CLOSING_QUOTES)
    return core.lower() not in ABBREVIATIONS and core.endswith((".", "!", "?"))


def is_soft_pause(word: str) -> bool:
    """Recognize comma and semicolon pauses for natural subtitle boundaries."""
    return word.rstrip(CLOSING_QUOTES).endswith((",", ";"))


def build_scene_blocks(
    scene: dict[str, str],
    scene_order: int,
    first_block_order: int,
) -> list[dict[str, Any]]:
    """Split one scene into readable subtitle blocks."""
    words = scene["narration"].split()
    blocks: list[dict[str, Any]] = []
    current_words: list[str] = []

    def emit() -> None:
        if not current_words:
            return
        lines = wrap_words(current_words)
        if not 1 <= len(lines) <= MAX_LINES:
            raise ValueError(
                f"Scene {scene_order} contains a word that cannot fit "
                f"within {MAX_LINES} subtitle lines."
            )
        block_order = first_block_order + len(blocks)
        blocks.append({
            "block_id": f"subtitle_{block_order:03d}",
            "scene_id": scene["scene_id"],
            "scene_order": scene_order,
            "block_order": block_order,
            "text": " ".join(current_words),
            "words": list(current_words),
            "layout": {
                "lines": lines,
                "line_count": len(lines),
                "max_line_chars": max(map(len, lines)),
                "position": "lower_center",
                "alignment": "center",
            },
            "timing": {"start_seconds": None, "end_seconds": None},
        })

    for word in words:
        if len(wrap_words([word])) > MAX_LINES:
            raise ValueError(
                f"Scene {scene_order} contains a word longer than the "
                f"{MAX_LINES}-line subtitle capacity."
            )

        candidate = current_words + [word]
        if current_words and len(wrap_words(candidate)) > MAX_LINES:
            emit()
            current_words = [word]
        else:
            current_words.append(word)

        if is_sentence_end(word):
            emit()
            current_words = []
        elif is_soft_pause(word) and len(wrap_words(current_words)) == MAX_LINES:
            emit()
            current_words = []

    emit()
    return blocks


def build_subtitle_blocks(script: dict[str, Any]) -> list[dict[str, Any]]:
    """Build ordered blocks across all scenes, preserving scene boundaries."""
    blocks: list[dict[str, Any]] = []
    for scene_order, scene in enumerate(script["scenes"], 1):
        scene_blocks = build_scene_blocks(scene, scene_order, len(blocks) + 1)
        blocks.extend(scene_blocks)
    if not blocks:
        raise ValueError("No subtitle blocks were generated from the Step 03 script.")
    return blocks


def build_output(script: dict[str, Any], input_path: Path) -> dict[str, Any]:
    """Assemble the Step 04 handoff for manual review and Step 05 timing."""
    blocks = build_subtitle_blocks(script)
    return {
        "schema_version": 1,
        "subtitle_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "awaiting_manual_review",
        "source": {
            "script_file": str(input_path),
            "script_title": script["title"],
            "script_language": script["language"],
            "target_duration_seconds": script["target_duration_seconds"],
        },
        "format": {
            "max_line_chars": MAX_LINE_CHARS,
            "max_lines": MAX_LINES,
            "position": "lower_center",
            "alignment": "center",
        },
        "blocks": blocks,
        "approval": {
            "status": "pending",
            "reviewed_at": None,
            "reviewer_note": "",
        },
        "instructions": (
            "Review the wording, block boundaries, and displayed line layout. "
            "Block text preserves the original scene narration. Display lines may "
            "use a visual hyphen only when an unusually long word must wrap. "
            "Timing remains null until Step 05 TTS assigns measured block timings. "
            "Set both status and approval.status to approved after manual review."
        ),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace the output JSON to prevent partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run(force: bool = False) -> None:
    """Execute the ordered Step 04 subtitle-building procedure."""
    input_path, output_path = configure_paths()
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Step 04 output already exists: {output_path}. Use --force to replace it."
        )

    source_payload = load_script(input_path)
    validated_script = validate_script(source_payload)
    output = build_output(validated_script, input_path)
    write_json(output_path, output)

    print(
        f"Step 04 complete: {len(output['blocks'])} subtitle blocks "
        f"from {len(validated_script['scenes'])} scenes."
    )
    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subtitle Builder: create reviewable subtitle blocks from Step 03."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing Step_04_Subtitles.json output.",
    )
    args = parser.parse_args()
    run(force=args.force)


if __name__ == "__main__":
    main()
