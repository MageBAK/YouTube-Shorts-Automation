#!/usr/bin/env python3
"""Step 04: split an approved Step 03 script into reviewable subtitle blocks."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import uuid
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
\n\nROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = current_run_dir(ROOT / "data")
INPUT_PATH = RUN_DIR / "Step_03_Script.json"
OUTPUT_PATH = RUN_DIR / "Step_04_Subtitles.json"
EXPECTED_SCRIPT_SCHEMA_VERSION = 3
MIN_SCENES = 5
MAX_SCENES = 9
MAX_LINE_CHARS = 22
MAX_LINES = 2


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


def validate_approved_script(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != EXPECTED_SCRIPT_SCHEMA_VERSION:
        raise ValueError(
            f"Script.json schema_version must be {EXPECTED_SCRIPT_SCHEMA_VERSION}; "
            "regenerate it with the current Step 03 workflow."
        )
    if payload.get("status") != "approved":
        raise ValueError("Script.json status must be approved before Step 04.")
    approval = payload.get("approval")
    if not isinstance(approval, dict) or approval.get("status") != "approved":
        raise ValueError("Script.json approval.status must be approved before Step 04.")
    if not str(payload.get("script_id") or "").strip():
        raise ValueError("Script.json is missing script_id.")

    script = payload.get("script")
    if not isinstance(script, dict):
        raise ValueError("Script.json is missing the script object.")
    if not str(script.get("title") or "").strip():
        raise ValueError("Approved script is missing its title.")
    if str(script.get("language") or "").lower() != "en":
        raise ValueError("Step 04 accepts English scripts only.")

    scenes = script.get("scenes")
    if not isinstance(scenes, list) or not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        raise ValueError(f"Approved script must contain {MIN_SCENES}–{MAX_SCENES} scenes.")

    scene_ids: set[str] = set()
    narration_parts: list[str] = []
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be an object.")
        if set(scene) != {"scene_id", "narration"}:
            raise ValueError(
                f"Scene {index} must contain only scene_id and narration; "
                "visual and production directions belong to later steps."
            )
        scene_id = str(scene.get("scene_id") or "").strip()
        narration = " ".join(str(scene.get("narration") or "").split())
        if not scene_id or scene_id in scene_ids:
            raise ValueError(f"Scene {index} has a missing or duplicate scene_id.")
        if not narration:
            raise ValueError(f"Scene {index} has empty narration.")
        scene_ids.add(scene_id)
        narration_parts.append(narration)

    complete_narration = " ".join(narration_parts)
    stored_narration = " ".join(str(script.get("narration") or "").split())
    if not stored_narration or stored_narration != complete_narration:
        raise ValueError("Script narration does not match the ordered scene narration.")
    return script


def _display_tokens(words: list[str], max_chars: int) -> list[tuple[str, bool]]:
    """Return display tokens; split unusually long words visually without changing TTS text."""
    tokens: list[tuple[str, bool]] = []
    for word in words:
        remaining = word
        continuation = False
        while len(remaining) > max_chars:
            piece = remaining[: max_chars - 1] + "-"
            tokens.append((piece, continuation))
            remaining = remaining[max_chars - 1 :]
            continuation = True
        tokens.append((remaining, continuation))
    return tokens


def _join_tokens(tokens: list[tuple[str, bool]]) -> str:
    line = ""
    for token, continuation in tokens:
        line = f"{line}{'' if continuation else ' '}{token}".strip()
    return line


def _greedy_wrap(tokens: list[tuple[str, bool]], max_chars: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for token, continuation in tokens:
        candidate = f"{current}{'' if continuation else ' '}{token}".strip()
        if current and len(candidate) > max_chars:
            lines.append(current)
            current = token
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def wrap_words(words: list[str], max_chars: int = MAX_LINE_CHARS) -> list[str]:
    """Balance two-line display text while preserving the original narration."""
    tokens = _display_tokens(words, max_chars)
    if not tokens:
        return []

    single_line = _join_tokens(tokens)
    if len(single_line) <= max_chars:
        return [single_line]

    if MAX_LINES == 2 and len(tokens) >= 2:
        best_pair: list[str] | None = None
        best_score: tuple[int, int, int] | None = None

        for i in range(1, len(tokens)):
            line1 = _join_tokens(tokens[:i])
            line2 = _join_tokens(tokens[i:])
            if len(line1) <= max_chars and len(line2) <= max_chars:
                score = (
                    abs(len(line1) - len(line2)),
                    max(len(line1), len(line2)),
                    int(len(line1) < len(line2)),
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = [line1, line2]

        if best_pair is not None:
            return best_pair

    return _greedy_wrap(tokens, max_chars)


ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "vs.", "u.s.", "u.k.",
}


def _ends_sentence(word: str) -> bool:
    """Detect sentence endings while ignoring common abbreviations."""
    core = word.rstrip("\\\"'”’)]}")
    if core.lower() in ABBREVIATIONS:
        return False
    return core.endswith((".", "!", "?"))


def _ends_soft_pause(word: str) -> bool:
    """Detect comma/semicolon pauses; callers use these only after two display lines."""
    core = word.rstrip("\\\"'”’)]}")
    return core.endswith((",", ";"))


def split_scene(scene: dict[str, Any], scene_index: int, first_block_index: int) -> list[dict[str, Any]]:
    narration = " ".join(str(scene.get("narration", "")).split())
    if not narration:
        raise ValueError(f"Scene {scene_index} has empty narration.")
    words = narration.split()
    blocks: list[dict[str, Any]] = []
    current_words: list[str] = []

    def emit() -> None:
        if not current_words:
            return
        lines = wrap_words(current_words)
        if not 1 <= len(lines) <= MAX_LINES:
            raise ValueError(
                f"Scene {scene_index} contains a word too long to fit within "
                f"{MAX_LINES} subtitle lines."
            )
        if any(len(line) > MAX_LINE_CHARS for line in lines):
            raise ValueError(f"Scene {scene_index} produced a subtitle line over {MAX_LINE_CHARS} characters.")
        block_index = first_block_index + len(blocks)
        blocks.append({
            "block_id": f"subtitle_{block_index:03d}",
            "scene_id": str(scene["scene_id"]),
            "scene_order": scene_index,
            "block_order": block_index,
            "text": " ".join(current_words),
            "words": list(current_words),
            "layout": {
                "lines": lines,
                "line_count": len(lines),
                "max_line_chars": max(len(line) for line in lines),
                "position": "lower_center",
                "alignment": "center",
            },
            "timing": {"start_seconds": None, "end_seconds": None},
        })

    for word in words:
        if len(wrap_words([word])) > MAX_LINES:
            raise ValueError(
                f"Scene {scene_index} contains a word longer than the "
                f"{MAX_LINES}-line subtitle capacity."
            )
        candidate = current_words + [word]
        if current_words and len(wrap_words(candidate)) > MAX_LINES:
            emit()
            current_words = [word]
        else:
            current_words.append(word)

        # Keep sentence boundaries intact so Step 05 can time natural speech units.
        if _ends_sentence(word):
            emit()
            current_words = []
        elif _ends_soft_pause(word) and len(wrap_words(current_words)) >= 2:
            emit()
            current_words = []
    emit()
    return blocks


def build_subtitles(payload: dict[str, Any]) -> dict[str, Any]:
    script = validate_approved_script(payload)
    all_blocks: list[dict[str, Any]] = []
    for scene_index, scene in enumerate(script["scenes"], 1):
        all_blocks.extend(split_scene(scene, scene_index, len(all_blocks) + 1))

    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError("Approved Script.json is missing source provenance metadata.")
    return {
        "schema_version": 1,
        "subtitle_id": str(uuid.uuid4()),
        "created_at": timestamp(),
        "status": "awaiting_manual_review",
        "source": {
            "script_file": str(INPUT_PATH.relative_to(ROOT)),
            "script_id": payload["script_id"],
            "script_schema_version": payload["schema_version"],
            "script_title": script["title"],
            "selected_title_id": source.get("selected_title_id"),
            "job_identity": source.get("job_identity"),
        },
        "format": {
            "max_line_chars": MAX_LINE_CHARS,
            "max_lines": MAX_LINES,
            "position": "lower_center",
            "alignment": "center",
        },
        "blocks": all_blocks,
        "approval": {"status": "pending", "reviewed_at": None, "reviewer_note": ""},
        "instructions": (
            "Review the exact wording, block boundaries, and displayed line layout. "
            "The block text preserves the original narration; display lines are balanced across up to two lines where possible. "
            "Blocks end at sentence punctuation and may end at a comma/semicolon after two display lines. "
            "Common abbreviations (Mr., Mrs., Ms., Dr., vs., U.S., U.K.) do not trigger sentence splitting. "
            "layout.lines may use a visual hyphen only when an unusually long word must wrap. "
            "Timing is null "
            "until Step 05 TTS writes the measured block timeline. Set both status and "
            "approval.status to approved after manual review."
        ),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write complete JSON beside the destination, then atomically replace it."""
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
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def generate() -> None:
    source = load_json(INPUT_PATH)
    output = build_subtitles(source)
    atomic_write_json(OUTPUT_PATH, output)
    print(f"Created {len(output['blocks'])} subtitle blocks from {len(source['script']['scenes'])} scenes.")
    print(f"Saved review data: {OUTPUT_PATH.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split an approved Step 03 script into subtitle blocks.")
    parser.parse_args()
    generate()


if __name__ == "__main__":
    main()
