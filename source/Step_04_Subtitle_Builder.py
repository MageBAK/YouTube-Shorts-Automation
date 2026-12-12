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

REPO_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "source" else Path(__file__).resolve().parent
ROOT = REPO_ROOT
RUN_DATA_DIR = Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
INPUT_PATH = RUN_DATA_DIR / "Step_03_Script_Generation.json"
OUTPUT_PATH = RUN_DATA_DIR / "Step_04_Subtitle_Builder.json"

EXPECTED_LANGUAGE = "en"
MIN_SCENES = 5
MAX_SCENES = 9
MIN_DURATION_SECONDS = 35
MAX_DURATION_SECONDS = 55
MAX_LINE_CHARS = 22
MAX_LINES = 2
WEAK_END_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "as", "at", "by",
    "for", "from", "in", "into", "of", "on", "onto", "to", "with",
    "that", "which", "who", "whose", "when", "while", "because",
}
ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "vs.", "etc.", "u.s.", "u.k.", "e.g.", "i.e.", "a.m.", "p.m.",
}
MULTI_DOT_ABBR_RE = re.compile(r"^(?:[a-zA-Z]\.){2,}$")
CLOSING_QUOTES = "\"'”’)]}"


def configure_paths(
    input_arg: str | None = None,
    output_arg: str | None = None,
) -> tuple[Path, Path]:
    """Resolve CLI paths, then environment overrides, then repository defaults."""
    input_value = (input_arg or "").strip() or os.getenv("STEP04_INPUT_PATH", "").strip()
    output_value = (output_arg or "").strip() or os.getenv("STEP04_OUTPUT_PATH", "").strip()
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
    if isinstance(payload, list):
        # Step 03 list contract: first item is the hook, last item is the ending,
        # and every item between them is a scene narration.
        if len(payload) < MIN_SCENES + 2:
            raise ValueError(
                f"Step 03 script list must contain a hook, {MIN_SCENES}–{MAX_SCENES} scenes, and an ending."
            )
        if any(not isinstance(item, str) or not item.strip() for item in payload):
            raise ValueError("Every Step 03 script list item must be a non-empty string.")
        narration_items = [re.sub(r"\s+", " ", item).strip() for item in payload]
        total_words = sum(len(item.split()) for item in narration_items)
        estimated_duration = round(total_words * 60 / 150)
        return {
            "title": "Step 03 Script",
            "language": "en",
            "target_duration_seconds": max(MIN_DURATION_SECONDS, min(MAX_DURATION_SECONDS, estimated_duration)),
            "hook": narration_items[0],
            "scenes": [
                {"narration": narration}
                for narration in narration_items[1:-1]
            ],
            "ending": narration_items[-1],
        }
    if not isinstance(payload, dict):
        raise ValueError("Step 03 output must be a JSON object or an array of narration strings.")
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
    if isinstance(duration, bool) or not isinstance(duration, int) or not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS:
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
    """Balance words into at most two lines; fail here if they cannot fit."""
    if not words:
        return []

    # Keep ordinary hyphenated compounds intact. Split only an overlong token,
    # preferring an existing hyphen boundary before forced visual hyphenation.
    expanded: list[tuple[str, bool]] = []
    for word in words:
        remaining = word
        while len(remaining) > MAX_LINE_CHARS:
            boundary = remaining.rfind("-", 1, MAX_LINE_CHARS + 1)
            if boundary >= 0:
                cut = boundary + 1
                expanded.append((remaining[:cut], True))
                remaining = remaining[cut:]
            else:
                cut = MAX_LINE_CHARS - 1
                expanded.append((remaining[:cut] + "-", True))
                remaining = remaining[cut:]
        if remaining:
            expanded.append((remaining, False))

    lines: list[str] = []
    current = ""
    previous_fragment = False
    for token, is_fragment in expanded:
        separator = "" if previous_fragment else (" " if current else "")
        candidate = current + separator + token
        if current and len(candidate) > MAX_LINE_CHARS:
            lines.append(current)
            current = token
        else:
            current = candidate
        previous_fragment = is_fragment

    if current:
        lines.append(current)
    if len(lines) > MAX_LINES:
        raise ValueError(
            f"Subtitle text exceeds the {MAX_LINES}-line capacity "
            f"({MAX_LINE_CHARS} characters per line)."
        )
    return lines


def is_sentence_end(word: str) -> bool:
    """Recognize sentence punctuation while excluding common abbreviations."""
    core = word.rstrip(CLOSING_QUOTES)
    lower = core.lower()
    if lower in ABBREVIATIONS or MULTI_DOT_ABBR_RE.fullmatch(core):
        return False
    return core.endswith((".", "!", "?"))


def is_soft_pause(word: str) -> bool:
    """Recognize clause punctuation for natural subtitle boundaries."""
    return word.rstrip(CLOSING_QUOTES).endswith((",", ";", ":", "—", "–"))


def is_weak_boundary_word(word: str) -> bool:
    """Return whether a word is an awkward function-word block ending."""
    core = word.strip(".,;:!?—–()[]{}\"'“”‘’").lower()
    return core in WEAK_END_WORDS


def refresh_block(block: dict[str, Any], words: list[str]) -> None:
    """Update all derived display fields after moving words between blocks."""
    lines = wrap_words(words)
    block["words"] = list(words)
    block["text"] = " ".join(words)
    block["layout"]["lines"] = lines
    block["layout"]["line_count"] = len(lines)
    block["layout"]["max_line_chars"] = max(map(len, lines))


def rebalance_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid orphan blocks and weak-word endings without crossing scene boundaries."""
    # First, repair one-word / very short blocks by moving a short tail from
    # the previous block. Move the fewest words that leave a natural boundary.
    for index in range(1, len(blocks)):
        previous, current = blocks[index - 1], blocks[index]
        if previous["scene_id"] != current["scene_id"]:
            continue
        current_words = list(current["words"])
        if len(current_words) > 1 and len(current["text"]) > 8:
            continue
        previous_words = list(previous["words"])
        if (
            len(previous_words) < 2
            or is_sentence_end(previous_words[-1])
            or is_soft_pause(previous_words[-1])
        ):
            continue

        for move_count in range(1, len(previous_words)):
            new_previous = previous_words[:-move_count]
            new_current = previous_words[-move_count:] + current_words
            if is_weak_boundary_word(new_previous[-1]):
                continue
            try:
                wrap_words(new_previous)
                wrap_words(new_current)
            except ValueError:
                continue
            refresh_block(previous, new_previous)
            refresh_block(current, new_current)
            break

    # Then move trailing function words forward when the next block can
    # absorb them, keeping both blocks within the two-line display limit.
    for index in range(len(blocks) - 1):
        current, following = blocks[index], blocks[index + 1]
        if current["scene_id"] != following["scene_id"]:
            continue
        current_words = list(current["words"])
        following_words = list(following["words"])
        if (
            len(current_words) < 2
            or is_sentence_end(current_words[-1])
            or is_soft_pause(current_words[-1])
        ):
            continue

        move_count = 0
        for word in reversed(current_words):
            if not is_weak_boundary_word(word):
                break
            move_count += 1
        if not move_count or move_count >= len(current_words):
            continue

        new_current = current_words[:-move_count]
        new_following = current_words[-move_count:] + following_words
        try:
            wrap_words(new_current)
            wrap_words(new_following)
        except ValueError:
            continue
        refresh_block(current, new_current)
        refresh_block(following, new_following)

    return blocks


def capitalize_first_letter(word: str) -> str:
    """Capitalize the first alphabetic character without changing the rest."""
    for index, character in enumerate(word):
        if character.isalpha():
            return word[:index] + character.upper() + word[index + 1:]
    return word


def build_scene_blocks(
    scene: dict[str, str],
    scene_order: int,
    first_block_order: int,
) -> list[dict[str, Any]]:
    """Split one scene into readable subtitle blocks."""
    # Separate em/en dashes embedded between words so they can form readable
    # clause boundaries instead of becoming oversized compound tokens.
    narration = re.sub(r"(?<=\w)[—–](?=\w)", r"\g<0> ", scene["narration"])
    words = narration.split()
    blocks: list[dict[str, Any]] = []
    current_words: list[str] = []
    sentence_start = True

    def emit() -> None:
        if not current_words:
            return
        lines = wrap_words(current_words)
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
        if sentence_start:
            word = capitalize_first_letter(word)
            if any(character.isalpha() for character in word):
                sentence_start = False
        wrap_words([word])
        candidate = current_words + [word]
        if current_words:
            try:
                wrap_words(candidate)
            except ValueError:
                emit()
                current_words = [word]
            else:
                current_words.append(word)
        else:
            current_words.append(word)

        if is_sentence_end(word):
            emit()
            current_words = []
            sentence_start = True
        elif is_soft_pause(word):
            punctuation = word.rstrip(CLOSING_QUOTES)
            if punctuation.endswith((":", "—", "–")) or len(" ".join(current_words)) >= MAX_LINE_CHARS * 0.75:
                emit()
                current_words = []

    emit()
    return blocks


def build_subtitle_blocks(script: dict[str, Any]) -> list[dict[str, Any]]:
    """Build subtitle blocks for the hook, every scene, and the ending in order."""
    ordered_segments = [
        {"scene_id": "hook", "narration": script["hook"]},
        *script["scenes"],
        {"scene_id": "ending", "narration": script["ending"]},
    ]
    blocks: list[dict[str, Any]] = []
    for scene_order, scene in enumerate(ordered_segments, 1):
        scene_blocks = build_scene_blocks(scene, scene_order, len(blocks) + 1)
        blocks.extend(scene_blocks)
    if not blocks:
        raise ValueError("No subtitle blocks were generated from the Step 03 script.")
    return rebalance_blocks(blocks)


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
            # Keep separately supplied fields without duplicating them in captions.
            "hook": script["hook"],
            "ending": script["ending"],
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


def write_json(path: Path, payload: Any) -> None:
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
            if isinstance(payload, list) and all(isinstance(row, list) for row in payload):
                lines = [
                    "  " + json.dumps(row, ensure_ascii=False, separators=(", ", ": "))
                    for row in payload
                ]
                handle.write("[\n" + ",\n".join(lines) + "\n]\n")
            else:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run(
    force: bool = False,
    input_arg: str | None = None,
    output_arg: str | None = None,
) -> None:
    """Execute the ordered Step 04 subtitle-building procedure."""
    input_path, output_path = configure_paths(input_arg, output_arg)
    print(f"[Step 04] Starting subtitle build from {input_path.name}.", flush=True)
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Step 04 output already exists: {output_path}. Use --force to replace it."
        )

    source_payload = load_script(input_path)
    validated_script = validate_script(source_payload)
    print(f"[Step 04] Loaded script with {len(validated_script['scenes'])} scenes; building subtitle blocks.", flush=True)
    output = build_output(validated_script, input_path)
    subtitle_rows = [[block["scene_id"], block["text"]] for block in output["blocks"]]
    write_json(output_path, subtitle_rows)

    print(
        f"Step 04 complete: {len(output['blocks'])} subtitle blocks "
        f"from {len(validated_script['scenes'])} scenes plus the hook and ending.",
        flush=True,
    )
    print(f"[Step 04] Saved: {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subtitle Builder: create reviewable subtitle blocks from Step 03."
    )
    parser.add_argument("--input", help="Override the Step 03 input JSON path.")
    parser.add_argument("--output", help="Override the Step 04 output JSON path.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing Step_04_Subtitle_Builder.json output.",
    )
    args = parser.parse_args()
    run(force=args.force, input_arg=args.input, output_arg=args.output)


if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("04", "Subtitle_Builder", main)

