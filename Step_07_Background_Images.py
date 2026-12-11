#!/usr/bin/env python3
"""Step 07: prepare approved scene images as video-ready background assets."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

from PIL import Image, ImageEnhance, ImageOps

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
\n\nROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_DIR = current_run_dir(ROOT / "data")
SCRIPT_PATH = RUN_DIR / "Step_03_Script.json"
SUBTITLES_PATH = RUN_DIR / "Step_04_Subtitles.json"
IMAGES_PATH = RUN_DIR / "Step_06_Images.json"
AUDIO_PATH = RUN_DIR / "Step_05_voiceover.mp3"
OUTPUT_PATH = RUN_DIR / "Step_07_Background_Images.json"
SOURCE_IMAGE_DIR = RUN_DIR
OUTPUT_DIR = RUN_DIR
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
COLOR_ENHANCEMENT = 1.03
CONTRAST_ENHANCEMENT = 1.04
VIGNETTE_STRENGTH = 0.16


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
    root: Path,
) -> list[dict[str, Any]]:
    for name, payload in (
        ("Script.json", script),
        ("Subtitles.json", subtitles),
        ("Images.json", images),
    ):
        if payload.get("status") != "approved":
            raise ValueError(f"{name} status must be approved before Step 07.")
        if payload.get("approval", {}).get("status") != "approved":
            raise ValueError(f"{name} approval.status must be approved before Step 07.")
    script_content = script.get("script")
    if not isinstance(script_content, dict):
        raise ValueError("Approved Script.json must contain the Step 03 script object.")
    scenes = script_content.get("scenes")
    records = images.get("images")
    if not isinstance(scenes, list) or not 5 <= len(scenes) <= 9:
        raise ValueError("Approved Script.json must contain 5–9 scenes.")
    if not isinstance(records, list) or len(records) != len(scenes):
        raise ValueError("Images.json must contain exactly one image for each script scene.")
    if not subtitles.get("blocks") or not subtitles.get("tts", {}).get("block_timeline"):
        raise ValueError("Approved Subtitles.json must contain subtitle blocks and TTS timeline.")
    audio_path = RUN_DIR / "Step_05_voiceover.mp3"
    if not audio_path.is_file() or audio_path.stat().st_size < 500:
        raise FileNotFoundError("Approved Step_05_voiceover.mp3 is missing or incomplete in the active run folder.")

    validated = []
    image_root = RUN_DIR.resolve()
    for index, (scene, record) in enumerate(zip(scenes, records), 1):
        if not isinstance(scene, dict) or not isinstance(record, dict):
            raise ValueError(f"Scene image record {index} must be an object.")
        scene_id = str(scene.get("scene_id") or "").strip()
        if not scene_id or record.get("scene_id") != scene_id:
            raise ValueError(f"Images.json scene order does not match Script.json at position {index}.")
        relative = Path(str(record.get("image_file") or ""))
        if relative.is_absolute():
            raise ValueError(f"Image path must be repository-relative: {relative}")
        image_path = (root / relative).resolve()
        if not image_path.is_relative_to(image_root):
            raise ValueError(f"Image path must stay inside the active run folder: {relative}")
        if not image_path.is_file() or image_path.stat().st_size < 500:
            raise FileNotFoundError(f"Scene image is missing or incomplete: {relative}")
        validated.append({"scene_id": scene_id, "scene_order": index, "source_path": image_path})
    return validated


def create_background(source_path: Path, output_path: Path) -> tuple[int, int]:
    with Image.open(source_path) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
    image = ImageEnhance.Color(image).enhance(COLOR_ENHANCEMENT)
    image = ImageEnhance.Contrast(image).enhance(CONTRAST_ENHANCEMENT)

    # Keep the center readable while gently reducing edge brightness.
    radial = Image.radial_gradient("L").resize(
        (OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.BICUBIC
    )
    edge_mask = ImageOps.invert(radial).point(
        lambda value: min(255, int(value * VIGNETTE_STRENGTH))
    )
    overlay = Image.new("RGBA", (OUTPUT_WIDTH, OUTPUT_HEIGHT), (0, 0, 0, 0))
    overlay.putalpha(edge_mask)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.save(output_path, format="JPEG", quality=94, optimize=True)
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError(f"Background image was not created correctly: {output_path.name}")
    return OUTPUT_WIDTH, OUTPUT_HEIGHT


def generate(force: bool = False) -> None:
    script = load_json(SCRIPT_PATH)
    subtitles = load_json(SUBTITLES_PATH)
    images = load_json(IMAGES_PATH)
    inputs = validate_approved_inputs(script, subtitles, images, ROOT)
    if OUTPUT_PATH.exists() and not force:
        raise RuntimeError(
            "Step_07_Background_Images.json already exists in the active run folder. Use --force only for intentional regeneration."
        )
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.glob("Step_07_background_*.jpg")) and not force:
        raise RuntimeError("Background image files already exist. Use --force only for intentional regeneration.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    staged_outputs = []
    staged_manifest = None
    try:
        with tempfile.TemporaryDirectory(prefix="step07_backgrounds_", dir=str(OUTPUT_DIR)) as temporary:
            staging = Path(temporary)
            for item in inputs:
                index = item["scene_order"]
                staged_path = staging / f"Step_07_background_{index:02d}.jpg"
                width, height = create_background(item["source_path"], staged_path)
                final_path = OUTPUT_DIR / staged_path.name
                staged_outputs.append((staged_path, final_path))
                records.append({
                    "scene_id": item["scene_id"],
                    "scene_order": index,
                    "source_image": item["source_path"].relative_to(ROOT).as_posix(),
                    "background_file": final_path.relative_to(ROOT).as_posix(),
                    "width": width,
                    "height": height,
                    "format": "jpg",
                    "processing": {
                        "color_enhancement": COLOR_ENHANCEMENT,
                        "contrast_enhancement": CONTRAST_ENHANCEMENT,
                        "vignette_strength": VIGNETTE_STRENGTH,
                    },
                })

            result = {
                "status": "awaiting_manual_review",
                "approval": {"status": "pending", "reviewed_at": None, "reviewer_note": ""},
                "source": {
                    "script_file": str(SCRIPT_PATH.relative_to(ROOT)),
                    "subtitles_file": str(SUBTITLES_PATH.relative_to(ROOT)),
                    "images_file": str(IMAGES_PATH.relative_to(ROOT)),
                    "audio_file": str(AUDIO_PATH.relative_to(ROOT)),
                },
                "image_size": {"width": OUTPUT_WIDTH, "height": OUTPUT_HEIGHT, "aspect_ratio": "9:16"},
                "backgrounds": records,
                "generated_at": timestamp(),
                "instructions": "Review all processed backgrounds. Set status and approval.status to approved before downstream media steps.",
            }
            staged_manifest = stage_json(OUTPUT_PATH, result)
            staged_outputs.append((staged_manifest, OUTPUT_PATH))
            obsolete = []
            if force:
                keep = {destination.name for _, destination in staged_outputs}
                obsolete = [
                    path for path in OUTPUT_DIR.glob("Step_07_background_*.jpg")
                    if path.name not in keep
                ]
            commit_staged_outputs(staged_outputs, remove_paths=obsolete)
    finally:
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
    print(f"Prepared {len(records)} background images and updated {OUTPUT_PATH.relative_to(ROOT)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare approved scene images as background assets.")
    parser.add_argument("--force", action="store_true", help="Replace existing background assets and manifest.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
