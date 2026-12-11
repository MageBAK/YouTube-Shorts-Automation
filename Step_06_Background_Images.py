#!/usr/bin/env python3
"""Step 06: generate scene images with OnnxStream and prepare vertical backgrounds."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = ROOT / "Step_03_Script_Generation.json"
SUBTITLES_PATH = ROOT / "Step_04_Subtitle_Builder.json"
AUDIO_PATH = ROOT / "Step_05_Voiceover_Generator.mp3"
SRT_PATH = ROOT / "Step_05_Voiceover_Generator.srt"
OUTPUT_PATH = ROOT / "Step_06_Background_Images.json"
IMAGE_PREFIX = "Step_06_Background_Images"
MODEL_REPO = "vitoplantamura/stable-diffusion-xl-turbo-1.0-anyshape-onnxstream"
MODEL_ID = "stable-diffusion-xl-turbo-1.0-anyshape-onnxstream"
ENGINE_NAME = "OnnxStream"
WIDTH = 1080
HEIGHT = 1920
SOURCE_WIDTH = 512
SOURCE_HEIGHT = 896
STEPS = 1
COLOR_ENHANCEMENT = 1.03
CONTRAST_ENHANCEMENT = 1.04
VIGNETTE_STRENGTH = 0.16


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def scene_rows() -> list[tuple[str, str]]:
    script = load_json(SCRIPT_PATH)
    subtitles = load_json(SUBTITLES_PATH)
    if not isinstance(script, list) or len(script) < 7:
        raise ValueError("Step 03 must be an ordered list containing hook, at least five scenes, and ending.")
    if any(not isinstance(text, str) or not text.strip() for text in script):
        raise ValueError("Every Step 03 narration item must be a non-empty string.")
    if not isinstance(subtitles, list) or not subtitles:
        raise ValueError("Step 04 must be an ordered [scene_id, subtitle_text] array.")

    scene_ids: list[str] = []
    for index, row in enumerate(subtitles, 1):
        if (
            not isinstance(row, list) or len(row) != 2
            or not isinstance(row[0], str) or not row[0].strip()
            or not isinstance(row[1], str) or not row[1].strip()
        ):
            raise ValueError(f"Step 04 row {index} must contain a scene ID and subtitle text.")
        scene_id = row[0].strip()
        if not scene_ids or scene_ids[-1] != scene_id:
            if scene_id in scene_ids:
                raise ValueError(f"Step 04 scene {scene_id!r} appears in more than one group.")
            scene_ids.append(scene_id)

    if scene_ids[0] != "hook" or scene_ids[-1] != "ending":
        raise ValueError("Step 04 scene order must begin with hook and end with ending.")
    if len(script) != len(scene_ids):
        raise ValueError(
            f"Step 03 has {len(script)} narration items but Step 04 has {len(scene_ids)} scene groups."
        )

    return [(scene_id, " ".join(text.split())) for scene_id, text in zip(scene_ids, script)]


def background_image(source_path: Path, output_path: Path) -> None:
    with Image.open(source_path) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (WIDTH, HEIGHT),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
    image = ImageEnhance.Color(image).enhance(COLOR_ENHANCEMENT)
    image = ImageEnhance.Contrast(image).enhance(CONTRAST_ENHANCEMENT)

    radial = Image.radial_gradient("L").resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
    edge_mask = ImageOps.invert(radial).point(
        lambda value: min(255, int(value * VIGNETTE_STRENGTH))
    )
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    overlay.putalpha(edge_mask)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.save(output_path, format="JPEG", quality=94, optimize=True)
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError(f"Background image output is missing or incomplete: {output_path.name}")


def generate_one(
    binary: Path,
    model_dir: Path,
    scene_id: str,
    narration: str,
    output_path: Path,
) -> None:
    seed = zlib.crc32(scene_id.encode("utf-8")) & 0x7FFFFFFF
    prompt = (
        f"{narration}, cinematic documentary still, realistic natural lighting, "
        "vertical portrait composition, one coherent scene, no text, no captions, "
        "no letters, no logos, no watermark"
    )
    command = [
        str(binary),
        "--models-path", str(model_dir) + os.sep,
        "--turbo",
        "--rpi-lowmem",
        "--steps", str(STEPS),
        "--threads", str(max(1, min(4, os.cpu_count() or 1))),
        "--res", f"{SOURCE_WIDTH}x{SOURCE_HEIGHT}",
        "--seed", str(seed),
        "--prompt", prompt,
        "--neg-prompt", "text, watermark, logo, blurry, distorted, extra limbs",
        "--output", str(output_path),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout or "")[-5000:]
        raise RuntimeError(
            f"{ENGINE_NAME} failed for {scene_id} (exit {completed.returncode}).\n{detail}"
        )
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError(f"{ENGINE_NAME} produced no usable image for {scene_id}.")
    with Image.open(output_path) as image:
        image.verify()


def write_manifest(path: Path, rows: list[list[str]]) -> None:
    rendered = "[\n"
    rendered += ",\n".join(
        "  " + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        for row in rows
    )
    rendered += "\n]\n"
    path.write_text(rendered, encoding="utf-8", newline="\n")


def generate(force: bool = False) -> None:
    if not AUDIO_PATH.is_file() or AUDIO_PATH.stat().st_size < 500:
        raise FileNotFoundError("Step 05 voiceover MP3 is missing or incomplete.")
    if not SRT_PATH.is_file() or SRT_PATH.stat().st_size < 20:
        raise FileNotFoundError("Step 05 voiceover SRT is missing or incomplete.")

    scenes = scene_rows()
    binary_value = os.environ.get("ONNXSTREAM_BIN", "").strip()
    model_value = os.environ.get("ONNXSTREAM_MODEL_DIR", "").strip()
    binary = Path(binary_value) if binary_value else None
    model_dir = Path(model_value) if model_value else None
    if binary is None or not binary.is_file():
        raise FileNotFoundError("Set ONNXSTREAM_BIN to the built OnnxStream sd executable.")
    if model_dir is None:
        raise ValueError("Set ONNXSTREAM_MODEL_DIR to the OnnxStream model cache directory.")

    targets = [ROOT / f"{IMAGE_PREFIX}_{index:02d}.jpg" for index in range(1, len(scenes) + 1)]
    if not force and (OUTPUT_PATH.exists() or any(path.exists() for path in targets)):
        raise FileExistsError("Step 06 outputs already exist. Use --force to regenerate them.")

    ROOT.mkdir(parents=True, exist_ok=True)
    output_rows: list[list[str]] = []
    with tempfile.TemporaryDirectory(prefix=".step06-backgrounds-", dir=ROOT) as temp_dir:
        staging = Path(temp_dir)
        for index, (scene_id, narration) in enumerate(scenes, 1):
            started = time.monotonic()
            print(f"[Step 06] Generating {index}/{len(scenes)}: {scene_id}", flush=True)
            source = staging / f"source_{index:02d}.png"
            final = staging / f"{IMAGE_PREFIX}_{index:02d}.jpg"
            generate_one(binary, model_dir, scene_id, narration, source)
            background_image(source, final)
            elapsed = time.monotonic() - started
            print(f"[Step 06] Ready {index}/{len(scenes)}: {scene_id} ({elapsed:.1f}s)", flush=True)
            output_rows.append([scene_id, targets[index - 1].name])

        staged_manifest = staging / OUTPUT_PATH.name
        write_manifest(staged_manifest, output_rows)

        backups: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        staged_outputs = [(staging / path.name, path) for path in targets]
        staged_outputs.append((staged_manifest, OUTPUT_PATH))
        try:
            if force:
                for _, destination in staged_outputs:
                    if destination.exists():
                        backup = staging / f"{destination.name}.bak"
                        os.replace(destination, backup)
                        backups.append((backup, destination))
            for staged, destination in staged_outputs:
                os.replace(staged, destination)
                installed.append(destination)
        except Exception:
            for destination in reversed(installed):
                destination.unlink(missing_ok=True)
            for backup, destination in reversed(backups):
                if backup.exists():
                    os.replace(backup, destination)
            raise

    print(f"[Step 06] Complete: {len(output_rows)} scene backgrounds.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and prepare scene background images with OnnxStream.")
    parser.add_argument("--force", action="store_true", help="Replace existing Step 06 outputs.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
