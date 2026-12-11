#!/usr/bin/env python3
"""Step 06: generate scene images with OnnxStream and prepare vertical backgrounds."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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
MAX_ATTEMPTS = 3
PASS_SCORE = 80
REVIEW_MODEL = "Gemma 4 E4B"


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


def parse_json_object(text: str) -> dict[str, Any]:
    candidate = text.strip()
    try:
        value = json.loads(candidate)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    while start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(candidate)):
            char = candidate[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(candidate[start:index + 1])
                        if isinstance(value, dict):
                            return value
                    except json.JSONDecodeError:
                        break
        start = candidate.find("{", start + 1)
    raise ValueError("Gemma 4 did not return a valid JSON review object.")


def review_prompt(scenes: list[tuple[str, str]]) -> str:
    context = [{"scene_id": scene_id, "narration": narration} for scene_id, narration in scenes]
    return (
        "You are the final multimodal quality reviewer for a YouTube Shorts background set. "
        "Inputs include one full voiceover audio file and one generated background image per scene. "
        "The images are provided in the exact order listed below. Listen to the audio and inspect "
        "each image. Check that each image clearly fits its scene narration, the complete image "
        "sequence follows the narration, no image contradicts the spoken content, images are usable "
        "as vertical backgrounds, and the voiceover is audible and intelligible. Do not require "
        "literal objects that the narration does not establish. Return one JSON object only with "
        "overall_status PASS or FAIL, overall_score integer 0-100, audio_status PASS or FAIL, "
        "overall_reason, and scene_reviews containing exactly one item per listed scene with "
        "scene_id, status PASS or FAIL, score integer 0-100, and reason. PASS requires every "
        "scene to pass, audio to pass, and overall_score >= 80. Otherwise return FAIL. "
        "Be conservative and give short concrete reasons. Scene context and image order: "
        + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    )


def review_candidate(
    binary: Path, model_path: Path, mmproj_path: Path, wav_path: Path,
    image_paths: list[Path], scenes: list[tuple[str, str]],
) -> dict[str, Any]:
    command = [
        str(binary), "--model", str(model_path), "--mmproj", str(mmproj_path),
        "--audio", str(wav_path), "--image", ",".join(str(path) for path in image_paths),
        "--prompt", review_prompt(scenes), "--ctx-size", "32768",
        "--threads", str(max(1, min(4, os.cpu_count() or 1))),
        "--n-predict", "900", "--temp", "0", "--reasoning", "off",
        "--reasoning-budget", "0", "--jinja", "--no-warmup", "--simple-io",
        "--log-disable", "--no-display-prompt", "--no-show-timings",
    ]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout or "")[-5000:]
        raise RuntimeError(f"Gemma 4 verification failed (exit {completed.returncode}).\n{detail}")
    report = parse_json_object(completed.stdout or "")
    ids = [scene_id for scene_id, _ in scenes]
    raw_reviews = report.get("scene_reviews")
    if not isinstance(raw_reviews, list):
        raise ValueError("Gemma 4 review is missing scene_reviews.")
    by_id: dict[str, dict[str, Any]] = {}
    for item in raw_reviews:
        if not isinstance(item, dict):
            continue
        scene_id = str(item.get("scene_id") or "").strip()
        if scene_id in ids and scene_id not in by_id:
            raw_score = item.get("score")
            score = raw_score if isinstance(raw_score, int) and not isinstance(raw_score, bool) else 0
            by_id[scene_id] = {
                "scene_id": scene_id,
                "status": str(item.get("status") or "FAIL").upper(),
                "score": max(0, min(100, score)),
                "reason": str(item.get("reason") or "No review reason returned.")[:400],
            }
    scene_reviews = [
        by_id.get(scene_id, {
            "scene_id": scene_id, "status": "FAIL", "score": 0,
            "reason": "Gemma 4 omitted this scene from its review.",
        })
        for scene_id in ids
    ]
    raw_total = report.get("overall_score")
    if not isinstance(raw_total, int) or isinstance(raw_total, bool):
        raw_total = round(sum(item["score"] for item in scene_reviews) / max(1, len(scene_reviews)))
    total = max(0, min(100, raw_total))
    audio_status = str(report.get("audio_status") or "FAIL").upper()
    all_pass = len(by_id) == len(ids) and all(
        item["status"] == "PASS" and item["score"] >= PASS_SCORE for item in scene_reviews
    )
    status = str(report.get("overall_status") or "FAIL").upper()
    if not (
        status == "PASS" and audio_status == "PASS" and all_pass
        and total >= PASS_SCORE
    ):
        status = "FAIL"
    return {
        "status": status, "score": total,
        "audio_status": audio_status if audio_status in {"PASS", "FAIL"} else "FAIL",
        "reason": str(report.get("overall_reason") or "No overall reason returned.")[:800],
        "scene_reviews": scene_reviews,
    }


def convert_audio(ffmpeg: str, source: Path, destination: Path) -> None:
    completed = subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(source), "-vn",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    if completed.returncode != 0 or not destination.is_file() or destination.stat().st_size < 1000:
        detail = (completed.stdout or "")[-3000:]
        raise RuntimeError(f"Could not prepare Step 05 voiceover for Gemma 4 review.\n{detail}")


def generate(force: bool = False) -> None:
    if not AUDIO_PATH.is_file() or AUDIO_PATH.stat().st_size < 500:
        raise FileNotFoundError("Step 05 voiceover MP3 is missing or incomplete.")
    if not SRT_PATH.is_file() or SRT_PATH.stat().st_size < 20:
        raise FileNotFoundError("Step 05 voiceover SRT is missing or incomplete.")

    scenes = scene_rows()
    configured = {
        "ONNXSTREAM_BIN": os.environ.get("ONNXSTREAM_BIN", "").strip(),
        "ONNXSTREAM_MODEL_DIR": os.environ.get("ONNXSTREAM_MODEL_DIR", "").strip(),
        "LLAMA_MTMD_CLI": os.environ.get("LLAMA_MTMD_CLI", "").strip(),
        "STEP06_GEMMA_MODEL": os.environ.get("STEP06_GEMMA_MODEL", "").strip(),
        "STEP06_GEMMA_MMPROJ": os.environ.get("STEP06_GEMMA_MMPROJ", "").strip(),
    }
    paths = {key: Path(value) if value else None for key, value in configured.items()}
    for key in ("ONNXSTREAM_BIN", "LLAMA_MTMD_CLI", "STEP06_GEMMA_MODEL", "STEP06_GEMMA_MMPROJ"):
        if paths[key] is None or not paths[key].is_file():
            raise FileNotFoundError(f"Set {key} to an existing file.")
    if paths["ONNXSTREAM_MODEL_DIR"] is None or not paths["ONNXSTREAM_MODEL_DIR"].is_dir():
        raise FileNotFoundError("Set ONNXSTREAM_MODEL_DIR to the OnnxStream model cache directory.")

    image_names = [f"{IMAGE_PREFIX}_{i:02d}.jpg" for i in range(1, len(scenes) + 1)]
    if not force and (OUTPUT_PATH.exists() or any((ROOT / name).exists() for name in image_names)):
        raise FileExistsError("Step 06 outputs already exist. Use --force to regenerate them.")

    chosen: dict[str, Any] | None = None
    best_review: dict[str, Any] | None = None
    best_attempt = 0
    best_dir: Path | None = None
    attempt_history: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=".step06-backgrounds-", dir=ROOT) as temp_name:
        staging = Path(temp_name)
        wav_path = staging / "voiceover_review.wav"
        convert_audio(os.environ.get("FFMPEG_PATH", "").strip() or "ffmpeg", AUDIO_PATH, wav_path)

        for attempt in range(1, MAX_ATTEMPTS + 1):
            candidate_dir = staging / f"attempt_{attempt:02d}"
            candidate_dir.mkdir()
            candidate_images: list[Path] = []
            attempt_started = time.monotonic()
            try:
                for index, (scene_id, narration) in enumerate(scenes, 1):
                    source_path = candidate_dir / f"source_{index:02d}.png"
                    final_path = candidate_dir / image_names[index - 1]
                    print(
                        f"[Step 06][Generate] attempt {attempt}/{MAX_ATTEMPTS}, "
                        f"scene {index}/{len(scenes)}: {scene_id}",
                        flush=True,
                    )
                    generate_one(
                        paths["ONNXSTREAM_BIN"], paths["ONNXSTREAM_MODEL_DIR"],
                        scene_id, narration, source_path, attempt,
                    )
                    background_image(source_path, final_path)
                    source_path.unlink(missing_ok=True)
                    candidate_images.append(final_path)

                print(f"[Step 06][Verify] Gemma 4 reviewing attempt {attempt}/{MAX_ATTEMPTS}.", flush=True)
                review = review_candidate(
                    paths["LLAMA_MTMD_CLI"], paths["STEP06_GEMMA_MODEL"],
                    paths["STEP06_GEMMA_MMPROJ"], wav_path, candidate_images, scenes,
                )
            except Exception as exc:
                review = {
                    "status": "FAIL", "score": 0, "audio_status": "FAIL",
                    "reason": f"Generation or verification error: {type(exc).__name__}: {exc}"[:800],
                    "scene_reviews": [],
                }

            elapsed = time.monotonic() - attempt_started
            print(
                f"[Step 06][Verify] attempt {attempt}: {review['status']} "
                f"(score={review['score']}, audio={review['audio_status']}, {elapsed:.1f}s)",
                flush=True,
            )
            print(f"[Step 06][Verify] reason: {review['reason']}", flush=True)
            for item in review.get("scene_reviews", []):
                print(
                    f"[Step 06][Verify] {item['scene_id']}: {item['status']} "
                    f"score={item['score']} reason={item['reason']}",
                    flush=True,
                )
            attempt_history.append({"attempt": attempt, **review})

            complete_set = len(candidate_images) == len(scenes)
            if complete_set and (best_review is None or review["score"] > best_review["score"]):
                if best_dir is not None:
                    shutil.rmtree(best_dir, ignore_errors=True)
                best_dir = staging / "best_candidate"
                shutil.copytree(candidate_dir, best_dir)
                best_review = review
                best_attempt = attempt

            if review["status"] == "PASS" and complete_set:
                chosen = {
                    "status": "PASS", "attempts": attempt,
                    "selected_attempt": attempt, "review": review,
                }
                break

            shutil.rmtree(candidate_dir, ignore_errors=True)
            if attempt < MAX_ATTEMPTS:
                print("[Step 06][Verify] FAIL: deleting this candidate set and regenerating.", flush=True)

        if chosen is None:
            if best_dir is None or best_review is None:
                raise RuntimeError("All generation attempts failed before a complete image set was produced.")
            print(
                f"[Step 06][Fallback] All {MAX_ATTEMPTS} reviews failed. "
                f"Keeping attempt {best_attempt} with score {best_review['score']}.",
                flush=True,
            )
            chosen = {
                "status": "BEST_EFFORT", "attempts": MAX_ATTEMPTS,
                "selected_attempt": best_attempt, "review": best_review,
            }

        chosen["engine"] = "OnnxStream"
        chosen["model"] = "stable-diffusion-xl-turbo-1.0-anyshape-onnxstream"
        chosen["review_model"] = REVIEW_MODEL
        chosen["review_threshold"] = PASS_SCORE
        chosen["attempt_history"] = attempt_history
        chosen["images"] = [
            [scene_id, image_names[index]]
            for index, (scene_id, _) in enumerate(scenes)
        ]
        chosen["audio_file"] = AUDIO_PATH.name
        selected_dir = best_dir if chosen["status"] == "BEST_EFFORT" else (
            staging / f"attempt_{chosen['selected_attempt']:02d}"
        )

        staged_manifest = staging / OUTPUT_PATH.name
        staged_manifest.write_text(
            json.dumps(chosen, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staged_files = [(selected_dir / name, ROOT / name) for name in image_names]
        staged_files.append((staged_manifest, OUTPUT_PATH))
        backups: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        try:
            if force:
                for _, destination in staged_files:
                    if destination.exists():
                        backup = staging / f"{destination.name}.bak"
                        os.replace(destination, backup)
                        backups.append((backup, destination))
            for staged, destination in staged_files:
                os.replace(staged, destination)
                installed.append(destination)
        except Exception:
            for destination in reversed(installed):
                destination.unlink(missing_ok=True)
            for backup, destination in reversed(backups):
                if backup.exists():
                    os.replace(backup, destination)
            raise

    print(
        f"[Step 06] Complete: status={chosen['status']}, "
        f"selected_attempt={chosen['selected_attempt']}, {len(scenes)} scene backgrounds.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and prepare scene background images with OnnxStream.")
    parser.add_argument("--force", action="store_true", help="Replace existing Step 06 outputs.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
