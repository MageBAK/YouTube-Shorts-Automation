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

REPO_ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "source" else Path(__file__).resolve().parent
ROOT = REPO_ROOT
RUN_DATA_DIR = Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
CONFIG_PATH = ROOT / "config" / "Step_06_Background_Images_Config.json"


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def load_settings() -> dict[str, Any]:
    settings = load_json(CONFIG_PATH)
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("Step_06_Background_Images_Config.json must have schema_version=1.")
    for section in ("inputs", "outputs", "engine", "generation", "image_processing", "review"):
        if not isinstance(settings.get(section), dict):
            raise ValueError(f"Step 06 config section {section!r} must be an object.")
    for key in ("script", "subtitles"):
        if not isinstance(settings["inputs"].get(key), str) or not settings["inputs"][key].strip():
            raise ValueError(f"Step 06 config input {key!r} is required.")
    for key in ("manifest", "image_prefix"):
        if not isinstance(settings["outputs"].get(key), str) or not settings["outputs"][key].strip():
            raise ValueError(f"Step 06 config output {key!r} is required.")
    if int(settings["review"].get("max_attempts", 0)) < 1:
        raise ValueError("Step 06 review.max_attempts must be at least 1.")
    if not 0 <= int(settings["review"].get("pass_score", -1)) <= 100:
        raise ValueError("Step 06 review.pass_score must be between 0 and 100.")
    return settings


def scene_rows(settings: dict[str, Any]) -> list[tuple[str, str]]:
    script = load_json(RUN_DATA_DIR / settings["inputs"]["script"])
    subtitles = load_json(RUN_DATA_DIR / settings["inputs"]["subtitles"])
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


def background_image(source_path: Path, output_path: Path, settings: dict[str, Any]) -> None:
    image_settings = settings["image_processing"]
    width = int(image_settings["width"])
    height = int(image_settings["height"])
    with Image.open(source_path) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (width, height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
    image = ImageEnhance.Color(image).enhance(float(image_settings["color_enhancement"]))
    image = ImageEnhance.Contrast(image).enhance(float(image_settings["contrast_enhancement"]))

    radial = Image.radial_gradient("L").resize((width, height), Image.Resampling.BICUBIC)
    vignette_strength = float(image_settings["vignette_strength"])
    edge_mask = ImageOps.invert(radial).point(
        lambda value: min(255, int(value * vignette_strength))
    )
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    overlay.putalpha(edge_mask)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.save(output_path, format="JPEG", quality=int(image_settings["jpeg_quality"]), optimize=True)
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError(f"Background image output is missing or incomplete: {output_path.name}")


def generate_one(
    binary: Path,
    model_dir: Path,
    scene_id: str,
    narration: str,
    output_path: Path,
    attempt: int = 1,
    settings: dict[str, Any] | None = None,
) -> None:
    if settings is None:
        raise ValueError("Step 06 settings are required for image generation.")
    engine = settings["engine"]
    generation = settings["generation"]
    model_id = str(engine["model_id"])
    engine_name = str(engine["name"])
    seed = (zlib.crc32(scene_id.encode("utf-8")) + attempt) & 0x7FFFFFFF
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
        "--steps", str(int(generation["steps"])),
        "--threads", str(max(1, min(int(generation["max_threads"]), os.cpu_count() or 1))),
        "--res", f"{int(generation['source_width'])}x{int(generation['source_height'])}",
        "--seed", str(seed),
        "--prompt", prompt,
        "--neg-prompt", "text, watermark, logo, blurry, distorted, extra limbs",
        "--output", str(output_path),
    ]
    # Metadata is nested under component directories (for example sdxl_unet).
    model_root = model_dir / model_id
    metadata_files = list(model_root.rglob("model.txt")) if model_root.is_dir() else []
    has_model_metadata = any(path.is_file() and path.stat().st_size > 0 for path in metadata_files)
    if not has_model_metadata:
        command.append("--download")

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
            f"{engine_name} failed for {scene_id} (exit {completed.returncode}).\n{detail}"
        )
    if not output_path.is_file() or output_path.stat().st_size < 500:
        raise RuntimeError(f"{engine_name} produced no usable image for {scene_id}.")
    with Image.open(output_path) as image:
        image.verify()


def parse_json_object(text: str) -> dict[str, Any]:
    candidate = text.strip()
    final_markers = ("<|channel>final", "<channel|>final", "<|channel|>final")
    final_positions = [(candidate.rfind(marker), marker) for marker in final_markers]
    final_positions = [(position, marker) for position, marker in final_positions if position >= 0]
    if final_positions:
        position, marker = max(final_positions, key=lambda item: item[0])
        candidate = candidate[position + len(marker):].strip()
    elif "<channel|>" in candidate:
        candidate = candidate.rsplit("<channel|>", 1)[-1].strip()
        if candidate.startswith(("analysis", "thought")):
            raise ValueError("Gemma 4 returned a reasoning channel without a final response channel.")
        if candidate.startswith("final"):
            candidate = candidate[len("final"):].strip()
    elif any(marker in candidate for marker in ("<|channel>analysis", "<|channel>thought", "<channel|>analysis", "<channel|>thought")):
        raise ValueError("Gemma 4 returned a reasoning channel without a final response channel.")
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


def review_prompt(scenes: list[tuple[str, str]], pass_score: int) -> str:
    context = [{"scene_id": scene_id, "narration": narration} for scene_id, narration in scenes]
    return (
        "You are the final image quality reviewer for a YouTube Shorts background set. "
        "The generated images are provided in the exact scene order listed below. Inspect each image. "
        "Check that each image clearly fits its scene narration, the complete image sequence follows "
        "the narration, no image contradicts the spoken content, and each image is usable as a vertical "
        "background. Do not review audio. Do not require literal objects that the narration does not "
        "establish. Return one JSON object only with overall_status PASS or FAIL, overall_score integer "
        "0-100, overall_reason, and scene_reviews containing exactly one item per listed scene with "
        "scene_id, status PASS or FAIL, score integer 0-100, and reason. PASS requires every scene "
        f"to pass and overall_score >= {pass_score}. Otherwise return FAIL. Be conservative and give short "
        "concrete reasons. Scene context and image order: "
        + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    )


def review_candidate(
    binary: Path, model_path: Path, mmproj_path: Path,
    image_paths: list[Path], scenes: list[tuple[str, str]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    review_settings = settings["review"]
    command = [
        str(binary), "--model", str(model_path), "--mmproj", str(mmproj_path),
        "--image", ",".join(str(path) for path in image_paths),
        "--prompt", review_prompt(scenes, int(review_settings["pass_score"])),
        "--ctx-size", str(int(review_settings["context_size"])),
        "--threads", str(max(1, min(int(review_settings["max_threads"]), os.cpu_count() or 1))),
        "--n-predict", str(int(review_settings["max_prediction_tokens"])), "--temp", "0",
        "--jinja", "--no-warmup", "--simple-io",
        "--log-disable", "--no-display-prompt", "--no-show-timings",
    ]
    if bool(review_settings.get("no_mmproj_offload", False)):
        command.append("--no-mmproj-offload")
    completed = subprocess.run(
        command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout or "")[-5000:]
        raise RuntimeError(f"Gemma 4 image verification failed (exit {completed.returncode}).\\n{detail}")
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
    pass_score = int(settings["review"]["pass_score"])
    all_pass = len(by_id) == len(ids) and all(
        item["status"] == "PASS" and item["score"] >= pass_score for item in scene_reviews
    )
    status = str(report.get("overall_status") or "FAIL").upper()
    if not (status == "PASS" and all_pass and total >= pass_score):
        status = "FAIL"
    return {
        "status": status, "score": total,
        "reason": str(report.get("overall_reason") or "No overall reason returned.")[:800],
        "scene_reviews": scene_reviews,
    }


def generate(force: bool = False) -> None:
    settings = load_settings()
    scenes = scene_rows(settings)
    output_path = RUN_DATA_DIR / settings["outputs"]["manifest"]
    image_prefix = settings["outputs"]["image_prefix"]
    max_attempts = int(settings["review"]["max_attempts"])
    pass_score = int(settings["review"]["pass_score"])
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
    if paths["ONNXSTREAM_MODEL_DIR"] is None:
        raise FileNotFoundError("Set ONNXSTREAM_MODEL_DIR to the OnnxStream model cache directory.")
    paths["ONNXSTREAM_MODEL_DIR"].mkdir(parents=True, exist_ok=True)

    image_names = [f"{image_prefix}_{i:02d}.jpg" for i in range(1, len(scenes) + 1)]
    if force and output_path.is_file():
        previous = load_json(output_path)
        if isinstance(previous, dict) and previous.get("status") == "REVIEW_ERROR":
            existing_images = [RUN_DATA_DIR / name for name in image_names]
            if all(path.is_file() and path.stat().st_size >= 500 for path in existing_images):
                print("[Step 06][Resume] Reusing existing images and retrying Gemma review only.", flush=True)
                try:
                    resumed_review = review_candidate(
                        paths["LLAMA_MTMD_CLI"], paths["STEP06_GEMMA_MODEL"],
                        paths["STEP06_GEMMA_MMPROJ"], existing_images, scenes, settings,
                    )
                except Exception as exc:
                    resumed_review = {
                        "status": "ERROR", "score": 0,
                        "reason": f"Image review runtime error: {type(exc).__name__}: {exc}"[:800],
                        "scene_reviews": [],
                    }
                    previous["status"] = "REVIEW_ERROR"
                else:
                    if resumed_review["status"] == "PASS":
                        previous["status"] = "PASS"
                    else:
                        print(
                            "[Step 06][Resume] Review completed but image quality failed; "
                            "starting a new generation attempt.",
                            flush=True,
                        )
                        resumed_review = None
                if resumed_review is not None:
                    previous["review"] = resumed_review
                    previous.setdefault("attempt_history", []).append({
                        "attempt": previous.get("selected_attempt", 1),
                        "review_retry": True,
                        **resumed_review,
                    })
                    temp_manifest = output_path.with_name(output_path.name + ".tmp")
                    temp_manifest.write_text(
                        json.dumps(previous, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(temp_manifest, output_path)
                    print(
                        f"[Step 06][Resume] Review result: {previous['status']}; "
                        "existing images were not regenerated.",
                        flush=True,
                    )
                    return
    if not force and (output_path.exists() or any((RUN_DATA_DIR / name).exists() for name in image_names)):
        raise FileExistsError("Step 06 outputs already exist. Use --force to regenerate them.")

    chosen: dict[str, Any] | None = None
    best_review: dict[str, Any] | None = None
    best_attempt = 0
    best_dir: Path | None = None
    attempt_history: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=".step06-backgrounds-", dir=ROOT) as temp_name:
        staging = Path(temp_name)
        for attempt in range(1, max_attempts + 1):
            candidate_dir = staging / f"attempt_{attempt:02d}"
            candidate_dir.mkdir()
            candidate_images: list[Path] = []
            attempt_started = time.monotonic()
            try:
                for index, (scene_id, narration) in enumerate(scenes, 1):
                    source_path = candidate_dir / f"source_{index:02d}.png"
                    final_path = candidate_dir / image_names[index - 1]
                    print(
                        f"[Step 06][Generate] attempt {attempt}/{max_attempts}, "
                        f"scene {index}/{len(scenes)}: {scene_id}",
                        flush=True,
                    )
                    generate_one(
                        paths["ONNXSTREAM_BIN"], paths["ONNXSTREAM_MODEL_DIR"],
                        scene_id, narration, source_path, attempt, settings,
                    )
                    background_image(source_path, final_path, settings)
                    source_path.unlink(missing_ok=True)
                    candidate_images.append(final_path)
            except Exception as exc:
                review = {
                    "status": "FAIL", "score": 0,
                    "reason": f"Image generation error: {type(exc).__name__}: {exc}"[:800],
                    "scene_reviews": [],
                }
            else:
                # A reviewer/runtime error is not an image-quality failure.
                # Preserve the complete generated set and stop without retrying generation.
                print(f"[Step 06][Verify] Gemma 4 reviewing attempt {attempt}/{max_attempts}.", flush=True)
                try:
                    review = review_candidate(
                        paths["LLAMA_MTMD_CLI"], paths["STEP06_GEMMA_MODEL"],
                        paths["STEP06_GEMMA_MMPROJ"], candidate_images, scenes, settings,
                    )
                except Exception as exc:
                    review = {
                        "status": "ERROR", "score": 0,
                        "reason": f"Image review runtime error: {type(exc).__name__}: {exc}"[:800],
                        "scene_reviews": [],
                    }
                    attempt_history.append({"attempt": attempt, **review})
                    chosen = {
                        "status": "REVIEW_ERROR", "attempts": attempt,
                        "selected_attempt": attempt, "review": review,
                    }
                    print(
                        f"[Step 06][Verify] REVIEW_ERROR; preserving {len(candidate_images)} "
                        f"generated images and stopping: {review['reason']}",
                        flush=True,
                    )
                    break

            elapsed = time.monotonic() - attempt_started
            print(
                f"[Step 06][Verify] attempt {attempt}: {review['status']} "
                f"(score={review['score']}, {elapsed:.1f}s)",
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
            if attempt < max_attempts:
                print("[Step 06][Verify] FAIL: deleting this candidate set and regenerating.", flush=True)

        if chosen is None:
            if best_dir is None or best_review is None:
                raise RuntimeError("All generation attempts failed before a complete image set was produced.")
            print(
                f"[Step 06][Fallback] All {max_attempts} reviews failed. "
                f"Keeping attempt {best_attempt} with score {best_review['score']}.",
                flush=True,
            )
            chosen = {
                "status": "BEST_EFFORT", "attempts": max_attempts,
                "selected_attempt": best_attempt, "review": best_review,
            }

        chosen["engine"] = str(settings["engine"]["name"])
        chosen["model"] = str(settings["engine"]["model_id"])
        chosen["review_model"] = str(settings["review"]["model_name"])
        chosen["review_threshold"] = pass_score
        chosen["attempt_history"] = attempt_history
        chosen["images"] = [
            [scene_id, image_names[index]]
            for index, (scene_id, _) in enumerate(scenes)
        ]
        selected_dir = best_dir if chosen["status"] == "BEST_EFFORT" else (
            staging / f"attempt_{chosen['selected_attempt']:02d}"
        )

        staged_manifest = staging / output_path.name
        staged_manifest.write_text(
            json.dumps(chosen, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staged_files = [(selected_dir / name, RUN_DATA_DIR / name) for name in image_names]
        staged_files.append((staged_manifest, output_path))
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
