#!/usr/bin/env python3
"""Step 06: generate scene images with OnnxStream and prepare vertical backgrounds."""
from __future__ import annotations

import argparse
import copy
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
# Embedded Step configuration: keep this as the single source of truth.
BACKGROUND_IMAGE_SETTINGS = json.loads(r'''{
  "schema_version": 1,
  "inputs": {
    "script": "Step_03_Script_Generation.json",
    "subtitles": "Step_04_Subtitle_Builder.json"
  },
  "outputs": {
    "manifest": "Step_06_Background_Images.json",
    "image_prefix": "Step_06_Background_Images"
  },
  "engine": {
    "name": "OnnxStream",
    "model_id": "stable-diffusion-xl-turbo-1.0-anyshape-onnxstream"
  },
  "generation": {
    "source_width": 512,
    "source_height": 896,
    "steps": 1,
    "max_threads": 4
  },
  "image_processing": {
    "width": 1080,
    "height": 1920,
    "color_enhancement": 1.03,
    "contrast_enhancement": 1.04,
    "vignette_strength": 0.16,
    "jpeg_quality": 94
  },
  "review": {
    "model_name": "Gemma 4 E4B",
    "pass_score": 80,
    "context_size": 32768,
    "max_prediction_tokens": 1024,
    "max_threads": 4,
    "no_mmproj_offload": true,
    "selection_policy": "first_pass",
    "continue_on_quality_fail": false,
    "retry_until_pass": true
  }
}''')


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def load_settings() -> dict[str, Any]:
    settings = copy.deepcopy(BACKGROUND_IMAGE_SETTINGS)
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("Embedded Step 06 settings must have schema_version=1.")
    for section in ("inputs", "outputs", "engine", "generation", "image_processing", "review"):
        if not isinstance(settings.get(section), dict):
            raise ValueError(f"Step 06 config section {section!r} must be an object.")
    for key in ("script", "subtitles"):
        if not isinstance(settings["inputs"].get(key), str) or not settings["inputs"][key].strip():
            raise ValueError(f"Step 06 config input {key!r} is required.")
    for key in ("manifest", "image_prefix"):
        if not isinstance(settings["outputs"].get(key), str) or not settings["outputs"][key].strip():
            raise ValueError(f"Step 06 config output {key!r} is required.")
    if settings["review"].get("retry_until_pass") is not True:
        raise ValueError("Step 06 review.retry_until_pass must be true.")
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
    custom_prompt: str | None = None,
) -> None:
    if settings is None:
        raise ValueError("Step 06 settings are required for image generation.")
    engine = settings["engine"]
    generation = settings["generation"]
    model_id = str(engine["model_id"])
    engine_name = str(engine["name"])
    seed = (zlib.crc32(scene_id.encode("utf-8")) + attempt) & 0x7FFFFFFF
    base_description = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else narration
    prompt = (
        f"{base_description}, cinematic documentary still, realistic natural lighting, "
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

    time_binary = Path("/usr/bin/time")
    if not time_binary.is_file():
        raise FileNotFoundError("GNU time is required for Step 06 child-process Peak RSS diagnostics.")

    timed_command = [str(time_binary), "-v", *command]
    started_at = time.monotonic()
    completed = subprocess.run(
        timed_command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed_seconds = time.monotonic() - started_at
    rss_match = re.search(
        r"Maximum resident set size \(kbytes\):\s*(\d+)",
        completed.stdout or "",
    )
    peak_rss_kb = int(rss_match.group(1)) if rss_match else None
    print(
        f"[Step 06][Timing] {scene_id} attempt {attempt}: "
        f"generated in {elapsed_seconds:.1f}s"
        + (
            f"; OnnxStream Peak RSS {peak_rss_kb / 1024:.1f} MiB ({peak_rss_kb} kB)"
            if peak_rss_kb is not None else
            "; Peak RSS unavailable (GNU time did not report a value)"
        ),
        flush=True,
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
    snippet = repr(text.strip()[-600:])
    raise ValueError(
        "Gemma 4 did not return a valid JSON review object. "
        f"Output tail: {snippet}"
    )


def review_prompt(
    scene_id: str, narration: str, pass_score: int,
    previous_context: str = "", next_context: str = "",
) -> str:
    context = {
        "scene_id": scene_id,
        "narration": narration,
        "previous_scene_summary": previous_context or "None",
        "next_scene_summary": next_context or "None",
    }
    return (
        "You are reviewing ONE YouTube Shorts vertical background image. "
        "Only the attached image belongs to the target scene. Judge whether it clearly fits "
        "the target narration, is visually coherent, usable as a vertical background, and has "
        "no obvious artifacts, text, logos, or watermark. Neighboring scene summaries are "
        "context only; do not expect their content in this image. Return JSON only with "
        "scene_id, status PASS or FAIL, score integer 0-100, reason, and revised_prompt "
        "(a concrete English visual description for the next image-generation attempt to fix "
        "specific visual problems if FAIL; use an empty string if PASS). "
        f"PASS requires score >= {pass_score}. Be conservative and concise. Context: "
        + json.dumps(context, ensure_ascii=False, separators=(",", ":"))

    )


def review_candidate(
    binary: Path, model_path: Path, mmproj_path: Path,
    image_path: Path, scene_id: str, narration: str,
    previous_context: str, next_context: str, settings: dict[str, Any],
) -> dict[str, Any]:
    review_settings = settings["review"]
    command = [
        str(binary), "--model", str(model_path), "--mmproj", str(mmproj_path),
        "--image", str(image_path),
        "--prompt", review_prompt(
            scene_id, narration, int(review_settings["pass_score"]),
            previous_context, next_context,
        ),
        "--ctx-size", str(int(review_settings["context_size"])),
        "--threads", str(max(1, min(int(review_settings["max_threads"]), os.cpu_count() or 1))),
        "--n-predict", str(int(review_settings["max_prediction_tokens"])), "--temp", "0",
        "--jinja", "--no-warmup",
    ]
    if bool(review_settings.get("no_mmproj_offload", False)):
        command.append("--no-mmproj-offload")
    completed = subprocess.run(
        command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout or "")[-5000:]
        raise RuntimeError(f"Gemma 4 image verification failed (exit {completed.returncode}).\n{detail}")
    report = parse_json_object(completed.stdout or "")
    raw_score = report.get("score")
    if not isinstance(raw_score, int) or isinstance(raw_score, bool):
        raise ValueError(f"Gemma 4 returned no valid score for {scene_id}.")
    score = max(0, min(100, raw_score))
    status = str(report.get("status") or "FAIL").upper()
    pass_score = int(review_settings["pass_score"])
    if status != "PASS" or score < pass_score:
        status = "FAIL"
    return {
        "scene_id": scene_id,
        "status": status,
        "score": score,
        "reason": str(report.get("reason") or "No review reason returned.")[:400],
        "revised_prompt": (
            str(report.get("revised_prompt") or "").strip()[:350]
            if status == "FAIL" else ""
        ),
    }


def generate(force: bool = False) -> None:
    settings = load_settings()
    scenes = scene_rows(settings)
    output_path = RUN_DATA_DIR / settings["outputs"]["manifest"]
    image_prefix = settings["outputs"]["image_prefix"]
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
    cache_root = RUN_DATA_DIR / ".step06-background-review-cache"
    previous_manifest: dict[str, Any] = {}
    if output_path.is_file():
        try:
            loaded_manifest = load_json(output_path)
            if isinstance(loaded_manifest, dict):
                previous_manifest = loaded_manifest
        except (OSError, ValueError):
            previous_manifest = {}
    resume = bool(
        force
        and previous_manifest.get("status") == "REVIEW_ERROR"
        and cache_root.is_dir()
    )
    if not resume:
        # Candidate state is reusable only for an explicit REVIEW_ERROR resume.
        shutil.rmtree(cache_root, ignore_errors=True)
    if not force and (
        output_path.exists()
        or any((RUN_DATA_DIR / name).exists() for name in image_names)
    ):
        raise FileExistsError("Step 06 outputs already exist. Use --force to regenerate or resume review.")

    previous_scenes = {
        item.get("scene_id"): item
        for item in previous_manifest.get("scenes", [])
        if isinstance(item, dict) and isinstance(item.get("scene_id"), str)
    }
    scene_results: list[dict[str, Any]] = []
    attempt_history: list[dict[str, Any]] = (
        list(previous_manifest.get("attempt_history", [])) if resume
        and isinstance(previous_manifest.get("attempt_history"), list) else []
    )
    selected_images: list[tuple[Path, Path]] = []
    selected_indices: set[int] = set()
    final_status = "PASS"

    with tempfile.TemporaryDirectory(prefix=".step06-backgrounds-", dir=RUN_DATA_DIR) as temp_name:
        staging = Path(temp_name)
        for index, (scene_id, narration) in enumerate(scenes):
            scene_number = index + 1
            final_image = RUN_DATA_DIR / image_names[index]

            # A scene selected before a reviewer error is already safely persisted.
            previous_scene = previous_scenes.get(scene_id, {}) if resume else {}
            if (
                previous_scene.get("status") == "PASS"
                and final_image.is_file()
                and final_image.stat().st_size >= 500
            ):
                scene_results.append(previous_scene)
                selected_indices.add(index)
                continue

            scene_cache = cache_root / f"scene_{scene_number:02d}"
            scene_cache.mkdir(parents=True, exist_ok=True)
            candidate_records: list[dict[str, Any]] = []
            previous_context = scenes[index - 1][1][:240] if index > 0 else ""
            next_context = scenes[index + 1][1][:240] if index + 1 < len(scenes) else ""
            review_error: dict[str, Any] | None = None
            next_prompt: str | None = None

            attempt = 1
            while True:
                candidate_path = scene_cache / f"attempt_{attempt:02d}.jpg"
                state_path = scene_cache / f"attempt_{attempt:02d}.json"

                if not candidate_path.is_file() or candidate_path.stat().st_size < 500:
                    candidate_path.unlink(missing_ok=True)
                    state_path.unlink(missing_ok=True)
                    with tempfile.TemporaryDirectory(
                        prefix=f".step06-scene-{scene_number:02d}-",
                        dir=staging,
                    ) as attempt_temp:
                        attempt_dir = Path(attempt_temp)
                        source_path = attempt_dir / "source.png"
                        generated_path = attempt_dir / image_names[index]
                        print(
                            f"[Step 06][Generate] scene {scene_number}/{len(scenes)} {scene_id}, "
                            f"attempt {attempt}"
                            + (" (using revised prompt)" if next_prompt else ""),
                            flush=True,
                        )
                        generate_one(
                            paths["ONNXSTREAM_BIN"], paths["ONNXSTREAM_MODEL_DIR"],
                            scene_id, narration, source_path, attempt, settings,
                            custom_prompt=next_prompt,
                        )
                        background_image(source_path, generated_path, settings)
                        if not generated_path.is_file() or generated_path.stat().st_size < 500:
                            raise RuntimeError(f"Scene {scene_id} image was not generated correctly.")
                        with Image.open(generated_path) as image:
                            image.verify()
                        shutil.copy2(generated_path, candidate_path)

                stored_review: dict[str, Any] | None = None
                if state_path.is_file():
                    try:
                        state = load_json(state_path)
                        if (
                            isinstance(state, dict)
                            and state.get("scene_id") == scene_id
                            and state.get("attempt") == attempt
                            and state.get("status") in ("PASS", "FAIL")
                            and isinstance(state.get("score"), int)
                        ):
                            stored_review = state
                    except (OSError, ValueError):
                        stored_review = None

                if stored_review is None:
                    print(
                        f"[Step 06][Verify] {scene_id} attempt {attempt}",
                        flush=True,
                    )
                    try:
                        review = review_candidate(
                            paths["LLAMA_MTMD_CLI"], paths["STEP06_GEMMA_MODEL"],
                            paths["STEP06_GEMMA_MMPROJ"], candidate_path, scene_id,
                            narration, previous_context, next_context, settings,
                        )
                    except Exception as exc:
                        review_error = {
                            "scene_id": scene_id,
                            "status": "ERROR",
                            "score": 0,
                            "reason": f"Gemma review runtime error: {type(exc).__name__}: {exc}"[:800],
                        }
                        attempt_history.append({
                            "scene_id": scene_id, "attempt": attempt, **review_error,
                        })
                        break
                    stored_review = {"attempt": attempt, **review}
                    state_path.write_text(
                        json.dumps(
                            {"scene_id": scene_id, "attempt": attempt, **review},
                            ensure_ascii=False,
                            indent=2,
                        ) + "\n",
                        encoding="utf-8",
                    )
                    attempt_history.append({"scene_id": scene_id, **stored_review})
                else:
                    print(
                        f"[Step 06][Resume] Reusing {scene_id} attempt {attempt} "
                        f"review ({stored_review['status']}, score={stored_review['score']}).",
                        flush=True,
                    )

                candidate_records.append({
                    "attempt": attempt,
                    "score": int(stored_review["score"]),
                    "status": str(stored_review["status"]),
                    "reason": str(stored_review.get("reason") or ""),
                    "revised_prompt": str(stored_review.get("revised_prompt") or "").strip()[:350],
                    "path": candidate_path,
                })
                print(
                    f"[Step 06][Verify] {scene_id} attempt {attempt}: "
                    f"{stored_review['status']} score={stored_review['score']} "
                    f"({stored_review.get('reason', '')})",
                    flush=True,
                )
                if stored_review["status"] == "PASS":
                    break
                revised = str(stored_review.get("revised_prompt") or "").strip()
                if revised:
                    next_prompt = revised
                    print(
                        f"[Step 06][Generate] {scene_id}: using Gemma revised_prompt "
                        f"for attempt {attempt + 1}.",
                        flush=True,
                    )
                attempt += 1

            if review_error is not None:
                scene_results.append({
                    "scene_id": scene_id,
                    "status": "REVIEW_ERROR",
                    "attempts": len(candidate_records) + 1,
                    "selected_attempt": None,
                    "review": review_error,
                })
                final_status = "REVIEW_ERROR"
                print(
                    f"[Step 06][Verify] REVIEW_ERROR on {scene_id}: {review_error['reason']}\n"
                    "[Step 06][Verify] candidate image and prior scene outputs are preserved for --force resume.",
                    flush=True,
                )
                break

            if not candidate_records:
                raise RuntimeError(f"No generated image candidate exists for scene {scene_id}.")
            selected = next((item for item in candidate_records if item["status"] == "PASS"), None)
            if selected is None:
                raise RuntimeError(f"Scene {scene_id} exited its retry loop without a PASS review.")
            staged_selected = staging / image_names[index]
            shutil.copy2(selected["path"], staged_selected)
            selected_images.append((staged_selected, final_image))
            selected_indices.add(index)
            scene_status = "PASS"
            scene_results.append({
                "scene_id": scene_id,
                "status": scene_status,
                "attempts": len(candidate_records),
                "selected_attempt": selected["attempt"],
                "selected_score": selected["score"],
                "review": {
                    "status": selected["status"],
                    "score": selected["score"],
                    "reason": selected["reason"],
                },
                "candidate_reviews": [
                    {key: value for key, value in item.items() if key != "path"}
                    for item in candidate_records
                ],
            })
            print(
                f"[Step 06][Select] {scene_id}: selected attempt {selected['attempt']} "
                f"({selected['score']} points), {scene_status}.",
                flush=True,
            )

            # The selected image is staged; discard all temporary candidates for this scene.
            shutil.rmtree(scene_cache, ignore_errors=True)

        if final_status != "REVIEW_ERROR" and len(selected_indices) != len(scenes):
            raise RuntimeError("Step 06 did not produce a complete image set.")

        manifest = {
            "status": final_status,
            "attempts_per_scene_max": None,
            "retry_policy": "until_pass",
            "scene_count": len(scenes),
            "completed_scene_count": len(selected_indices),
            "engine": str(settings["engine"]["name"]),
            "model": str(settings["engine"]["model_id"]),
            "review_model": str(settings["review"]["model_name"]),
            "review_threshold": pass_score,
            "resume_available": final_status == "REVIEW_ERROR",
            "scenes": scene_results,
            "attempt_history": attempt_history,
            "images": [
                [scenes[i][0], image_names[i]]
                for i in range(len(scenes)) if i in selected_indices
            ],
        }
        staged_manifest = staging / output_path.name
        staged_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        backups: list[tuple[Path, Path]] = []
        installed: list[Path] = []
        staged_files = selected_images + [(staged_manifest, output_path)]
        try:
            if force and not resume:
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

    if final_status != "REVIEW_ERROR":
        shutil.rmtree(cache_root, ignore_errors=True)

    print(
        f"[Step 06] Complete: status={final_status}, "
        f"{len(selected_indices)}/{len(scenes)} scene backgrounds selected.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and prepare scene background images with OnnxStream.")
    parser.add_argument("--force", action="store_true", help="Replace existing Step 06 outputs.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("06", "Background_Images", main)

