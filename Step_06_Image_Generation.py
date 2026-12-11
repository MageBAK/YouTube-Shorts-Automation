#!/usr/bin/env python3
"""Step 06: generate one vertical AI image for each approved script scene."""
from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import urllib.error
import urllib.request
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
PROJECT_SETTINGS_FILE = ROOT / "config" / "Common.json"
SCRIPT_PATH = RUN_DIR / "Step_03_Script.json"
SUBTITLES_PATH = RUN_DIR / "Step_04_Subtitles.json"
AUDIO_PATH = RUN_DIR / "Step_05_voiceover.mp3"
OUTPUT_PATH = RUN_DIR / "Step_06_Images.json"
IMAGE_DIR = RUN_DIR
ROLE_PATH = ("AI_Image",)
IMAGE_WIDTH = 720
IMAGE_HEIGHT = 1280
MIN_IMAGE_BYTES = 20_000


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
    script: dict[str, Any], subtitles: dict[str, Any], audio_path: Path
) -> list[dict[str, Any]]:
    for name, payload in (("Script.json", script), ("Subtitles.json", subtitles)):
        if payload.get("status") != "approved":
            raise ValueError(f"{name} status must be approved before Step 06.")
        if payload.get("approval", {}).get("status") != "approved":
            raise ValueError(f"{name} approval.status must be approved before Step 06.")
    script_content = script.get("script")
    if not isinstance(script_content, dict):
        raise ValueError("Approved Script.json must contain the Step 03 script object.")
    scenes = script_content.get("scenes")
    if not isinstance(scenes, list) or not 5 <= len(scenes) <= 9:
        raise ValueError("Approved Script.json must contain 5–9 scenes.")
    scene_ids: set[str] = set()
    validated_scenes = []
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be an object.")
        scene_id = str(scene.get("scene_id") or "").strip()
        prompt = " ".join(str(scene.get("visual_prompt") or scene.get("narration") or "").split())
        if not scene_id or scene_id in scene_ids:
            raise ValueError(f"Scene {index} has a missing or duplicate scene_id.")
        if not prompt:
            raise ValueError(f"Scene {scene_id} has neither visual_prompt nor narration for image generation.")
        scene_ids.add(scene_id)
        validated_scenes.append({**scene, "visual_prompt": prompt})
    blocks = subtitles.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Approved Subtitles.json must contain subtitle blocks.")
    timeline = subtitles.get("tts", {}).get("block_timeline")
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("Approved Subtitles.json must contain the reviewed TTS block timeline.")
    timeline_ids = {str(item.get("block_id")) for item in timeline if isinstance(item, dict)}
    for block in blocks:
        if not isinstance(block, dict) or str(block.get("block_id") or "") not in timeline_ids:
            raise ValueError("TTS timeline is missing one or more subtitle blocks.")
        if block.get("scene_id") not in scene_ids:
            raise ValueError(f"Subtitle block references an unknown scene: {block.get('scene_id')}")
    if not audio_path.is_file() or audio_path.stat().st_size < 500:
        raise FileNotFoundError("Approved Step_05_voiceover.mp3 is missing or incomplete in the active run folder.")
    return validated_scenes


def get_image_candidates(config: dict[str, Any]) -> list[dict[str, str]]:
    role: Any = config
    for key in ROLE_PATH:
        role = role.get(key, {}) if isinstance(role, dict) else {}
    if not isinstance(role, dict):
        raise ValueError("Step 06 settings file must contain an object.AI_Image.")
    candidates = []
    for backend in ("API", "llama.cpp", "ONNX Runtime"):
        entries = role.get(backend, [])
        if not isinstance(entries, list):
            raise ValueError(f"AI_Image.{backend} must be a list.")
        for item in entries:
            if isinstance(item, dict):
                manufacturer = str(item.get("manufacturer") or "").strip()
                model_id = str(item.get("model_id") or "").strip()
                if manufacturer and model_id:
                    candidates.append({
                        "manufacturer": manufacturer,
                        "model_id": model_id,
                        "backend": backend,
                    })
    if not candidates:
        raise RuntimeError("No image-generation model is configured in config/Common.json under steps.step_06.")
    return candidates


def request_cloudflare_image(prompt: str, model_id: str) -> bytes:
    account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CF_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise RuntimeError("CF_ACCOUNT_ID and CF_API_TOKEN GitHub Secrets are required.")
    if not model_id.startswith("@cf/"):
        raise ValueError(f"Unsupported Cloudflare image model ID: {model_id}")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
    body = json.dumps({"prompt": prompt[:2048], "steps": 8}).encode("utf-8")
    request = urllib.request.Request(
        url, data=body,
        headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Cloudflare image API HTTP {exc.code}: {detail}") from exc
    encoded = (result.get("result") or {}).get("image")
    if not isinstance(encoded, str) or not encoded:
        raise RuntimeError("Cloudflare image API returned no image payload.")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise RuntimeError("Cloudflare image API returned invalid base64 image data.") from exc
    if len(image_bytes) < MIN_IMAGE_BYTES:
        raise RuntimeError("Generated image payload is unexpectedly small.")
    return image_bytes


def prepare_image(image_bytes: bytes, output_path: Path) -> tuple[int, int]:
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as image:
        image = image.convert("RGB")
        width, height = image.size
        if width < 256 or height < 256:
            raise ValueError("Generated image dimensions are too small.")
        target_ratio = IMAGE_WIDTH / IMAGE_HEIGHT
        current_ratio = width / height
        if current_ratio > target_ratio:
            crop_width = int(height * target_ratio)
            left = (width - crop_width) // 2
            image = image.crop((left, 0, left + crop_width, height))
        else:
            crop_height = int(width / target_ratio)
            top = (height - crop_height) // 2
            image = image.crop((0, top, width, top + crop_height))
        image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.LANCZOS)
        image.save(output_path, format="JPEG", quality=92, optimize=True)
    if not output_path.is_file() or output_path.stat().st_size < MIN_IMAGE_BYTES:
        raise RuntimeError("Processed image file is missing or incomplete.")
    return IMAGE_WIDTH, IMAGE_HEIGHT




def generate(force: bool = False) -> None:
    script = load_json(SCRIPT_PATH)
    subtitles = load_json(SUBTITLES_PATH)
    scenes = validate_approved_inputs(script, subtitles, AUDIO_PATH)
    project_settings = load_json(PROJECT_SETTINGS_FILE)
    steps = project_settings.get("steps")
    step_settings = steps.get("step_06") if isinstance(steps, dict) else None
    if not isinstance(step_settings, dict):
        raise ValueError("config/Common.json is missing steps.step_06.")
    candidates = get_image_candidates(step_settings)
    existing_images = list(IMAGE_DIR.glob("Step_06_scene_*.jpg")) if IMAGE_DIR.exists() else []
    if (OUTPUT_PATH.exists() or existing_images) and not force:
        raise RuntimeError(
            "Existing image manifest or scene images were found. "
            "Preserve them first; use --force only for intentional regeneration."
        )

    failures = []
    selected_model = None
    for candidate in candidates:
        if candidate["backend"] != "API":
            failures.append(
                f"{candidate['backend']} {candidate['manufacturer']}/{candidate['model_id']}: "
                "image runtime adapter and exact validated runtime manifest are not configured"
            )
            continue
        if candidate["manufacturer"].casefold() != "cloudflare":
            failures.append(f"{candidate['manufacturer']}/{candidate['model_id']}: provider adapter is not implemented")
            continue
        selected_model = candidate
        break
    if selected_model is None:
        raise RuntimeError("No configured image backend could be executed: " + "; ".join(failures))

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    staged_outputs: list[tuple[Path, Path]] = []
    staged_manifest: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="step06_images_", dir=str(IMAGE_DIR)) as temporary:
            staging = Path(temporary)
            for index, scene in enumerate(scenes, 1):
                scene_id = str(scene["scene_id"])
                prompt = " ".join(str(scene["visual_prompt"]).split())
                full_prompt = (
                    f"{prompt}, cinematic photorealistic visual, vertical portrait composition, "
                    "single coherent scene, no text, no captions, no logos, no watermark"
                )
                image_bytes = request_cloudflare_image(full_prompt, selected_model["model_id"])
                staged_path = staging / f"Step_06_scene_{index:02d}.jpg"
                width, height = prepare_image(image_bytes, staged_path)
                final_path = IMAGE_DIR / staged_path.name
                staged_outputs.append((staged_path, final_path))
                records.append({
                    "scene_id": scene_id,
                    "scene_order": index,
                    "image_file": final_path.relative_to(ROOT).as_posix(),
                    "prompt": prompt,
                    "provider": selected_model["manufacturer"],
                    "model_id": selected_model["model_id"],
                    "width": width,
                    "height": height,
                    "format": "jpg",
                })
                print(f"Generated {index}/{len(scenes)}: {scene_id}")

            result = {
                "status": "awaiting_manual_review",
                "approval": {"status": "pending", "reviewed_at": None, "reviewer_note": ""},
                "source": {
                    "script_file": str(SCRIPT_PATH.relative_to(ROOT)),
                    "subtitles_file": str(SUBTITLES_PATH.relative_to(ROOT)),
                    "audio_file": str(AUDIO_PATH.relative_to(ROOT)),
                },
                "image_size": {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT, "aspect_ratio": "9:16"},
                "images": records,
                "generated_at": timestamp(),
                "instructions": "Each image prompt uses the scene visual_prompt when present, otherwise the approved narration text. Review every scene image against the approved script and narration. Set status and approval.status to approved before Step 07.",
            }
            staged_manifest = stage_json(OUTPUT_PATH, result)
            staged_outputs.append((staged_manifest, OUTPUT_PATH))
            commit_staged_outputs(staged_outputs)
    finally:
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
    print(f"Created {len(records)} scene images and updated {OUTPUT_PATH.relative_to(ROOT)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate approved-script scene images.")
    parser.add_argument("--force", action="store_true", help="Replace existing scene images and manifest.")
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
