"""Shared execution-report writer for pipeline Steps 01–08.

Every step writes one stable *_report.json beside its run artifacts. Existing
step-specific report fields are preserved; common execution metadata is merged
into the same document.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any, Callable

REPORT_SCHEMA_VERSION = 1

STEP_FILES: dict[str, dict[str, list[str]]] = {
    "01": {"inputs": [], "outputs": ["Step_01_Collect_Candidates.json"]},
    "02": {"inputs": ["Step_01_Collect_Candidates.json"], "outputs": ["Step_02_Title_Generator_report.json"]},
    "03": {"inputs": ["Step_02_Title_Generator_report.json"], "outputs": ["Step_03_Script_Generation.json"]},
    "04": {"inputs": ["Step_03_Script_Generation.json"], "outputs": ["Step_04_Subtitle_Builder.json"]},
    "05": {
        "inputs": ["Step_03_Script_Generation.json", "Step_04_Subtitle_Builder.json"],
        "outputs": [
            "Step_05_Voiceover_Generator.mp3", "Step_05_Voiceover_Generator.srt",
            "Step_05_Expression_Plan.json", "Step_05_Scene_Audio", "Step_05_Scene_Reviews",
        ],
    },
    "06": {"inputs": ["Step_03_Script_Generation.json", "Step_05_Voiceover_Generator.mp3"], "outputs": ["Step_06_Background_Images.json", "Step_06_Background_Images_*.jpg"]},
    "07": {
        "inputs": [
            "Step_03_Script_Generation.json", "Step_04_Subtitle_Builder.json",
            "Step_05_Voiceover_Generator.mp3", "Step_05_Expression_Plan.json",
            "Step_06_Background_Images.json",
        ],
        "outputs": ["Step_07_Music_Generator.wav", "Step_07_Music_Generator.json"],
    },
    "08": {
        "inputs": [
            "Step_03_Script_Generation.json", "Step_04_Subtitle_Builder.json",
            "Step_05_Voiceover_Generator.mp3", "Step_06_Background_Images.json",
            "Step_07_Music_Generator.json",
        ],
        "outputs": ["Step_08_Sound_Effects.json", "Step_08_sfx_*.wav"],
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _run_directory() -> Path:
    configured = os.getenv("RUN_DATA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    args = sys.argv[1:]
    for index, value in enumerate(args):
        if value == "--output" and index + 1 < len(args):
            return Path(args[index + 1]).expanduser().resolve().parent
        if value.startswith("--output="):
            return Path(value.split("=", 1)[1]).expanduser().resolve().parent
    return Path.cwd().resolve()


def _existing_paths(run_dir: Path, names: list[str]) -> list[str]:
    found: list[str] = []
    for name in names:
        matches = sorted(run_dir.glob(name)) if any(token in name for token in "*?[") else [run_dir / name]
        for path in matches:
            if path.is_file():
                found.append(path.relative_to(run_dir).as_posix())
            elif path.is_dir():
                found.append(path.relative_to(run_dir).as_posix() + "/")
    return sorted(set(found))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_with_report(step_id: str, step_name: str, main: Callable[[], Any]) -> Any:
    """Run a step entry point and always persist its normalized execution report."""
    if step_id not in STEP_FILES:
        raise ValueError(f"Unsupported report step: {step_id}")
    # Step 05's --phase calls are internal worker subprocesses, not full runs.
    if step_id == "05" and "--phase" in sys.argv:
        return main()

    run_dir = _run_directory()
    report_path = run_dir / f"Step_{step_id}_{step_name}_report.json"
    started_at = _now()
    started_clock = monotonic()
    error: dict[str, str] | None = None
    result: Any = None
    failure: BaseException | None = None
    execution_status = "success"
    try:
        result = main()
        if isinstance(result, dict) and result.get("status") in {"generation_failed", "rejected"}:
            raise RuntimeError(f"Step returned non-success status: {result.get('status')}")
        # Step 06 intentionally exits zero when a scene review needs a resumable retry.
        primary_output = STEP_FILES[step_id]["outputs"][0]
        primary_path = run_dir / primary_output
        if primary_path.is_file() and primary_path.suffix.lower() == ".json":
            try:
                manifest = json.loads(primary_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict) and str(manifest.get("status", "")).upper() == "REVIEW_ERROR":
                    execution_status = "needs_review"
            except (OSError, json.JSONDecodeError):
                pass
    except BaseException as exc:
        failure = exc
        error = {
            "type": type(exc).__name__,
            "message": str(exc)[:4000],
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-12000:],
        }
    finished_at = _now()

    existing: dict[str, Any] = {}
    if report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    common = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "step": f"Step {step_id}",
        "step_name": step_name.replace("_", " "),
        "execution_status": "failed" if failure else execution_status,
        "started_at": started_at,
        "completed_at": finished_at,
        "duration_seconds": round(monotonic() - started_clock, 3),
        "inputs": _existing_paths(run_dir, STEP_FILES[step_id]["inputs"]),
        "outputs": _existing_paths(run_dir, STEP_FILES[step_id]["outputs"]),
        "error": error,
    }
    existing.update(common)
    try:
        _atomic_json(report_path, existing)
        print(f"[Step {step_id}] Standard report saved: {report_path.name}", flush=True)
    except Exception as report_exc:
        print(
            f"[Step {step_id}] WARNING: report could not be saved: "
            f"{type(report_exc).__name__}: {report_exc}",
            flush=True,
        )
        if failure is None:
            failure = report_exc
    if failure is not None:
        raise failure
    return result
