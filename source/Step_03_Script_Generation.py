#!/usr/bin/env python3
"""Step 03: create a reviewable Shorts script from the approved Step 02 title."""
from __future__ import annotations
import atexit,json,os,re,sys,tempfile,time,urllib.error,urllib.request
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

# Inlined run-folder helpers.
import re as _run_re
from datetime import datetime as _RunDateTime
from zoneinfo import ZoneInfo as _RunZoneInfo, ZoneInfoNotFoundError as _RunZoneInfoNotFoundError
_RUN_NAME_RE = _run_re.compile(r"^\d{8}$")
_STEP01_OUTPUT_NAME = "Step_01_Collect_Candidates.json"
_LEGACY_STEP01_OUTPUT_NAME = "Step_01_YT_Most_Population.json"

ROLE_DISPLAY_NAMES = {
    "story_architect": "Story Architect",
    "narrative_writer": "Narrative Writer",
    "content_editor": "Content Editor",
    "quality_reviewer": "Quality Reviewer",
}
ROLE_ID_COMPATIBILITY = {
    "story_architect": "script_architect",
    "narrative_writer": "script_writer",
    "content_editor": "ai_editor",
    "quality_reviewer": "ai_judge",
}

def current_run_dir(data_root):
    candidates = [
        path for path in data_root.iterdir()
        if path.is_dir() and _RUN_NAME_RE.fullmatch(path.name)
        and ((path / _STEP01_OUTPUT_NAME).is_file() or (path / _LEGACY_STEP01_OUTPUT_NAME).is_file())
    ] if data_root.exists() else []
    if not candidates:
        raise FileNotFoundError("No Step 01 input was found in a YYYYMMDD run folder.")
    return max(candidates, key=lambda item: item.name)
def step_output(data_root, filename):
    if Path(filename).name != filename or not filename.startswith("Step_"): raise ValueError("Run artifact filenames must be simple Step_-prefixed names.")
    return current_run_dir(data_root) / filename


import importlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:  # Optional until an Import backend is invoked.
    HfApi = None
    hf_hub_download = None


class ImportRuntimeError(RuntimeError):
    def __init__(self, phase: str, message: str):
        super().__init__(message)
        self.phase = phase


_MODEL_CACHE: dict[str, Any] = {}


def runtime_cache_root() -> Path:
    configured = os.getenv("STEP02_MODEL_CACHE", "").strip()
    candidate = Path(configured).expanduser() if configured else Path(os.getenv("RUNNER_TEMP", "/tmp")) / "step03_model_cache"
    temporary_root = Path(os.getenv("RUNNER_TEMP", "/tmp")).expanduser().resolve()
    resolved = candidate.resolve()
    if resolved == temporary_root or not resolved.is_relative_to(temporary_root):
        raise ImportRuntimeError("configuration", "STEP02_MODEL_CACHE must be a dedicated directory inside RUNNER_TEMP")
    return resolved


def cleanup_runtime_workspace() -> None:
    clear_model_cache()
    workspace = runtime_cache_root()
    if workspace.exists():
        shutil.rmtree(workspace)
    if workspace.exists():
        raise ImportRuntimeError("cleanup", f"Temporary runtime workspace still exists after cleanup: {workspace}")


_RUNTIME_PACKAGES_READY: set[str] = set()


def _ensure_import_dependencies(method: str) -> None:
    global HfApi, hf_hub_download
    if method in _RUNTIME_PACKAGES_READY:
        return
    if method not in {"llama.cpp", "onnxruntime"}:
        raise ImportRuntimeError("configuration", f"No installed runtime adapter for Import method: {method}")
    workspace = runtime_cache_root()
    target = workspace / "python_packages"
    if _RUNTIME_PACKAGES_READY:
        clear_model_cache()
        for directory in ("python_packages", "huggingface", "models"):
            previous = workspace / directory
            if previous.exists():
                shutil.rmtree(previous)
        _RUNTIME_PACKAGES_READY.clear()
    elif target.exists():
        clear_model_cache()
        shutil.rmtree(target, ignore_errors=False)
    target.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", "--prefer-binary", "--target", str(target), "huggingface_hub>=1.2,<2"]
    if method == "llama.cpp":
        command.extend(["--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cpu", "llama-cpp-python>=0.3.34,<0.4"])
    else:
        command.append("onnxruntime-genai==0.14.1")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=1800)
        sys.path.insert(0, str(target))
        importlib.invalidate_caches()
        hub = importlib.import_module("huggingface_hub")
        HfApi = hub.HfApi
        hf_hub_download = hub.hf_hub_download
        importlib.import_module("llama_cpp" if method == "llama.cpp" else "onnxruntime_genai")
    except Exception as exc:
        shutil.rmtree(target, ignore_errors=True)
        raise ImportRuntimeError("dependency_install", f"Could not prepare temporary {method} runtime dependencies: {exc}") from exc
    _RUNTIME_PACKAGES_READY.add(method)


def load_runtime_manifest(source: Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(source, dict):
        value = source
    else:
        try:
            value = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImportRuntimeError("manifest", f"Cannot read Import runtime manifest: {exc}") from exc
    validate_runtime_manifest(value)
    return value


def validate_runtime_manifest(value: Any) -> None:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Import runtime manifest must be an object with schema_version=1")
    if value.get("execution_priority") != ["manufacturer_direct_api", "intermediary_api", "ollama", "lmstudio", "llama.cpp", "onnxruntime"]:
        raise ValueError("Import runtime execution priority must use the shared six-tier policy")
    packages = value.get("packages")
    if not isinstance(packages, dict):
        raise ValueError("Import runtime manifest packages must be an object")
    for key in ("llama_cpp", "onnxruntime", "model_download"):
        if not isinstance(packages.get(key), dict):
            raise ValueError(f"Import runtime package configuration is missing: {key}")
    models = value.get("models")
    if not isinstance(models, list):
        raise ValueError("Import runtime manifest models must be a list")
    seen: set[str] = set()
    for index, item in enumerate(models):
        label = f"models[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be an object")
        manifest_id = item.get("runtime_manifest_id")
        if not isinstance(manifest_id, str) or not manifest_id.strip() or manifest_id in seen:
            raise ValueError(f"{label}.runtime_manifest_id must be unique and non-empty")
        seen.add(manifest_id)
        method = item.get("import_method")
        expected_by_prefix = {"IMPORT:ollama:": "ollama", "IMPORT:lmstudio:": "lmstudio", "IMPORT:llama_cpp:": "llama.cpp", "IMPORT:onnx:": "onnxruntime"}
        expected = next((value for prefix, value in expected_by_prefix.items() if manifest_id.startswith(prefix)), None)
        if expected is None or method != expected:
            raise ValueError(f"{label}.import_method does not match its runtime_manifest_id")
        if item.get("access_type") != "IMPORT":
            raise ValueError(f"{label}.access_type must be IMPORT")
        for field in ("source_file", "manufacturer", "catalog_model_id", "repo_id", "source_url"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"{label}.{field} is required")
        files = item.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"{label}.files must be a non-empty list")
        file_names: set[str] = set()
        for file_index, file_item in enumerate(files):
            file_label = f"{label}.files[{file_index}]"
            if not isinstance(file_item, dict):
                raise ValueError(f"{file_label} must be an object")
            filename = file_item.get("filename")
            if not isinstance(filename, str) or not filename or Path(filename).name != filename:
                raise ValueError(f"{file_label}.filename must be a plain repository filename")
            if filename in file_names:
                raise ValueError(f"{file_label}.filename is duplicated")
            file_names.add(filename)
            if not isinstance(file_item.get("max_bytes"), int) or file_item["max_bytes"] <= 0:
                raise ValueError(f"{file_label}.max_bytes must be a positive integer")
        total_limit = item.get("max_download_bytes")
        if not isinstance(total_limit, int) or total_limit <= 0:
            raise ValueError(f"{label}.max_download_bytes must be a positive integer")
        if item.get("enabled") is True:
            filenames = {row["filename"] for row in files}
            if method == "llama.cpp":
                if item.get("model_file") not in filenames:
                    raise ValueError(f"{label}.model_file must reference one of its declared files")
                context = item.get("context")
                if not isinstance(context, dict) or not all(
                    isinstance(context.get(field), int) and context[field] > 0
                    for field in ("n_ctx", "n_threads", "n_batch")
                ):
                    raise ValueError(f"{label} llama.cpp context settings are incomplete")
                if context.get("n_gpu_layers") != 0:
                    raise ValueError(f"{label} must use CPU-only llama.cpp settings")
            else:
                context = item.get("context")
                if not isinstance(context, dict) or context.get("cpu_only") is not True:
                    raise ValueError(f"{label} ONNX settings must explicitly require CPU")
                if not isinstance(item.get("chat_template_file"), str) or item["chat_template_file"] not in filenames:
                    raise ValueError(f"{label}.chat_template_file must reference one of its declared files")
                if not isinstance(context.get("max_context_tokens"), int) or context["max_context_tokens"] <= 0:
                    raise ValueError(f"{label}.context.max_context_tokens must be a positive integer")


def load_validation_report(source: Path | dict[str, Any] | None = None) -> dict[str, Any]:
    if source is None:
        configured = os.getenv("STEP02_MODELS_CONFIG_FILE", "").strip()
        config_path = Path(configured) if configured else Path("config/Models.json")
        try:
            models_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImportRuntimeError("validation_report", f"Cannot read central model configuration: {exc}") from exc
        if not isinstance(models_config, dict):
            raise ImportRuntimeError("validation_report", "Central model configuration must be an object")
        source = models_config.get("import_runtime_validation")
    if isinstance(source, dict):
        report = source
    elif isinstance(source, Path):
        if not source.is_file():
            return {"schema_version": 1, "status": "not_run", "passed_manifest_ids": [], "results": []}
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImportRuntimeError("validation_report", f"Cannot read Import runtime validation report: {exc}") from exc
    elif source is None:
        return {"schema_version": 1, "status": "not_run", "passed_manifest_ids": [], "results": []}
    else:
        raise ImportRuntimeError("validation_report", "Import runtime validation source must be an object or path")
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ImportRuntimeError("validation_report", "Import runtime validation report schema is invalid")
    passed = report.get("passed_manifest_ids")
    if not isinstance(passed, list) or any(not isinstance(item, str) for item in passed):
        raise ImportRuntimeError("validation_report", "passed_manifest_ids must be a list of strings")
    return report


def enrich_import_candidates(
    candidates: list[dict[str, Any]],
    manifest: dict[str, Any],
    validation: dict[str, Any],
) -> list[dict[str, Any]]:
    manifest_by_id = {item["runtime_manifest_id"]: item for item in manifest.get("models", [])}
    passed = set(validation.get("passed_manifest_ids", []))
    enriched: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        manifest_id = item.get("runtime_manifest_id")
        runtime = manifest_by_id.get(manifest_id) if isinstance(manifest_id, str) else None
        if runtime is not None:
            item["_runtime_config"] = runtime
            if manifest_id in passed:
                item["runtime_validation_status"] = (
                    "user_confirmed_passed"
                    if validation.get("validation_source") == "user_confirmation"
                    else "passed"
                )
                item["runtime_validation_source"] = validation.get("validation_source", "assistant_observed")
            else:
                item["runtime_validation_status"] = "not_tested"
        enriched.append(item)
    return enriched


def ordered_import_candidates(
    candidates: list[dict[str, Any]],
    role: str,
    validated_manifest_ids: set[str],
) -> list[dict[str, Any]]:
    """Return only validated role candidates in the shared local-engine order."""
    priority = {"ollama": 0, "lmstudio": 1, "llama.cpp": 2, "onnxruntime": 3}
    eligible = [
        item for item in candidates
        if item.get("enabled") is not False
        and item.get("runtime_manifest_id") in validated_manifest_ids
        and (role in (item.get("eligible_roles") or [])
             or ROLE_ID_COMPATIBILITY.get(role) in (item.get("eligible_roles") or []))
        and isinstance(item.get("_runtime_config"), dict)
        and item["_runtime_config"].get("enabled") is True
    ]
    return sorted(
        eligible,
        key=lambda item: (
            priority.get(str(item.get("import_method")), 99),
            int(item.get("backup_order", 10**6)),
            str(item.get("runtime_manifest_id", "")),
        ),
    )


def _file_metadata(repo_id: str, filenames: list[str]) -> dict[str, int]:
    if HfApi is None:
        raise ImportRuntimeError("dependency", "huggingface_hub is required for Import model downloads")
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
    except Exception as exc:
        raise ImportRuntimeError("download_metadata", f"Cannot inspect public model repository {repo_id}: {exc}") from exc
    sizes = {}
    for sibling in info.siblings or []:
        name = getattr(sibling, "rfilename", None)
        size = getattr(sibling, "size", None)
        if name in filenames:
            if not isinstance(size, int) or size < 0:
                raise ImportRuntimeError("download_metadata", f"Repository did not expose a reliable size for {repo_id}/{name}")
            sizes[name] = size
    missing = [name for name in filenames if name not in sizes]
    if missing:
        raise ImportRuntimeError("download_metadata", f"Required files are missing from {repo_id}: {', '.join(missing)}")
    return sizes


def _prepare_files(runtime: dict[str, Any]) -> Path:
    _ensure_import_dependencies(str(runtime.get("import_method", "")))
    if hf_hub_download is None:
        raise ImportRuntimeError("dependency", "huggingface_hub is required for Import model downloads")
    repo_id = runtime["repo_id"]
    files = runtime["files"]
    filenames = [item["filename"] for item in files]
    sizes = _file_metadata(repo_id, filenames)
    total = sum(sizes.values())
    if total > runtime["max_download_bytes"]:
        raise ImportRuntimeError(
            "download_limit",
            f"{repo_id} requires {total:,} bytes, above the configured {runtime['max_download_bytes']:,}-byte limit",
        )
    for file_item in files:
        if sizes[file_item["filename"]] > file_item["max_bytes"]:
            raise ImportRuntimeError(
                "download_limit",
                f"{repo_id}/{file_item['filename']} exceeds its configured per-file size limit",
            )

    root = runtime_cache_root()
    hf_cache = root / "huggingface"
    try:
        downloaded = {
            name: Path(hf_hub_download(repo_id=repo_id, filename=name, cache_dir=str(hf_cache)))
            for name in filenames
        }
    except Exception as exc:
        raise ImportRuntimeError("download", f"Model file download failed for {repo_id}: {exc}") from exc

    if runtime["import_method"] == "llama.cpp":
        model_path = downloaded[runtime["model_file"]]
        if not model_path.is_file():
            raise ImportRuntimeError("download", f"Downloaded GGUF model file is missing: {model_path}")
        return model_path

    model_dir = root / "models" / runtime["model_directory"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, source in downloaded.items():
        destination = model_dir / name
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() and destination.resolve() == source.resolve():
                continue
            destination.unlink()
        try:
            destination.symlink_to(source)
        except OSError:
            shutil.copy2(source, destination)
    for name in filenames:
        if not (model_dir / name).is_file():
            raise ImportRuntimeError("download", f"Required ONNX model file is missing: {model_dir / name}")
    return model_dir


def _load_llama(runtime: dict[str, Any]):
    key = runtime["runtime_manifest_id"]
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    clear_model_cache()
    model_path = _prepare_files(runtime)
    try:
        from llama_cpp import Llama
        context = runtime["context"]
        model = Llama(
            model_path=str(model_path),
            n_ctx=context["n_ctx"],
            n_batch=context["n_batch"],
            n_threads=context["n_threads"],
            n_gpu_layers=0,
            use_mmap=bool(context.get("use_mmap", True)),
            verbose=bool(context.get("verbose", False)),
        )
    except Exception as exc:
        raise ImportRuntimeError("load", f"llama.cpp could not load {runtime['catalog_model_id']}: {exc}") from exc
    _MODEL_CACHE[key] = model
    return model


def _load_onnx(runtime: dict[str, Any]):
    key = runtime["runtime_manifest_id"]
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    clear_model_cache()
    model_dir = _prepare_files(runtime)
    try:
        import onnxruntime_genai as og
        config = og.Config(str(model_dir))
        if runtime["context"].get("cpu_only") is True:
            config.clear_providers()
        model = og.Model(config)
        tokenizer = og.Tokenizer(model)
        template = (model_dir / runtime["chat_template_file"]).read_text(encoding="utf-8")
    except Exception as exc:
        raise ImportRuntimeError("load", f"ONNX Runtime GenAI could not load {runtime['catalog_model_id']}: {exc}") from exc
    loaded = {"model": model, "tokenizer": tokenizer, "template": template, "module": og}
    _MODEL_CACHE[key] = loaded
    return loaded


def invoke_import_model(
    model: dict[str, Any],
    prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1600,
) -> dict[str, Any]:
    runtime = model.get("_runtime_config")
    if not isinstance(runtime, dict):
        raise ImportRuntimeError("configuration", f"No runtime manifest entry is attached to {model.get('model_id')}")
    started = time.monotonic()
    method = runtime.get("import_method")
    if method == "llama.cpp":
        llm = _load_llama(runtime)
        generation = runtime["generation"]
        try:
            result = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=min(max_tokens, int(generation.get("max_tokens_cap", max_tokens))),
                top_p=float(generation.get("top_p", 0.9)),
                repeat_penalty=float(generation.get("repeat_penalty", 1.05)),
                response_format=generation.get("response_format", {"type": "json_object"}),
            )
            answer = result["choices"][0]["message"]["content"]
            usage = result.get("usage")
        except Exception as exc:
            raise ImportRuntimeError("generate", f"llama.cpp generation failed for {runtime['catalog_model_id']}: {exc}") from exc
        provider = "llama.cpp"
    elif method == "onnxruntime":
        loaded = _load_onnx(runtime)
        og = loaded["module"]
        model_obj, tokenizer = loaded["model"], loaded["tokenizer"]
        messages = json.dumps([{"role": "user", "content": prompt}], ensure_ascii=False)
        try:
            formatted = tokenizer.apply_chat_template(
                template_str=loaded["template"],
                messages=messages,
                add_generation_prompt=True,
            )
            input_tokens = tokenizer.encode(formatted)
            params = og.GeneratorParams(model_obj)
            generation = runtime["generation"]
            context_limit = int(runtime["context"].get("max_context_tokens", 0))
            if context_limit and len(input_tokens) >= context_limit:
                raise ValueError(
                    f"ONNX prompt uses {len(input_tokens)} tokens, reaching the configured {context_limit}-token context limit"
                )
            available_tokens = context_limit - len(input_tokens) if context_limit else max_tokens
            max_new_tokens = min(
                max_tokens,
                int(generation.get("max_new_tokens_cap", max_tokens)),
                available_tokens,
            )
            params.set_search_options(
                max_length=len(input_tokens) + max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature,
                top_p=float(generation.get("top_p", 0.9)),
                top_k=int(generation.get("top_k", 50)),
                repetition_penalty=float(generation.get("repetition_penalty", 1.1)),
            )
            generator = og.Generator(model_obj, params)
            generator.append_tokens(input_tokens)
            while not generator.is_done():
                generator.generate_next_token()
            sequence = generator.get_sequence(0)
            answer = tokenizer.decode(sequence[len(input_tokens):])
            usage = {
                "prompt_tokens": len(input_tokens),
                "completion_tokens": max(0, len(sequence) - len(input_tokens)),
            }
        except Exception as exc:
            raise ImportRuntimeError("generate", f"ONNX Runtime generation failed for {runtime['catalog_model_id']}: {exc}") from exc
        provider = "onnxruntime"
    else:
        raise ImportRuntimeError("configuration", f"Unsupported Import method: {method!r}")

    if not isinstance(answer, str) or not answer.strip():
        raise ImportRuntimeError("generate", f"{runtime['catalog_model_id']} returned an empty response")
    return {
        "raw": answer,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "usage": usage,
        "request_retries": 0,
        "provider": provider,
        "manufacturer": model.get("manufacturer"),
        "model_id": model.get("model_id"),
        "access_type": "IMPORT",
        "import_method": method,
        "runtime_manifest_id": runtime["runtime_manifest_id"],
    }


def _json_object_present(value: str) -> bool:
    try:
        json.loads(value.strip())
        return True
    except (TypeError, json.JSONDecodeError):
        match = re.search(r"\{.*\}", value, flags=re.S)
        if not match:
            return False
        try:
            json.loads(match.group(0))
            return True
        except json.JSONDecodeError:
            return False


def run_import_smoke_tests(
    candidates: list[dict[str, Any]],
    manifest: dict[str, Any],
    validation_path: Path,
) -> dict[str, Any]:
    manifest_by_id = {item["runtime_manifest_id"]: item for item in manifest.get("models", [])}
    results: list[dict[str, Any]] = []
    passed_ids: list[str] = []
    required_backends = {"llama.cpp", "onnxruntime"}
    for candidate in candidates:
        manifest_id = candidate.get("runtime_manifest_id")
        runtime = manifest_by_id.get(manifest_id)
        if not isinstance(runtime, dict) or runtime.get("enabled") is not True:
            continue
        test = runtime["smoke_test"]
        model = dict(candidate)
        model["_runtime_config"] = runtime
        phase = "load"
        started = time.monotonic()
        try:
            response = invoke_import_model(
                model,
                str(test["prompt"]),
                temperature=float(runtime["generation"].get("temperature", 0.2)),
                max_tokens=int(test.get("max_tokens", test.get("max_new_tokens", 64))),
            )
            phase = "response_validation"
            raw = response["raw"]
            if test.get("require_nonempty", True) and not raw.strip():
                raise ValueError("Smoke test returned an empty response")
            json_valid = _json_object_present(raw)
            if test.get("require_json") and not json_valid:
                raise ValueError("Smoke test response was not valid JSON")
            results.append({
                "runtime_manifest_id": manifest_id,
                "import_method": runtime["import_method"],
                "model_id": runtime["catalog_model_id"],
                "status": "passed",
                "phase": "load_generate",
                "duration_ms": int((time.monotonic() - started) * 1000),
                "json_output_valid": json_valid,
                "output_preview": raw.strip()[:240],
            })
            passed_ids.append(manifest_id)
        except Exception as exc:
            error_phase = getattr(exc, "phase", phase)
            results.append({
                "runtime_manifest_id": manifest_id,
                "import_method": runtime["import_method"],
                "model_id": runtime["catalog_model_id"],
                "status": "failed",
                "phase": error_phase,
                "duration_ms": int((time.monotonic() - started) * 1000),
                "error": f"{type(exc).__name__}: {str(exc)[:700]}",
            })
        finally:
            clear_model_cache()

    passed_backends = {
        row["import_method"] for row in results if row.get("status") == "passed"
    }
    missing_backends = sorted(required_backends - passed_backends)
    report = {
        "schema_version": 1,
        "manifest_version": manifest.get("manifest_version"),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "passed" if not missing_backends else "failed",
        "required_backends": sorted(required_backends),
        "passed_backends": sorted(passed_backends),
        "missing_backends": missing_backends,
        "passed_manifest_ids": passed_ids,
        "results": results,
    }
    validation_path = Path(validation_path)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = validation_path.with_name(validation_path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(validation_path)
    return report


def clear_model_cache() -> None:
    for value in list(_MODEL_CACHE.values()):
        targets = [value]
        if isinstance(value, dict):
            targets = [value.get("model")]
        for target in targets:
            close = getattr(target, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
    _MODEL_CACHE.clear()


ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
PROJECT_SETTINGS=ROOT/"config/Common.json"
STEP02_OUTPUT_NAMES=("Step_02_Title_Generator.json","Step_02_Shorts_Title_Pipeline.json")
RUN_DIR=Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
ARENA=RUN_DIR/STEP02_OUTPUT_NAMES[0]
OUTPUT=RUN_DIR/"Step_03_Script_Generation.json"

_GEMMA_MODEL_ID = "gemma-4-e4b-it"
_GEMMA_MODEL_FILE = "google_gemma-4-E4B-it-Q4_K_M.gguf"
_GEMMA_PROCESS = None
_GEMMA_BASE_URL = ""


def _gemma_model_path():
    configured = os.getenv("STEP03_MODEL_PATH", "").strip()
    if not configured:
        raise RuntimeError("STEP03_MODEL_PATH is required for Gemma-4-E4B-it.")
    path = Path(configured).expanduser().resolve()
    if path.name != _GEMMA_MODEL_FILE or not path.is_file():
        raise FileNotFoundError(f"Gemma model file is missing or invalid: {path}")
    return path


def _stop_gemma_server():
    global _GEMMA_PROCESS, _GEMMA_BASE_URL
    process = _GEMMA_PROCESS
    _GEMMA_PROCESS = None
    _GEMMA_BASE_URL = ""
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _start_gemma_server():
    global _GEMMA_PROCESS, _GEMMA_BASE_URL
    if _GEMMA_PROCESS is not None and _GEMMA_PROCESS.poll() is None and _GEMMA_BASE_URL:
        return _GEMMA_BASE_URL

    model_path = _gemma_model_path()
    server_path = os.getenv("LLAMA_SERVER_PATH", "").strip() or "llama-server"
    host = os.getenv("STEP03_LLAMA_HOST", "127.0.0.1").strip()
    port = max(1, min(65535, int(os.getenv("STEP03_LLAMA_PORT", "8080"))))
    context_size = max(2048, int(os.getenv("STEP03_CONTEXT_SIZE", "8192")))
    threads = max(1, int(os.getenv("STEP03_THREADS", str(os.cpu_count() or 4))))
    flash_attention = os.getenv("STEP03_FLASH_ATTN", "on").strip().lower()
    if flash_attention not in {"on", "off", "auto"}:
        raise ValueError("STEP03_FLASH_ATTN must be on, off, or auto.")

    server_dir = Path(server_path).resolve().parent if os.sep in server_path else None
    env = os.environ.copy()
    if server_dir and server_dir.is_dir():
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{server_dir}:{existing_ld}" if existing_ld else str(server_dir)

    command = [
        server_path, "--model", str(model_path), "--alias", _GEMMA_MODEL_ID,
        "--host", host, "--port", str(port), "--ctx-size", str(context_size),
        "--threads", str(threads), "--threads-batch", str(threads),
        "--batch-size", "2048", "--ubatch-size", "512",
        "--flash-attn", flash_attention, "--cache-prompt", "--parallel", "1",
        "--n-gpu-layers", "0", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--jinja", "--reasoning-budget", "0", "--reasoning", "off", "--no-webui", "--log-disable",
    ]
    _GEMMA_PROCESS = subprocess.Popen(
        command, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    _GEMMA_BASE_URL = f"http://{host}:{port}"
    deadline = time.monotonic() + float(os.getenv("STEP03_SERVER_START_TIMEOUT", "600"))
    last_error = "server did not become healthy"
    while time.monotonic() < deadline:
        if _GEMMA_PROCESS.poll() is not None:
            exit_code = _GEMMA_PROCESS.returncode
            _stop_gemma_server()
            raise RuntimeError(f"llama-server exited during startup (exit_code={exit_code}).")
        try:
            request = urllib.request.Request(
                _GEMMA_BASE_URL + "/health", headers={"Accept": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=3) as response:
                if response.status == 200:
                    atexit.register(_stop_gemma_server)
                    return _GEMMA_BASE_URL
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = type(exc).__name__
        time.sleep(0.3)
    _stop_gemma_server()
    raise TimeoutError(f"llama-server health check timed out: {last_error}")


def _call_gemma(prompt, temperature, max_tokens, schema):
    base_url = _start_gemma_server()
    payload = {
        "model": _GEMMA_MODEL_ID,
        "messages": [{"role": "user", "content": str(prompt).rstrip()}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
        "response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": schema}},
        "reasoning_budget": 0,
    }
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    timeout = max(60, int(os.getenv("STEP03_INFERENCE_TIMEOUT", "1800")))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Gemma-4-E4B-it inference failed: {type(exc).__name__}: {exc}") from exc
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Gemma response contains no choices.")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Gemma response contains no text.")
    return content.strip(), round((time.monotonic() - started) * 1000, 2), result.get("usage")



def configure_run_paths():
    global RUN_DIR, ARENA, OUTPUT
    input_override=os.getenv("STEP03_INPUT_PATH","").strip()
    if input_override:
        ARENA=Path(input_override).expanduser().resolve()
        RUN_DIR=ARENA.parent
    else:
        root_candidates=[Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()/name for name in STEP02_OUTPUT_NAMES]
        existing=next((path for path in root_candidates if path.is_file()),None)
        if existing is not None:
            ARENA=existing
            RUN_DIR=existing.parent
        else:
            RUN_DIR=current_run_dir(ROOT)
            ARENA=next((RUN_DIR/name for name in STEP02_OUTPUT_NAMES if (RUN_DIR/name).is_file()),RUN_DIR/STEP02_OUTPUT_NAMES[0])
    output_override=os.getenv("STEP03_OUTPUT_PATH","").strip()
    OUTPUT=Path(output_override).expanduser().resolve() if output_override else RUN_DIR/"Step_03_Script_Generation.json"
    if not ARENA.is_file():
        raise FileNotFoundError(f"Step 02 pipeline JSON was not found: {ARENA}")
def atomic_write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp_path=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path.parent,
                prefix=f".{path.name}.",suffix=".tmp",delete=False) as handle:
            temp_path=Path(handle.name)
            handle.write(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path,path)
    except Exception:
        if temp_path is not None:
            try:temp_path.unlink(missing_ok=True)
            except OSError:pass
        raise
def load(path, expected_type=dict):
    if not path.is_file():
        try:
            label = str(path.relative_to(ROOT))
        except ValueError:
            label = str(path)
        raise FileNotFoundError(f"Required file not found: {label}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if expected_type is not None and not isinstance(value, expected_type):
        expected_name = (
            " or ".join(item.__name__ for item in expected_type)
            if isinstance(expected_type, tuple)
            else expected_type.__name__
        )
        raise ValueError(f"Expected JSON {expected_name} in {path.name}")
    return value
def post(url,payload,headers):
    request_data=json.dumps(payload,ensure_ascii=False).encode()
    request_headers={"Content-Type":"application/json",
        "User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",**headers}
    start=time.perf_counter()
    http_retries=0
    network_retries=0
    while True:
        req=urllib.request.Request(url,data=request_data,headers=request_headers,method="POST")
        try:
            with urllib.request.urlopen(req,timeout=120) as response:
                body=json.loads(response.read().decode())
            if not isinstance(body,dict):
                raise RuntimeError("Provider returned non-object JSON")
            return body,round((time.perf_counter()-start)*1000,2)
        except urllib.error.HTTPError as exc:
            detail=exc.read().decode(errors="replace")[:600]
            retryable=exc.code in {408,409,425,429} or 500<=exc.code<=599
            if not retryable or http_retries>=3:
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
            retry_after=exc.headers.get("Retry-After") if exc.headers else None
            delay=None
            if retry_after:
                try:
                    delay=float(retry_after)
                except (TypeError,ValueError):
                    try:
                        retry_at=parsedate_to_datetime(retry_after)
                        if retry_at.tzinfo is None:
                            retry_at=retry_at.replace(tzinfo=timezone.utc)
                        delay=(retry_at-datetime.now(timezone.utc)).total_seconds()
                    except (TypeError,ValueError,OverflowError):
                        delay=None
            if delay is None:
                delay=min(20.0,3.0*(2**http_retries))
            delay=min(25.0,max(2.0,delay))
            print(f"Temporary HTTP {exc.code}; retry {http_retries+1}/3 in {delay:.1f}s.")
            time.sleep(delay)
            http_retries+=1
        except (urllib.error.URLError,TimeoutError,ConnectionError,OSError) as exc:
            if network_retries>=2:
                raise RuntimeError(f"Network error after {network_retries} retries: {exc}") from exc
            delay=3.0*(2**network_retries)
            print(f"Temporary network error; retry {network_retries+1}/2 in {delay:.1f}s: {exc}")
            time.sleep(delay)
            network_retries+=1
def invoke(model,prompt,temperature=.35,max_tokens=1800):
    prompt=prompt.rstrip()+"\n\nOutput raw JSON only. No thinking text. No Markdown fences or explanatory prose."
    access=str(model.get("access_type","")).upper()
    protocol=str(model.get("protocol","")).strip().lower()
    model_id=str(model.get("model_id","")).strip()
    base_url=str(model.get("base_url","")).strip().rstrip("/")
    if access=="IMPORT":
        response=invoke_import_model(model,prompt,temperature=temperature,max_tokens=max_tokens)
        return response["raw"],response["duration_ms"],response.get("usage")
    if access!="API":
        raise RuntimeError("Unsupported Step 03 model access type: "+(access or "missing"))
    if not model_id or not base_url:
        raise ValueError(f"Configured model {model_id or 'unknown'} requires model_id and base_url.")
    key_env=str(model.get("api_key_env","")).strip()
    if not key_env:
        raise ValueError(f"{model_id}: api_key_env is missing from the Step 03 role configuration.")
    key=os.getenv(key_env,"").strip()
    if not key:
        raise RuntimeError(f"Required API credential is missing: {key_env}")
    headers={"Authorization":"Bearer "+key}
    if protocol=="google_generate_content":
        url=f"{base_url}/v1beta/models/{model_id}:generateContent?key={key}"
        payload={"contents":[{"parts":[{"text":prompt}]}],
            "generationConfig":{"temperature":temperature,"maxOutputTokens":max_tokens,"responseMimeType":"application/json"}}
        body,ms=post(url,payload,{})
        candidates=body.get("candidates") or []
        parts=candidates[0].get("content",{}).get("parts",[]) if candidates else []
        answer="\n".join(str(x.get("text","")) for x in parts if isinstance(x,dict))
        usage=body.get("usageMetadata")
    elif protocol=="openai_chat_completions":
        url=base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        request_payload={"model":model_id,"messages":[{"role":"user","content":prompt}],
            "temperature":temperature,"max_tokens":max_tokens}
        if model.get("json_mode",True):
            request_payload["response_format"]={"type":"json_object"}
        reasoning_effort=model.get("reasoning_effort")
        if reasoning_effort:
            effort=str(reasoning_effort)
            if str(model.get("provider","")).strip().casefold()=="nvidia":
                request_payload["reasoning_effort"]=effort
            else:
                request_payload["reasoning"]={"effort":effort}
        body,ms=post(url,request_payload,headers)
        choices=body.get("choices") or []
        choice=choices[0] if choices else {}
        message=choice.get("message") or {}
        answer=message.get("content","")
        if isinstance(answer,list):
            answer="\n".join(str(x.get("text","")) for x in answer if isinstance(x,dict))
        usage=body.get("usage")
        if not str(answer).strip():
            finish_reason=choice.get("finish_reason","unknown")
            refusal=message.get("refusal")
            completion_details=usage.get("completion_tokens_details",{}) if isinstance(usage,dict) else {}
            reasoning_tokens=completion_details.get("reasoning_tokens","unknown") if isinstance(completion_details,dict) else "unknown"
            raise RuntimeError(
                f"Provider returned empty message content for {model_id}; "
                f"finish_reason={finish_reason}; refusal={refusal or 'none'}; "
                f"reasoning_tokens={reasoning_tokens}; usage={json.dumps(usage,ensure_ascii=False)}"
            )
    elif protocol=="cohere_chat_v2":
        payload={"model":model_id,"messages":[{"role":"user","content":prompt}],
            "temperature":temperature,"max_tokens":max_tokens,"response_format":{"type":"json_object"}}
        if model_id in {"command-a-reasoning-08-2025","command-a-plus-05-2026"}:
            payload["thinking"]={"token_budget":700}
        body,ms=post(f"{base_url}/v2/chat",payload,headers)
        message=body.get("message") or {}
        content=message.get("content") or []
        answer=content if isinstance(content,str) else "\n".join(
            str(x.get("text","")) for x in content if isinstance(x,dict) and x.get("type")=="text")
        usage=body.get("usage") or (body.get("meta") or {}).get("tokens")
    else:
        raise RuntimeError(f"Unsupported Step 03 text protocol: {protocol}")
    if not str(answer).strip():
        raise RuntimeError("Provider returned empty response")
    return str(answer),ms,usage

def model_signature(model):
    return (model.get("access_type"),model.get("provider"),model.get("model_id"),model.get("protocol"))

def _catalog_rows(path):
    value=json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value,list) else [value]

def _validate_catalog_entry(model, expected_access):
    source_file=str(model.get("source_file","")).replace("\\","/")
    if expected_access=="API":
        allowed_prefix="Models/LLM/API/"
    else:
        allowed_prefix={
            "ollama":"Models/LLM/Ollama/",
            "lmstudio":"Models/LLM/LM Studio/",
            "llama.cpp":"Models/LLM/llama.cpp/",
            "onnxruntime":"Models/LLM/ONNX/",
        }.get(str(model.get("import_method","")),"")
        if not allowed_prefix:
            raise ValueError(f"Unsupported local Import method: {model.get('import_method')}")
    if not source_file.startswith(allowed_prefix):
        raise ValueError(f"Model source is outside the allowed Models catalog: {source_file}")
    catalog_path=(ROOT/source_file).resolve()
    if not catalog_path.is_relative_to((ROOT/"Models/LLM").resolve()) or not catalog_path.is_file():
        raise ValueError(f"Model catalog file is missing or outside Models/LLM: {source_file}")
    catalog_id=str(model.get("catalog_model_id") or model.get("model_id") or "").strip()
    expected_catalog_manufacturer=str(model.get("catalog_manufacturer","")).strip()
    if not catalog_id:
        raise ValueError(f"Model catalog ID is missing: {source_file}")
    matches=[
        row for row in _catalog_rows(catalog_path)
        if isinstance(row,dict) and row.get("Model")==catalog_id
        and (not expected_catalog_manufacturer or row.get("Manufacturer")==expected_catalog_manufacturer)
    ]
    if len(matches)!=1:
        raise ValueError(f"Configured model must match exactly one record in {source_file}: {catalog_id}")
    hierarchy=matches[0].get("Hierarchy",[])
    if not isinstance(hierarchy,list) or not any(code in {"TX-GE-CH","TX-GE-RS"} for code in hierarchy):
        raise ValueError(f"Configured model is not catalog-classified for text/chat or reasoning: {catalog_id}")
    if not str(model.get("manufacturer") or model.get("model_origin") or "").strip():
        raise ValueError(f"Actual model manufacturer/origin is missing: {catalog_id}")
    if not str(model.get("model_origin") or model.get("manufacturer") or "").strip():
        raise ValueError(f"Model origin is missing: {catalog_id}")
    return model

def load_role_selection():
    settings=load(PROJECT_SETTINGS)
    steps=settings.get("steps")
    step_settings=steps.get("step_03") if isinstance(steps,dict) else None
    if not isinstance(step_settings,dict):
        raise ValueError("config/Common.json is missing steps.step_03.")
    selection=step_settings.get("role_selection")
    if not isinstance(selection,dict):
        raise ValueError("Shared project settings are missing Step 03 role_selection.")
    selection=dict(selection)
    if selection.get("schema_version")!=2 or selection.get("project_version")!="5.2.0":
        raise ValueError("Step 03 role selection must use schema_version=2 and project_version=5.2.0.")
    roles=selection.get("roles")
    if isinstance(roles, dict) and set(roles) == set(ROLE_ID_COMPATIBILITY.values()):
        roles = {new_id: roles[legacy_id] for new_id, legacy_id in ROLE_ID_COMPATIBILITY.items()}
        selection["roles"] = roles
    if not isinstance(roles,dict) or set(roles)!=set(ROLE_DISPLAY_NAMES):
        raise ValueError("Step 03 must define exactly: Story Architect, Narrative Writer, Content Editor, and Quality Reviewer.")
    for role_id,role in roles.items():
        api_candidates=role.get("api_candidates") if isinstance(role,dict) else None
        import_fallbacks=role.get("import_fallbacks") if isinstance(role,dict) else None
        if not isinstance(api_candidates,list) or len(api_candidates)<1:
            raise ValueError(f"roles.{role_id}.api_candidates must contain at least one API model; no upper limit applies.")
        if not isinstance(import_fallbacks,list):
            raise ValueError(f"roles.{role_id}.import_fallbacks must be a list.")
        for model in api_candidates:
            _validate_catalog_entry(model,"API")
            if _api_execution_tier(model) not in {0,1}:
                raise ValueError(f"API route is not classifiable into the direct or intermediary tier: {model.get('provider')} / {model.get('model_id')}")
            if str(model.get("access_type","")).upper()!="API" or model.get("protocol") not in {
                "google_generate_content","openai_chat_completions","cohere_chat_v2"
            }:
                raise ValueError(f"Unsupported API model protocol for {role_id}: {model.get('model_id')}")
            if not model.get("provider") or not model.get("base_url") or not model.get("api_key_env"):
                raise ValueError(f"API model connection metadata is incomplete: {model.get('model_id')}")
    import_candidates=selection.get("import_candidates")
    if not isinstance(import_candidates,list):
        raise ValueError("Step 03 import_candidates must be a list.")
    for model in import_candidates:
        _validate_catalog_entry(model,"IMPORT")
        if model.get("import_method") not in {"llama.cpp","onnxruntime"}:
            raise ValueError(f"Step 03 execution adapter is not implemented for Import method: {model.get('import_method')}")
    try:
        manifest=load_runtime_manifest(step_settings.get('import_runtime'))
        manifest_by_id={item["runtime_manifest_id"]:item for item in manifest.get("models",[])}
        for candidate in import_candidates:
            runtime=manifest_by_id.get(candidate.get("runtime_manifest_id"))
            if not isinstance(runtime,dict):
                raise ValueError(f"Import candidate has no runtime manifest entry: {candidate.get('runtime_manifest_id')}")
            for field in ("source_file","manufacturer","catalog_model_id","import_method"):
                if candidate.get(field)!=runtime.get(field):
                    raise ValueError(f"Import candidate/runtime manifest mismatch for {candidate.get('runtime_manifest_id')}: {field}")
            if candidate.get("model_id")!=runtime.get("catalog_model_id"):
                raise ValueError(f"Import candidate model ID does not match runtime manifest: {candidate.get('runtime_manifest_id')}")
        known_import_ids={item.get("runtime_manifest_id") for item in import_candidates}
        for role_id,role in roles.items():
            unknown=set(role.get("import_fallbacks",[]))-known_import_ids
            if unknown:
                raise ValueError(f"roles.{role_id} references unknown Import fallbacks: {sorted(unknown)}")
        models_config=load(ROOT/"config/Models.json")
        validation=load_validation_report(models_config.get("import_runtime_validation"))
        if validation.get("manifest_version")!=manifest.get("manifest_version"):
            validation={**validation,"passed_manifest_ids":[]}
        selection["_import_candidates"]=enrich_import_candidates(import_candidates,manifest,validation)
        selection["_validated_import_manifest_ids"]=list(validation.get("passed_manifest_ids",[]))
        selection["_import_runtime_ready"]=True
    except Exception as exc:
        selection["_import_candidates"]=[]
        selection["_validated_import_manifest_ids"]=[]
        selection["_import_runtime_ready"]=False
        selection["_import_runtime_error"]=f"{type(exc).__name__}: {exc}"
        print(f"Step 03 Import backup unavailable; API candidates remain enabled: {selection['_import_runtime_error']}")
    return selection

def _api_execution_tier(model):
    try:
        config=load(ROOT/"config/Models.json")
        route_policy=config.get("api_provider_classification",{})
        provider=str(model.get("provider","")).strip().casefold()
        manufacturer=str(model.get("manufacturer","")).strip().casefold()
        direct={str(value).strip().casefold() for value in route_policy.get("known_direct_provider_catalogs",[])}
        intermediary={str(value).strip().casefold() for value in route_policy.get("known_intermediary_provider_catalogs",[])}
        if provider in direct:
            return 0 if provider==manufacturer else 1
        if provider in intermediary:
            return 1
    except Exception:
        pass
    return 99

def _object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

_TEXT = {"type": "string", "minLength": 1}
_SCRIPT_SCHEMA = _object_schema({
    "title": _TEXT, "language": {"type": "string", "enum": ["en"]},
    "target_duration_seconds": {"type": "integer", "minimum": 35, "maximum": 55},
    "hook": _TEXT, "ending": _TEXT,
    "scenes": {"type": "array", "minItems": 5, "maxItems": 9,
               "items": _object_schema({"scene_id": _TEXT, "narration": _TEXT})},
})
_ROLE_SCHEMAS = {
    "story_architect": _object_schema({
        "story_angle": _TEXT, "core_promise": _TEXT, "audience_takeaway": _TEXT,
        "beats": {"type": "array", "minItems": 5, "maxItems": 9,
                  "items": _object_schema({"beat_id": _TEXT, "act": {"type": "string", "enum": ["HOOK", "BUILD_UP", "CLIMAX", "PAYOFF"]}, "purpose": _TEXT, "key_point": _TEXT})},
        "fact_safety_notes": {"type": "array", "items": _TEXT},
    }),
    "narrative_writer": _SCRIPT_SCHEMA,
    "content_editor": _SCRIPT_SCHEMA,
    "quality_reviewer": _object_schema({
        "decision": {"type": "string", "enum": ["APPROVE", "REVISE", "REJECT"]},
        "score": {"type": "integer", "minimum": 0, "maximum": 100},
        "reasons": {"type": "array", "minItems": 1, "items": _TEXT},
        "revision_instructions": {"type": "string"},
    }),
}

def invoke_step_role(role_id, prompt, validator, temperature=.35, max_tokens=1800):
    role_label = ROLE_DISPLAY_NAMES[role_id]
    role_started = time.monotonic()
    request_prompt = prompt

    for attempt in range(2):
        attempt_started = time.monotonic()
        try:
            raw, elapsed, usage = _call_gemma(
                request_prompt, temperature=temperature, max_tokens=max_tokens, schema=_ROLE_SCHEMAS[role_id]
            )
            value = validator(parse_model_json(raw))
            return value, {
                "provider": "llama.cpp",
                "model_id": _GEMMA_MODEL_ID,
                "manufacturer": "Google",
                "model_origin": "Google",
                "duration_ms": elapsed,
                "usage": usage,
            }, []
        except ValueError as exc:
            if attempt == 0:
                request_prompt = (
                    prompt
                    + "\n\nYour previous response failed JSON/schema validation: "
                    + str(exc)[:500]
                    + "\nReturn corrected valid JSON only and follow every schema constraint exactly."
                )
                print(
                    f"[Step 03] !! {role_label}: validation failed; retrying once "
                    f"(attempt took {time.monotonic() - attempt_started:.1f}s)",
                    flush=True,
                )
                continue
            print(
                f"[Step 03] !! {role_label}: failed validation after retry "
                f"({time.monotonic() - role_started:.1f}s): {type(exc).__name__}: {exc}",
                flush=True,
            )
            raise RuntimeError(f"{role_label} returned invalid JSON/schema: {exc}") from exc
        except Exception as exc:
            print(
                f"[Step 03] !! {role_label}: model request failed "
                f"({time.monotonic() - role_started:.1f}s): {type(exc).__name__}: {exc}",
                flush=True,
            )
            raise RuntimeError(f"{role_label} failed: {type(exc).__name__}: {exc}") from exc

    raise RuntimeError(f"{role_label} did not produce a valid response.")

def parse_model_json(raw):
    fence=chr(96)*3;raw=re.sub(r"^"+re.escape(fence)+r"(?:json)?\s*","",raw.strip(),flags=re.I);raw=re.sub(r"\s*"+re.escape(fence)+r"$","",raw)
    try:value=json.loads(raw)
    except json.JSONDecodeError:
        a,b=raw.find("{"),raw.rfind("}")
        if a<0 or b<=a:raise ValueError("Model response did not contain JSON")
        value=json.loads(raw[a:b+1])
    if not isinstance(value,dict):raise ValueError("Model response must be an object")
    return value

def load_step01_source():
    """Restore source metadata from the Step 01 artifact next to this run."""
    candidates = (
        RUN_DIR / _STEP01_OUTPUT_NAME,
        RUN_DIR / _LEGACY_STEP01_OUTPUT_NAME,
        ROOT / _STEP01_OUTPUT_NAME,
        ROOT / _LEGACY_STEP01_OUTPUT_NAME,
    )
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        payload = load(path)
        category_id = str(payload.get("videoCategoryId") or payload.get("category_id") or "")
        collected_at = str(payload.get("collected_at") or "")
        if not category_id or not collected_at:
            continue
        return {
            "category_id": category_id,
            "videoCategoryId": category_id,
            "collected_at": collected_at,
            "category_name": str(payload.get("category_name") or "General"),
            "region_code": str(payload.get("region_code") or "US"),
        }
    raise FileNotFoundError(
        "Step 03 requires the Step 01 collection JSON beside the Step 02 result "
        "to restore category and collection metadata."
    )

def get_selected_title(step02_payload):
    """Read only the two-value Step 02 handoff and restore Step 1 context separately."""
    if not isinstance(step02_payload, list) or len(step02_payload) != 2:
        raise ValueError("Step 02 result must be [title, thumbnail_text].")
    title, thumbnail_text = step02_payload
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Step 02 result item 1 must be the title.")
    if not isinstance(thumbnail_text, str) or not thumbnail_text.strip():
        raise ValueError("Step 02 result item 2 must be thumbnail_text.")
    return {
        "title": title.strip(),
        "thumbnail_text": thumbnail_text.strip(),
    }, load_step01_source()

def load_step01_trend_evidence(source):
    source_timestamp = str(source.get("collected_at") or "")
    source_category = str(source.get("videoCategoryId") or source.get("category_id") or "")
    candidates = list(dict.fromkeys((
        RUN_DIR / "Step_01_Collect_Candidates.json",
        ROOT / "Step_01_Collect_Candidates.json",
    )))
    for path in candidates:
        if not path.is_file():
            continue
        step01 = load(path)
        if str(step01.get("collected_at") or "") != source_timestamp:
            continue
        if str(step01.get("videoCategoryId") or "") != source_category:
            continue
        rows = step01.get("data")
        if not isinstance(rows, list):
            raise ValueError("Matching Step 01 source data must be an array.")
        evidence = []
        for rank, row in enumerate(rows[:50], 1):
            if isinstance(row, dict):
                title = row.get("title")
                description = row.get("context") or row.get("description")
            elif isinstance(row, list) and len(row) == 2:
                title, description = row
            else:
                continue
            if not isinstance(title, str) or not title.strip():
                continue
            item = {"rank": rank, "title": re.sub(r"\s+", " ", title).strip()}
            if isinstance(description, str) and description.strip():
                item["description"] = description.strip()[:500]
            if isinstance(row, dict) and row.get("video_id"):
                item["video_id"] = row["video_id"]
            evidence.append(item)
        return evidence
    raise FileNotFoundError(
        "A matching Step_01_Collect_Candidates.json was not found for this Step 02 run "
        "(collected_at and videoCategoryId must match)."
    )

def resolve_source_anchor(selected, source):
    path = ARENA.parent / "Step_02_Title_Generator_report.json"
    if not path.is_file():
        print("[Step 03] Warning: Step 02 report missing; no source anchor.", flush=True)
        return None
    report = load(path)
    report_source = report.get("source", {})
    if str(report_source.get("collected_at")) != source["collected_at"] or str(report_source.get("videoCategoryId")) != source["videoCategoryId"]:
        raise ValueError("Step 02 report source metadata does not match Step 01.")
    def matches(row):
        return isinstance(row, dict) and all(str(row.get(k, "")).strip() == selected[k] for k in ("title", "thumbnail_text"))
    if not matches(report.get("final_selection")):
        raise ValueError("Step 02 report final selection does not match handoff.")
    ranks = {row.get("source_rank") for row in report.get("ranked_candidates", []) if matches(row)}
    if not ranks:
        ranks = {row.get("source_rank") for row in report.get("finalists", []) if matches(row)}
    if len(ranks) != 1:
        raise ValueError("Cannot resolve unique selected source rank.")
    rank = next(iter(ranks))
    rows = [row for row in report_source.get("trend_evidence", []) if row.get("rank") == rank]
    if len(rows) != 1 or type(rank) is not int:
        raise ValueError("Selected source rank is invalid.")
    row = rows[0]
    if row.get("video_id"):
        originals = [item for item in source["trend_evidence"] if item.get("video_id") == row["video_id"]]
        if len(originals) != 1:
            raise ValueError("Selected video_id does not match Step 01 evidence.")
        return {**originals[0], "rank": rank}
    return {"rank": rank, "title": row["title"], "description": row.get("context") or row.get("description") or ""}

def build_story_architect_prompt(selected, source):
    category = source.get("category_name") or "General"
    trend_evidence = source.get("trend_evidence", [])
    trend_examples = [
        {"title": str(item.get("title", ""))[:180], "description": str(item.get("description", ""))[:300]}
        for item in trend_evidence if isinstance(item, dict) and item.get("title")
    ][:8]
    return f"""You are the Story Architect. Design a spoken-story blueprint; do NOT write the finished narration.
Approved title (preserve exactly): {selected['title']}
Approved thumbnail text (support its promise; do not simply repeat it): {selected['thumbnail_text']}
Category: {category}
Selected source anchor (unverified source metadata; do not invent beyond it): {json.dumps(source.get("source_anchor"), ensure_ascii=False)}
Step 1 trend title/description examples are style inspiration only, never facts about the target video:
{json.dumps(trend_examples, ensure_ascii=False)}
Create 5–9 sequential beats for a 35–55 second YouTube Short.
Each beat must add a clear narrative step and give the Narrative Writer a concrete communication goal.
Use four ordered acts: HOOK (first beat only), BUILD_UP (one or more beats), CLIMAX (one or more beats), PAYOFF (last beat only). Assign each beat its act. Build tension through a supported contrast or unanswered question, not invented events. If the source has no documented climax, use the strongest supported contrast. Avoid chronological diary-style lists.
Use plain, conversational ideas rather than abstract essay concepts. Avoid repeating the exact title or thumbnail phrase.
Only use what the approved title, thumbnail and selected source anchor support. Do not invent scenes, events, locations, statistics, quotations, motives, or sources.
Do not write dialogue or full narration.
Return ONLY JSON:
{{"story_angle":"...","core_promise":"...","audience_takeaway":"...","beats":[{{"beat_id":"beat_01","act":"HOOK","purpose":"...","key_point":"..."}}],"fact_safety_notes":["..."]}}"""

def validate_story_architecture(payload):
    beats=payload.get("beats")
    if not isinstance(beats,list) or not 5<=len(beats)<=9:
        raise ValueError("Story Architect must return 5–9 sequential beats.")
    result={}
    for field in ("story_angle","core_promise","audience_takeaway"):
        value=payload.get(field)
        if not isinstance(value,str) or not value.strip():
            raise ValueError(f"Story Architect {field} must be a non-empty string.")
        result[field]=value.strip()
    normalized=[]
    for index,beat in enumerate(beats,1):
        if not isinstance(beat,dict):
            raise ValueError(f"Story Architect beat {index} must be an object.")
        purpose=str(beat.get("purpose","")).strip()
        key_point=str(beat.get("key_point","")).strip()
        if not purpose or not key_point:
            raise ValueError(f"Story Architect beat {index} requires purpose and key_point.")
        normalized.append({"beat_id":f"beat_{index:02d}","act":beat.get("act"),"purpose":purpose,"key_point":key_point})
    acts = [beat["act"] for beat in normalized]
    if acts[0] != "HOOK" or acts[-1] != "PAYOFF" or not re.fullmatch(r"HOOK (?:BUILD_UP )+(?:CLIMAX )+PAYOFF", " ".join(str(act) for act in acts)):
        raise ValueError("Beats must follow HOOK, BUILD_UP, CLIMAX, PAYOFF in order.")
    notes=payload.get("fact_safety_notes",[])
    if isinstance(notes,str):
        notes=[notes]
    if not isinstance(notes,list) or not all(isinstance(x,str) and x.strip() for x in notes):
        raise ValueError("Story Architect fact_safety_notes must be a list of non-empty strings.")
    result["beats"]=normalized
    result["fact_safety_notes"]=[x.strip() for x in notes]
    return result

def build_narrative_writer_prompt(selected, source, story_architecture):
    category = source.get("category_name") or "General"
    beat_count = len(story_architecture.get("beats", []))
    trend_evidence = source.get("trend_evidence", [])
    trend_examples = [
        {"title": str(item.get("title", ""))[:180], "description": str(item.get("description", ""))[:300]}
        for item in trend_evidence if isinstance(item, dict) and item.get("title")
    ][:8]
    return f"""You are the Narrative Writer. Write a complete, ready-to-record spoken script using the Story Architect blueprint.
Approved title (preserve exactly as metadata): {selected['title']}
Approved thumbnail text (support its promise; do not quote it): {selected['thumbnail_text']}
Category: {category}
Selected source anchor: {json.dumps(source.get("source_anchor"), ensure_ascii=False)}
Story Architect blueprint:
{json.dumps(story_architecture, ensure_ascii=False)}
Step 1 trend examples are style references only, never facts about this video:
{json.dumps(trend_examples, ensure_ascii=False)}
Requirements:
- Write 95–145 spoken words in natural US English; aim for 105–125 words for about 45 seconds.
- Scene narration is the entire spoken script. Put the exact hook sentence at the start of scene_01 and the exact ending sentence at the end of the final scene. The hook/ending fields are metadata copies of those spoken sentences; do not omit them from scenes or speak them twice.
- Follow the four acts: immediate hook, escalating supported contrast, strongest supported moment, memorable payoff. Avoid diary-style And then / Next transitions. End with a specific callback, contrast or natural question, never a generic perfect-day summary. Avoid repeating descriptive adjectives or salient content words three or more times. Read aloud mentally: short complete sentences, natural breaths, varied rhythm, no fragments or literary filler.\n- Never use semicolons (;) or em dashes (—) in spoken lines; use periods or commas instead.
- Use concrete, everyday spoken language. Prefer clear actions and plain descriptions over abstract or literary wording. Avoid terms such as "duality", "chasm", "facade", "tangible", "boundless", and "undeniable".
- Do not repeat the exact full title or thumbnail phrase anywhere in narration.
- Stay within facts supported by the approved title, thumbnail and selected source anchor. Do not invent events, locations, possessions, dialogue, statistics, motives, sources, or claims. Trend examples are not evidence about this video.
- Follow the {beat_count} beats in exact 1-to-1 order and output EXACTLY {beat_count} sequential scenes (scene_01 through scene_{beat_count:02d}).
- The title and thumbnail remain unchanged as metadata; do not speak them as a closing tagline.
- The saved result is only ordered spoken lines: hook, each scene's narration, then ending. Do not include visual prompts, shot lists, audio, music, or editing instructions.
Return ONLY JSON:
{{"title":{json.dumps(selected['title'])},"language":"en","target_duration_seconds":45,
"hook":"opening spoken sentence","ending":"final spoken sentence",
"scenes":[{{"scene_id":"scene_01","narration":"complete narration including the exact hook"}}]}}"""

def build_content_editor_prompt(selected, script, revision_feedback=None, revision_round=0, max_revisions=3, source=None):
    scene_count = len(script.get("scenes", []))
    revision = (
        f"Revision round {revision_round} of {max_revisions}. Apply the Quality Reviewer feedback precisely: {revision_feedback}\n"
        if revision_feedback else
        "Perform the first editorial pass. Improve clarity, spoken rhythm, pacing, and naturalness.\n"
    )
    return f"""You are the Content Editor. Edit only the spoken script and preserve its supported meaning.
Approved title (preserve exactly as metadata): {selected['title']}
Approved thumbnail text (support its promise; do not quote it): {selected.get('thumbnail_text') or "(not supplied)"}
Selected source anchor: {json.dumps((source or {}).get("source_anchor"), ensure_ascii=False)}
{revision}
- Read every line aloud mentally. Remove awkward fragments, repeated descriptive words (three or more uses), generic superlatives, diary-style transitions and literary filler. Preserve the four-act progression. Finish with a specific supported callback, contrast or natural question, not a generic summary.
- Keep 95–145 spoken words; aim for 105–125. Add no filler.\n- Never use semicolons (;) or em dashes (—) in spoken lines; use periods or commas instead.
- The first scene narration must begin with the exact hook sentence. The final scene narration must end with the exact ending sentence. Hook and ending metadata must match the spoken scene text exactly.
- Use plain, concrete, conversational US English; remove abstract essay wording such as "duality", "chasm", "facade", "tangible", "boundless", and "undeniable".
- Never repeat the exact full title or thumbnail phrase in narration.
- Do not add unsupported events, locations, possessions, dialogue, statistics, motives, or facts.
- Keep the Story Architect's beat order, EXACTLY {scene_count} scenes, and 35–55 second target.
Return the complete revised script in the same JSON schema:
{json.dumps(script,ensure_ascii=False)}
Return ONLY JSON with title, language, target_duration_seconds, hook, ending, and scenes containing only scene_id and narration."""

def _clean_spoken_punctuation(text: str) -> str:
    """Normalize spoken narration to periods and commas, never semicolons or em dashes."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(
        r"\s*;\s*([\"'“‘(\[]?)([a-z])",
        lambda match: ". " + match.group(1) + match.group(2).upper(),
        cleaned,
    )
    cleaned = re.sub(r"\s*;\s*", ". ", cleaned)
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize(payload, selected_title, thumbnail_text=""):
    if not isinstance(payload, dict):
        raise ValueError("Script response must be a JSON object.")

    language = str(payload.get("language") or "en").strip().lower()
    if language != "en":
        raise ValueError("Script language must be English (en).")

    duration = payload.get("target_duration_seconds", 45)
    if type(duration) is not int or not 35 <= duration <= 55:
        raise ValueError("target_duration_seconds must be an integer from 35 to 55.")

    hook = payload.get("hook")
    ending = payload.get("ending")
    if not isinstance(hook, str) or not hook.strip():
        raise ValueError("Script hook must be a non-empty string.")
    if not isinstance(ending, str) or not ending.strip():
        raise ValueError("Script ending must be a non-empty string.")
    hook_clean = _clean_spoken_punctuation(hook)
    ending_clean = _clean_spoken_punctuation(ending)

    scenes = payload.get("scenes")
    if not isinstance(scenes, list) or not 5 <= len(scenes) <= 9:
        raise ValueError("Script must contain 5–9 sequential scenes.")

    normalized_scenes = []
    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise ValueError(f"Scene {index} must be an object.")
        narration = scene.get("narration")
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError(f"Scene {index} narration must be a non-empty string.")
        normalized_scenes.append({
            "scene_id": f"scene_{index:02d}",
            "narration": _clean_spoken_punctuation(narration),
        })

    if not normalized_scenes[0]["narration"].startswith(hook_clean):
        raise ValueError("scene_01 narration must begin with the exact hook sentence.")
    if not normalized_scenes[-1]["narration"].endswith(ending_clean):
        raise ValueError("The final scene narration must end with the exact ending sentence.")

    full_text = " ".join(scene["narration"] for scene in normalized_scenes)
    word_count = len(full_text.split())
    if not 95 <= word_count <= 145:
        raise ValueError(
            f"Total spoken word count ({word_count}) must be between 95 and 145."
        )

    for phrase in (selected_title, thumbnail_text):
        phrase_clean = re.sub(r"\s+", " ", str(phrase or "").replace("\n", " ")).strip()
        if phrase_clean and phrase_clean.casefold() in full_text.casefold():
            raise ValueError("Narration must not repeat the exact title or thumbnail phrase.")

    return {
        "title": selected_title,
        "language": "en",
        "target_duration_seconds": duration,
        "hook": hook_clean,
        "ending": ending_clean,
        "scenes": normalized_scenes,
    }

def subtitle_lines(script: dict[str, Any]) -> list[str]:
    """Flatten approved narration into hook, per-scene lines, and ending."""
    hook = script["hook"].strip()
    ending = script["ending"].strip()
    scenes = [
        str(scene.get("narration") or "").strip()
        for scene in script.get("scenes", [])
        if isinstance(scene, dict)
    ]
    if scenes and scenes[0].startswith(hook):
        scenes[0] = scenes[0][len(hook):].strip()
    if scenes and scenes[-1].endswith(ending):
        scenes[-1] = scenes[-1][:-len(ending)].strip()
    return [hook, *(line for line in scenes if line), ending]


def validate_script_against_architecture(
    payload, selected_title, story_architecture, thumbnail_text=""
):
    script = normalize(payload, selected_title, thumbnail_text)
    expected_scenes = len(story_architecture.get("beats", []))
    if len(script["scenes"]) != expected_scenes:
        raise ValueError(
            f"Narrative Writer/Content Editor scene count ({len(script['scenes'])}) "
            f"must match the Story Architect beat count ({expected_scenes})."
        )
    return script

def build_quality_reviewer_prompt(selected, script, source, revision_round=0, max_revisions=3):
    category = source.get("category_name") or "General"
    can_revise = revision_round < max_revisions
    mode = (
        f"Choose APPROVE, REVISE, or REJECT. Rewrites used: {revision_round}/{max_revisions}. "
        "Use REVISE for fixable quality problems."
        if can_revise else
        f"FINAL DECISION: all {max_revisions} rewrites have been used. Choose only APPROVE or REJECT."
    )
    return f"""You are the Quality Reviewer. Assess the script that will actually be spoken.
Title: {selected['title']}
Thumbnail text: {selected['thumbnail_text']}
Category: {category}
Selected source anchor: {json.dumps(source.get("source_anchor"), ensure_ascii=False)}
{mode}
Review:
1. Does the spoken script deliver the title and thumbnail promise without repeating either exact phrase?
2. Does scene_01 start with the exact hook and does the final scene end with the exact ending?
3. Is it 95–145 spoken words, paced naturally for a 35–55 second Short?
4. Does every scene move the story forward using concrete, conversational US English?
5. Are claims limited to what the title/context supports?\n6. Do the spoken lines avoid semicolons (;) and em dashes (—)?
Quality scoring:
- Check source anchor explicitly: unsupported events or details cap score at 60 and require correction or rejection.
- Deduct at least 25 for diary-style chronological lists without tension or payoff. Deduct at least 15 for repeated descriptive adjectives or salient content words (three or more uses), awkward fragments, or generic closing summaries. Identify the exact repeated words and weak lines. Do not penalize necessary names, function words or unavoidable subject references.
- Require a clear hook, build-up, supported climax and specific payoff. Never demand an invented twist. On the final review use REJECT instead of REVISE for any unresolved major defect.
- Deduct at least 25 points and choose REVISE if the script reads like an abstract summary, leans on literary abstractions, lacks a clear scene-to-scene progression, or is padded.
- Exact title/thumbnail phrase repetition, hook/ending mismatch, or a word count outside 95–145 are major defects; choose REVISE and score no higher than 60.
- A score of 90+ requires a natural spoken voice, clear progression, concrete language, exact hook/ending placement, and no filler.
- APPROVE only when the script is ready to record and its score is at least 70.
- REVISE means one specific edit can fix the script. REJECT only for a fundamental, unfixable failure.
Return JSON only:
{{"decision":"APPROVE|REVISE|REJECT","score":85,"reasons":["concise reason"],"revision_instructions":"specific editor instructions or empty string"}}
Script JSON:
{json.dumps(script, ensure_ascii=False)}
Spoken narration:
{" ".join(scene["narration"] for scene in script.get("scenes", []))}"""

def validate_quality_review(payload,allow_revise=True):
    decision=str(payload.get("decision","")).strip().upper()
    allowed={"APPROVE","REVISE","REJECT"} if allow_revise else {"APPROVE","REJECT"}
    if decision not in allowed:
        raise ValueError("Quality Reviewer returned an invalid decision for this review stage.")
    score=payload.get("score")
    if type(score) is not int or not 0<=score<=100:
        raise ValueError("Quality Reviewer score must be an integer from 0 to 100.")
    if decision=="APPROVE" and score<70:
        raise ValueError("APPROVE requires a Quality Reviewer score of at least 70; reassess the script and return its actual score.")
    reasons=payload.get("reasons")
    if isinstance(reasons,str):
        reasons=[reasons]
    if not isinstance(reasons,list) or not reasons or not all(isinstance(x,str) and x.strip() for x in reasons):
        raise ValueError("Quality Reviewer reasons must be a non-empty list of strings.")
    instructions=str(payload.get("revision_instructions") or "").strip()
    if decision=="REVISE" and not instructions:
        raise ValueError("Quality Reviewer must provide revision_instructions for REVISE.")
    return {"decision":decision,"score":score,"reasons":[x.strip() for x in reasons],
        "revision_instructions":instructions}

def generate(force: bool = False):
    step02_payload = load(ARENA, expected_type=list)
    selected, source = get_selected_title(step02_payload)
    del step02_payload
    if not isinstance(source.get("trend_evidence"), list):
        source = {**source, "trend_evidence": load_step01_trend_evidence(source)}

    if OUTPUT.exists():
        if not force:
            raise RuntimeError(
                "Step_03_Script_Generation.json already exists and now stores only the script. "
                "Use --force to replace it."
            )

    if force and OUTPUT.exists():
        OUTPUT.unlink()
    source["source_anchor"] = resolve_source_anchor(selected, source)
    story_architecture, _, _ = invoke_step_role(
        "story_architect",
        build_story_architect_prompt(selected, source),
        validate_story_architecture, temperature=.25, max_tokens=2200,
    )

    narrative_draft, _, _ = invoke_step_role(
        "narrative_writer",
        build_narrative_writer_prompt(selected, source, story_architecture),
        lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", "")),
        temperature=.55, max_tokens=2400,
    )

    edited_script, _, _ = invoke_step_role(
        "content_editor",
        build_content_editor_prompt(selected, narrative_draft, source=source),
        lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", "")),
        temperature=.25, max_tokens=2400,
    )

    quality_review, _, _ = invoke_step_role(
        "quality_reviewer",
        build_quality_reviewer_prompt(selected, edited_script, source, 0, 3),
        lambda payload: validate_quality_review(payload, allow_revise=True),
        temperature=.1, max_tokens=2200,
    )
    final_script = edited_script
    revision_round = 0
    revisions = []

    while quality_review["decision"] == "REVISE" and revision_round < 3:
        revision_round += 1
        print(
            f"[Step 03] Quality Reviewer requested revision {revision_round}/3: "
            f"{quality_review['revision_instructions']}",
            flush=True,
        )
        revised, _, _ = invoke_step_role(
            "content_editor",
            build_content_editor_prompt(
                selected, final_script, quality_review["revision_instructions"], revision_round, 3, source=source
            ),
            lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", "")),
            temperature=.25, max_tokens=2400,
        )
        revised_review, _, _ = invoke_step_role(
            "quality_reviewer",
            build_quality_reviewer_prompt(selected, revised, source, revision_round, 3),
            lambda payload: validate_quality_review(payload, allow_revise=revision_round < 3),
            temperature=.1, max_tokens=2200,
        )

        accepted = revised_review["score"] >= quality_review["score"] and revised_review["decision"] != "REJECT"
        revisions.append({"round": revision_round, "script": revised, "review": revised_review, "accepted": accepted})
        if accepted:
            final_script, quality_review = revised, revised_review

    approved = quality_review["decision"] == "APPROVE" and quality_review["score"] >= 70
    report = {
        "status": "approved" if approved else "rejected",
        "selected": selected, "source": source, "story_architecture": story_architecture,
        "narrative_draft": narrative_draft, "edited_script": edited_script,
        "final_script": final_script, "quality_review": quality_review,
        "word_count": sum(len(scene["narration"].split()) for scene in final_script["scenes"]),
        "revisions": revisions,
    }
    atomic_write_json(OUTPUT.with_name("Step_03_Script_Generation_report.json"), report)
    if not approved:
        raise RuntimeError(f"Quality gate failed: {quality_review['decision']} ({quality_review['score']}/100)")
    atomic_write_json(OUTPUT, subtitle_lines(final_script))

def main():
    import argparse
    parser=argparse.ArgumentParser(description="Generate a script from Step 02 title and thumbnail_text.")
    parser.add_argument("--force",action="store_true",
        help="Replace the existing script-only output file.")
    args=parser.parse_args()
    try:
        configure_run_paths()
        generate(force=args.force)
    except Exception as exc:
        print(f"[Step 03] Pipeline failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        cleanup_runtime_workspace()

if __name__=="__main__":
    main()
