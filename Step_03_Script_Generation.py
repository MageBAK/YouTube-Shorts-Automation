#!/usr/bin/env python3
"""Step 03: create a reviewable Shorts script from the approved Step 02 title."""
from __future__ import annotations
import json,os,re,sys,tempfile,time,urllib.error,urllib.request,uuid
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

# Inlined run-folder helpers.
import re as _run_re
from datetime import datetime as _RunDateTime
from zoneinfo import ZoneInfo as _RunZoneInfo, ZoneInfoNotFoundError as _RunZoneInfoNotFoundError
_RUN_NAME_RE = _run_re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{3,})$")
_STEP01_OUTPUT_NAME = "Step_01_Collect_Candidates.json"
_LEGACY_STEP01_OUTPUT_NAME = "Step_01_YT_Most_Population.json"
def current_run_dir(data_root):
    candidates = [
        path for path in data_root.iterdir()
        if path.is_dir() and _RUN_NAME_RE.fullmatch(path.name)
        and ((path / _STEP01_OUTPUT_NAME).is_file() or (path / _LEGACY_STEP01_OUTPUT_NAME).is_file())
    ] if data_root.exists() else []
    if not candidates:
        raise FileNotFoundError("No Step 01 input was found in data/YYYY-MM-DD_NNN.")
    return max(candidates, key=lambda item: (item.name[:10], int(item.name.rsplit("_", 1)[1])))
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
        and role in (item.get("eligible_roles") or [])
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
RUN_DIR=ROOT
ARENA=ROOT/STEP02_OUTPUT_NAMES[0]
OUTPUT=ROOT/"Step_03_Script.json"

def configure_run_paths():
    global RUN_DIR, ARENA, OUTPUT
    input_override=os.getenv("STEP03_INPUT_PATH","").strip()
    if input_override:
        ARENA=Path(input_override).expanduser().resolve()
        RUN_DIR=ARENA.parent
    else:
        root_candidates=[ROOT/name for name in STEP02_OUTPUT_NAMES]
        existing=next((path for path in root_candidates if path.is_file()),None)
        if existing is not None:
            ARENA=existing
            RUN_DIR=ROOT
        else:
            RUN_DIR=current_run_dir(ROOT/"data")
            ARENA=next((RUN_DIR/name for name in STEP02_OUTPUT_NAMES if (RUN_DIR/name).is_file()),RUN_DIR/STEP02_OUTPUT_NAMES[0])
    output_override=os.getenv("STEP03_OUTPUT_PATH","").strip()
    OUTPUT=Path(output_override).expanduser().resolve() if output_override else RUN_DIR/"Step_03_Script.json"
    if not ARENA.is_file():
        raise FileNotFoundError(f"Step 02 pipeline JSON was not found: {ARENA}")
def timestamp():return datetime.now(timezone.utc).isoformat(timespec="seconds")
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
def load(path):
    if not path.is_file():raise FileNotFoundError(f"Required file not found: {path.relative_to(ROOT)}")
    value=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value,dict):raise ValueError(f"Expected JSON object in {path.name}")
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
    if not isinstance(roles,dict) or set(roles)!={"script_architect","script_writer","ai_editor","ai_judge"}:
        raise ValueError("Step 03 must define exactly the four script AI roles.")
    for role_name,role in roles.items():
        api_candidates=role.get("api_candidates") if isinstance(role,dict) else None
        import_fallbacks=role.get("import_fallbacks") if isinstance(role,dict) else None
        if not isinstance(api_candidates,list) or len(api_candidates)<1:
            raise ValueError(f"roles.{role_name}.api_candidates must contain at least one API model; no upper limit applies.")
        if not isinstance(import_fallbacks,list):
            raise ValueError(f"roles.{role_name}.import_fallbacks must be a list.")
        for model in api_candidates:
            _validate_catalog_entry(model,"API")
            if _api_execution_tier(model) not in {0,1}:
                raise ValueError(f"API route is not classifiable into the direct or intermediary tier: {model.get('provider')} / {model.get('model_id')}")
            if str(model.get("access_type","")).upper()!="API" or model.get("protocol") not in {
                "google_generate_content","openai_chat_completions","cohere_chat_v2"
            }:
                raise ValueError(f"Unsupported API model protocol for {role_name}: {model.get('model_id')}")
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
        for role_name,role in roles.items():
            unknown=set(role.get("import_fallbacks",[]))-known_import_ids
            if unknown:
                raise ValueError(f"roles.{role_name} references unknown Import fallbacks: {sorted(unknown)}")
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

def get_role_models(role_selection,arena,role_name,excluded_manufacturers=()):
    roles=role_selection.get("roles")
    role=roles.get(role_name) if isinstance(roles,dict) else None
    if not isinstance(role,dict):
        raise ValueError(f"Step 03 role selection is missing roles.{role_name}.")
    excluded={str(x).strip().casefold() for x in excluded_manufacturers if str(x).strip()}
    result=[];seen=set()
    api_candidates=sorted(enumerate(role.get("api_candidates",[])),key=lambda pair:(_api_execution_tier(pair[1]),pair[0]))
    for _,model in api_candidates:
        origin=str(model.get("model_origin") or model.get("manufacturer","")).strip().casefold()
        signature=model_signature(model)
        if origin and origin not in excluded and signature not in seen:
            result.append(model);seen.add(signature)
    if role.get("import_fallbacks") and role_selection.get("_import_runtime_ready"):
        allowed=set(role.get("import_fallbacks",[]))
        local=ordered_import_candidates(
            role_selection.get("_import_candidates",[]),
            role_name,
            set(role_selection.get("_validated_import_manifest_ids",[])),
        )
        for model in local:
            origin=str(model.get("model_origin") or model.get("manufacturer","")).strip().casefold()
            signature=model_signature(model)
            if model.get("runtime_manifest_id") in allowed and origin and origin not in excluded and signature not in seen:
                result.append(model);seen.add(signature)
    if not result:
        raise RuntimeError(f"No eligible API or validated Import model remains for roles.{role_name} after manufacturer separation.")
    return result

def invoke_role(role_selection,arena,role_name,prompt,validator,excluded_manufacturers=(),temperature=.35,max_tokens=1800):
    candidates=get_role_models(role_selection,arena,role_name,excluded_manufacturers)
    failures=[]
    for model in candidates:
        try:
            retry_prompt=prompt
            for attempt in range(2):
                raw,elapsed,usage=invoke(model,retry_prompt,temperature=temperature,max_tokens=max_tokens)
                try:
                    value=validator(parse_model_json(raw))
                except ValueError as exc:
                    if attempt==0:
                        retry_prompt=(
                            prompt
                            + "\n\nYour previous response failed JSON/schema validation: "
                            + str(exc)[:500]
                            + "\nReturn corrected valid JSON only and follow every schema constraint exactly."
                        )
                        continue
                    raise
                chosen={key:item for key,item in model.items() if not key.startswith("_")}
                chosen.update({"duration_ms":elapsed,"usage":usage})
                return value,chosen,failures
        except Exception as exc:
            failures.append({"provider":model.get("provider"),"model_id":model.get("model_id"),
                "manufacturer":model.get("manufacturer"),"model_origin":model.get("model_origin"),
                "access_type":model.get("access_type"),
                "error":f"{type(exc).__name__}: {str(exc)[:500]}"})
    raise RuntimeError(f"All configured {role_name} models failed: "+json.dumps(failures,ensure_ascii=False))

def parse_model_json(raw):
    fence=chr(96)*3;raw=re.sub(r"^"+re.escape(fence)+r"(?:json)?\s*","",raw.strip(),flags=re.I);raw=re.sub(r"\s*"+re.escape(fence)+r"$","",raw)
    try:value=json.loads(raw)
    except json.JSONDecodeError:
        a,b=raw.find("{"),raw.rfind("}")
        if a<0 or b<=a:raise ValueError("Model response did not contain JSON")
        value=json.loads(raw[a:b+1])
    if not isinstance(value,dict):raise ValueError("Model response must be an object")
    return value
def _valid_approval_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def get_selected_title(arena):
    if not isinstance(arena, dict) or arena.get("schema_version") != 2:
        raise ValueError("Shorts_Title_Pipeline.json must use the v3.4 title-pipeline schema.")
    if arena.get("status") != "awaiting_manual_review":
        raise ValueError("Step 02 must finish with finalists awaiting manual approval.")

    approval = arena.get("approval")
    if not isinstance(approval, dict) or approval.get("status") != "approved":
        raise ValueError("Step 02 requires an explicit human title approval.")
    if approval.get("approval_method") != "manual":
        raise ValueError("Step 03 accepts manual title approval only.")
    if arena.get("ai_final_selection") not in (None, {}):
        raise ValueError("Step 02 must not contain an AI-selected final-winner record.")

    candidates = arena.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Shorts_Title_Pipeline.json candidates must be a list.")

    validated_options = {}
    final_candidates = arena.get("final_candidates")
    if isinstance(final_candidates, list) and final_candidates:
        if len(final_candidates) > 5:
            raise ValueError("Step 02 may provide no more than five final candidates.")
        for option in final_candidates:
            if not isinstance(option, dict) or not isinstance(option.get("candidate_id"), str):
                raise ValueError("Each final candidate must contain a candidate_id.")
            candidate_id = option["candidate_id"]
            if candidate_id in validated_options:
                raise ValueError("Step 02 final_candidates contains duplicate candidate IDs.")
            matches = [
                row for row in candidates
                if isinstance(row, dict) and row.get("candidate_id") == candidate_id
            ]
            if len(matches) != 1:
                raise ValueError(f"Final candidate {candidate_id} must match exactly one source candidate.")
            candidate = matches[0]
            title_type = candidate.get("type")
            if title_type not in {"direct", "curiosity"} or option.get("type") != title_type:
                raise ValueError(f"Final candidate {candidate_id} has an invalid title type.")
            title = option.get("title")
            if not isinstance(title, str) or not title.strip() or candidate.get("title") != title:
                raise ValueError(f"Final candidate {candidate_id} does not match its source title.")
            evaluation = candidate.get("evaluation")
            scores = evaluation.get("scores") if isinstance(evaluation, dict) else None
            if not isinstance(scores, dict) or type(scores.get("total")) is not int or scores["total"] != option.get("score"):
                raise ValueError(f"Final candidate {candidate_id} score does not match its evaluation.")
            if evaluation.get("semantic_duplicate") is True:
                raise ValueError(f"Final candidate {candidate_id} is marked as a semantic duplicate.")
            status = option.get("status")
            if status not in {"locked", "human_review_required"}:
                raise ValueError(f"Final candidate {candidate_id} is not eligible for human review.")
            gates = evaluation.get("hard_gates")
            thumbnail_gate = candidate.get("thumbnail_gate")
            thumbnail_status = thumbnail_gate.get("status") if isinstance(thumbnail_gate, dict) else None
            if not isinstance(gates, dict):
                raise ValueError(f"Final candidate {candidate_id} is missing Hard Gate results.")
            if status == "locked":
                if (
                    scores["total"] < 85
                    or evaluation.get("passed_hard_gates") is not True
                    or thumbnail_status != "pass"
                ):
                    raise ValueError(f"Locked candidate {candidate_id} does not satisfy the 85-point full-gate criteria.")
            else:
                if scores["total"] < 75:
                    raise ValueError(f"Human-review candidate {candidate_id} is below 75 points.")
                queue = arena.get("human_review_queue")
                queue_matches = [
                    item for item in queue if isinstance(item, dict)
                    and item.get("candidate_id") == candidate_id
                    and item.get("type") == title_type
                ] if isinstance(queue, list) else []
                if len(queue_matches) != 1:
                    raise ValueError(f"Human-review candidate {candidate_id} is missing its unique review-queue record.")
                queue_item = queue_matches[0]
                if queue_item.get("title") != title or queue_item.get("score") != scores["total"]:
                    raise ValueError(f"Human-review candidate {candidate_id} queue record does not match.")
            pending = [
                gate for gate in ("content_alignment", "thumbnail_non_overlap")
                if gates.get(gate) == "pending"
            ]
            if option.get("pending_gates", []) != pending:
                raise ValueError(f"Final candidate {candidate_id} pending_gates do not match its Hard Gates.")
            validated_options[candidate_id] = (option, candidate, evaluation, title_type)
    else:
        # Backward compatibility for existing Step 02 records containing only Direct/Curiosity options.
        final_selection = arena.get("final_selection")
        if not isinstance(final_selection, dict):
            raise ValueError("Step 02 final_selection must contain Direct and Curiosity options.")
        for title_type in ("direct", "curiosity"):
            option = final_selection.get(title_type)
            if not isinstance(option, dict) or not isinstance(option.get("candidate_id"), str):
                raise ValueError(f"Step 02 must provide one final {title_type} candidate.")
            candidate_id = option["candidate_id"]
            matches = [
                row for row in candidates
                if isinstance(row, dict) and row.get("candidate_id") == candidate_id
            ]
            if len(matches) != 1:
                raise ValueError(f"Final {title_type} option must match exactly one source candidate.")
            candidate = matches[0]
            title = option.get("title")
            if candidate.get("type") != title_type or candidate.get("title") != title:
                raise ValueError(f"Final {title_type} option does not match its source candidate.")
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"Final {title_type} title is empty.")
            evaluation = candidate.get("evaluation")
            scores = evaluation.get("scores") if isinstance(evaluation, dict) else None
            if not isinstance(scores, dict) or type(scores.get("total")) is not int or scores["total"] != option.get("score"):
                raise ValueError(f"Final {title_type} score does not match its evaluation.")
            if evaluation.get("semantic_duplicate") is True:
                raise ValueError(f"Final {title_type} option is marked as a semantic duplicate.")
            if option.get("status") not in {"locked", "human_review_required"}:
                raise ValueError(f"Final {title_type} option is not eligible for human review.")
            if option["status"] == "locked":
                thumbnail_gate = candidate.get("thumbnail_gate")
                thumbnail_status = thumbnail_gate.get("status") if isinstance(thumbnail_gate, dict) else None
                if scores["total"] < 85 or evaluation.get("passed_hard_gates") is not True or thumbnail_status != "pass":
                    raise ValueError(f"Locked {title_type} option does not satisfy the 85-point full-gate criteria.")
            else:
                if scores["total"] < 75:
                    raise ValueError(f"Human-review {title_type} option is below 75 points.")
                queue = arena.get("human_review_queue")
                queue_matches = [
                    item for item in queue if isinstance(item, dict)
                    and item.get("candidate_id") == candidate_id and item.get("type") == title_type
                ] if isinstance(queue, list) else []
                if len(queue_matches) != 1:
                    raise ValueError(f"Human-review {title_type} option is missing its unique review-queue record.")
                queue_item = queue_matches[0]
                if queue_item.get("title") != title or queue_item.get("score") != scores["total"]:
                    raise ValueError(f"Human-review {title_type} queue record does not match its candidate.")
            validated_options[candidate_id] = (option, candidate, evaluation, title_type)

    selected_id = approval.get("selected_title_id")
    kind = approval.get("selected_title_type")
    if not isinstance(selected_id, str) or not selected_id.strip():
        raise ValueError("Manual approval must identify a final candidate by candidate ID.")
    if selected_id not in validated_options:
        raise ValueError("Manual approval candidate ID is not present in the validated finalist list.")
    selected, candidate, evaluation, selected_type = validated_options[selected_id]
    if kind != selected_type:
        raise ValueError("Manual approval title type does not match the selected candidate.")

    gates = evaluation.get("hard_gates")
    if not isinstance(gates, dict):
        raise ValueError("Selected title is missing validated Hard Gate results.")
    content_alignment = gates.get("content_alignment")
    if content_alignment not in {"pass", "pending"}:
        raise ValueError("Selected title has a failed or invalid Content Alignment Hard Gate.")
    if gates.get("expectation_matching") != "pass":
        raise ValueError("Selected title did not pass the required Expectation Matching Hard Gate.")
    thumbnail_gate = candidate.get("thumbnail_gate")
    thumbnail_status = thumbnail_gate.get("status") if isinstance(thumbnail_gate, dict) else None
    if thumbnail_status not in {"pass", "pending"} or gates.get("thumbnail_non_overlap") != thumbnail_status:
        raise ValueError("Selected title has an invalid or inconsistent thumbnail Hard Gate.")

    pending_gates = [
        gate for gate in ("content_alignment", "thumbnail_non_overlap")
        if gates.get(gate) == "pending"
    ]
    if approval.get("pending_gates") != pending_gates:
        raise ValueError("Approval pending_gates does not match the selected candidate's actual Hard Gates.")
    if selected.get("pending_gates") is not None and selected.get("pending_gates") != pending_gates:
        raise ValueError("Final selection pending_gates does not match the selected candidate.")
    if not _valid_approval_timestamp(approval.get("approved_at")):
        raise ValueError("Manual title approval is missing a valid approved_at timestamp.")
    if not _valid_approval_timestamp(approval.get("reviewed_at")):
        raise ValueError("Manual title approval is missing a valid reviewed_at timestamp.")
    reviewer_note = approval.get("reviewer_note")
    if not isinstance(reviewer_note, str) or not reviewer_note.strip():
        raise ValueError("Manual title approval requires a non-empty reviewer_note.")
    if "content_alignment" in pending_gates and not any(word in reviewer_note.casefold() for word in ("content", "script", "source", "evidence", "대본", "내용", "근거", "자료")):
        raise ValueError("Reviewer note must record the pending Content Alignment check.")
    if "thumbnail_non_overlap" in pending_gates and not any(word in reviewer_note.casefold() for word in ("thumbnail", "썸네일")):
        raise ValueError("Reviewer note must record the pending thumbnail non-overlap check.")

    source = arena.get("source")
    if not isinstance(source, dict):
        raise ValueError("Shorts_Title_Pipeline.json is missing its trend source metadata.")
    return {
        "candidate_id": selected_id,
        "title_type": selected_type,
        "title": selected["title"].strip(),
        "thumbnail_text": str(selected.get("thumbnail_text") or candidate.get("thumbnail_text") or "").strip(),
        "score": selected["score"],
        "approval_method": "manual",
        "winner_reason": "",
        "creative_advantage": "",
        "pending_gates": pending_gates,
    }, source


def build_architect_prompt(arena,selected,source):
    category=source.get("category_name") or "General"
    trend_evidence=source.get("trend_evidence",[])
    trend_examples=[
        {"title":str(item.get("title",""))[:180],"description":str(item.get("description",""))[:300]}
        for item in trend_evidence if isinstance(item,dict) and item.get("title")
    ][:8]
    return f"""You are the Script Architect. Design the story blueprint; do NOT write the finished narration.
Approved title (preserve exactly): {selected['title']}
Approved thumbnail text (support its promise; do not simply repeat it): {selected.get('thumbnail_text') or "(not supplied)"}
Title type: {selected['title_type']}
Category: {category}
Step 02 run ID: {arena.get('run_id','unknown')}
Unresolved evidence gates: {json.dumps(selected.get('pending_gates',[]),ensure_ascii=False)}
Step 01 trend title/description examples are inspiration only, never facts about the target video:
{json.dumps(trend_examples,ensure_ascii=False)}
Create a coherent 5–9 beat structure for a 35–55 second YouTube Short.
Each beat must state its narrative purpose and the key information the Writer should communicate.
Plan a strong opening, logical development, and satisfying payoff.
Do not invent facts, statistics, quotations, sources, or details absent from the title/context.
The Writer will convert each beat into spoken narration. Do not write dialogue or full narration.
Return ONLY JSON:
{{"story_angle":"...","core_promise":"...","audience_takeaway":"...","beats":[{{"beat_id":"beat_01","purpose":"...","key_point":"..."}}],"fact_safety_notes":["..."]}}"""


def validate_architecture(payload):
    beats=payload.get("beats")
    if not isinstance(beats,list) or not 5<=len(beats)<=9:
        raise ValueError("Script Architect must return 5–9 sequential beats.")
    result={}
    for field in ("story_angle","core_promise","audience_takeaway"):
        value=payload.get(field)
        if not isinstance(value,str) or not value.strip():
            raise ValueError(f"Script Architect {field} must be a non-empty string.")
        result[field]=value.strip()
    normalized=[]
    for index,beat in enumerate(beats,1):
        if not isinstance(beat,dict):
            raise ValueError(f"Architect beat {index} must be an object.")
        purpose=str(beat.get("purpose","")).strip()
        key_point=str(beat.get("key_point","")).strip()
        if not purpose or not key_point:
            raise ValueError(f"Architect beat {index} requires purpose and key_point.")
        normalized.append({"beat_id":f"beat_{index:02d}","purpose":purpose,"key_point":key_point})
    notes=payload.get("fact_safety_notes",[])
    if isinstance(notes,str):
        notes=[notes]
    if not isinstance(notes,list) or not all(isinstance(x,str) and x.strip() for x in notes):
        raise ValueError("Architect fact_safety_notes must be a list of non-empty strings.")
    result["beats"]=normalized
    result["fact_safety_notes"]=[x.strip() for x in notes]
    return result


def build_writer_prompt(arena,selected,source,architecture):
    category=source.get("category_name") or "General"
    trend_evidence=source.get("trend_evidence",[])
    trend_examples=[
        {"title":str(item.get("title",""))[:180],"description":str(item.get("description",""))[:300]}
        for item in trend_evidence if isinstance(item,dict) and item.get("title")
    ][:8]
    return f"""You are the Script Writer. Write the spoken script using the approved Architect blueprint.
Approved title (preserve exactly): {selected['title']}
Approved thumbnail text (support its promise; do not simply repeat it): {selected.get('thumbnail_text') or "(not supplied)"}
Title type: {selected['title_type']}
Category: {category}
Step 02 run ID: {arena.get('run_id','unknown')}
Architect blueprint:
{json.dumps(architecture,ensure_ascii=False)}
Requirements:
- Write natural, engaging English for a general US audience.
- Target 35–55 seconds, roughly 85–130 spoken words.
- Fulfil the approved title and thumbnail promise without changing either.
- Step 01 trend title/description examples are inspiration only, never facts about this target video:
{json.dumps(trend_examples,ensure_ascii=False)}
- Do not invent facts to make a trend example appear to describe this video.
- Follow the Architect beats in order; each beat should become one sequential scene.
- Use a strong spoken hook, coherent development, and a satisfying payoff.
- Do not invent statistics, quotations, sources, or specific factual claims.
- Divide the spoken narration into 5–9 sequential scenes.
- Joining scene narration with spaces must form the complete narration in order.
- This step is script-only. Do not create visual prompts, image directions, shot lists, subtitles, captions, audio, music, or editing instructions.
Return ONLY JSON:
{{"title":{json.dumps(selected['title'])},"language":"en","target_duration_seconds":45,
"hook":"opening spoken sentence","ending":"final spoken sentence",
"scenes":[{{"scene_id":"scene_01","narration":"..."}}]}}"""


def build_editor_prompt(selected,script,revision_feedback=None,revision_round=0,max_revisions=3):
    revision = (
        f"Revision round {revision_round} of {max_revisions}. Apply the Judge feedback precisely: {revision_feedback}\n"
        if revision_feedback else
        "Perform the first editorial pass. Improve clarity, spoken rhythm, pacing, and naturalness.\n"
    )
    return f"""You are the AI Script Editor.
Edit ONLY the spoken script. Do not add visual, image, subtitle, voice, music, sound-effect, or video-editing directions.
Approved title (preserve exactly): {selected['title']}
Approved thumbnail text (support its promise): {selected.get('thumbnail_text') or "(not supplied)"}
{revision}
Keep the Architect's story structure and both approved promises, factual restraint, and 35–55 second target. Keep 5–9 sequential scenes.
Return the complete revised script in the same JSON schema:
{json.dumps(script,ensure_ascii=False)}
Return ONLY JSON with title, language, target_duration_seconds, hook, ending, and scenes containing only scene_id and narration."""


def build_judge_prompt(selected,script,source,revision_count=0,max_revisions=3):
    category=source.get("category_name") or "General"
    can_revise=revision_count<max_revisions
    mode=(f"Choose APPROVE, REVISE, or REJECT. Rewrites already used: {revision_count}/{max_revisions}. REVISE only when another rewrite is available."
          if can_revise else
          f"FINAL DECISION: all {max_revisions} rewrites have been used. Choose only APPROVE or REJECT.")
    return f"""You are the independent AI Script Alignment Judge.
Evaluate ONLY the script text. Do not evaluate images, visual prompts, subtitles, TTS, voice, music, SFX, or editing.
Approved title: {selected['title']}
Approved thumbnail text: {selected.get('thumbnail_text') or "(not supplied)"}
Category: {category}
Step 02 unresolved evidence gates: {json.dumps(selected.get('pending_gates',[]))}
{mode}
Judge these dimensions:
1. Does the script fulfil the promises of the approved title and thumbnail text?
2. Is the story coherent, complete, and engaging when spoken?
3. Is the narration natural and paced for a 35–55 second Short?
4. Are factual claims appropriately restrained and supported by the supplied context? Trend titles are inspiration only, not evidence.
Decision meanings:
- APPROVE: ready for Step 04; the script must earn a score of at least 70.
- REVISE: one specific editorial revision is necessary and likely to fix the script; only allowed while rewrites remain.
- REJECT: the script fundamentally fails the title promise or has a serious unresolved content problem.
Score requirements:
- Independently evaluate the script and assign its actual integer score from 0 to 100.
- An APPROVE decision with a score below 70 is invalid.
Return JSON only:
{{"decision":"APPROVE|REVISE|REJECT","score":85,"reasons":["concise reason"],"revision_instructions":"specific editor instructions or empty string"}}
Script:
{json.dumps(script,ensure_ascii=False)}"""


def normalize(payload,approved_title):
    scenes=payload.get("scenes")
    if not isinstance(scenes,list) or not 5<=len(scenes)<=9:
        raise ValueError("Script must contain 5–9 scenes.")
    narration_parts=[];normalized=[]
    for i,scene in enumerate(scenes,1):
        if not isinstance(scene,dict):
            raise ValueError(f"Scene {i} is not an object.")
        narration=re.sub(r"\s+"," ",str(scene.get("narration","")).strip())
        if not narration:
            raise ValueError(f"Scene {i} has empty narration.")
        narration_parts.append(narration)
        normalized.append({"scene_id":f"scene_{i:02d}","narration":narration})
    full=" ".join(narration_parts)
    # First/last scene narration are authoritative for hook and ending metadata.
    hook=normalized[0]["narration"]
    ending=normalized[-1]["narration"]
    words=len(full.split())
    if not 70<=words<=150:
        raise ValueError(f"Narration must contain 70–150 words; received {words}.")
    try:
        duration=int(payload.get("target_duration_seconds",45))
    except (TypeError,ValueError):
        duration=45
    return {"title":approved_title,"language":"en","target_duration_seconds":max(20,min(60,duration)),
        "hook":hook,"ending":ending,"narration":full,"word_count":words,"scenes":normalized}

def validate_architecture_aligned_script(payload,approved_title,architecture):
    script=normalize(payload,approved_title)
    expected_scenes=len(architecture.get("beats",[]))
    if len(script["scenes"])!=expected_scenes:
        raise ValueError(
            f"Writer/Editor scene count ({len(script['scenes'])}) must match the Architect beat count ({expected_scenes})."
        )
    return script


def validate_judge(payload,allow_revise=True):
    decision=str(payload.get("decision","")).strip().upper()
    allowed={"APPROVE","REVISE","REJECT"} if allow_revise else {"APPROVE","REJECT"}
    if decision not in allowed:
        raise ValueError("Judge returned an invalid decision for this review stage.")
    score=payload.get("score")
    if type(score) is not int or not 0<=score<=100:
        raise ValueError("Judge score must be an integer from 0 to 100.")
    if decision=="APPROVE" and score<70:
        raise ValueError("APPROVE requires a Judge score of at least 70; reassess the script and return its actual score.")
    reasons=payload.get("reasons")
    if isinstance(reasons,str):
        reasons=[reasons]
    if not isinstance(reasons,list) or not all(isinstance(x,str) and x.strip() for x in reasons):
        raise ValueError("Judge reasons must be a non-empty list of strings.")
    instructions=str(payload.get("revision_instructions") or "").strip()
    if decision=="REVISE" and not instructions:
        raise ValueError("Judge must provide revision_instructions for REVISE.")
    return {"decision":decision,"score":score,"reasons":[x.strip() for x in reasons],
        "revision_instructions":instructions}

def script_job_identity(selected, source):
    title_identity = re.sub(r"\s+", " ", selected["title"]).strip().casefold()
    thumbnail_identity = re.sub(r"\s+", " ", selected.get("thumbnail_text") or "").strip().casefold()
    return {
        "category_id": str(source.get("category_id") or source.get("videoCategoryId") or ""),
        "source_checkpoint": str(source.get("collected_at") or ""),
        "selected_title_id": selected["candidate_id"],
        "selected_title_identity": title_identity,
        "selected_thumbnail_identity": thumbnail_identity,
    }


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
            if not isinstance(row, list) or len(row) != 2:
                continue
            title, description = row
            if not isinstance(title, str) or not title.strip():
                continue
            item = {"rank": rank, "title": re.sub(r"\\s+", " ", title).strip()}
            if isinstance(description, str) and description.strip():
                item["description"] = description.strip()[:500]
            evidence.append(item)
        return evidence
    raise FileNotFoundError(
        "A matching Step_01_Collect_Candidates.json was not found for this Step 02 run "
        "(collected_at and videoCategoryId must match)."
    )


def generate(force: bool = False):
    role_selection,arena=load_role_selection(),load(ARENA)
    selected,source=get_selected_title(arena)
    if not isinstance(source.get("trend_evidence"), list):
        source = {**source, "trend_evidence": load_step01_trend_evidence(source)}
    job_identity=script_job_identity(selected,source)
    if not job_identity["category_id"] or not job_identity["source_checkpoint"]:
        raise ValueError("Step 02 source must include category_id and collected_at to establish a safe Script.json job identity.")
    if OUTPUT.exists():
        if force:
            print("FORCE: replacing the existing Step_03_Script.json after explicit manual confirmation.")
        else:
            existing = load(OUTPUT)
            existing_identity = existing.get("source", {}).get("job_identity")
            if existing_identity != job_identity:
                raise RuntimeError(
                    "Existing Step_03_Script.json belongs to a different Step 02 job. "
                    "Preserve the existing review artifact; use --force only for an intentional replacement."
                )
            print("Refreshing the existing Step_03_Script.json for the same approved Step 02 job.")

    failures={"architect":[],"writer":[],"editor":[],"judge":[]}
    architecture,architect_model,architect_failures=invoke_role(
        role_selection,arena,"script_architect",build_architect_prompt(arena,selected,source),
        validate_architecture,temperature=.25,max_tokens=2200)
    failures["architect"].extend(architect_failures)

    writer_raw,writer_model,writer_failures=invoke_role(
        role_selection,arena,"script_writer",build_writer_prompt(arena,selected,source,architecture),
        lambda payload: validate_architecture_aligned_script(payload,selected["title"],architecture),
        temperature=.55,max_tokens=2400)
    failures["writer"].extend(writer_failures)

    edited,editor_model,editor_failures=invoke_role(
        role_selection,arena,"ai_editor",build_editor_prompt(selected,writer_raw),
        lambda payload: validate_architecture_aligned_script(payload,selected["title"],architecture),
        temperature=.25,max_tokens=2400)
    failures["editor"].extend(editor_failures)
    initial_editor_model=editor_model
    revision_editor_models=[]
    first_judge,judge_model,judge_failures=invoke_role(
        role_selection,arena,"ai_judge",build_judge_prompt(selected,edited,source,0,3),
        lambda payload: validate_judge(payload,allow_revise=True),temperature=.1,max_tokens=2200,
        excluded_manufacturers=(editor_model.get("model_origin") or editor_model.get("manufacturer",""),))
    failures["judge"].extend(judge_failures)
    judge_history=[first_judge]
    final_script=edited
    final_judge=first_judge
    revision_count=0

    while final_judge["decision"]=="REVISE" and revision_count<3:
        revision_count+=1
        revised,revision_editor_model,editor_failures=invoke_role(
            role_selection,arena,"ai_editor",
            build_editor_prompt(selected,final_script,final_judge["revision_instructions"],revision_count,3),
            lambda payload: validate_architecture_aligned_script(payload,selected["title"],architecture),
            temperature=.25,max_tokens=2400)
        failures["editor"].extend(editor_failures)
        revision_editor_models.append(revision_editor_model)
        final_script=revised
        final_judge,judge_model,judge_failures=invoke_role(
            role_selection,arena,"ai_judge",
            build_judge_prompt(selected,final_script,source,revision_count,3),
            lambda payload: validate_judge(payload,allow_revise=revision_count<3),
            temperature=.1,max_tokens=2200,
            excluded_manufacturers=(revision_editor_model.get("model_origin") or revision_editor_model.get("manufacturer",""),))
        failures["judge"].extend(judge_failures)
        judge_history.append(final_judge)

    decision=final_judge["decision"]
    approved=decision=="APPROVE"
    output={"schema_version":3,"script_id":str(uuid.uuid4()),"created_at":timestamp(),
        "status":"approved" if approved else "awaiting_manual_review",
        "source":{"arena_file":str(ARENA.relative_to(ROOT)),"arena_run_id":arena.get("run_id"),
            "arena_category":source.get("category_name"),"category_id":source.get("category_id"),
            "source_checkpoint_collected_at":source.get("collected_at"),"region_code":source.get("region_code"),
            "job_identity":job_identity,"selected_title_id":selected["candidate_id"],
            "selected_title_type":selected["title_type"],"selected_title_score":selected.get("score"),
            "selected_thumbnail_text":selected.get("thumbnail_text") or None,
            "approval_method":selected.get("approval_method"),"winner_reason":selected.get("winner_reason"),
            "creative_advantage":selected.get("creative_advantage"),"unresolved_gates":selected.get("pending_gates",[])},
        "architecture":architecture,"script":final_script,
        "generation":{"pipeline":"Script Architect -> Script Writer -> Python Rule Engine -> AI Script Editor <-> AI Alignment Judge",
            "scope":"script_only","max_rewrite_rounds":3,
            "architect":{"role":"script_architect","selected_model":architect_model,"runs_once":True},
            "writer":{"role":"script_writer","selected_model":writer_model},
            "editor":{"role":"ai_editor","initial_model":initial_editor_model,
                "revision_models":revision_editor_models,"revision_count":revision_count},
            "judge":{"role":"ai_judge","selected_model":judge_model},"failed_candidates":failures},
        "judge":{"decision":decision,"score":final_judge["score"],"reasons":final_judge["reasons"],
            "revision_instructions":final_judge["revision_instructions"],"history":judge_history,
            "revision_count":revision_count,"max_rewrite_rounds":3},
        "approval":{"status":"approved" if approved else "pending",
            "reviewed_at":timestamp() if approved else None,
            "reviewer_note":"AI Alignment Judge approved the script." if approved else "AI Alignment Judge did not approve the script; manual review is required.",
            "approval_method":"ai_judge_auto" if approved else None},
        "instructions":"This Step 03 artifact contains script narration only. Step 04 may proceed only when status and approval.status are both approved."}
    atomic_write_json(OUTPUT,output)
    print(f"Judge decision: {decision} ({final_judge['score']}/100); rewrites: {revision_count}/3; saved {OUTPUT.relative_to(ROOT)}.")


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Generate a reviewable script from the approved Step 02 title.")
    parser.add_argument("--force",action="store_true",
        help="Replace an existing script artifact belonging to a different Step 02 job.")
    args=parser.parse_args()
    try:
        configure_run_paths()
        generate(force=args.force)
    finally:
        cleanup_runtime_workspace()

if __name__=="__main__":
    main()
