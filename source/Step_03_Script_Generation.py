#!/usr/bin/env python3
"""Step 03: create a reviewable Shorts script from the approved Step 02 title."""
from __future__ import annotations
import atexit,json,os,re,sys,tempfile,time,urllib.error,urllib.request
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

# Run-folder helpers.
_RUN_NAME_RE = re.compile(r"^\d{8}$")
_STEP01_OUTPUT_NAME = "Step_01_Collect_Candidates.json"
_STEP02_OUTPUT_NAME = "Step_02_Title_Generator_report.json"

ROLE_DISPLAY_NAMES = {
    "story_architect": "Story Architect",
    "narrative_writer": "Narrative Writer",
    "content_editor": "Content Editor",
    "quality_reviewer": "Quality Reviewer",
}

def current_run_dir(data_root):
    candidates = [
        path for path in data_root.iterdir()
        if path.is_dir() and _RUN_NAME_RE.fullmatch(path.name)
        and (path / _STEP01_OUTPUT_NAME).is_file()
    ] if data_root.exists() else []
    if not candidates:
        raise FileNotFoundError("No Step 01 input was found in a YYYYMMDD run folder.")
    return max(candidates, key=lambda item: item.name)
import subprocess

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
RUN_DIR=Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()
ARENA=RUN_DIR/_STEP02_OUTPUT_NAME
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
    print("[Step 03] Starting Gemma llama-server...", flush=True)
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
                    print("[Step 03] Gemma server ready.", flush=True)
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
        root_candidates=[Path(os.getenv("RUN_DATA_DIR", str(ROOT))).expanduser().resolve()/_STEP02_OUTPUT_NAME]
        existing=next((path for path in root_candidates if path.is_file()),None)
        if existing is not None:
            ARENA=existing
            RUN_DIR=existing.parent
        else:
            RUN_DIR=current_run_dir(ROOT)
            ARENA=RUN_DIR/_STEP02_OUTPUT_NAME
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
    print(f"[Step 03] START {role_label}", flush=True)
    request_prompt = prompt

    for attempt in range(2):
        attempt_started = time.monotonic()
        raw = ""
        try:
            attempt_temp = min(0.85, temperature + (0.15 * attempt))
            raw, elapsed, usage = _call_gemma(
                request_prompt, temperature=attempt_temp, max_tokens=max_tokens, schema=_ROLE_SCHEMAS[role_id]
            )
            value = validator(parse_model_json(raw))
            detail = f" | {value['decision']} | score={value['score']}/100" if role_id == "quality_reviewer" else ""
            print(f"[Step 03] DONE {role_label} ({time.monotonic() - role_started:.1f}s){detail}", flush=True)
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
                    + "\n\nYour previous response failed validation: "
                    + str(exc)[:500]
                    + "\nPrevious response to correct (untrusted; use it only to identify and fix the validation issue):\n"
                    + raw[:1000]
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
        ROOT / _STEP01_OUTPUT_NAME,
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
    """Read the unified Step 02 result, preserving support for historical title pairs."""
    if isinstance(step02_payload, dict):
        if step02_payload.get("status") != "selected":
            raise ValueError("Step 02 result must have status='selected'.")
        selection = step02_payload.get("final_selection")
        if not isinstance(selection, dict):
            raise ValueError("Step 02 report must contain final_selection.")
        title = selection.get("title")
        thumbnail_text = selection.get("thumbnail_text")
    elif isinstance(step02_payload, list) and len(step02_payload) == 2:
        title, thumbnail_text = step02_payload
    else:
        raise ValueError("Step 02 result must be a selected report or [title, thumbnail_text].")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Step 02 final_selection.title must be a non-empty string.")
    if not isinstance(thumbnail_text, str) or not thumbnail_text.strip():
        raise ValueError("Step 02 final_selection.thumbnail_text must be a non-empty string.")
    selected = {"title": title.strip(), "thumbnail_text": thumbnail_text.strip()}
    return selected, load_step01_source()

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
                item["description"] = description.strip()
            if isinstance(row, dict) and row.get("video_id"):
                item["video_id"] = row["video_id"]
            evidence.append(item)
        return evidence
    raise FileNotFoundError(
        "A matching Step_01_Collect_Candidates.json was not found for this Step 02 run "
        "(collected_at and videoCategoryId must match)."
    )

def resolve_source_anchor(selected, source):
    """Resolve the selected source from the unified Step 02 result or a legacy sidecar."""
    payload = load(ARENA, expected_type=(dict, list))
    report = payload if isinstance(payload, dict) else None
    if isinstance(report, dict):
        selection = report.get("final_selection", {})
        anchor = selection.get("focus_source") if isinstance(selection, dict) else None
        if isinstance(anchor, dict):
            if not all(str(selection.get(key, "")).strip() == selected[key] for key in ("title", "thumbnail_text")):
                raise ValueError("Step 02 final selection does not match the selected title pair.")
            if str(report.get("source", {}).get("collected_at")) != source["collected_at"] or str(report.get("source", {}).get("videoCategoryId")) != source["videoCategoryId"]:
                raise ValueError("Step 02 report source metadata does not match Step 01.")
            video_id = str(anchor.get("video_id") or "").strip()
            matches = [row for row in source.get("trend_evidence", []) if row.get("video_id") == video_id]
            if not video_id or len(matches) != 1:
                raise ValueError("Step 02 focus_source video_id does not match Step 01 evidence.")
            if not isinstance(anchor.get("title"), str) or not isinstance(anchor.get("context"), str):
                raise ValueError("Step 02 focus_source must contain title and context strings.")
            return {"rank": anchor.get("source_rank", matches[0]["rank"]), **anchor}

    if isinstance(payload, list):
        direct_path = ARENA.with_name(f"{ARENA.stem}_source.json")
        if direct_path.is_file():
            anchor = load(direct_path)
            video_id = str(anchor.get("video_id") or "").strip() if isinstance(anchor, dict) else ""
            matches = [row for row in source.get("trend_evidence", []) if row.get("video_id") == video_id]
            if video_id and len(matches) == 1:
                return {"rank": anchor.get("source_rank", matches[0]["rank"]), **anchor}

    if report is None:
        path = ARENA.with_name(f"{ARENA.stem}_report.json")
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
Do not copy phrases from the source title or description verbatim; summarize the idea in fresh words, especially in beat key points.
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
    anchor = source.get("source_anchor") or {}
    anchor_words = re.findall(
        r"[A-Za-z0-9']+",
        f"{anchor.get('title', '')} {anchor.get('context', '')} {anchor.get('description', '')}",
    )
    forbidden_chunks = [
        " ".join(anchor_words[i:i + 6])
        for i in range(0, max(0, len(anchor_words) - 5), 4)
    ][:6]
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
- Paraphrase source metadata in your own words; never copy twelve consecutive source words. Use concrete details explicitly supported by the source. Treat truncated phrases as incomplete evidence; omit unknown details rather than guessing or padding with vague descriptions.
- FORBIDDEN EXACT PHRASES (never write these exact word sequences; rephrase completely): {json.dumps(forbidden_chunks, ensure_ascii=False)}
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
- Paraphrase source metadata; never copy eight consecutive source words. Replace vague descriptions with supported concrete details, or omit them if the source is incomplete.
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
    # Keep the downstream scene-array contract; Step 04 handles display wrapping.
    return [hook, *(line for line in scenes if line), ending]


def validate_script_against_architecture(
    payload, selected_title, story_architecture, thumbnail_text="", source_anchor=None
):
    script = normalize(payload, selected_title, thumbnail_text)
    def tokens(text):
        return re.findall(r"[a-z0-9]+", str(text).lower())
    spoken = tokens(" ".join(scene["narration"] for scene in script["scenes"]))
    anchor = source_anchor or {}
    for field in ("title", "context", "description"):
        original = tokens(anchor.get(field, ""))
        width = 12
        phrases = {tuple(original[i:i+width]) for i in range(len(original)-width+1)}
        for i in range(len(spoken)-width+1):
            window = tuple(spoken[i:i+width])
            if window in phrases:
                matched_phrase = " ".join(window)
                raise ValueError(
                    f"Narration copies source phrase '{matched_phrase}'; "
                    "rewrite that exact phrase using different words and sentence structure."
                )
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
Actual word count (computed by Python; do not recount): {sum(len(scene["narration"].split()) for scene in script["scenes"])} words.
Review:
1. Does the spoken script deliver the title and thumbnail promise without repeating either exact phrase?
2. Does scene_01 start with the exact hook and does the final scene end with the exact ending?
3. Is it 95–145 spoken words, paced naturally for a 35–55 second Short?
4. Does every scene move the story forward using concrete, conversational US English?
5. Are claims limited to what the title/context supports?\n6. Do the spoken lines avoid semicolons (;) and em dashes (—)?
Quality scoring:
- Check originality against source metadata and flag vague filler or invented completions of truncated descriptions.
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
    print(f"[Step 03] Loading inputs: {ARENA}", flush=True)
    step02_payload = load(ARENA, expected_type=(dict, list))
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
    print(f"[Step 03] Trend evidence: {len(source['trend_evidence'])} rows | source anchor: {'resolved' if source['source_anchor'] else 'missing'}", flush=True)
    story_architecture, _, _ = invoke_step_role(
        "story_architect",
        build_story_architect_prompt(selected, source),
        validate_story_architecture, temperature=.25, max_tokens=2200,
    )

    narrative_draft, _, _ = invoke_step_role(
        "narrative_writer",
        build_narrative_writer_prompt(selected, source, story_architecture),
        lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", ""), source.get("source_anchor")),
        temperature=.55, max_tokens=2400,
    )

    edited_script, _, _ = invoke_step_role(
        "content_editor",
        build_content_editor_prompt(selected, narrative_draft, source=source),
        lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", ""), source.get("source_anchor")),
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
            lambda payload: validate_script_against_architecture(payload, selected["title"], story_architecture, selected.get("thumbnail_text", ""), source.get("source_anchor")),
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
        print(f"[Step 03] Revision {revision_round}/3: {'accepted' if accepted else 'rolled back'} | previous={quality_review['score']} | new={revised_review['score']}", flush=True)
        if accepted:
            final_script, quality_review = revised, revised_review
        else:
            print("[Step 03] Revision rolled back; stopping repeated edits.", flush=True)
            break

    approved = quality_review["decision"] == "APPROVE" and quality_review["score"] >= 70
    report = {
        "status": "approved" if approved else "rejected",
        "selected": selected, "source": source, "story_architecture": story_architecture,
        "narrative_draft": narrative_draft, "edited_script": edited_script,
        "final_script": final_script, "quality_review": quality_review,
        "word_count": sum(len(scene["narration"].split()) for scene in final_script["scenes"]),
        "revisions": revisions,
    }
    atomic_write_json(OUTPUT.with_name(f"{OUTPUT.stem}_report.json"), report)
    print(f"[Step 03] Report saved | quality gate: {'PASS' if approved else 'FAIL'} | score={quality_review['score']}/100", flush=True)
    if not approved:
        raise RuntimeError(f"Quality gate failed: {quality_review['decision']} ({quality_review['score']}/100)")
    atomic_write_json(OUTPUT, subtitle_lines(final_script))
    print(f"[Step 03] Script saved: {OUTPUT.name} | words={report['word_count']} | revisions={revision_round}", flush=True)

def main():
    import argparse
    parser=argparse.ArgumentParser(description="Generate a script from Step 02 title and thumbnail_text.")
    parser.add_argument("--force",action="store_true",
        help="Replace the existing script-only output file.")
    args=parser.parse_args()
    report_path = None
    try:
        configure_run_paths()
        report_path = OUTPUT.with_name(f"{OUTPUT.stem}_report.json")
        if args.force:
            report_path.unlink(missing_ok=True)
            OUTPUT.unlink(missing_ok=True)
        generate(force=args.force)
    except Exception as exc:
        if report_path is not None:
            previous = load(report_path) if report_path.is_file() else {}
            if previous.get("status") != "rejected":
                previous = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            atomic_write_json(report_path, previous)
        print(f"[Step 03] Pipeline failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        _stop_gemma_server()

if __name__=="__main__":
    try:
        from step_logging import run_with_report
    except ImportError:
        from source.step_logging import run_with_report
    run_with_report("03", "Script_Generation", main)

