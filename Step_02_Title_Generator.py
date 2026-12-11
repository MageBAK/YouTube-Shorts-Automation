#!/usr/bin/env python3
"""Step 02: Shorts title pipeline using one Gemma-4-E4B-it model and one Judge evaluation."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable



# Input discovery supports the Step 01 sample at repository root and legacy dated data runs.
_RUN_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{3,})$")
_STEP01_OUTPUT_NAME = "Step_01_Collect_Candidates.json"
_LEGACY_STEP01_OUTPUT_NAME = "Step_01_YT_Most_Population.json"
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_LENGTH_TOKEN_RE = re.compile(r"[$€£¥]?\w+(?:[.,]\d+)?(?:[+#%]+)?", re.UNICODE)
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_THUMBNAIL_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?")
_JSON_FENCE_OPEN_RE = re.compile(r"^\x60{3}(?:json)?\s*", re.IGNORECASE)
_JSON_FENCE_CLOSE_RE = re.compile(r"\s*\x60{3}$")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_GITHUB_OUTPUT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
def current_run_dir(data_root):
    candidates = [
        path for path in data_root.iterdir()
        if path.is_dir() and _RUN_NAME_RE.fullmatch(path.name)
        and ((path / _STEP01_OUTPUT_NAME).is_file() or (path / _LEGACY_STEP01_OUTPUT_NAME).is_file())
    ] if data_root.exists() else []
    if not candidates:
        raise FileNotFoundError("No Step 01 input JSON was found. Place Step_01_Collect_Candidates.json beside this script, or in a dated data/YYYY-MM-DD_NNN run folder.")
    return max(candidates, key=lambda item: (item.name[:10], int(item.name.rsplit("_", 1)[1])))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import atexit
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen





# --- Single-model Gemma runtime ---
_GEMMA_MODEL_ID = "gemma-4-e4b-it"
_GEMMA_BASE_URL = ""
_GEMMA_PROCESS: subprocess.Popen | None = None
_GEMMA_LOCK = threading.RLock()


# Fixed Step 02 model source.
_GEMMA_MODEL_FILE = "google_gemma-4-E4B-it-Q4_K_M.gguf"
_GEMMA_MODEL_AUTHOR = "bartowski"
_GEMMA_MODEL_REPOSITORY = "google_gemma-4-E4B-it-GGUF"


def _gemma_model_entry() -> tuple[str, str, str]:
    return (_GEMMA_MODEL_FILE, _GEMMA_MODEL_AUTHOR, _GEMMA_MODEL_REPOSITORY)


def _gemma_model_path() -> Path:
    filename, _, _ = _gemma_model_entry()
    configured = os.getenv("STEP02_MODEL_PATH", "").strip()
    if not configured:
        raise RuntimeError("STEP02_MODEL_PATH is required for the Gemma-4-E4B-it runtime.")
    model_path = Path(configured).expanduser().resolve()
    if model_path.name != filename:
        raise ValueError(
            f"STEP02_MODEL_PATH must point to the configured model file {filename!r}."
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"Gemma-4-E4B-it model file was not found: {model_path}")
    return model_path


def _stop_gemma_server() -> None:
    global _GEMMA_PROCESS, _GEMMA_BASE_URL
    with _GEMMA_LOCK:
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


def _start_gemma_server() -> str:
    global _GEMMA_PROCESS, _GEMMA_BASE_URL
    with _GEMMA_LOCK:
        if _GEMMA_PROCESS is not None and _GEMMA_PROCESS.poll() is None and _GEMMA_BASE_URL:
            return _GEMMA_BASE_URL

        model_path = _gemma_model_path()
        server_path = os.getenv("LLAMA_SERVER_PATH", "").strip() or "llama-server"
        host = os.getenv("STEP02_LLAMA_HOST", "127.0.0.1").strip()
        port = max(1, min(65535, int(os.getenv("STEP02_LLAMA_PORT", "8080"))))
        context_size = max(2048, int(os.getenv("STEP02_CONTEXT_SIZE", "8192")))
        threads = max(1, int(os.getenv("STEP02_THREADS", str(os.cpu_count() or 4))))
        flash_attention = os.getenv("STEP02_FLASH_ATTN", "auto").strip().lower()
        if flash_attention not in {"on", "off", "auto"}:
            raise ValueError("STEP02_FLASH_ATTN must be one of: on, off, auto.")
        server_dir = Path(server_path).resolve().parent if os.sep in server_path else None
        env = os.environ.copy()
        if server_dir and server_dir.is_dir():
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{server_dir}:{existing_ld}" if existing_ld else str(server_dir)

        command = [
            server_path,
            "--model", str(model_path),
            "--alias", _GEMMA_MODEL_ID,
            "--host", host,
            "--port", str(port),
            "--ctx-size", str(context_size),
            "--threads", str(threads),
            "--threads-batch", str(threads),
            "--batch-size", "2048",
            "--ubatch-size", "512",
            "--flash-attn", flash_attention,
            "--cache-prompt",
            "--parallel", "1",
            "--n-gpu-layers", "0",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--jinja",
            "--reasoning-budget", "0",
            "--reasoning", "off",
            "--no-webui",
            "--log-disable",
        ]
        print("[Step 02] starting llama-server", flush=True)
        _GEMMA_PROCESS = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _GEMMA_BASE_URL = f"http://{host}:{port}"
        deadline = time.monotonic() + float(os.getenv("STEP02_SERVER_START_TIMEOUT", "240"))
        last_error = "server did not become healthy"
        while time.monotonic() < deadline:
            if _GEMMA_PROCESS.poll() is not None:
                code = _GEMMA_PROCESS.returncode
                _stop_gemma_server()
                raise RuntimeError(f"llama-server exited during startup (exit_code={code}).")
            try:
                request = Request(_GEMMA_BASE_URL + "/health", headers={"Accept": "application/json"})
                with urlopen(request, timeout=3) as response:
                    if response.status == 200:
                        print(f"[Step 02] llama-server ready ({_GEMMA_BASE_URL})", flush=True)
                        atexit.register(_stop_gemma_server)
                        return _GEMMA_BASE_URL
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                last_error = type(exc).__name__
            time.sleep(0.3)
        _stop_gemma_server()
        raise TimeoutError(f"llama-server health check timed out: {last_error}")


def _call_gemma(
    prompt: str,
    temperature: float,
    max_tokens: int,
    response_schema: dict[str, Any] | None = None,
) -> str:
    base_url = _start_gemma_server()
    response_format = (
        {
            "type": "json_schema",
            "json_schema": {
                "name": "step02_role_response",
                "strict": True,
                "schema": response_schema,
            },
        }
        if response_schema is not None
        else {"type": "json_object"}
    )
    payload = {
        "model": _GEMMA_MODEL_ID,
        "messages": [{"role": "user", "content": str(prompt).rstrip()}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
        "response_format": response_format,
        "reasoning_budget": 0,
    }
    request = Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    timeout = max(60, int(os.getenv("STEP02_INFERENCE_TIMEOUT", "900")))
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Gemma-4-E4B-it inference request failed: {type(exc).__name__}: {exc}") from exc
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Gemma-4-E4B-it response contains no choices.")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Gemma-4-E4B-it response contains no text.")
    content = _THINK_TAG_RE.sub("", content).strip()
    return content


# --- Inlined from AI_Category_Synthesizer.py ---
def category_synthesizer_prompt(
    category_name: str,
    category_description: str = "",
    target_audience: str = "General US YouTube Shorts audience",
    current_year: int | None = None,
) -> str:
    year = current_year or datetime.now(timezone.utc).year
    return f"""Role: Template Synthesizer
Create five reusable English YouTube Shorts title archetypes for this category.
Current year: {year}
Category: {category_name}
Target audience: {target_audience or "General US YouTube Shorts audience"}
Category context: {category_description or "Use broad, established category knowledge."}
An archetype is a reusable title structure, not a claim about a real event, person, statistic, or video.
Do not invent facts, examples presented as facts, or specific current trends.
Do not put hardcoded years, [Timeframe], [Year], or other date/year slots in archetype patterns or templates. Keep archetypes evergreen and reusable; do not make a year part of the title structure.
Make the five patterns meaningfully different and useful for both Direct and Curiosity title generation.
Return JSON only:
{{"archetypes":[{{"archetype_id":"P1","pattern":"...","purpose":"...","template":"..."}}]}}
"""


def validate_category_synthesizer_output(payload: dict[str, Any]) -> list[dict[str, str]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("archetypes"), list):
        raise ValueError("Template Synthesizer response must contain archetypes")
    items = payload["archetypes"]
    if len(items) != 5:
        raise ValueError("Template Synthesizer must return exactly five archetypes")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Template Synthesizer returned a non-object archetype")
        archetype_id = item.get("archetype_id")
        if not isinstance(archetype_id, str) or not archetype_id.strip():
            raise ValueError("Archetype is missing archetype_id")
        archetype_id = archetype_id.strip()
        if archetype_id in seen:
            raise ValueError("Template Synthesizer returned duplicate archetype IDs")
        fields = {}
        for key in ("pattern", "purpose", "template"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Archetype {archetype_id} is missing {key}")
            fields[key] = value.strip()[:500]
        seen.add(archetype_id)
        result.append({"archetype_id": archetype_id, **fields})
    return result

# --- Title and thumbnail pair refiner ---
def ai_editor_prompt(rows, feedback="", current_year: int | None = None, tone_tag="category-appropriate conversational"):
    year = current_year or datetime.now(timezone.utc).year
    brief = [
        {
            "candidate_id": row["candidate_id"],
            "title": row["title"],
            "thumbnail_text": row["thumbnail_text"],
            "type": row["type"],
            "current_visual_width": visual_width(row["title"]),
        }
        for row in rows
    ]
    forbidden_text = ", ".join(f'"{term}"' for term in DEFAULT_FORBIDDEN_TERMS)
    return f"""Role: Title & Copy Refiner
Refine each title and its paired thumbnail text in natural US English.
Preserve each candidate's type and supported meaning. Do not add facts.
Title target: visual width 48–58. Forbidden terms: {forbidden_text}.
Thumbnail text: prefer 2–4 words and 12–22 characters; hard maximum 5 words, 26 characters, 2 lines, and 14 characters per line. Keep the thumbnail phrase complementary to its title; do not repeat two consecutive content words from the title.
Current year: {year}. Tone: {tone_tag}.
Feedback: {feedback or "None"}
Candidates: {json.dumps(brief, ensure_ascii=False)}
Return JSON only: {{"titles":[{{"candidate_id":"...","title":"...","thumbnail_text":"..."}}]}}"""


def validate_ai_editor_output(payload, rows):
    if not isinstance(payload, dict) or not isinstance(payload.get("titles"), list):
        raise ValueError("Title & Copy Refiner response must contain a titles list")
    expected = {row["candidate_id"] for row in rows}
    edits = {}
    for item in payload["titles"]:
        if not isinstance(item, dict):
            raise ValueError("Refiner returned a non-object candidate")
        candidate_id = item.get("candidate_id")
        if candidate_id not in expected or candidate_id in edits:
            raise ValueError("Refiner returned an unknown or duplicate candidate")
        title = item.get("title")
        thumbnail_text = item.get("thumbnail_text")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Refiner returned an empty title")
        if not isinstance(thumbnail_text, str) or not thumbnail_text.strip():
            raise ValueError("Refiner returned empty thumbnail text")
        thumbnail_text = _normalize_thumbnail_copy(thumbnail_text)
        issues = thumbnail_copy_violations(thumbnail_text)
        if issues:
            raise ValueError("Invalid refined thumbnail text: " + ", ".join(issues))
        edits[candidate_id] = {
            "title": _WHITESPACE_RE.sub(" ", title).strip(),
            "thumbnail_text": thumbnail_text.strip(),
        }
    if set(edits) != expected:
        raise ValueError("Refiner omitted one or more candidates")
    return edits

# --- Python and prompt validation helpers ---
# AI Filter removed: semantic duplicate review is integrated into the single Judge call.

# --- Title and thumbnail pair generators ---
def _generator_prompt(data, feedback="", locked="", archetypes=None, title_type="direct"):
    titles = [row.get("title", "") for row in data.get("titles", []) if row.get("title")][:10]
    evidence = [
        {
            "rank": item.get("rank"),
            "title": str(item.get("title", ""))[:180],
            "description": str(item.get("description", ""))[:140],
        }
        for item in data.get("trend_evidence", [])[:10]
        if isinstance(item, dict) and item.get("title")
    ]
    patterns = archetypes or data.get("archetypes", [])
    evidence_text = json.dumps(evidence, ensure_ascii=False)
    pattern_text = json.dumps(patterns, ensure_ascii=False)
    forbidden_text = ", ".join(f'"{term}"' for term in DEFAULT_FORBIDDEN_TERMS)
    mix = (
        f"Use {data.get('trend_percent', 0)}% observed trend structures and "
        f"{data.get('general_pattern_percent', 100)}% category patterns."
    )
    if not titles:
        mix = "Use category knowledge and the five archetypes only; do not invent trend examples."
    elif data.get("trend_percent", 0) == 0:
        mix += " Use source titles as topic anchors, not framing to imitate."
    locked_rule = (
        f"Avoid wording or meaning too close to this locked title: {locked}"
        if locked else "No title is locked."
    )
    year = resolve_current_year(data)
    if title_type == "curiosity":
        role = "Curiosity Title & Copy Generator"
        angle = "Favor a truthful curiosity gap, twist, contrast, or story tension."
        variation = "Use an angle distinct from the Direct generator."
    else:
        role = "Direct Title & Copy Generator"
        angle = "Favor concrete information, clarity, specificity, and immediate comprehension."
        variation = "Use a direct, immediately understandable angle."

    # Keep shared data and rules first so Direct/Curiosity calls share the longest prompt prefix.
    return f"""Step 02 shared generation context
Category: {data.get('category_name', 'General')}
Current year: {year}
Paired title/description evidence (top 10): {evidence_text}
Category archetypes: {pattern_text}
Shared rules:
- Use natural US English; do not invent facts, dates, people, or events. Each description applies only to its paired title.
- Keep titles clear, natural, and within visual width 48–58.
- Thumbnail: 2–4 words preferred, 5 maximum; 12–22 characters preferred, 26 maximum; 1–2 lines, 14 characters maximum per line.
- Make thumbnail copy complement the title; avoid repeating key wording or two consecutive content words.
- Use archetypes as reusable structures, not factual claims.
- No hashtags, numeric prefixes, unsupported claims, or excessive clickbait.
- Forbidden terms: {forbidden_text}.
{mix}
{locked_rule}
Previous feedback: {feedback or "None"}

Role-specific task: {role}
{angle} {variation}
Create exactly six distinct English title/thumbnail pairs for US YouTube Shorts.
Return JSON only: {{"candidates":[{{"title":"...","thumbnail_text":"..."}}, ... exactly 6 items]}}
"""

def generator_a_prompt(data, feedback="", locked="", archetypes=None):
    return _generator_prompt(data, feedback, locked, archetypes, "direct")


def generator_b_prompt(data, feedback="", locked="", archetypes=None):
    return _generator_prompt(data, feedback, locked, archetypes, "curiosity")


# --- Inlined from AI_Judge.py ---
AI_SCORE_LIMITS = {
    "content_alignment": 30,
    "click_potential": 25,
    "clarity": 15,
    "novelty": 10,
    "retention_potential": 10,
    "thumbnail_synergy": 5,
}


def ai_judge_prompt(
    rows, category_name, source_titles, thumbnail_text="", locked_title="",
    content_context="", comparison_rows=None, source_evidence=None,
):
    evidence_brief = [
        {
            "rank": item.get("rank"),
            "title": str(item.get("title", ""))[:180],
            "description": str(item.get("description", ""))[:140],
        }
        for item in (source_evidence or [])[:10]
        if isinstance(item, dict) and item.get("title")
    ]
    brief = [
        {"candidate_id": row["candidate_id"], "title": row["title"], "thumbnail_text": row["thumbnail_text"], "type": row["type"],
         "visual_width": row["visual_width"], "length_score": row["length_score"]}
        for row in rows
    ]
    comparison_brief = [
        {"candidate_id": row["candidate_id"], "title": row["title"], "thumbnail_text": row.get("thumbnail_text", ""), "type": row["type"]}
        for row in (comparison_rows if comparison_rows is not None else rows)
    ]
    return f"""Role: Candidate Evaluator
Evaluate every English title and thumbnail-text pair for category: {category_name}.
Step 1 titles and uploader descriptions are source evidence. Each description applies only to its paired title; do not combine facts across sources.
Available Step 1 title/description evidence (top 10): {json.dumps(evidence_brief, ensure_ascii=False)}
Use only the available Step 1 evidence and category context; do not claim this verifies the actual video.
Each candidate includes its own thumbnail_text. Evaluate the pair together.
Locked title to avoid: {locked_title or "None"}

Hard Gates:
1. Content Alignment: assess consistency with the available Step 1 title/description evidence. Do not mark pending; reject concrete claims unsupported by that evidence.
2. Thumbnail Non-overlap: assess each candidate's title against its paired thumbnail_text. Mark pass only when they complement each other without repeating the same key phrase; otherwise fail. This gate cannot be pending.
3. Expectation Matching: return expectation_score as a JSON integer from 1 to 5 only (never 0, null, a float, or a string); it passes only at >= 3. If uncertain, choose 1 (fail), never 0. The expectation_matching gate must agree with the score.

Score dimensions (maximum 95; Python adds length up to 5):
Content Alignment 30, Click Potential 25, Clarity 15, Novelty 10, Retention Potential 10, Thumbnail Synergy 5.

Keep feedback under 100 characters and redundancy_reason under 80 characters. Never include a double-quote character (") inside any string value; use single quotes (') for quoted phrases instead. Output compact single-line JSON with no indentation or unnecessary whitespace.

Semantic duplicate review (integrated into this single Judge call):
- Compare each candidate being evaluated against every entry in the global comparison list, including candidates outside this batch and across Direct and Curiosity types.
- Mark semantic_duplicate=true only when another candidate expresses substantially the same promise, angle, or information.
- For each duplicate, set duplicate_of to the stronger candidate's exact candidate_id and provide a concise redundancy_reason.
- Shared topics alone do not make candidates duplicates; preserve distinct framing and curiosity mechanisms.
- Preserve distinct Direct and Curiosity options when both styles have eligible candidates.
- Never invent similarity scores or claim evidence that was not supplied.

Do not select one overall winner and do not auto-approve. Python retains up to five eligible candidates for manual approval.
Calculate each candidate total exactly: raw_total = six AI dimension scores + supplied Python length_score; available_max = 100 minus points excluded for pending dimensions; normalized total = round(raw_total / available_max * 100).
Every candidate in the current batch must receive exactly one evaluation. Do not output evaluations for comparison-list entries outside this batch.
Global candidates for duplicate comparison: {json.dumps(comparison_brief, ensure_ascii=False)}
Candidates to evaluate in this batch: {json.dumps(brief, ensure_ascii=False)}
Return JSON only:
{{"evaluations":[{{"candidate_id":"...","scores":{{"content_alignment":0,"click_potential":0,"clarity":0,"novelty":0,"retention_potential":0,"thumbnail_synergy":0}},
"hard_gates":{{"content_alignment":"pass|fail|pending","thumbnail_non_overlap":"pass|fail","expectation_matching":"pass|fail","expectation_score":1}},
"semantic_duplicate":false,"duplicate_of":null,"redundancy_reason":"None","feedback":"..."}}]}}
"""


def validate_ai_judge_output(
    payload: dict[str, Any],
    rows,
    content_context: str | None = None,
    thumbnail_text: str | None = None,
    comparison_rows=None,
):
    if not isinstance(payload, dict) or not isinstance(payload.get("evaluations"), list):
        raise ValueError("Candidate Evaluator response must contain evaluations")
    lookup = {
        row["candidate_id"]: row
        for row in (comparison_rows if comparison_rows is not None else rows)
    }
    batch_ids = {row["candidate_id"] for row in rows}
    evaluations = payload["evaluations"]
    ids = [item.get("candidate_id") for item in evaluations if isinstance(item, dict)]
    if len(ids) != len(evaluations) or len(ids) != len(batch_ids) or set(ids) != batch_ids:
        raise ValueError("Candidate Evaluator must return exactly one evaluation for every candidate in this batch")
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate Evaluator returned duplicate candidate evaluations")
    output = []
    for item in evaluations:
        candidate_id = item["candidate_id"]
        raw_scores = item.get("scores")
        if not isinstance(raw_scores, dict):
            raise ValueError(f"Candidate Evaluator scores missing for {candidate_id}")
        scores = {}
        for key, maximum in AI_SCORE_LIMITS.items():
            value = raw_scores.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                raise ValueError(f"Invalid {key} score for {candidate_id}; expected integer 0-{maximum}")
            scores[key] = value
        gates = item.get("hard_gates")
        if not isinstance(gates, dict):
            raise ValueError(f"Candidate Evaluator Hard Gates missing for {candidate_id}")
        content, thumbnail, expectation = gates.get("content_alignment"), gates.get("thumbnail_non_overlap"), gates.get("expectation_matching")
        candidate_thumbnail = str(lookup[candidate_id].get("thumbnail_text") or "").strip()
        if thumbnail_copy_violations(candidate_thumbnail):
            raise ValueError(f"Invalid paired thumbnail text for {candidate_id}")
        if content not in {"pass", "fail", "pending"} or thumbnail not in {"pass", "fail"}:
            raise ValueError(f"Invalid content/thumbnail gate for {candidate_id}")
        if expectation not in {"pass", "fail"}:
            raise ValueError(f"Invalid expectation gate for {candidate_id}")
        raw_expectation_score = gates.get("expectation_score")
        if isinstance(raw_expectation_score, bool):
            raise ValueError(
                f"Invalid expectation score for {candidate_id}: {raw_expectation_score!r}"
            )
        if isinstance(raw_expectation_score, float) and raw_expectation_score.is_integer():
            expectation_score = int(raw_expectation_score)
        elif isinstance(raw_expectation_score, str) and raw_expectation_score.strip().isdigit():
            expectation_score = int(raw_expectation_score.strip())
        elif isinstance(raw_expectation_score, int):
            expectation_score = raw_expectation_score
        else:
            raise ValueError(
                f"Invalid expectation score for {candidate_id}: {raw_expectation_score!r}"
            )

        if expectation_score == 0:
            expectation_score = 1
            expectation = "fail"
        elif not 1 <= expectation_score <= 5:
            raise ValueError(
                f"Invalid expectation score for {candidate_id}: {raw_expectation_score!r}"
            )

        expectation = "pass" if expectation_score >= 3 else "fail"
        feedback = item.get("feedback")
        if not isinstance(feedback, str) or not feedback.strip():
            raise ValueError(f"Candidate Evaluator feedback missing for {candidate_id}")
        semantic_duplicate, duplicate_of = item.get("semantic_duplicate"), item.get("duplicate_of")
        redundancy_reason = item.get("redundancy_reason")
        if not isinstance(semantic_duplicate, bool):
            raise ValueError(f"Candidate Evaluator semantic_duplicate must be boolean for {candidate_id}")
        if semantic_duplicate:
            if not isinstance(duplicate_of, str) or duplicate_of not in lookup or duplicate_of == candidate_id:
                semantic_duplicate = False
                duplicate_of = None
                redundancy_reason = "None"
            elif not isinstance(redundancy_reason, str) or not redundancy_reason.strip():
                redundancy_reason = "Similar framing to " + duplicate_of
        else:
            duplicate_of = None
            redundancy_reason = "None"
        python_length = lookup[candidate_id].get("length_score")
        if isinstance(python_length, bool) or not isinstance(python_length, int) or not 1 <= python_length <= 5:
            raise ValueError(f"Python length_score missing for {candidate_id}")
        excluded = []
        if content == "pending":
            scores["content_alignment"] = 0
            excluded.append("content_alignment")
        if thumbnail == "pending":
            scores["thumbnail_synergy"] = 0
            excluded.append("thumbnail_synergy")
        available_max = 5 + sum(maximum for key, maximum in AI_SCORE_LIMITS.items() if key not in excluded)
        raw_total = sum(scores.values()) + python_length
        total = round(raw_total * 100 / available_max) if available_max else 0
        hard_gate_pass = content == "pass" and thumbnail == "pass" and expectation == "pass"
        output.append({
            "candidate_id": candidate_id,
            "scores": {**scores, "length_score": python_length, "raw_total": raw_total,
                       "available_max": available_max, "excluded_dimensions": excluded,
                       "normalization": "available_dimensions_to_100" if excluded else "none", "total": total},
            "hard_gates": {"content_alignment": content, "thumbnail_non_overlap": thumbnail,
                           "expectation_matching": expectation, "expectation_score": expectation_score},
            "semantic_duplicate": semantic_duplicate,
            "duplicate_of": duplicate_of if semantic_duplicate else None,
            "redundancy_reason": str(redundancy_reason).strip()[:500],
            "feedback": feedback.strip()[:1000],
            "hard_gate_pass": hard_gate_pass,
            "score_pass": total >= AUTO_PASS_MIN_SCORE,
        })
    by_id = {item["candidate_id"]: item for item in output}
    for item in output:
        if item["semantic_duplicate"] and item["duplicate_of"] in by_id:
            target = by_id[item["duplicate_of"]]
            if target["semantic_duplicate"] or target["scores"]["total"] < item["scores"]["total"]:
                item["semantic_duplicate"] = False
                item["duplicate_of"] = None
                item["redundancy_reason"] = "None"
    # Cross-batch duplicate targets are validated after all Judge batches are merged.
    return {"evaluations": output}


# --- Step 02 model execution errors ---
class RoleExecutionError(RuntimeError):
    """Raised when the fixed Gemma-4-E4B-it model cannot complete a Step 02 role request."""


class JudgeExecutionError(RoleExecutionError):
    """Raised when either Judge evaluation request cannot complete."""


DEFAULT_FORBIDDEN_TERMS = (
    "shocking", "insane", "mind-blowing", "mind blowing",
    "you won't believe",
)


def normalize_title(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = _PUNCTUATION_RE.sub(" ", value)
    return _WHITESPACE_RE.sub(" ", value).strip()


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "you", "your", "how", "they", "we", "he", "she",
    "them", "his", "her", "our", "about", "after", "before", "over", "under",
    "than", "then",
}


def _stem_token(word: str) -> str:
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2]:
            word = word[:-1]
    elif len(word) > 3 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def title_tokens(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    # Keep Unicode words and meaningful title markers such as $100, 100%, and C++.
    tokens = _LENGTH_TOKEN_RE.findall(normalized)
    return {
        _stem_token(word)
        for word in tokens
        if word not in STOP_WORDS
    }


def jaccard_similarity(left: str, right: str) -> float:
    a, b = title_tokens(left), title_tokens(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def visual_width(value: str) -> int:
    """ALL-CAPS ASCII runs and emoji count as 2; other code points count as 1."""
    width = 0
    i = 0
    while i < len(value):
        char = value[i]
        if char.isascii() and char.isalpha() and char.isupper():
            end = i
            while end < len(value) and value[end].isascii() and value[end].isalpha() and value[end].isupper():
                end += 1
            run = end - i
            width += run * 2 if run >= 2 else 1
            i = end
            continue
        code = ord(char)
        category = unicodedata.category(char)
        is_emoji = (
            0x1F000 <= code <= 0x1FAFF
            or 0x2600 <= code <= 0x27BF
            or category == "So"
        )
        width += 2 if is_emoji else 1
        i += 1
    return width


def length_score(width: int) -> int:
    if 48 <= width <= 58:
        return 5
    if 59 <= width <= 66:
        return 3
    if width <= 47:
        return 2
    return 1


def remove_exact_duplicates(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        title = str(row.get("title", "")).strip()
        key = normalize_title(title)
        if not key:
            rejected.append({"candidate_id": row.get("candidate_id"), "reason": "empty_title"})
        elif key in seen:
            rejected.append({"candidate_id": row.get("candidate_id"), "reason": "normalized_exact_duplicate"})
        else:
            seen.add(key)
            accepted.append(dict(row))
    return accepted, rejected


def apply_python_rules(
    rows: Iterable[dict[str, Any]],
    thumbnail_text: str = "",
    locked_title: str = "",
    forbidden_terms: Iterable[str] = DEFAULT_FORBIDDEN_TERMS,
    thumbnail_jaccard_limit: float = 0.50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [dict(row) for row in rows]
    rows, duplicate_rejections = remove_exact_duplicates(rows)
    accepted: list[dict[str, Any]] = []
    rejected = list(duplicate_rejections)
    forbidden = tuple(term.casefold() for term in forbidden_terms)
    for row in rows:
        title = str(row.get("title", "")).strip()
        reasons: list[str] = []
        if any(term in title.casefold() for term in forbidden):
            reasons.append("forbidden_term")
        if locked_title and normalize_title(title) == normalize_title(locked_title):
            reasons.append("locked_title_exact_duplicate")
        candidate_thumbnail = str(row.get("thumbnail_text") or thumbnail_text or "").strip()
        row["thumbnail_text"] = candidate_thumbnail
        reasons.extend(thumbnail_copy_violations(candidate_thumbnail))
        if candidate_thumbnail and jaccard_similarity(title, candidate_thumbnail) >= thumbnail_jaccard_limit:
            reasons.append("thumbnail_jaccard_ge_0_50")
        title_terms = [word.casefold() for word in _ASCII_WORD_RE.findall(title)]
        copy_terms = [word.casefold() for word in _ASCII_WORD_RE.findall(candidate_thumbnail)]
        stop_words = {"a", "an", "the", "to", "of", "and", "or", "in", "on", "is", "it", "for", "with", "at", "by"}
        title_content = [word for word in title_terms if word not in stop_words]
        copy_content = [word for word in copy_terms if word not in stop_words]
        title_pairs = set(zip(title_content, title_content[1:]))
        copy_pairs = set(zip(copy_content, copy_content[1:]))
        if title_pairs & copy_pairs:
            reasons.append("thumbnail_repeats_two_consecutive_title_words")
        if reasons:
            rejected.append({"candidate_id": row.get("candidate_id"), "title": title, "reasons": reasons})
            continue
        width = visual_width(title)
        row["visual_width"] = width
        row["length_score"] = length_score(width)
        accepted.append(row)
    return accepted, rejected


def stable_candidate_sort(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            not bool(row.get("hard_gate_pass")),
            -int(row.get("total_score", 0)),
            -int(row.get("length_score", 0)),
            int(row.get("order_idx", 0)),
        ),
    )

# --- Inlined from State_Machine.py ---
MAX_ATTEMPTS = 3
MAX_LOCK_COLLISIONS = 3
AUTO_PASS_MIN_SCORE = 85
PARTIAL_LOCK_MIN_SCORE = 85


@dataclass
class PipelineState:
    attempt_count: int = 1
    locked_titles: dict[str, dict[str, Any]] = field(default_factory=dict)
    consecutive_k_zero: int = 0
    lock_collision_count: int = 0
    lock_collision_penalty_applied: bool = False
    editor_revision_used: bool = False
    attempts_exhausted: bool = False

    @property
    def partial_lock(self) -> bool:
        return len(self.locked_titles) == 1

    @property
    def missing_type(self) -> str | None:
        if len(self.locked_titles) != 1:
            return None
        return "curiosity" if "direct" in self.locked_titles else "direct"

    @property
    def complete(self) -> bool:
        return {"direct", "curiosity"}.issubset(self.locked_titles)

    def consume_attempt(self) -> int:
        """Public state-machine entry point used by the pipeline orchestrator."""
        return self._consume_attempt()

    def _consume_attempt(self) -> int:
        if self.attempt_count >= MAX_ATTEMPTS:
            self.attempts_exhausted = True
            return self.attempt_count
        self.attempt_count += 1
        if self.attempt_count >= MAX_ATTEMPTS:
            self.attempts_exhausted = True
        return self.attempt_count

    def lock(self, title_type: str, candidate: dict[str, Any]) -> None:
        if title_type not in {"direct", "curiosity"}:
            raise ValueError("Only Direct or Curiosity titles can be locked")
        if title_type in self.locked_titles:
            raise ValueError(f"{title_type} is already locked and cannot be regenerated")
        self.locked_titles[title_type] = dict(candidate)
        self.lock_collision_count = 0
        self.lock_collision_penalty_applied = False
        self.consecutive_k_zero = 0

    def record_candidate_count(self, valid_count: int) -> str:
        if valid_count < 0:
            raise ValueError("valid_count cannot be negative")
        if valid_count == 0:
            self.consecutive_k_zero += 1
            if self.consecutive_k_zero >= 2:
                return "path_b"
            if self.attempt_count < MAX_ATTEMPTS:
                self._consume_attempt()
                return "retry_generator"
            return "path_a"
        self.consecutive_k_zero = 0
        return "continue"

    def record_partial_lock_empty(self, has_valid_evaluated_candidate: bool) -> str:
        """Handle an empty missing-type result without incrementing the K==0 streak."""
        if not self.partial_lock:
            raise ValueError("record_partial_lock_empty requires Partial Lock state")
        if self.attempt_count < MAX_ATTEMPTS:
            self._consume_attempt()
            return "retry_generator"
        return self.fallback_path(has_valid_evaluated_candidate)

    def record_lock_collision(self) -> str:
        self.lock_collision_count += 1
        if self.lock_collision_count >= MAX_LOCK_COLLISIONS and not self.lock_collision_penalty_applied:
            self.lock_collision_penalty_applied = True
            return "regenerate_with_locked_title_avoidance"
        return "continue"

    def allow_editor_revision(self) -> bool:
        """Allow one integrated Editor pass without consuming a Generator round."""
        if self.editor_revision_used or self.attempt_count >= MAX_ATTEMPTS:
            return False
        self.editor_revision_used = True
        return True

    def advance_after_round(self) -> bool:
        """Consume one slot for the next Generator round after the current round is complete."""
        if self.attempt_count >= MAX_ATTEMPTS:
            self.attempts_exhausted = True
            return False
        self._consume_attempt()
        return True

    def fallback_path(self, has_valid_evaluated_candidate: bool) -> str:
        if self.consecutive_k_zero >= 2:
            return "path_b"
        if self.attempt_count >= MAX_ATTEMPTS and has_valid_evaluated_candidate:
            return "path_a"
        if not has_valid_evaluated_candidate:
            return "path_b"
        return "retry"


# Step 02 operational configuration (embedded; keep this file self-contained).

RUN_DIR: Path | None = None
VIDEOS: Path | None = None
OUTPUT: Path | None = None


def configure_run_paths() -> None:
    global RUN_DIR, VIDEOS, OUTPUT
    explicit_input = os.getenv("STEP02_INPUT_PATH", "").strip()
    if explicit_input:
        VIDEOS = Path(explicit_input).expanduser().resolve()
        if not VIDEOS.is_file():
            raise FileNotFoundError(f"STEP02_INPUT_PATH does not exist: {VIDEOS}")
        RUN_DIR = VIDEOS.parent
    else:
        root_input = ROOT / _STEP01_OUTPUT_NAME
        if root_input.is_file():
            VIDEOS = root_input
            RUN_DIR = ROOT
        else:
            RUN_DIR = current_run_dir(ROOT / "data")
            preferred = RUN_DIR / _STEP01_OUTPUT_NAME
            VIDEOS = preferred if preferred.is_file() else RUN_DIR / _LEGACY_STEP01_OUTPUT_NAME
    explicit_output = os.getenv("STEP02_OUTPUT_PATH", "").strip()
    default_output_name = f"{Path(__file__).stem}.json"
    OUTPUT = Path(explicit_output).expanduser().resolve() if explicit_output else RUN_DIR / default_output_name


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path.relative_to(ROOT)}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    nested = value.get("data")
    if isinstance(nested, dict):
        nested = dict(nested)
        nested["videoCategoryId"] = value.get("videoCategoryId")
        nested["category_name"] = value.get("category_name") or nested.get("category_name") or "General"
        nested["region_code"] = nested.get("region_code") or "US"
        return nested
    return value


def atomic_save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _repair_json_string_quotes(raw: str) -> str:
    """Escape likely unescaped quotes and literal control characters inside JSON strings."""
    output = []
    in_string = False
    escaped = False
    index = 0
    structural_after_quote = {",", "}", "]", ":"}
    while index < len(raw):
        char = raw[index]
        if in_string:
            if escaped:
                output.append(char)
                escaped = False
            elif char == "\\":
                output.append(char)
                escaped = True
            elif char == '"':
                lookahead = index + 1
                while lookahead < len(raw) and raw[lookahead].isspace():
                    lookahead += 1
                next_char = raw[lookahead] if lookahead < len(raw) else ""
                if next_char and next_char not in structural_after_quote:
                    output.append('\\"')
                else:
                    output.append(char)
                    in_string = False
            elif char == "\n":
                output.append("\\n")
            elif char == "\r":
                output.append("\\r")
            elif char == "\t":
                output.append("\\t")
            else:
                output.append(char)
        else:
            output.append(char)
            if char == '"':
                in_string = True
                escaped = False
        index += 1
    return "".join(output)


def parse_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        cleaned = _JSON_FENCE_OPEN_RE.sub("", raw)
        cleaned = _JSON_FENCE_CLOSE_RE.sub("", cleaned)
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response did not contain JSON")
        candidate = cleaned[start:end + 1]
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as original_error:
            repaired = _repair_json_string_quotes(candidate)
            repaired = _TRAILING_COMMA_RE.sub(r"\1", repaired)
            try:
                value = json.loads(repaired)
            except json.JSONDecodeError as repair_error:
                raise ValueError(
                    "Model response JSON could not be repaired "
                    f"(original: {original_error}; repaired: {repair_error})"
                ) from repair_error
    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object")
    return value

def trend_data(videos: dict[str, Any]) -> dict[str, Any]:
    """Prepare Step 01 title/description pairs as compact trend evidence."""
    outer = videos
    videos = outer.get("data") if isinstance(outer.get("data"), dict) else outer
    collected_at = parse_datetime(videos.get("collected_at")) or datetime.now(timezone.utc)
    raw_rows = videos.get("data", [])
    if not isinstance(raw_rows, list):
        raw_rows = videos.get("videos", [])
    rows = []
    for row in raw_rows:
        if isinstance(row, list) and len(row) >= 2:
            title, description = row[0], row[1]
        elif isinstance(row, dict):
            # Read legacy object-shaped Step 01 records.
            title, description = row.get("title"), row.get("description", "")
        else:
            continue
        if isinstance(title, str) and title.strip():
            rows.append({"title": title.strip(), "description": str(description or "").strip()})
    if not rows and isinstance(videos.get("title"), list):
        # Backward compatibility for older Step 01 files with parallel arrays.
        titles_in = videos.get("title", [])
        descriptions_in = videos.get("description", [])
        descriptions_in = descriptions_in if isinstance(descriptions_in, list) else []
        rows = [
            {"title": title.strip(), "description": str(descriptions_in[index] or "").strip()}
            for index, title in enumerate(titles_in)
            if isinstance(title, str) and title.strip()
        ][:50]
    rows = rows[:50]
    titles = [{"title": _WHITESPACE_RE.sub(" ", row["title"]).strip()} for row in rows]
    evidence = []
    for rank, row in enumerate(rows, 1):
        item = {"rank": rank, "title": _WHITESPACE_RE.sub(" ", row["title"]).strip()}
        if row["description"]:
            item["description"] = row["description"][:500]
        evidence.append(item)
    return {
        "collected_at": videos.get("collected_at"),
        "videoCategoryId": str(outer.get("videoCategoryId") or videos.get("videoCategoryId") or ""),
        "category_name": str(outer.get("category_name") or videos.get("category_name") or "General"),
        "region_code": str(outer.get("region_code") or videos.get("region_code") or "US"),
        "window_hours": 60,
        "count_60h": len(rows),
        "raw_titles": titles,
        "trend_evidence": evidence,
    }

def parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def resolve_current_year(data: dict[str, Any] | None = None) -> int:
    """Use the source collection year when valid; otherwise use the current UTC year."""
    if isinstance(data, dict):
        parsed = parse_datetime(data.get("collected_at"))
        if parsed is not None:
            return parsed.year
    return datetime.now(timezone.utc).year


def safe_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def source_mix(count: int) -> tuple[int, int, str]:
    if count <= 4:
        return 0, 100, "category_only"
    if count <= 15:
        return 60, 40, "weak_trend"
    if count <= 30:
        return 75, 25, "medium_trend"
    return 90, 10, "strong_trend"


ROLE_LABELS = {
    "template_synthesizer": "Template Synthesizer",
    "direct_title_copy_generator": "Direct Title & Copy Generator",
    "curiosity_title_copy_generator": "Curiosity Title & Copy Generator",
    "candidate_evaluator": "Candidate Evaluator",
    "title_copy_refiner": "Title & Copy Refiner",
}


def call_role(
    role: str,
    prompt: Any,
    validator,
    temperature: float = 0.2,
    max_tokens: int = 1600,
    call_history: list[dict[str, Any]] | None = None,
    response_schema: dict[str, Any] | None = None,
):
    """Execute a logical Step 02 role with the single fixed Gemma-4-E4B-it model."""
    failures = []
    last_error = ""
    max_json_retries = 3 if role == "candidate_evaluator" else 2
    role_label = ROLE_LABELS.get(role, role)
    for retry_index in range(max_json_retries):
        started_at = time.monotonic()
        print(
            f"[Step 02] -> {role_label} started "
            f"(attempt {retry_index + 1}/{max_json_retries})",
            flush=True,
        )
        request_prompt = prompt() if callable(prompt) else prompt
        if retry_index > 0 and last_error:
            request_prompt += (
                f"\n\nPrevious response failed schema validation: {last_error}\n"
                "Correct that exact issue. Return valid JSON only and preserve every required field."
            )
        try:
            routed_text = _call_gemma(
                request_prompt, temperature, max_tokens, response_schema=response_schema
            )
        except Exception as exc:
            failure = {
                "role": role,
                "role_name": role_label,
                "status": "failed",
                "phase": "gemma_execution",
                "model": _gemma_model_entry()[0],
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
            failures.append(failure)
            if call_history is not None:
                call_history.append(failure)
            elapsed = time.monotonic() - started_at
            print(
                f"[Step 02] !! {role_label} failed ({elapsed:.1f}s): {type(exc).__name__}",
                flush=True,
            )
            message = f"Gemma-4-E4B-it could not execute {role_label}: {failure['error']}"
            if role == "candidate_evaluator":
                raise JudgeExecutionError(message) from exc
            raise RoleExecutionError(message) from exc

        try:
            validated = validator(parse_json(routed_text))
        except Exception as exc:
            failure = {
                "role": role,
                "role_name": role_label,
                "status": "invalid_response",
                "model": _gemma_model_entry()[0],
                "retry": retry_index + 1,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
            last_error = failure["error"]
            elapsed = time.monotonic() - started_at
            retry_state = (
                f"retrying ({retry_index + 2}/{max_json_retries})"
                if retry_index + 1 < max_json_retries
                else "no retries remain"
            )
            print(
                f"[Step 02] !! {role_label} invalid response "
                f"({elapsed:.1f}s): {type(exc).__name__}; {retry_state}",
                flush=True,
            )
            failures.append(failure)
            if call_history is not None:
                call_history.append(failure)
            continue

        elapsed = time.monotonic() - started_at
        print(f"[Step 02] <- {role_label} completed ({elapsed:.1f}s)", flush=True)
        metadata = {
            "role": role,
            "role_name": role_label,
            "status": "success",
            "manufacturer": _gemma_model_entry()[1],
            "model_id": _gemma_model_entry()[0],
            "model": _gemma_model_entry()[0],
            "provider": "llama.cpp-direct",
            "json_retry": retry_index,
        }
        if call_history is not None:
            call_history.append(metadata)
        return validated, metadata

    message = f"Gemma-4-E4B-it returned no valid structured response for {role_label}: " + " | ".join(
        item["error"] for item in failures
    )
    if role == "candidate_evaluator":
        raise JudgeExecutionError(message)
    raise RoleExecutionError(message)


def thumbnail_gate(
    title: str,
    thumbnail_text: str,
    semantic_review_status: str = "pending",
) -> dict[str, Any]:
    if not thumbnail_text.strip():
        return {
            "status": "pending",
            "reason": "thumbnail_text_missing",
            "cosine_similarity": None,
            "jaccard_similarity": None,
        }
    jac = jaccard_similarity(title, thumbnail_text)
    if jac >= 0.50 or semantic_review_status == "fail":
        status, reason = "fail", "thumbnail_title_overlap"
    elif semantic_review_status == "pass":
        status, reason = "pass", "ai_judge_semantic_review"
    else:
        status, reason = "pending", "ai_judge_semantic_review_pending"
    return {
        "status": status,
        "reason": reason,
        "cosine_similarity": None,
        "jaccard_similarity": round(jac, 4),
    }


def _apply_path_b_fallback(data: dict[str, Any], locked: dict[str, dict[str, Any]]) -> None:
    """Preserve existing locks and send Partial Lock items to manual review."""
    final_selection = {"direct": None, "curiosity": None}
    review_queue = []
    for title_type, row in locked.items():
        partial = row.get("lock_status") == "partial_lock"
        pending_gates = list(row.get("pending_gates", []))
        score = row["evaluation"]["scores"]["total"]
        final_selection[title_type] = {
            "candidate_id": row["candidate_id"],
            "title": row["title"],
            "thumbnail_text": row["thumbnail_text"],
            "score": score,
            "status": "human_review_required" if partial else "locked",
            "pending_gates": pending_gates,
            "approval_status": "pending_human_verification" if partial else "hard_gates_passed",
        }
        if partial:
            review_queue.append({
                "type": title_type,
                "candidate_id": row["candidate_id"],
                "title": row["title"],
                "thumbnail_text": row["thumbnail_text"],
                "score": score,
                "reason": "partial_lock_pending_hard_gate",
                "pending_gates": pending_gates,
            })
    data["final_selection"] = final_selection
    data["generation_failed"] = [
        {"type": title_type, "reason": "path_b_no_automatic_output"}
        for title_type in ("direct", "curiosity")
        if title_type not in locked
    ]
    data["human_review_queue"] = review_queue



def _generator_response_schema() -> dict[str, Any]:
    # This pattern enforces both the 14-character line limit and 26-character total.
    thumbnail_text_schema = {
        "type": "string",
        "minLength": 1,
        "pattern": r"^([^\n]{1,14}|[^\n]{1,11}\n[^\n]{1,14}|[^\n]{12}\n[^\n]{1,13}|[^\n]{13}\n[^\n]{1,12}|[^\n]{14}\n[^\n]{1,11})$",
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["candidates"],
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": 6,
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["title", "thumbnail_text"],
                    "properties": {
                        "title": {"type": "string", "minLength": 1},
                        "thumbnail_text": thumbnail_text_schema,
                    },
                },
            },
        },
    }


def _run_generator(role, source, archetypes, feedback, locked_title, attempt, order_start, history):
    prompt_builder = generator_a_prompt if role == "direct_title_copy_generator" else generator_b_prompt
    prompt_factory = lambda: prompt_builder(source, feedback, locked_title, source.get("archetypes", archetypes))
    temperature = 0.55 if role == "direct_title_copy_generator" else 0.80
    pairs, _ = call_role(
        role,
        prompt_factory,
        lambda payload: validate_six_titles(payload),
        temperature,
        900,
        history,
        response_schema=_generator_response_schema(),
    )
    title_type = "direct" if role == "direct_title_copy_generator" else "curiosity"
    rows = []
    for offset, pair in enumerate(pairs):
        rows.append({
            "candidate_id": f"A{attempt}_{title_type.upper()}_{order_start + offset + 1}",
            "attempt": attempt,
            "type": title_type,
            "title": pair["title"],
            "thumbnail_text": pair["thumbnail_text"],
            "order_idx": order_start + offset,
        })
    return rows


def _run_generators_sequential(
    source, archetypes, feedback, locked_title, attempt, order_start, history
):
    """Run the Direct then Curiosity generator through the shared Gemma-4-E4B-it runtime."""
    generated = {}
    errors = {}
    order_by_role = {
        "direct_title_copy_generator": order_start,
        "curiosity_title_copy_generator": order_start + 6,
    }
    for role in ("direct_title_copy_generator", "curiosity_title_copy_generator"):
        try:
            generated[role] = _run_generator(
                role, source, archetypes, feedback, locked_title,
                attempt, order_by_role[role], history,
            )
        except Exception as exc:
            errors[role] = exc
    return generated, errors


def _normalize_thumbnail_copy(text: str) -> str:
    """Reflow copy onto at most two 14-character lines without removing words."""
    if not isinstance(text, str):
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    cleaned = _WHITESPACE_RE.sub(" ", normalized).strip()
    if not cleaned:
        return ""
    words = cleaned.split(" ")
    if len(words) > 5 or any(len(word) > 14 for word in words):
        return cleaned

    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= 14:
            current = candidate
            continue
        if current:
            lines.append(current)
        if len(lines) >= 2:
            return cleaned
        current = word
    if current:
        lines.append(current)
    if len(lines) > 2:
        return cleaned
    return "\n".join(lines)


def thumbnail_copy_violations(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return ["thumbnail_empty"]
    normalized = text.strip()
    lines = normalized.splitlines() or [normalized]
    words = _THUMBNAIL_WORD_RE.findall(normalized)
    reasons = []
    if len(words) > 5:
        reasons.append("thumbnail_over_5_words")
    if len(normalized) > 26:
        reasons.append("thumbnail_over_26_characters")
    if len(lines) > 2:
        reasons.append("thumbnail_over_2_lines")
    if any(len(line.strip()) > 14 for line in lines):
        reasons.append("thumbnail_line_over_14_characters")
    return reasons


def validate_six_titles(payload):
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 6:
        raise ValueError("Each title-and-copy generator must return exactly six pairs")
    result = []
    seen = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("Generator candidate must contain title and thumbnail_text")
        title = item.get("title")
        thumbnail_text = item.get("thumbnail_text")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Generator returned an empty title")
        if not isinstance(thumbnail_text, str) or not thumbnail_text.strip():
            raise ValueError("Generator returned empty thumbnail text")
        title = _WHITESPACE_RE.sub(" ", title).strip()
        thumbnail_text = _normalize_thumbnail_copy(thumbnail_text)
        issues = thumbnail_copy_violations(thumbnail_text)
        if issues:
            raise ValueError("Invalid thumbnail text: " + ", ".join(issues))
        key = title.casefold()
        if key in seen:
            raise ValueError("Generator returned duplicate titles")
        seen.add(key)
        result.append({"title": title, "thumbnail_text": thumbnail_text})
    return result


def record_candidate_lock_collision(state: PipelineState, rejections: list[dict[str, Any]]) -> str | None:
    """Count one locked-title collision event per candidate round."""
    if any(
        item.get("rejection_type") == "lock_collision"
        or "locked_title_exact_duplicate" in item.get("reasons", [])
        for item in rejections
    ):
        return state.record_lock_collision()
    return None



def _ai_editor_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["titles"],
        "properties": {
            "titles": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["candidate_id", "title", "thumbnail_text"],
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "title": {"type": "string", "minLength": 1},
                        "thumbnail_text": {
                            "type": "string",
                            "minLength": 1,
                            "pattern": r"^([^\n]{1,14}|[^\n]{1,11}\n[^\n]{1,14}|[^\n]{12}\n[^\n]{1,13}|[^\n]{13}\n[^\n]{1,12}|[^\n]{14}\n[^\n]{1,11})$",
                        },
                    },
                },
            },
        },
    }


def _run_ai_editor(rows, feedback, history, current_year=None, tone_tag="category-appropriate conversational"):
    if not rows:
        return rows
    if len(rows) > 12:
        raise ValueError("Title & Copy Refiner may receive at most twelve candidates")
    updated = []
    batch_size = 8
    response_schema = _ai_editor_response_schema()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompt = ai_editor_prompt(batch, feedback, current_year=current_year, tone_tag=tone_tag)
        edits, _ = call_role(
            "title_copy_refiner",
            prompt,
            lambda payload, batch=batch: validate_ai_editor_output(payload, batch),
            0.15,
            650,
            history,
            response_schema=response_schema,
        )
        by_id = {row["candidate_id"]: row for row in batch}
        for candidate_id, pair in edits.items():
            item = dict(by_id[candidate_id])
            item["title"] = pair["title"]
            item["thumbnail_text"] = pair["thumbnail_text"]
            item["visual_width"] = visual_width(item["title"])
            item["length_score"] = length_score(item["visual_width"])
            updated.append(item)
    return updated


def validate_post_editor_candidates(rows, thumbnail_text, locked_title):
    """Reapply deterministic Python rules after every Editor pass."""
    accepted, rule_rejections = apply_python_rules(
        rows,
        thumbnail_text=thumbnail_text,
        locked_title=locked_title,
    )
    return accepted, rule_rejections


def best_passing_candidate(rows, title_type):
    """Select an automatic-pass or safe Pending Partial Lock candidate."""
    candidates = []
    for row in rows:
        evaluation = row.get("evaluation", {})
        if row.get("type") != title_type or not isinstance(evaluation, dict) or evaluation.get("semantic_duplicate") is True:
            continue
        scores = evaluation.get("scores", {})
        gates = evaluation.get("hard_gates", {})
        total = scores.get("total")
        if isinstance(total, bool) or not isinstance(total, int):
            continue

        if evaluation.get("passed_hard_gates") is True and evaluation.get("score_pass") is True:
            lock_status = "locked"
        else:
            content = gates.get("content_alignment")
            thumbnail = gates.get("thumbnail_non_overlap")
            expectation = gates.get("expectation_matching")
            thumbnail_result = row.get("thumbnail_gate", {}).get("status")
            pending_gates = [
                gate for gate, status in (
                    ("content_alignment", content),
                    ("thumbnail_non_overlap", thumbnail),
                )
                if status == "pending"
            ]
            # Partial Lock is an internal generation-state lock, never approval:
            # all non-pending gates must pass, at least one gate must be pending,
            # and the normalized score must meet PARTIAL_LOCK_MIN_SCORE (85).
            # No AI-selected overall winner exists; Python selects independently by title type.
            safe_pending = (
                total >= PARTIAL_LOCK_MIN_SCORE
                and bool(pending_gates)
                and content in {"pass", "pending"}
                and thumbnail in {"pass", "pending"}
                and expectation == "pass"
                and thumbnail_result == thumbnail
            )
            if not safe_pending:
                continue
            lock_status = "partial_lock"

        candidates.append({
            **row,
            "hard_gate_pass": lock_status == "locked",
            "lock_status": lock_status,
            "pending_gates": [
                gate for gate, status in evaluation.get("hard_gates", {}).items()
                if status == "pending"
            ],
            "total_score": total,
            "length_score": row.get("length_score", 0),
        })
    ranked = stable_candidate_sort(candidates)
    return ranked[0] if ranked else None


def is_human_review_eligible(row: dict[str, Any]) -> bool:
    """Allow pending, but never failed, Hard Gates into the >=75 human-review queue."""
    evaluation = row.get("evaluation")
    if not isinstance(evaluation, dict) or evaluation.get("semantic_duplicate") is True:
        return False
    scores = evaluation.get("scores")
    gates = evaluation.get("hard_gates")
    thumbnail_gate_result = row.get("thumbnail_gate")
    if not isinstance(scores, dict) or not isinstance(gates, dict):
        return False
    if not isinstance(thumbnail_gate_result, dict):
        return False
    total = scores.get("total")
    if isinstance(total, bool) or not isinstance(total, int) or total < 75 or evaluation.get("semantic_duplicate") is True:
        return False
    thumbnail_status = thumbnail_gate_result.get("status")
    return (
        gates.get("content_alignment") in {"pass", "pending"}
        and gates.get("thumbnail_non_overlap") in {"pass", "pending"}
        and gates.get("expectation_matching") == "pass"
        and thumbnail_status in {"pass", "pending"}
        and gates.get("thumbnail_non_overlap") == thumbnail_status
    )



def _ai_judge_response_schema() -> dict[str, Any]:
    score_properties = {
        key: {"type": "integer", "minimum": 0, "maximum": maximum}
        for key, maximum in AI_SCORE_LIMITS.items()
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["evaluations"],
        "properties": {
            "evaluations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "candidate_id", "scores", "hard_gates", "semantic_duplicate",
                        "duplicate_of", "redundancy_reason", "feedback",
                    ],
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "scores": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": list(AI_SCORE_LIMITS.keys()),
                            "properties": score_properties,
                        },
                        "hard_gates": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "content_alignment", "thumbnail_non_overlap",
                                "expectation_matching", "expectation_score",
                            ],
                            "properties": {
                                "content_alignment": {"type": "string", "enum": ["pass", "fail", "pending"]},
                                "thumbnail_non_overlap": {"type": "string", "enum": ["pass", "fail"]},
                                "expectation_matching": {"type": "string", "enum": ["pass", "fail"]},
                                "expectation_score": {"type": "integer", "minimum": 1, "maximum": 5},
                            },
                        },
                        "semantic_duplicate": {"type": "boolean"},
                        "duplicate_of": {"type": ["string", "null"]},
                        "redundancy_reason": {"type": "string", "maxLength": 80},
                        "feedback": {"type": "string", "maxLength": 100},
                    },
                },
            },
        },
    }


def _evaluate_judge_batch(
    batch_rows, source, thumbnail_text, locked_title, content_context,
    history, role_name, comparison_rows,
):
    prompt = ai_judge_prompt(
        batch_rows,
        source["category_name"],
        [item["title"] for item in source["titles"]],
        thumbnail_text,
        locked_title,
        content_context,
        comparison_rows=comparison_rows,
        source_evidence=source.get("trend_evidence", []),
    )
    validator = lambda payload: validate_ai_judge_output(
        payload, batch_rows, content_context, thumbnail_text,
        comparison_rows=comparison_rows,
    )
    return call_role(
        role_name, prompt, validator, 0.1, 850, history,
        response_schema=_ai_judge_response_schema(),
    )


def _run_ai_judge(rows, source, thumbnail_text, locked_title, content_context, history):
    batch_size = 6
    judge_a_evals = []
    judge_a_meta = {}

    def evaluate_with_fallback(batch):
        nonlocal judge_a_meta
        try:
            result, judge_a_meta = _evaluate_judge_batch(
                batch, source, thumbnail_text, locked_title, content_context,
                history, "candidate_evaluator", rows,
            )
            judge_a_evals.extend(result["evaluations"])
        except JudgeExecutionError as exc:
            message = str(exc).casefold()
            split_markers = (
                "returned no valid structured response",
                "context length",
                "maximum context",
                "prompt too long",
                "too many tokens",
                "response_format",
                "json_schema",
            )
            if len(batch) <= 1 or not any(marker in message for marker in split_markers):
                raise
            midpoint = len(batch) // 2
            evaluate_with_fallback(batch[:midpoint])
            evaluate_with_fallback(batch[midpoint:])

    for start in range(0, len(rows), batch_size):
        evaluate_with_fallback(rows[start:start + batch_size])

    judge_b_meta = judge_a_meta
    judge_a_by_id = {item["candidate_id"]: item for item in judge_a_evals}
    judge_b_by_id = judge_a_by_id
    combined = []
    scored_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate_id = row["candidate_id"]
        judge_a = judge_a_by_id[candidate_id]
        judge_b = judge_b_by_id[candidate_id]
        scores_a = judge_a["scores"]
        scores_b = judge_b["scores"]
        scores = {key: int(scores_a[key]) for key in AI_SCORE_LIMITS}
        scores["length_score"] = row["length_score"]
        scores["excluded_dimensions"] = sorted(set(
            scores_a.get("excluded_dimensions", []) + scores_b.get("excluded_dimensions", [])
        ))
        scores["available_max"] = 100 - sum(
            AI_SCORE_LIMITS[key]
            for key in scores["excluded_dimensions"]
            if key in AI_SCORE_LIMITS
        )
        scores["raw_total"] = sum(scores[key] for key in AI_SCORE_LIMITS) + scores["length_score"]
        scores["normalization"] = "single_judge_single_model"
        scores["total"] = (
            round(scores["raw_total"] * 100 / scores["available_max"])
            if scores["available_max"] else 0
        )
        scored_by_id[candidate_id] = scores

    combined_totals = {
        candidate_id: scores["total"]
        for candidate_id, scores in scored_by_id.items()
    }
    duplicate_consensus = {
        candidate_id: judge_a_by_id[candidate_id].get("duplicate_of")
        for candidate_id in judge_a_by_id
        if (
            judge_a_by_id[candidate_id].get("semantic_duplicate") is True
            and judge_b_by_id[candidate_id].get("semantic_duplicate") is True
            and judge_a_by_id[candidate_id].get("duplicate_of")
            == judge_b_by_id[candidate_id].get("duplicate_of")
        )
    }
    type_by_id = {row["candidate_id"]: row.get("type") for row in rows}
    valid_duplicates = {
        candidate_id: target_id
        for candidate_id, target_id in duplicate_consensus.items()
        if (
            target_id in combined_totals
            and target_id not in duplicate_consensus
            and type_by_id.get(target_id) == type_by_id.get(candidate_id)
            and combined_totals[target_id] > combined_totals[candidate_id]
        )
    }
    for row in rows:
        candidate_id = row["candidate_id"]
        judge_a = judge_a_by_id[candidate_id]
        judge_b = judge_b_by_id[candidate_id]
        scores = scored_by_id[candidate_id]

        gates_a, gates_b = judge_a["hard_gates"], judge_b["hard_gates"]
        gates = {}
        for key in ("content_alignment", "thumbnail_non_overlap", "expectation_matching"):
            left, right = gates_a[key], gates_b[key]
            gates[key] = "fail" if "fail" in (left, right) else "pass" if left == right == "pass" else "pending"
        gates["expectation_score"] = min(
            int(gates_a["expectation_score"]),
            int(gates_b["expectation_score"]),
        )
        duplicate_of = valid_duplicates.get(candidate_id)
        duplicate = duplicate_of is not None
        passed_hard_gates = all(
            gates[key] == "pass"
            for key in ("content_alignment", "thumbnail_non_overlap", "expectation_matching")
        )
        combined.append({
            "candidate_id": candidate_id,
            "scores": scores,
            "hard_gates": gates,
            "semantic_duplicate": duplicate,
            "duplicate_of": duplicate_of,
            "redundancy_reason": (
                " | ".join(
                    value for value in (
                        judge_a.get("redundancy_reason", ""),
                        judge_b.get("redundancy_reason", ""),
                    )
                    if value and value != "None"
                )[:1000] or "None"
            ) if duplicate else "None",
            "feedback": (
                "Single Judge: " + str(judge_a.get("feedback", ""))[:1000]
            ),
            "hard_gate_pass": passed_hard_gates,
            "passed_hard_gates": passed_hard_gates,
            "score_pass": scores["total"] >= AUTO_PASS_MIN_SCORE,
            "judge_reviews": {
                "single_judge": {
                    "manufacturer": judge_a_meta.get("manufacturer"),
                    "model_id": judge_a_meta.get("model_id"),
                    "scores": judge_a["scores"],
                    "hard_gates": judge_a["hard_gates"],
                    "semantic_duplicate": judge_a.get("semantic_duplicate", False),
                },
                "legacy_judge_b_mirror": True,
            },
        })
    return {
        "evaluations": {item["candidate_id"]: item for item in combined},
        "judge_assignments": {
            "single_judge": {
                "manufacturer": judge_a_meta.get("manufacturer"),
                "model_id": judge_a_meta.get("model_id"),
            },
            "legacy_judge_b_mirror": True,
        },
    }


def run_pipeline() -> dict[str, Any]:
    videos = load_json(VIDEOS)

    source = trend_data(videos)
    source["tone_tag"] = str(videos.get("tone_tag") or "category-appropriate conversational").strip()
    source["tone_tag_source"] = "upstream" if videos.get("tone_tag") else "category_fallback"
    history: list[dict[str, Any]] = []
    run_id = str(uuid.uuid4())

    data = {
        "schema_version": 2,
        "pipeline_version": "3.4",
        "run_id": run_id,
        "created_at": stamp(),
        "status": "running",
        "model_execution": "single_model_gemma_4_e4b_it",
        "source": source,
        "attempts": [],
        "candidates": [],
        "final_selection": {"direct": None, "curiosity": None},
        "final_candidates": [],
        "judge_assignments": {},
        "human_review_queue": [],
        "generation_failed": [],
        "model_call_history": history,
        "approval": {
            "status": "pending",
            "approval_method": None,
            "approved_at": None,
            "reviewed_at": None,
            "reviewer_note": "",
            "selected_title_id": None,
            "selected_title_type": None,
            "pending_gates": [],
        },
        "instructions": (
             "Review final_candidates (up to five) and human_review_queue. Select exactly one by candidate ID, "
            "record pending_gates in the exact listed order and a reviewer_note. If Content Alignment is pending, include content, source, evidence, script, 대본, 내용, or 근거; if thumbnail_non_overlap is pending, include thumbnail or 썸네일. Set approval_method=manual. Step 03 requires approval.status=approved."
        ),
        "review_warnings": [],
    }

    source["titles"] = source.get("raw_titles", [])
    source.pop("raw_titles", None)
    count = len(source["titles"])
    trend_percent, pattern_percent, band = source_mix(count)
    source.update({
        "usable_count": count,
        "band": band,
        "trend_percent": trend_percent,
        "general_pattern_percent": pattern_percent,
        "rejected_titles": [],
        "archetypes": [],
    })

    # Template Synthesizer runs when four or fewer usable source titles remain.
    if count <= 4:
        source["archetypes"] = []

        def rerun_category_synthesizer() -> None:
            refreshed, _ = call_role(
                "template_synthesizer",
                category_synthesizer_prompt(
                    source["category_name"],
                    source.get("category_description", ""),
                    source.get("target_audience", "General US YouTube Shorts audience"),
                    current_year=resolve_current_year(source),
                ),
                validate_category_synthesizer_output,
                0.2,
                800,
                history,
            )
            # Store the refreshed archetypes before the sequential Generator calls begin.
            source["archetypes"][:] = refreshed

        rerun_category_synthesizer()

    checkpoint_lock = threading.RLock()
    def checkpoint():
        with checkpoint_lock:
            data["model_call_history"] = history
            data["last_checkpoint_at"] = stamp()
            atomic_save_json(OUTPUT, data)

    checkpoint()
    thumbnail_text = str(videos.get("thumbnail_text") or "").strip()
    content_context = videos.get("content_context") or videos.get("script_content") or ""
    content_context = content_context if isinstance(content_context, str) else ""
    data["semantic_review"] = "Candidate Evaluator integrated; no separate Filter or embedding service"

    state = PipelineState()
    locked: dict[str, dict[str, Any]] = {}
    all_evaluated: list[dict[str, Any]] = []
    feedback = ""
    next_order = 0
    avoid_locked = False
    path_b = False

    while state.attempt_count <= MAX_ATTEMPTS and not state.complete:
        attempt = state.attempt_count
        print(
            f"[Step 02] === Round {attempt}/{MAX_ATTEMPTS} "
            f"(locked={list(locked.keys())}) ===",
            flush=True,
        )
        missing_type = state.missing_type
        partial = missing_type is not None
        locked_title = next(iter(locked.values()))["title"] if locked else ""
        generator_roles = (
            ["direct_title_copy_generator"] if partial and missing_type == "direct"
            else ["curiosity_title_copy_generator"] if partial and missing_type == "curiosity"
            else ["direct_title_copy_generator", "curiosity_title_copy_generator"]
        )
        generation_feedback = feedback
        if avoid_locked and locked_title:
            generation_feedback += f"\nAvoid phrasing similar to: {locked_title}"
            avoid_locked = False

        generated = []
        generation_errors = []
        if len(generator_roles) == 2:
            sequential_rows, sequential_errors = _run_generators_sequential(
                source, source["archetypes"], generation_feedback,
                locked_title, attempt, next_order, history,
            )
            for role in generator_roles:
                rows = sequential_rows.get(role, [])
                generated.extend(rows)
                error = sequential_errors.get(role)
                if error is not None:
                    if isinstance(error, RoleExecutionError):
                        raise error
                    generation_errors.append({
                        "role": role,
                        "error": f"{type(error).__name__}: {str(error)[:500]}",
                    })
            # Reserve six deterministic order slots per generator (12 total),
            # even when one role fails, so the next attempt cannot reuse an index.
            next_order += 12
        else:
            role = generator_roles[0]
            try:
                rows = _run_generator(
                    role, source, source["archetypes"], generation_feedback,
                    locked_title, attempt, next_order, history,
                )
                generated.extend(rows)
                next_order += len(rows)
            except RoleExecutionError:
                raise
            except Exception as exc:
                generation_errors.append({"role": role, "error": f"{type(exc).__name__}: {str(exc)[:500]}"})

        for row in generated:
            row["visual_width"] = visual_width(row["title"])
            row["length_score"] = length_score(row["visual_width"])
        data["candidates"].extend(dict(row) for row in generated)

        rule_accepted, rule_rejected = apply_python_rules(
            generated,
            thumbnail_text=thumbnail_text,
            locked_title=locked_title,
        )
        # Immediately retry only the title type with zero candidates passing Python rules.
        retry_types = [missing_type] if partial else ["direct", "curiosity"]
        role_by_type = {"direct": "direct_title_copy_generator", "curiosity": "curiosity_title_copy_generator"}
        for title_type in retry_types:
            if any(row.get("type") == title_type for row in rule_accepted):
                continue
            retry_role = role_by_type[title_type]
            retry_feedback = (
                f"Zero {title_type} candidates passed Python rules. "
                "Generate six new, distinct titles and avoid forbidden or overlapping wording."
            )
            try:
                retry_rows = _run_generator(
                    retry_role, source, source["archetypes"], retry_feedback,
                    locked_title, attempt, next_order, history,
                )
                next_order += 6
                generated.extend(retry_rows)
                data["candidates"].extend(dict(row) for row in retry_rows)
                retry_accepted, retry_rejections = apply_python_rules(
                    retry_rows,
                    thumbnail_text=thumbnail_text,
                    locked_title=locked_title,
                )
                rule_accepted.extend(retry_accepted)
                rule_rejected.extend(retry_rejections)
                data["attempts"].append({
                    "attempt": attempt,
                    "status": "zero_pass_generator_retry",
                    "role": retry_role,
                    "title_type": title_type,
                    "retry_generated_count": len(retry_rows),
                    "retry_pass_count": sum(1 for row in rule_accepted if row.get("type") == title_type),
                })
            except RoleExecutionError:
                raise
            except Exception as exc:
                generation_errors.append({
                    "role": retry_role,
                    "zero_pass_retry": True,
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                })
        if not generated:
            data["attempts"].append({
                "attempt": attempt,
                "status": "generator_failed_after_zero_pass_retry",
                "generator_errors": generation_errors,
                "generated_count": 0,
            })
            if attempt >= MAX_ATTEMPTS:
                break
            state.consume_attempt()
            checkpoint()
            feedback = "Both title generators failed. Retry the missing title types with six valid candidates each."
            continue
        # Partial Lock may evaluate only the missing title type. In a full round,
        # keep a stable shortlist with at most four candidates per type.
        selected_pool = [
            row for row in rule_accepted
            if not partial or row.get("type") == missing_type
        ]
        ranked_pool = stable_candidate_sort([
            {
                **row,
                "hard_gate_pass": False,
                "total_score": 0,
                "length_score": row.get("length_score", 0),
            }
            for row in selected_pool
        ])
        if partial:
            selected = [dict(row) for row in ranked_pool[:4]]
        else:
            selected = [
                dict(row)
                for title_type in ("direct", "curiosity")
                for row in [item for item in ranked_pool if item.get("type") == title_type][:4]
            ]
            selected = stable_candidate_sort(selected)
        candidate_rejections = []

        collision_action = record_candidate_lock_collision(state, rule_rejected)
        lock_collision = collision_action == "regenerate_with_locked_title_avoidance"
        if lock_collision:
            avoid_locked = True
            data["attempts"].append({
                "attempt": attempt,
                "status": "lock_collision_limit",
                "generated_count": len(generated),
                "rule_rejections": rule_rejected,
                "candidate_rejections": candidate_rejections,
            })
            if attempt >= MAX_ATTEMPTS:
                break
            state.consume_attempt()
            checkpoint()
            continue

        if not selected:
            if partial:
                has_valid_target = any(
                    row.get("type") == missing_type and is_human_review_eligible(row)
                    for row in all_evaluated
                )
                action = state.record_partial_lock_empty(has_valid_target)
            else:
                action = state.record_candidate_count(0)
            data["attempts"].append({
                "attempt": attempt,
                "status": "no_python_candidates",
                "generated_count": len(generated),
                "generator_errors": generation_errors,
                "rule_rejections": rule_rejected,
                "candidate_rejections": candidate_rejections,
                "consecutive_k_zero": state.consecutive_k_zero,
            })
            checkpoint()
            if action == "retry_generator":
                feedback = "No candidates passed Python rule checks. Change the angle and avoid prior rejected wording."
                continue
            path_b = action == "path_b"
            break

        state.record_candidate_count(len(selected))
        try:
            edited = _run_ai_editor(
                selected, feedback, history, resolve_current_year(source),
                tone_tag=source.get("tone_tag", "category-appropriate conversational"),
            )
            edited, post_editor_rejections = validate_post_editor_candidates(
                edited, thumbnail_text, locked_title
            )
            if not edited:
                data["attempts"].append({
                    "attempt": attempt,
                    "status": "post_editor_all_candidates_rejected",
                    "generated_count": len(generated),
                    "post_editor_rejections": post_editor_rejections,
                })
                checkpoint()
                if attempt >= MAX_ATTEMPTS:
                    break
                state.consume_attempt()
                feedback = "Editor output violated title constraints. Regenerate distinct candidates and preserve the locked title."
                continue
            judge_result = _run_ai_judge(edited, source, thumbnail_text, locked_title, content_context, history)
            evaluations = judge_result["evaluations"]
            data["judge_assignments"] = judge_result.get("judge_assignments", {})
        except RoleExecutionError:
            raise
        except Exception as exc:
            data["attempts"].append({
                "attempt": attempt,
                "status": "editor_or_judge_failed",
                "error": f"{type(exc).__name__}: {str(exc)[:700]}",
            })
            checkpoint()
            if attempt >= MAX_ATTEMPTS:
                break
            state.consume_attempt()
            feedback = "The prior evaluation failed. Regenerate valid candidates and return complete JSON."
            continue

        evaluated = []
        for row in edited:
            evaluation = evaluations[row["candidate_id"]]
            if evaluation.get("semantic_duplicate") is True:
                evaluation["passed_hard_gates"] = False
                evaluation["hard_gate_pass"] = False
                evaluation["score_pass"] = False
            gate = thumbnail_gate(
                row["title"],
                row.get("thumbnail_text", ""),
                semantic_review_status=evaluation["hard_gates"]["thumbnail_non_overlap"],
            )
            evaluation["hard_gates"]["thumbnail_non_overlap"] = gate["status"]
            evaluation["passed_hard_gates"] = (
                evaluation["hard_gates"]["content_alignment"] == "pass"
                and gate["status"] == "pass"
                and evaluation["hard_gates"]["expectation_matching"] == "pass"
            )
            evaluation["hard_gate_pass"] = evaluation["passed_hard_gates"]
            row = dict(row)
            row["thumbnail_gate"] = gate
            row["evaluation"] = evaluation
            evaluated.append(row)
            all_evaluated.append(row)
            for stored in data["candidates"]:
                if stored["candidate_id"] == row["candidate_id"]:
                    stored.update({
                        "title": row["title"],
                        "thumbnail_text": row["thumbnail_text"],
                        "visual_width": row["visual_width"],
                        "length_score": row["length_score"],
                        "thumbnail_gate": gate,
                        "evaluation": evaluation,
                    })

        # Candidate Evaluator scores and de-duplicates; Python retains one best candidate per title type.

        # Preserve the existing single Editor revision when candidates remain below the required thresholds.
        revision_targets = [
            row for row in evaluated
            if (
                not row["evaluation"].get("semantic_duplicate", False)
                and row["evaluation"]["hard_gates"].get("expectation_matching") == "pass"
                and all(
                    row["evaluation"]["hard_gates"].get(gate) in {"pass", "pending"}
                    for gate in ("content_alignment", "thumbnail_non_overlap")
                )
                and 70 <= row["evaluation"]["scores"]["total"] <= 84
            )
        ]
        revision_consumed = bool(revision_targets and state.allow_editor_revision())
        if revision_consumed:
            try:
                revision_feedback = "\n".join(
                    f"{row['title']}: {row['evaluation']['scores']['total']} points; "
                    f"{row['evaluation']['feedback']}"
                    for row in revision_targets
                )
                revised = _run_ai_editor(
                    revision_targets, revision_feedback, history, resolve_current_year(source),
                    tone_tag=source.get("tone_tag", "category-appropriate conversational"),
                )
                revised, revision_rejections = validate_post_editor_candidates(
                    revised, thumbnail_text, locked_title
                )
                if not revised:
                    raise ValueError(
                        "Editor revision candidates failed post-Editor deterministic/semantic validation: "
                        + json.dumps(revision_rejections, ensure_ascii=False)
                    )
                replacements = {row["candidate_id"]: row for row in revised}
                rejected_revision_ids = sorted(
                    {row["candidate_id"] for row in revision_targets} - set(replacements)
                )
                if rejected_revision_ids:
                    data["review_warnings"].append(
                        "Editor revision validation rejected candidate IDs "
                        + ", ".join(rejected_revision_ids)
                        + "; their last valid pre-revision titles were retained and re-judged "
                        "in the complete candidate pool."
                    )

                # A rejected Editor variant is not a reason to discard its previously
                # validated candidate. Keep that original title in the full Judge pool.
                # Successful replacements and retained originals are then evaluated together.
                judge_rows = []
                for original_row in evaluated:
                    judge_row = dict(original_row)
                    replacement = replacements.get(original_row["candidate_id"])
                    if replacement is not None:
                        judge_row.update(replacement)
                    judge_rows.append(judge_row)

                revised_judge_result = _run_ai_judge(
                    judge_rows, source, thumbnail_text, locked_title, content_context, history
                )
                revised_evaluations = revised_judge_result["evaluations"]
                data["judge_assignments"] = revised_judge_result.get("judge_assignments", data.get("judge_assignments", {}))

                # Stage every revised title and full-pool evaluation before mutating
                # evaluated/data, so an exception cannot leave a partially applied revision.
                staged_updates = []
                for row in judge_rows:
                    candidate_id = row["candidate_id"]
                    new_eval = revised_evaluations[candidate_id]
                    new_gate = thumbnail_gate(
                        row["title"],
                        row.get("thumbnail_text", ""),
                        semantic_review_status=new_eval["hard_gates"]["thumbnail_non_overlap"],
                    )
                    new_eval["hard_gates"]["thumbnail_non_overlap"] = new_gate["status"]
                    new_eval["passed_hard_gates"] = (
                        new_eval["hard_gates"]["content_alignment"] == "pass"
                        and new_gate["status"] == "pass"
                        and new_eval["hard_gates"]["expectation_matching"] == "pass"
                    )
                    new_eval["hard_gate_pass"] = new_eval["passed_hard_gates"]
                    row["thumbnail_gate"], row["evaluation"] = new_gate, new_eval
                    staged_updates.append(row)

                for row in staged_updates:
                    candidate_id = row["candidate_id"]
                    original = next(
                        item for item in evaluated if item["candidate_id"] == candidate_id
                    )
                    original.update(row)
                    for stored in data["candidates"]:
                        if stored["candidate_id"] == candidate_id:
                            stored.update({
                                "title": row["title"],
                                "thumbnail_text": row["thumbnail_text"],
                                "visual_width": row["visual_width"],
                                "length_score": row["length_score"],
                                "thumbnail_gate": row["thumbnail_gate"],
                                "evaluation": row["evaluation"],
                            })
            except RoleExecutionError:
                raise
            except Exception as exc:
                data["review_warnings"].append(
                    f"Integrated Editor revision failed and original candidate versions were retained: {type(exc).__name__}: {exc}"
                )

            # Revised candidates continue through the same per-type state machine.

        for title_type in ("direct", "curiosity"):
            if title_type in locked:
                continue
            best = best_passing_candidate(evaluated, title_type)
            if best is not None:
                locked[title_type] = best
                state.lock(title_type, best)

        data["attempts"].append({
            "attempt": attempt,
            "status": "evaluated",
            "generated_count": len(generated),
            "generator_errors": generation_errors,
            "rule_rejections": rule_rejected,
            "candidate_rejections": candidate_rejections,
            "selected_ids": [row["candidate_id"] for row in evaluated],
            "locked_types": sorted(locked),
            "partial_lock": state.partial_lock,
        })
        checkpoint()
        if state.complete:
            break
        feedback = "\n".join(
            f"{row['type']} {row['title']}: {row['evaluation']['scores']['total']} points; "
            f"gates={row['evaluation']['hard_gates']}; {row['evaluation']['feedback']}"
            for row in evaluated
        )
        if not state.advance_after_round():
            break

    if not path_b and not state.complete and state.attempt_count >= MAX_ATTEMPTS:
        target_types = {state.missing_type} if state.partial_lock else {"direct", "curiosity"}
        has_valid_candidate = any(
            row.get("type") in target_types and is_human_review_eligible(row)
            for row in all_evaluated
        )
        path_b = not has_valid_candidate

    if path_b:
        _apply_path_b_fallback(data, locked)
    else:
        for title_type in ("direct", "curiosity"):
            if title_type in locked:
                row = locked[title_type]
                data["final_selection"][title_type] = {
                    "candidate_id": row["candidate_id"],
                    "title": row["title"],
                    "thumbnail_text": row["thumbnail_text"],
                    "score": row["evaluation"]["scores"]["total"],
                    "status": (
                        "human_review_required"
                        if row.get("lock_status") == "partial_lock"
                        else "locked"
                    ),
                    "pending_gates": list(row.get("pending_gates", [])),
                    "approval_status": (
                        "pending_human_verification"
                        if row.get("lock_status") == "partial_lock"
                        else "hard_gates_passed"
                    ),
                }
                if row.get("lock_status") == "partial_lock":
                    data["human_review_queue"].append({
                        "type": title_type,
                        "candidate_id": row["candidate_id"],
                        "title": row["title"],
                        "thumbnail_text": row["thumbnail_text"],
                        "score": row["evaluation"]["scores"]["total"],
                        "reason": "partial_lock_pending_hard_gate",
                        "pending_gates": list(row.get("pending_gates", [])),
                    })
                continue
            eligible = [
                row for row in all_evaluated
                if row["type"] == title_type and is_human_review_eligible(row)
            ]
            eligible = stable_candidate_sort([
                {
                    **row,
                    "hard_gate_pass": row["evaluation"]["passed_hard_gates"],
                    "total_score": row["evaluation"]["scores"]["total"],
                    "length_score": row["length_score"],
                }
                for row in eligible
            ])
            best = eligible[0] if eligible else None
            if best and best["evaluation"]["scores"]["total"] >= 75:
                data["final_selection"][title_type] = {
                    "candidate_id": best["candidate_id"],
                    "title": best["title"],
                    "thumbnail_text": best["thumbnail_text"],
                    "score": best["evaluation"]["scores"]["total"],
                    "status": "human_review_required",
                }
                data["human_review_queue"].append({
                    "type": title_type,
                    "candidate_id": best["candidate_id"],
                    "title": best["title"],
                    "thumbnail_text": best["thumbnail_text"],
                    "score": best["evaluation"]["scores"]["total"],
                    "reason": "fallback_review_or_pending_hard_gate",
                    "pending_gates": [
                        gate for gate, status in best["evaluation"]["hard_gates"].items()
                        if status == "pending"
                    ],
                })
            else:
                data["generation_failed"].append({
                    "type": title_type,
                    "best_candidate": {
                        "candidate_id": best["candidate_id"],
                        "title": best["title"],
                        "thumbnail_text": best["thumbnail_text"],
                        "score": best["evaluation"]["scores"]["total"],
                    } if best else None,
                })

    # Retain up to five highest-ranked candidates for explicit operator approval.
    final_pool = []
    for row in all_evaluated:
        evaluation = row.get("evaluation", {})
        scores = evaluation.get("scores", {}) if isinstance(evaluation, dict) else {}
        total = scores.get("total")
        if (
            isinstance(total, bool)
            or not isinstance(total, int)
            or total < 75
            or evaluation.get("semantic_duplicate") is True
            or not is_human_review_eligible(row)
        ):
            continue
        final_pool.append({
            **row,
            "hard_gate_pass": evaluation.get("passed_hard_gates") is True,
            "total_score": total,
            "length_score": row.get("length_score", 0),
        })
    final_pool = stable_candidate_sort(final_pool)
    # Keep each candidate ID unique across repeated evaluation rounds.
    unique_final_pool = []
    seen_final_ids = set()
    for row in final_pool:
        candidate_id = row.get("candidate_id")
        if candidate_id in seen_final_ids:
            continue
        seen_final_ids.add(candidate_id)
        unique_final_pool.append(row)
    final_pool = unique_final_pool
    final_candidates = []
    # Normalize queue entries by the exact key Step 03 validates.
    unique_queue = []
    queued_keys = set()
    for item in data["human_review_queue"]:
        if not isinstance(item, dict):
            continue
        key = (item.get("candidate_id"), item.get("type"))
        if key in queued_keys:
            continue
        queued_keys.add(key)
        unique_queue.append(item)
    data["human_review_queue"] = unique_queue
    queued_ids = set(queued_keys)
    for row in final_pool[:5]:
        evaluation = row["evaluation"]
        gates = evaluation["hard_gates"]
        pending_gates = [
            gate for gate in ("content_alignment", "thumbnail_non_overlap")
            if gates.get(gate) == "pending"
        ]
        thumbnail_status = row.get("thumbnail_gate", {}).get("status")
        is_locked = (
            evaluation.get("passed_hard_gates") is True
            and evaluation.get("scores", {}).get("total", 0) >= 85
            and thumbnail_status == "pass"
        )
        finalist = {
            "candidate_id": row["candidate_id"],
            "title": row["title"],
            "thumbnail_text": row["thumbnail_text"],
            "type": row["type"],
            "score": evaluation["scores"]["total"],
            "status": "locked" if is_locked else "human_review_required",
            "pending_gates": pending_gates,
        }
        final_candidates.append(finalist)
        queue_key = (finalist["candidate_id"], finalist["type"])
        if not is_locked and queue_key not in queued_ids:
            data["human_review_queue"].append({
                "type": finalist["type"],
                "candidate_id": finalist["candidate_id"],
                "title": finalist["title"],
                "thumbnail_text": finalist["thumbnail_text"],
                "score": finalist["score"],
                "reason": "top_five_finalist_review",
                "pending_gates": pending_gates,
            })
            queued_ids.add(queue_key)
    data["final_candidates"] = final_candidates

    if not content_context.strip():
        data["review_warnings"].append(
            "Content Alignment cannot be fully verified: Step 01 input contains no script/content_context. "
            "Candidate Evaluator marks this Hard Gate pending."
        )
    latest_by_role = {}
    for item in history:
        if item.get("status") == "success":
            latest_by_role[item["role"]] = item

    def resolved_model(role):
        return latest_by_role.get(role) or {}

    gen_a_model = resolved_model("direct_title_copy_generator")
    gen_b_model = resolved_model("curiosity_title_copy_generator")
    editor_model = resolved_model("title_copy_refiner")
    judge_model = resolved_model("candidate_evaluator")
    judge_b_model = judge_model
    shared_model = {
        "manufacturer": editor_model.get("manufacturer") or "Google",
        "model_id": editor_model.get("model_id") or _gemma_model_entry()[0],
    }
    data["manufacturer_separation"] = {
        "mode": "single_model",
        "single_model_mode": True,
        "shared_model": shared_model,
        "generator": sorted({
            value for value in (
                gen_a_model.get("manufacturer"),
                gen_b_model.get("manufacturer"),
            ) if value
        }),
        "generator_independent": False,
        "editor": editor_model.get("manufacturer") or "Google",
        "judge_a": {"manufacturer": judge_model.get("manufacturer"), "model_id": judge_model.get("model_id")},
        "judge_b": {"manufacturer": judge_b_model.get("manufacturer"), "model_id": judge_b_model.get("model_id")},
        "judges_independent": False,
        "valid": True,
        "independence_note": (
            "All Step 02 roles use the same Gemma-4-E4B-it model. A single Judge evaluation is used; "
            "the former duplicate Judge B call was removed for runtime efficiency."
        ),
    }
    data["status"] = (
        "awaiting_manual_review"
        if data["final_candidates"] or data["human_review_queue"] or any(data["final_selection"].values())
        else "generation_failed"
    )
    data["model_call_history"] = history
    checkpoint()
    return data


def output_path_label() -> str:
    if isinstance(OUTPUT, Path):
        try:
            return OUTPUT.relative_to(ROOT).as_posix()
        except ValueError:
            return str(OUTPUT)
    return f"{Path(__file__).stem}.json"


def _write_github_output(name: str, value: str) -> None:
    output_path = os.getenv("GITHUB_OUTPUT", "").strip()
    if not output_path:
        return
    if not _GITHUB_OUTPUT_NAME_RE.fullmatch(name):
        raise ValueError("Invalid GitHub Actions output name.")
    if "\n" in value or "\r" in value:
        raise ValueError("GitHub Actions output values must be single-line.")
    with Path(output_path).open("a", encoding="utf-8") as stream:
        stream.write(f"{name}={value}\n")


def main() -> None:
    configure_run_paths()
    _write_github_output("result_file", output_path_label())
    result = run_pipeline()
    print(f"Step 02 Shorts Title Pipeline completed: {result['status']}; saved {output_path_label()}")
    if result.get("status") == "generation_failed":
        raise SystemExit(1)



if __name__ == "__main__":
    main()

