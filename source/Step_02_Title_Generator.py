#!/usr/bin/env python3
"""Step 02: Shorts title pipeline using one Gemma-4-E4B-it model and one Candidate Evaluator evaluation."""
from __future__ import annotations

import atexit
import difflib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen



# Input discovery supports the Step 01 sample at repository root and legacy dated data runs.
_RUN_NAME_RE = re.compile(r"^\d{8}$")
STEP01_INPUT_FILENAME = "Step_01_Collect_Candidates.json"
LEGACY_STEP01_INPUT_FILENAME = "Step_01_YT_Most_Population.json"  # Read-only compatibility for legacy Step 01 artifacts.
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SIMILARITY_WORD_TOKEN_RE = re.compile(r"[$€£¥]?\w+(?:[.,]\d+)?(?:[+#%]+)?", re.UNICODE)
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_THUMBNAIL_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?")
_JSON_FENCE_OPEN_RE = re.compile(r"^\x60{3}(?:json)?\s*", re.IGNORECASE)
_JSON_FENCE_CLOSE_RE = re.compile(r"\s*\x60{3}$")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_GITHUB_OUTPUT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_THUMBNAIL_TEXT_SCHEMA = {"type": "string", "minLength": 1, "maxLength": 26}
def current_run_dir(data_root):
    candidates = [
        path for path in data_root.iterdir()
        if path.is_dir() and _RUN_NAME_RE.fullmatch(path.name)
        and ((path / STEP01_INPUT_FILENAME).is_file() or (path / LEGACY_STEP01_INPUT_FILENAME).is_file())
    ] if data_root.exists() else []
    if not candidates:
        raise FileNotFoundError("No Step 01 input JSON was found beside this script or in a YYYYMMDD run folder.")
    return max(candidates, key=lambda item: item.name)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))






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
        flash_attention = os.getenv("STEP02_FLASH_ATTN", "on").strip().lower()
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
    except HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        detail = detail[:1200] or "no response body"
        raise RuntimeError(
            f"Gemma-4-E4B-it inference request failed: HTTP {exc.code}: {detail}"
        ) from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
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


# --- Inlined from Template_Synthesizer role ---
def template_synthesizer_prompt(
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


def validate_template_synthesizer_output(payload: dict[str, Any]) -> list[dict[str, str]]:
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
def title_copy_refiner_prompt(rows, feedback="", current_year: int | None = None, tone_tag="category-appropriate conversational"):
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
Thumbnail text: prefer 2–4 words and 12–22 characters; hard maximum 5 words, 26 characters, 2 lines, and 14 characters per line. Use a complete, natural US English phrase, never a clipped possessive/adjective fragment. Keep it complementary to its title; do not repeat two consecutive content words.
Current year: {year}. Tone: {tone_tag}.
Feedback: {feedback or "None"}
Candidates: {json.dumps(brief, ensure_ascii=False)}
Return JSON only: {{"candidates":[{{"candidate_id":"...","title":"...","thumbnail_text":"..."}}]}}"""


def validate_title_copy_refiner_output(payload, rows):
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise ValueError("Title & Copy Refiner response must contain a candidates list")
    expected = {row["candidate_id"] for row in rows}
    edits = {}
    for item in payload["candidates"]:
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

# --- Title and thumbnail pair generators ---
def _title_copy_generator_prompt(data, feedback="", locked="", archetypes=None, title_type="direct"):
    titles = [row.get("title", "") for row in data.get("titles", []) if row.get("title")][:10]
    evidence = [
        {
            "r": item.get("rank"),
            "t": str(item.get("title", ""))[:140],
            "c": str(item.get("context", ""))[:640],
            "v": item.get("views"),
            "l": item.get("likes"),
            "lr": item.get("like_rate"),
            "vph": item.get("views_per_hour"),
        }
        for item in data.get("trend_evidence", [])[:10]
        if isinstance(item, dict) and item.get("title")
    ]
    patterns = archetypes or data.get("archetypes", [])
    evidence_text = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    pattern_text = json.dumps(patterns, ensure_ascii=False, separators=(",", ":"))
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
Step 1 evidence (top 10 sorted by views/hour, then views and like rate; r=rank, t=title, c=clean context with uploader text and tags, v=views, l=likes, lr=like/view ratio, vph=views/hour): {evidence_text}
Observed category-neutral title patterns: {json.dumps(data.get("hook_patterns", {}), ensure_ascii=False, separators=(",", ":"))}
Category archetypes: {pattern_text}
Shared rules:
- Use natural US English. Never invent events, relationships, motives, dates, or people. Each context belongs only to its paired title; it combines cleaned uploader text and tags, which are unverified hints.
- Keep titles clear, natural, and within visual width 48–58.
- Thumbnail: 2–4 words preferred, 5 maximum; 12–22 characters preferred, 26 maximum; 1–2 lines, 14 characters maximum per line. Prefer common words of 8 letters or fewer. Never cut, abbreviate, or output a partial word. It must read as a complete, natural English phrase.
- Make thumbnail copy complement the title; avoid repeating key wording or two consecutive content words.
- Use archetypes as reusable structures, not factual claims. Evidence is sorted by views per hour, with views and like/view ratio as secondary signals. Use the performance metrics and aggregate hook-pattern summary only to weigh which title structures drew stronger response; they never establish video content. Tags are weak topic hints, not proof.
- Create an original title angle. Do not copy or lightly rephrase any Step 1 title, preserve its sentence skeleton, or reuse four or more consecutive distinctive words. Keep names and necessary topic terms when needed.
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

def direct_title_copy_generator_prompt(data, feedback="", locked="", archetypes=None):
    return _title_copy_generator_prompt(data, feedback, locked, archetypes, "direct")


def curiosity_title_copy_generator_prompt(data, feedback="", locked="", archetypes=None):
    return _title_copy_generator_prompt(data, feedback, locked, archetypes, "curiosity")


# --- Inlined from Candidate Evaluator role ---
AI_SCORE_LIMITS = {
    "content_alignment": 30,
    "click_potential": 25,
    "clarity": 15,
    "novelty": 10,
    "retention_potential": 10,
    "thumbnail_synergy": 5,
}


def candidate_evaluator_prompt(
    rows, category_name, source_titles, locked_title="",
    comparison_rows=None, source_evidence=None, pattern_summary=None,
):
    evidence_brief = [
        {
            "r": item.get("rank"),
            "t": str(item.get("title", ""))[:140],
            "c": str(item.get("context", ""))[:640],
            "v": item.get("views"),
            "l": item.get("likes"),
            "lr": item.get("like_rate"),
        }
        for item in (source_evidence or [])[:10]
        if isinstance(item, dict) and item.get("title")
    ]
    brief = [
        {"candidate_id": row["candidate_id"], "title": row["title"], "thumbnail_text": row["thumbnail_text"], "type": row["type"],
         "source_rank": row.get("source_rank"),
         "visual_width": row["visual_width"], "length_score": row["length_score"]}
        for row in rows
    ]
    comparison_brief = [
        {"candidate_id": row["candidate_id"], "title": row["title"], "thumbnail_text": row.get("thumbnail_text", ""), "type": row["type"]}
        for row in (comparison_rows if comparison_rows is not None else rows)
    ]
    return f"""Role: Candidate Evaluator
Evaluate every English title and thumbnail-text pair for category: {category_name}.
Step 1 titles and paired contexts are source evidence. Context combines cleaned uploader text and tags; both are unverified metadata and must not be blended across videos.
Available Step 1 evidence (progressive ranked window; each candidate's source_rank identifies its only factual anchor; r=rank, t=title, c=context, v=views, l=likes, lr=like/view ratio, vph=views/hour): {json.dumps(evidence_brief, ensure_ascii=False, separators=(",", ":"))}
Observed category-neutral title patterns: {json.dumps(pattern_summary or {}, ensure_ascii=False, separators=(",", ":"))}
Use only the source title/context whose rank equals each candidate's source_rank to verify that candidate's content. Do not mix facts across evidence rows; other ranks are comparison context only. Compare each candidate title against all Step 1 titles for distinctive phrase overlap and sentence-structure imitation. Exact or lightly edited copies are not original, even if they are accurate. Views per hour are the primary ranking signal, with views and like/view ratio as secondary engagement signals; use them and aggregate title-pattern frequencies to calibrate click_potential, never as evidence of video content. This metadata does not verify the actual video.
Each candidate includes its own thumbnail_text. Evaluate the pair together.
Locked title to avoid: {locked_title or "None"}

Hard Gates:
1. Content Alignment: assess consistency with the candidate's paired Step 1 title/context. Do not mark pending; reject concrete claims not explicitly supported by its title or uploader text. Treat tags as weak hints, never as proof of events.
2. Thumbnail Non-overlap, Completeness, and Natural English: require idiomatic US English, grammatical word order, and a complete standalone phrase that complements the title. Fail awkward constructions, unnatural word order, clipped fragments, or possessive/adjective phrases missing their noun, even when every token is a valid word. For example, "Names You See Appearing" is awkward and should fail. Score grammar and idiomatic phrasing under Clarity and Thumbnail Synergy.
3. Expectation Matching: return expectation_score as a JSON integer from 1 to 5 only (never 0, null, a float, or a string); it passes only at >= 3. If uncertain, choose 1 (fail), never 0. The expectation_matching gate must agree with the score.

Score dimensions (maximum 95; Python adds length up to 5):
Content Alignment 30, Click Potential 25, Clarity 15 (clear, grammatical, idiomatic title and thumbnail English), Novelty 10 (distinct from Step 1 source-title wording and structure), Retention Potential 10, Thumbnail Synergy 5 (natural, complementary thumbnail wording).

Keep feedback under 100 characters and redundancy_reason under 80 characters. Never include a double-quote character (") inside any string value; use single quotes (') for quoted phrases instead. Output compact single-line JSON with no indentation or unnecessary whitespace.

Semantic duplicate review (integrated into this single Candidate Evaluator call):
- Compare each candidate being evaluated against every entry in the global comparison list, including candidates outside this batch and across Direct and Curiosity types.
- Mark semantic_duplicate=true only when another candidate expresses substantially the same promise, angle, or information.
- For each duplicate, set duplicate_of to the stronger candidate's exact candidate_id and provide a concise redundancy_reason.
- Shared topics alone do not make candidates duplicates; preserve distinct framing and curiosity mechanisms.
- Preserve distinct Direct and Curiosity options when both styles have eligible candidates.
- Never invent similarity scores or claim evidence that was not supplied.

Score every candidate independently and consistently. Python selects exactly one eligible winner by highest AI-evaluated total score, using the existing deterministic tie-break order.
Calculate each candidate total exactly: raw_total = six AI dimension scores + supplied Python length_score; available_max = 100 minus points excluded for pending dimensions; normalized total = round(raw_total / available_max * 100).
Every candidate in the current batch must receive exactly one evaluation. Do not output evaluations for comparison-list entries outside this batch.
Global candidates for duplicate comparison: {json.dumps(comparison_brief, ensure_ascii=False, separators=(",", ":"))}
Candidates to evaluate in this batch: {json.dumps(brief, ensure_ascii=False, separators=(",", ":"))}
Return JSON only:
{{"evaluations":[{{"candidate_id":"...","scores":{{"content_alignment":0,"click_potential":0,"clarity":0,"novelty":0,"retention_potential":0,"thumbnail_synergy":0}},
"hard_gates":{{"content_alignment":"pass|fail|pending","thumbnail_non_overlap":"pass|fail","expectation_matching":"pass|fail","expectation_score":1}},
"semantic_duplicate":false,"duplicate_of":null,"redundancy_reason":"None","feedback":"..."}}]}}
"""


def validate_candidate_evaluator_output(
    payload: dict[str, Any],
    rows,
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
    # Cross-batch duplicate targets are validated after all Candidate Evaluator batches are merged.
    return {"evaluations": output}


# --- Step 02 model execution errors ---
class RoleExecutionError(RuntimeError):
    """Raised when the fixed Gemma-4-E4B-it model cannot complete a Step 02 role request."""


class CandidateEvaluatorExecutionError(RoleExecutionError):
    """Raised when either Candidate Evaluator evaluation request cannot complete."""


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
    tokens = _SIMILARITY_WORD_TOKEN_RE.findall(normalized)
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


THUMBNAIL_OVERLAP_STOP_WORDS = frozenset({
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "is", "it", "for",
    "with", "at", "by",
})


def source_title_similarity(left: str, right: str) -> tuple[float, float]:
    """Return content-token Jaccard and normalized wording similarity."""
    token_similarity = jaccard_similarity(left, right)
    wording_similarity = difflib.SequenceMatcher(
        None, normalize_title(left), normalize_title(right)
    ).ratio()
    return token_similarity, wording_similarity


def shares_four_distinctive_words(left: str, right: str) -> bool:
    """Detect a copied run of four consecutive non-stopword title tokens."""
    left_words = [
        word for word in normalize_title(left).split()
        if word not in STOP_WORDS
    ]
    right_words = [
        word for word in normalize_title(right).split()
        if word not in STOP_WORDS
    ]
    if len(left_words) < 4 or len(right_words) < 4:
        return False
    right_phrases = {
        tuple(right_words[index:index + 4])
        for index in range(len(right_words) - 3)
    }
    return any(
        tuple(left_words[index:index + 4]) in right_phrases
        for index in range(len(left_words) - 3)
    )


def apply_python_rules(
    rows: Iterable[dict[str, Any]],
    locked_title: str | Iterable[str] = "",
    forbidden_terms: Iterable[str] = DEFAULT_FORBIDDEN_TERMS,
    thumbnail_jaccard_limit: float = 0.50,
    source_titles: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [dict(row) for row in rows]
    rows, duplicate_rejections = remove_exact_duplicates(rows)
    accepted: list[dict[str, Any]] = []
    rejected = list(duplicate_rejections)
    forbidden = tuple(term.casefold() for term in forbidden_terms)
    if isinstance(locked_title, str):
        locked_titles = [locked_title] if locked_title else []
    else:
        locked_titles = [str(item) for item in locked_title if str(item).strip()]
    normalized_locked_titles = {normalize_title(item) for item in locked_titles}
    source_titles = [str(item).strip() for item in source_titles if str(item).strip()]
    for row in rows:
        title = str(row.get("title", "")).strip()
        reasons: list[str] = []
        if any(term in title.casefold() for term in forbidden):
            reasons.append("forbidden_term")
        if normalize_title(title) in normalized_locked_titles:
            reasons.append("locked_title_exact_duplicate")
        for source_title in source_titles:
            token_similarity, wording_similarity = source_title_similarity(title, source_title)
            shared_phrase = shares_four_distinctive_words(title, source_title)
            if token_similarity >= 0.70 or wording_similarity >= 0.82 or shared_phrase:
                reasons.append("source_title_too_similar")
                row["similar_source_title"] = source_title
                row["source_title_token_similarity"] = round(token_similarity, 3)
                row["source_title_wording_similarity"] = round(wording_similarity, 3)
                break
        candidate_thumbnail = str(row.get("thumbnail_text") or "").strip()
        row["thumbnail_text"] = candidate_thumbnail
        reasons.extend(thumbnail_copy_violations(candidate_thumbnail))
        if candidate_thumbnail and jaccard_similarity(title, candidate_thumbnail) >= thumbnail_jaccard_limit:
            reasons.append("thumbnail_jaccard_ge_0_50")
        title_terms = [word.casefold() for word in _ASCII_WORD_RE.findall(title)]
        copy_terms = [word.casefold() for word in _ASCII_WORD_RE.findall(candidate_thumbnail)]

        title_content = [word for word in title_terms if word not in THUMBNAIL_OVERLAP_STOP_WORDS]
        copy_content = [word for word in copy_terms if word not in THUMBNAIL_OVERLAP_STOP_WORDS]
        title_pairs = set(zip(title_content, title_content[1:]))
        copy_pairs = set(zip(copy_content, copy_content[1:]))
        if title_pairs & copy_pairs:
            reasons.append("thumbnail_repeats_two_consecutive_title_words")
        if reasons:
            rejection = {"candidate_id": row.get("candidate_id"), "title": title, "reasons": reasons}
            if row.get("similar_source_title"):
                rejection.update({
                    "similar_source_title": row["similar_source_title"],
                    "source_title_token_similarity": row.get("source_title_token_similarity"),
                    "source_title_wording_similarity": row.get("source_title_wording_similarity"),
                })
            rejected.append(rejection)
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
# Legacy state-machine helper limit; run_pipeline iterates until both title types pass.
MAX_ATTEMPTS = 3
MAX_LOCK_COLLISIONS = 3
_ANGLE_ROTATIONS = (
    "Frame around a surprising outcome, contrast, or turning point supported by the focus source.",
    "Frame around a specific detail, action, or moment from the focus source's context.",
    "Frame using a natural question or 'how/why' angle strictly supported by the focus source.",
    "Apply one of the category archetypes cleanly to the focus source without inventing facts.",
)
AUTO_PASS_MIN_SCORE = 85
PARTIAL_LOCK_MIN_SCORE = 85


@dataclass
class PipelineState:
    attempt_count: int = 1
    locked_titles: dict[str, dict[str, Any]] = field(default_factory=dict)
    consecutive_k_zero: int = 0
    lock_collision_count: int = 0
    lock_collision_penalty_applied: bool = False
    refiner_revision_used: bool = False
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

    def allow_refiner_revision(self) -> bool:
        """Allow one Title & Copy Refiner pass without consuming a Generator round."""
        if self.refiner_revision_used or self.attempt_count >= MAX_ATTEMPTS:
            return False
        self.refiner_revision_used = True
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
STEP01_CANDIDATES_PATH: Path | None = None
OUTPUT: Path | None = None


def configure_run_paths() -> None:
    global RUN_DIR, STEP01_CANDIDATES_PATH, OUTPUT
    explicit_input = os.getenv("STEP02_INPUT_PATH", "").strip()
    if explicit_input:
        STEP01_CANDIDATES_PATH = Path(explicit_input).expanduser().resolve()
        if not STEP01_CANDIDATES_PATH.is_file():
            raise FileNotFoundError(f"STEP02_INPUT_PATH does not exist: {STEP01_CANDIDATES_PATH}")
        RUN_DIR = STEP01_CANDIDATES_PATH.parent
    else:
        configured_run_dir = os.getenv("RUN_DATA_DIR", "").strip()
        if configured_run_dir:
            RUN_DIR = Path(configured_run_dir).expanduser().resolve()
            preferred = RUN_DIR / STEP01_INPUT_FILENAME
            STEP01_CANDIDATES_PATH = preferred if preferred.is_file() else RUN_DIR / LEGACY_STEP01_INPUT_FILENAME
            if not STEP01_CANDIDATES_PATH.is_file():
                raise FileNotFoundError(f"No Step 01 input found in RUN_DATA_DIR: {RUN_DIR}")
        else:
            today_dir = ROOT / datetime.now().astimezone().strftime("%Y%m%d")
            preferred = today_dir / STEP01_INPUT_FILENAME
            if preferred.is_file():
                RUN_DIR, STEP01_CANDIDATES_PATH = today_dir, preferred
            elif (ROOT / STEP01_INPUT_FILENAME).is_file():
                RUN_DIR, STEP01_CANDIDATES_PATH = ROOT, ROOT / STEP01_INPUT_FILENAME
            else:
                RUN_DIR = current_run_dir(ROOT)
                preferred = RUN_DIR / STEP01_INPUT_FILENAME
                STEP01_CANDIDATES_PATH = preferred if preferred.is_file() else RUN_DIR / LEGACY_STEP01_INPUT_FILENAME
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


def atomic_save_json(
    path: Path,
    value: dict[str, Any],
    *,
    compact: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            if compact:
                json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
            else:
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

def recent_topic_history(category_id: str, run_dir: Path) -> dict[str, Any]:
    """Load same-category Step 02 source titles and IDs from this and prior two dates."""
    date_match = re.fullmatch(r"\d{8}", run_dir.name)
    if not date_match:
        return {"days": [], "video_ids": set(), "titles": []}
    run_date = datetime.strptime(run_dir.name, "%Y%m%d").date()
    first_date = run_date - timedelta(days=2)
    days, video_ids, titles = [], set(), []
    for folder in sorted(ROOT.iterdir(), key=lambda item: item.name):
        if not folder.is_dir() or not re.fullmatch(r"\d{8}", folder.name):
            continue
        folder_date = datetime.strptime(folder.name, "%Y%m%d").date()
        if not first_date <= folder_date < run_date:
            continue
        report_filename = f"{OUTPUT.stem}_report.json" if isinstance(OUTPUT, Path) else "Step_02_Title_Generator_report.json"
        legacy_debug_filename = f"{OUTPUT.stem}_debug.json" if isinstance(OUTPUT, Path) else "Step_02_Title_Generator_debug.json"
        report_path = folder / report_filename
        legacy_debug_path = folder / legacy_debug_filename
        history_path = report_path if report_path.is_file() else legacy_debug_path
        if not history_path.is_file():
            continue
        try:
            payload = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        source = payload.get("source") if isinstance(payload, dict) else None
        if not isinstance(source, dict) or str(source.get("videoCategoryId", "")) != category_id:
            continue
        evidence = source.get("used_source_evidence")
        if not isinstance(evidence, list):
            evidence = source.get("trend_evidence", [])
        if not isinstance(evidence, list):
            continue
        days.append(folder.name)
        for item in evidence[:10]:
            if not isinstance(item, dict):
                continue
            video_id = item.get("video_id")
            title = item.get("title")
            if isinstance(video_id, str) and video_id.strip():
                video_ids.add(video_id.strip())
            if isinstance(title, str) and title.strip():
                titles.append(title.strip())
    return {"days": days, "video_ids": video_ids, "titles": titles}


def exclude_recent_topics(rows: list[dict[str, Any]], category_id: str, run_dir: Path):
    history = recent_topic_history(category_id, run_dir)
    retained, excluded = [], []
    for row in rows:
        video_id = str(row.get("video_id") or "").strip()
        if video_id and video_id in history["video_ids"]:
            excluded.append({"title": row["title"], "video_id": video_id, "reason": "recent_video_id"})
            continue
        closest = max(
            ((jaccard_similarity(row["title"], old_title), old_title) for old_title in history["titles"]),
            default=(0.0, ""),
        )
        if closest[0] >= 0.45:
            excluded.append({
                "title": row["title"],
                "video_id": video_id or None,
                "similarity": round(closest[0], 4),
                "matched_title": closest[1],
                "reason": "recent_title_jaccard_ge_0_45",
            })
            continue
        retained.append(row)
    return retained, {
        "history_days": history["days"],
        "history_video_id_count": len(history["video_ids"]),
        "history_title_count": len(history["titles"]),
        "excluded_count": len(excluded),
        "excluded": excluded,
    }


def title_pattern_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize broad, category-neutral title hooks and visual emphasis."""
    total = len(rows)
    definitions = {
        "condition_situation": re.compile(r"^\s*(?:when\b|if\b|pov\b|imagine\b)", re.IGNORECASE),
        "question_curiosity": re.compile(r"\?|^\s*(?:why\b|what\b|who\b|where\b|can\b|did\b|does\b)", re.IGNORECASE),
        "how_to_information": re.compile(r"^\s*(?:how\s+to\b|tips?\b|\d+\s+(?:ways|things|steps|facts)\b|the\s+secret\b)", re.IGNORECASE),
        "contrast_reversal": re.compile(r"\b(?:vs\.?|versus|before\s+(?:and|&)\s+after|expectation\s+vs\.?\s+reality|until)\b", re.IGNORECASE),
    }
    counts = {name: 0 for name in definitions}
    counts["visual_emphasis"] = 0
    for row in rows:
        title = str(row.get("title", ""))
        for name, pattern in definitions.items():
            if pattern.search(title):
                counts[name] += 1
        has_caps = bool(re.search(r"\b[A-Z]{2,}\b", title))
        has_symbol = any(
            unicodedata.category(char) in {"So", "Sk"} and ord(char) > 0x2000
            for char in title
        )
        if has_caps or has_symbol:
            counts["visual_emphasis"] += 1
    return {
        "sample_count": total,
        "counts": counts,
        "percentages": {
            name: round(count / total * 100, 1) if total else 0.0
            for name, count in counts.items()
        },
        "note": "Patterns may overlap; descriptive corpus statistics, not a quality judgment.",
    }


def trend_data(source_payload: dict[str, Any]) -> dict[str, Any]:
    """Prepare Step 01 title/context and popularity fields as compact trend evidence."""
    outer = source_payload
    source_data = outer.get("data") if isinstance(outer.get("data"), dict) else outer
    raw_rows = source_data.get("data", [])
    if not isinstance(raw_rows, list):
        raw_rows = source_data.get("videos", [])
    rows: list[dict[str, Any]] = []
    low_value_title_removed: list[str] = []
    spam_context_compressed_count = 0

    def optional_count(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            count = int(value)
        except (TypeError, ValueError):
            return None
        return count if count >= 0 else None

    for row in raw_rows:
        if isinstance(row, list) and len(row) >= 2:
            title, context = row[0], row[1]
            published_at = None
            video_id = None
            views, likes = None, None
        elif isinstance(row, dict):
            title = row.get("title")
            context = row.get("context", row.get("description", ""))
            published_at = row.get("published_at", row.get("publishedAt"))
            video_id = row.get("video_id")
            views = optional_count(row.get("views"))
            likes = optional_count(row.get("likes"))
        else:
            continue
        if isinstance(title, str) and title.strip():
            rows.append({
                "title": _WHITESPACE_RE.sub(" ", title).strip(),
                "context": _WHITESPACE_RE.sub(" ", str(context or "")).strip()[:640],
                "published_at": published_at if isinstance(published_at, str) else None,
                "video_id": video_id if isinstance(video_id, str) else None,
                "views": views,
                "likes": likes,
            })

    if not rows and isinstance(source_data.get("title"), list):
        # Backward compatibility for older Step 01 files with parallel arrays.
        titles_in = source_data.get("title", [])
        contexts_in = source_data.get("description", [])
        contexts_in = contexts_in if isinstance(contexts_in, list) else []
        rows = [
            {
                "title": _WHITESPACE_RE.sub(" ", title).strip(),
                "context": _WHITESPACE_RE.sub(
                    " ", str(contexts_in[index] if index < len(contexts_in) else "")
                ).strip()[:640],
                "published_at": None,
                "video_id": None,
                "views": None,
                "likes": None,
            }
            for index, title in enumerate(titles_in)
            if isinstance(title, str) and title.strip()
        ][:50]

    eligible_rows: list[dict[str, Any]] = []
    for row in rows:
        if _LOW_VALUE_TITLE_RE.search(row["title"]):
            low_value_title_removed.append(row["title"])
            continue
        original_context = row["context"]
        row["context"] = _compress_spam_context(original_context)[:300]
        if row["context"] != original_context:
            spam_context_compressed_count += 1
        eligible_rows.append(row)
    rows = eligible_rows[:50]
    category_id = str(outer.get("videoCategoryId") or source_data.get("videoCategoryId") or "")
    rows, dedup_summary = exclude_recent_topics(rows, category_id, RUN_DIR or ROOT)
    collected_at = parse_datetime(source_data.get("collected_at"))
    for row in rows:
        published_at = parse_datetime(row.get("published_at"))
        age_hours = (
            max((collected_at - published_at).total_seconds() / 3600, 1.0)
            if collected_at is not None and published_at is not None
            else None
        )
        row["views_per_hour"] = (
            row["views"] / age_hours
            if row["views"] is not None and age_hours is not None
            else None
        )
        row["like_rate"] = (
            row["likes"] / row["views"]
            if row["views"] is not None and row["views"] > 0 and row["likes"] is not None
            else None
        )

    engagement_rates = [row["like_rate"] for row in rows if row["like_rate"] is not None]
    median_like_rate = statistics.median(engagement_rates) if engagement_rates else None
    low_engagement_cutoff = median_like_rate * 0.1 if median_like_rate else None
    low_engagement_removed = []
    if len(engagement_rates) >= 10 and low_engagement_cutoff is not None:
        retained = []
        for row in rows:
            if row["like_rate"] is not None and row["like_rate"] < low_engagement_cutoff:
                low_engagement_removed.append({
                    "title": row["title"],
                    "views": row["views"],
                    "likes": row["likes"],
                    "like_rate": row["like_rate"],
                    "reason": "like_rate_below_10_percent_of_category_median",
                })
            else:
                retained.append(row)
        rows = retained

    has_vph = any(row["views_per_hour"] is not None for row in rows)
    if has_vph:
        rows.sort(
            key=lambda row: (
                row["views_per_hour"] if row["views_per_hour"] is not None else -1,
                row["views"] if row["views"] is not None else -1,
                row["like_rate"] if row["like_rate"] is not None else -1,
                row["likes"] if row["likes"] is not None else -1,
            ),
            reverse=True,
        )
        ranking_method = "views_per_hour_then_views_then_like_rate"
    elif any(row["views"] is not None or row["likes"] is not None for row in rows):
        rows.sort(
            key=lambda row: (
                row["views"] if row["views"] is not None else -1,
                row["like_rate"] if row["like_rate"] is not None else -1,
                row["likes"] if row["likes"] is not None else -1,
            ),
            reverse=True,
        )
        ranking_method = "views_then_like_rate_fallback"
    else:
        ranking_method = "step01_order_fallback"

    hook_patterns = title_pattern_summary(rows[:10])
    preprocessing = {
        "input_count": len(raw_rows) if isinstance(raw_rows, list) else 0,
        "low_value_title_removed_count": len(low_value_title_removed),
        "low_value_title_removed": low_value_title_removed,
        "spam_context_compressed_count": spam_context_compressed_count,
        "valid_count": len(rows) + len(low_engagement_removed),
        "low_engagement_removed_count": len(low_engagement_removed),
        "low_engagement_cutoff": low_engagement_cutoff,
        "category_median_like_rate": median_like_rate,
        "low_engagement_removed": low_engagement_removed,
        "recent_topic_dedup": dedup_summary,
        "ranking_method": ranking_method,
        "top_10_count": min(10, len(rows)),
    }

    titles = [{"title": row["title"]} for row in rows]
    evidence = []
    for rank, row in enumerate(rows, 1):
        item = {
            "rank": rank,
            "video_id": row["video_id"],
            "title": row["title"],
            "context": row["context"],
            "views": row["views"],
            "likes": row["likes"],
            "like_rate": row["like_rate"],
            "views_per_hour": row["views_per_hour"],
            "published_at": row["published_at"],
        }
        evidence.append(item)
    return {
        "collected_at": source_data.get("collected_at"),
        "videoCategoryId": str(outer.get("videoCategoryId") or source_data.get("videoCategoryId") or ""),
        "category_name": str(outer.get("category_name") or source_data.get("category_name") or "General"),
        "region_code": str(outer.get("region_code") or source_data.get("region_code") or "US"),
        "window_hours": 48,
        "count_48h": len(rows),
        "titles": titles,
        "trend_evidence": evidence,
        "hook_patterns": hook_patterns,
        "preprocessing": preprocessing,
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


def source_mix(count: int) -> tuple[int, int, str]:
    if count <= 4:
        return 0, 100, "category_only"
    if count <= 15:
        return 60, 40, "weak_trend"
    if count <= 30:
        return 75, 25, "medium_trend"
    return 90, 10, "strong_trend"


ROLE_DISPLAY_NAMES = {
    "template_synthesizer": "Template Synthesizer",
    "title_copy_generator": "Title & Copy Generator",
    "candidate_repair": "Candidate Repair",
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
    response_schema: dict[str, Any] | None = None,
):
    """Execute a logical Step 02 role with the single fixed Gemma-4-E4B-it model."""
    failures = []
    last_error = ""
    max_json_retries = 3 if role == "candidate_evaluator" else (1 if role == "candidate_repair" else 2)
    role_label = ROLE_DISPLAY_NAMES.get(role, role)
    for retry_index in range(max_json_retries):
        started_at = time.monotonic()
        print(
            f"[Step 02] -> {role_label} started "
            f"(attempt {retry_index + 1}/{max_json_retries}).",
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
            elapsed = time.monotonic() - started_at
            print(
                f"[Step 02] !! {role_label} failed after {elapsed:.1f}s: "
                f"{type(exc).__name__}.",
                flush=True,
            )
            failure = {
                "role": role,
                "role_name": role_label,
                "status": "failed",
                "phase": "gemma_execution",
                "model": _gemma_model_entry()[0],
                "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
            }
            failures.append(failure)
            message = f"Gemma-4-E4B-it could not execute {role_label}: {failure['error']}"
            if role == "candidate_evaluator":
                raise CandidateEvaluatorExecutionError(message) from exc
            raise RoleExecutionError(message) from exc

        try:
            validated = validator(parse_json(routed_text))
        except Exception as exc:
            elapsed = time.monotonic() - started_at
            print(
                f"[Step 02] !! {role_label} returned invalid JSON after {elapsed:.1f}s; "
                f"retry {retry_index + 1}/{max_json_retries}: {type(exc).__name__}.",
                flush=True,
            )
            failure = {
                "role": role,
                "role_name": role_label,
                "status": "invalid_response",
                "model": _gemma_model_entry()[0],
                "retry": retry_index + 1,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
            last_error = failure["error"]
            failures.append(failure)
            continue

        elapsed = time.monotonic() - started_at
        print(f"[Step 02] <- {role_label} completed in {elapsed:.1f}s.", flush=True)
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
        return validated, metadata

    message = f"Gemma-4-E4B-it returned no valid structured response for {role_label}: " + " | ".join(
        item["error"] for item in failures
    )
    if role == "candidate_evaluator":
        raise CandidateEvaluatorExecutionError(message)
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
            "jaccard_similarity": None,
        }
    jac = jaccard_similarity(title, thumbnail_text)
    if jac >= 0.50 or semantic_review_status == "fail":
        status, reason = "fail", "thumbnail_title_overlap"
    elif semantic_review_status == "pass":
        status, reason = "pass", "candidate_evaluator_semantic_review"
    else:
        status, reason = "pending", "candidate_evaluator_semantic_review_pending"
    return {
        "status": status,
        "reason": reason,
        "jaccard_similarity": round(jac, 4),
    }


def _title_copy_generator_response_schema() -> dict[str, Any]:
    # Shared schema enforces the 14-character line limit and 26-character total.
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
                        "thumbnail_text": dict(_THUMBNAIL_TEXT_SCHEMA),
                    },
                },
            },
        },
    }


def _run_title_copy_generator(role, source, archetypes, feedback, locked_title, attempt, order_start):
    prompt_builder = direct_title_copy_generator_prompt if role == "direct_title_copy_generator" else curiosity_title_copy_generator_prompt
    prompt_factory = lambda: prompt_builder(source, feedback, locked_title, source.get("archetypes", archetypes))
    temperature = 0.55 if role == "direct_title_copy_generator" else 0.80
    pairs, _ = call_role(
        role,
        prompt_factory,
        lambda payload: validate_six_title_copy_pairs(payload),
        temperature,
        900,
        response_schema=_title_copy_generator_response_schema(),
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
            "source_rank": source.get("focus_rank"),
            "order_idx": order_start + offset,
        })
    return rows


def _run_title_copy_generators_sequential(
    source, archetypes, feedback, locked_title, attempt, order_start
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
            generated[role] = _run_title_copy_generator(
                role, source, archetypes, feedback, locked_title,
                attempt, order_by_role[role],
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


_THUMBNAIL_DANGLING_ENDINGS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "and", "or", "but", "as", "into", "about", "than",
    "that", "which", "who", "whose", "because", "my", "your", "his",
    "her", "their", "our", "its", "this", "these", "those", "so", "yet",
}
_SPAM_REPEAT_RE = re.compile(r"\b((?:\w+)(?:\s+\w+){0,2})\b(?:\s+\1\b){2,}", re.IGNORECASE)
_LOW_VALUE_TITLE_RE = re.compile(
    r"^(?:subscribe(?:\s+for\s+(?:day|part|episode)\s*\d+)?\b|"
    r"follow\s+(?:me|us)(?:\s+for\s+more)?\b|"
    r"(?:part|day|episode)\s*\d+\b|wait\s+for\s+it\b)",
    re.IGNORECASE,
)


def _compress_spam_context(text: str) -> str:
    """Collapse a short phrase repeated three or more times in uploader context."""
    return _WHITESPACE_RE.sub(" ", _SPAM_REPEAT_RE.sub(r"\1", text)).strip()


_POSSESSIVE_DANGLING_ADJECTIVES = {
    "dark", "deep", "hidden", "true", "real", "broken", "lost", "final",
    "biggest", "greatest", "worst", "best", "first", "last", "strange",
    "impossible", "powerful", "ultimate",
}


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
    if words and (
        words[-1].casefold() in _THUMBNAIL_DANGLING_ENDINGS
        or words[-1].casefold().endswith(("'s", "’s"))
    ):
        reasons.append("thumbnail_ends_with_incomplete_function_word")
    if len(words) >= 2:
        previous = words[-2].casefold()
        final = words[-1].casefold()
        if previous.endswith(("'s", "’s")) and final in _POSSESSIVE_DANGLING_ADJECTIVES:
            reasons.append("thumbnail_possessive_adjective_missing_noun")
    return reasons

def validate_six_title_copy_pairs(payload):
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



def _title_copy_refiner_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["candidates"],
        "properties": {
            "candidates": {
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
                        "thumbnail_text": dict(_THUMBNAIL_TEXT_SCHEMA),
                    },
                },
            },
        },
    }


def _run_title_copy_refiner(rows, feedback, current_year=None, tone_tag="category-appropriate conversational", temperature=0.15):
    if not rows:
        return rows
    if len(rows) > 12:
        raise ValueError("Title & Copy Refiner may receive at most twelve candidates")

    response_schema = _title_copy_refiner_response_schema()

    def refine_batch(batch):
        prompt = title_copy_refiner_prompt(
            batch, feedback, current_year=current_year, tone_tag=tone_tag
        )
        try:
            edits, _ = call_role(
                "title_copy_refiner",
                prompt,
                lambda payload, batch=batch: validate_title_copy_refiner_output(payload, batch),
                temperature,
                650,
                response_schema=response_schema,
            )
        except RoleExecutionError as exc:
            if len(batch) <= 1:
                raise
            midpoint = len(batch) // 2
            left_batch = batch[:midpoint]
            right_batch = batch[midpoint:]
            return refine_batch(left_batch) + refine_batch(right_batch)

        by_id = {row["candidate_id"]: row for row in batch}
        refined = []
        for candidate_id, pair in edits.items():
            item = dict(by_id[candidate_id])
            item["title"] = pair["title"]
            item["thumbnail_text"] = pair["thumbnail_text"]
            item["visual_width"] = visual_width(item["title"])
            item["length_score"] = length_score(item["visual_width"])
            refined.append(item)
        return refined

    updated = []
    batch_size = 4
    for start in range(0, len(rows), batch_size):
        updated.extend(refine_batch(rows[start:start + batch_size]))
    return updated
def validate_post_refiner_candidates(rows, locked_title, source_titles=()):
    """Reapply deterministic Python rules after every Title & Copy Refiner pass."""
    accepted, rule_rejections = apply_python_rules(
        rows,
        locked_title=locked_title,
        source_titles=source_titles,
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
            # Partial Lock is an internal generation-state lock, not a final winner:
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


def is_selection_eligible(row: dict[str, Any]) -> bool:
    """Allow pending, but never failed, Hard Gates for automatic winner selection."""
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
    if isinstance(total, bool) or not isinstance(total, int) or total < 75:
        return False
    thumbnail_status = thumbnail_gate_result.get("status")
    return (
        gates.get("content_alignment") in {"pass", "pending"}
        and gates.get("thumbnail_non_overlap") in {"pass", "pending"}
        and gates.get("expectation_matching") == "pass"
        and thumbnail_status in {"pass", "pending"}
        and gates.get("thumbnail_non_overlap") == thumbnail_status
    )



def _candidate_evaluator_response_schema() -> dict[str, Any]:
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


def _evaluate_candidate_evaluator_batch(
    batch_rows, source, locked_title, role_id, comparison_rows,
):
    prompt = candidate_evaluator_prompt(
        batch_rows,
        source["category_name"],
        [item["title"] for item in source["titles"]],
        locked_title,
        comparison_rows=comparison_rows,
        source_evidence=source.get("trend_evidence", []),
        pattern_summary=source.get("hook_patterns", {}),
    )
    validator = lambda payload: validate_candidate_evaluator_output(
        payload, batch_rows, comparison_rows=comparison_rows,
    )
    return call_role(
        role_id, prompt, validator, 0.1, 850,
        response_schema=_candidate_evaluator_response_schema(),
    )


def _run_candidate_evaluator(rows, source, locked_title):
    batch_size = 6
    candidate_evaluations = []
    def evaluate_with_fallback(batch):
        try:
            result, _ = _evaluate_candidate_evaluator_batch(
                batch, source, locked_title, "candidate_evaluator", rows,
            )
            candidate_evaluations.extend(result["evaluations"])
        except CandidateEvaluatorExecutionError as exc:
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

    evaluation_by_id = {item["candidate_id"]: item for item in candidate_evaluations}
    scored_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate_id = row["candidate_id"]
        evaluation = evaluation_by_id[candidate_id]
        evaluator_scores = evaluation["scores"]
        scores = {key: int(evaluator_scores[key]) for key in AI_SCORE_LIMITS}
        scores["length_score"] = row["length_score"]
        scores["excluded_dimensions"] = sorted(set(evaluator_scores.get("excluded_dimensions", [])))
        scores["available_max"] = 100 - sum(
            AI_SCORE_LIMITS[key]
            for key in scores["excluded_dimensions"]
            if key in AI_SCORE_LIMITS
        )
        scores["raw_total"] = sum(scores[key] for key in AI_SCORE_LIMITS) + scores["length_score"]
        scores["normalization"] = "candidate_evaluator_single_model"
        scores["total"] = (
            round(scores["raw_total"] * 100 / scores["available_max"])
            if scores["available_max"] else 0
        )
        scored_by_id[candidate_id] = scores

    combined_totals = {
        candidate_id: scores["total"]
        for candidate_id, scores in scored_by_id.items()
    }
    duplicate_candidates = {
        candidate_id: evaluation.get("duplicate_of")
        for candidate_id, evaluation in evaluation_by_id.items()
        if evaluation.get("semantic_duplicate") is True
    }
    type_by_id = {row["candidate_id"]: row.get("type") for row in rows}
    valid_duplicates = {
        candidate_id: target_id
        for candidate_id, target_id in duplicate_candidates.items()
        if (
            target_id in combined_totals
            and target_id not in duplicate_candidates
            and type_by_id.get(target_id) == type_by_id.get(candidate_id)
            and combined_totals[target_id] > combined_totals[candidate_id]
        )
    }

    combined = []
    for row in rows:
        candidate_id = row["candidate_id"]
        evaluation = evaluation_by_id[candidate_id]
        scores = scored_by_id[candidate_id]
        gates = dict(evaluation["hard_gates"])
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
                str(evaluation.get("redundancy_reason", ""))[:1000] or "None"
            ) if duplicate else "None",
            "feedback": "Candidate Evaluator: " + str(evaluation.get("feedback", ""))[:1000],
            "hard_gate_pass": passed_hard_gates,
            "passed_hard_gates": passed_hard_gates,
            "score_pass": scores["total"] >= AUTO_PASS_MIN_SCORE,
        })
    return {
        "evaluations": {item["candidate_id"]: item for item in combined},
    }

def _combined_title_copy_generator_prompt(
    source: dict[str, Any], requested_types: list[str], feedback: str = "",
    locked_titles: list[str] | None = None, angle_hint: str = "",
) -> str:
    evidence = [
        {
            "r": item.get("rank"),
            "t": str(item.get("title", ""))[:140],
            "c": str(item.get("context", ""))[:300],
            "v": item.get("views"),
            "l": item.get("likes"),
            "lr": item.get("like_rate"),
            "vph": item.get("views_per_hour"),
        }
        for item in source.get("trend_evidence", [])[:10]
        if isinstance(item, dict) and item.get("title")
    ]
    archetypes = source.get("archetypes", [])
    forbidden = ", ".join(f'"{term}"' for term in DEFAULT_FORBIDDEN_TERMS)
    type_instructions = []
    for title_type in requested_types:
        if title_type == "direct":
            type_instructions.append(
                "direct: concrete, specific, immediately clear; use the source-supported topic."
            )
        else:
            type_instructions.append(
                "curiosity: truthful curiosity, contrast, or a reveal without inventing facts."
            )
    lock_text = "; ".join(locked_titles or []) or "none"
    return f"""Role: Title & Copy Generator
Category: {source.get('category_name', 'General')}
Current year: {resolve_current_year(source)}
Step 1 evidence, up to 10 ranked by views/hour: {json.dumps(evidence, ensure_ascii=False, separators=(',', ':'))}
Observed title patterns: {json.dumps(source.get('hook_patterns', {}), ensure_ascii=False, separators=(',', ':'))}
Category archetypes: {json.dumps(archetypes, ensure_ascii=False, separators=(',', ':'))}
Progressive evidence window: {source.get('evidence_window_count', len(evidence))} ranked source(s). Focus rank: {source.get('focus_rank') or 'none'}.
Exploration mode: {source.get('exploration_mode', 'progressive_evidence')}. Required angle: {angle_hint or source.get('angle_instruction') or 'none'}.
Prior candidates to avoid: {json.dumps(source.get('avoid_prior_candidates', []), ensure_ascii=False, separators=(',', ':'))}
Create exactly one candidate for each requested type: {', '.join(requested_types)}.
Type directions: {' '.join(type_instructions)}
Rules:
- Natural US English. Use only supported topic details; do not invent events, relationships, motives, dates, or people.
- Create an original title angle. Do not copy or lightly rephrase any Step 1 title, preserve its sentence skeleton, or reuse four or more consecutive distinctive words. Keep names and necessary topic terms when needed.
- A source description and its tags belong only to its paired source title. Treat tags as weak hints.
- Use only the Focus rank title and its paired context as the factual subject for each candidate. Prioritize the newly opened rank; if no new rank is available, try a different supported angle from the focus source. Other evidence rows may inform broad title structure only; never combine their people, events, or facts.
- Follow the Required angle when provided. Do not reuse a prior candidate's title framing or thumbnail phrasing from the avoidance list.
- If Focus rank is none, use category/archetype-level ideas only and make no specific factual claims.
- Views/hour is the primary structure-performance signal; views and like rate are secondary. Metrics never prove video content.
- Title target visual width 48–58. No hashtags, numeric prefixes, or forbidden terms: {forbidden}.
- Thumbnail copy: 2–4 words preferred, 5 maximum; 12–22 characters preferred, 26 maximum; one or two lines, max 14 characters per line.
- Thumbnail must be idiomatic, grammatical US English with natural word order and read as a complete standalone phrase, not a clipped or awkward fragment. Reject constructions like "Names You See Appearing".
- Avoid repeating the title's key phrase or two consecutive content words.
- Keep Direct and Curiosity candidates distinct in framing.
Avoid already locked titles: {lock_text}
Round feedback: {feedback or "none"}
Return compact JSON only with a top-level "candidates" array. Each item must contain "type", "title", and "thumbnail_text". Return exactly one item for each requested type.
"""


def _combined_title_copy_response_schema(requested_types: list[str]) -> dict[str, Any]:
    count = len(requested_types)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["candidates"],
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["type", "title", "thumbnail_text"],
                    "properties": {
                        "type": {"type": "string", "enum": requested_types},
                        "title": {"type": "string", "minLength": 1},
                        "thumbnail_text": dict(_THUMBNAIL_TEXT_SCHEMA),
                    },
                },
            },
        },
    }


def _validate_combined_title_copy_output(payload: Any, requested_types: list[str]) -> list[dict[str, str]]:
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(candidates, list) or len(candidates) != len(requested_types):
        raise ValueError(f"Expected exactly one candidate for each of {requested_types}.")
    output = []
    seen_types = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("Each candidate must be an object.")
        title_type = item.get("type")
        title = item.get("title")
        thumbnail = item.get("thumbnail_text")
        if title_type not in requested_types or title_type in seen_types:
            raise ValueError("Candidate types must match the requested types exactly once.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Candidate title is empty.")
        if not isinstance(thumbnail, str) or not thumbnail.strip():
            raise ValueError("Candidate thumbnail text is empty.")
        seen_types.add(title_type)
        output.append({
            "type": title_type,
            "title": _WHITESPACE_RE.sub(" ", title).strip(),
            "thumbnail_text": _normalize_thumbnail_copy(thumbnail),
        })
    if seen_types != set(requested_types):
        raise ValueError("One or more requested title types are missing.")
    return output


def _run_combined_title_copy_generator(
    source: dict[str, Any], requested_types: list[str], feedback: str,
    locked_titles: list[str], attempt: int, order_start: int,
    temperature: float = 0.65, angle_hint: str = "",
) -> list[dict[str, Any]]:
    prompt = lambda: _combined_title_copy_generator_prompt(
        source, requested_types, feedback, locked_titles, angle_hint
    )
    pairs, _ = call_role(
        "title_copy_generator",
        prompt,
        lambda payload: _validate_combined_title_copy_output(payload, requested_types),
        temperature,
        520,
        response_schema=_combined_title_copy_response_schema(requested_types),
    )
    rows = []
    for offset, pair in enumerate(pairs):
        title_type = pair["type"]
        rows.append({
            "candidate_id": f"R{attempt}_{title_type.upper()}_{order_start + offset + 1}",
            "attempt": attempt,
            "type": title_type,
            "title": pair["title"],
            "thumbnail_text": pair["thumbnail_text"],
            "source_rank": source.get("focus_rank"),
            "order_idx": order_start + offset,
        })
    return rows


def _candidate_repair_prompt(
    candidate: dict[str, Any], reasons: list[str], locked_titles: list[str],
    similar_source_title: str = "",
) -> str:
    return f"""Role: Candidate Repair
Repair only this one {candidate['type']} title and thumbnail pair.
Candidate: {json.dumps({'title': candidate.get('title', ''), 'thumbnail_text': candidate.get('thumbnail_text', '')}, ensure_ascii=False, separators=(',', ':'))}
Python rejection reasons: {', '.join(reasons)}
Locked titles to avoid: {json.dumps(locked_titles, ensure_ascii=False)}
Similar Step 1 source title to avoid imitating: {similar_source_title or "none"}
Keep the supported meaning and title type. Do not invent facts. If source_title_too_similar is listed, change the hook and sentence structure rather than swapping a few words.
Fix only the listed problems. Title target visual width 48–58.
Thumbnail must be complete natural US English, at most 5 words, 26 characters total, 2 lines, and 14 characters per line. Prefer common words of 8 letters or fewer. Never cut or output a partial word. No forbidden terms, hashtags, or title-copy overlap.
Return JSON only: {{"candidates":[{{"title":"...","thumbnail_text":"..."}}]}}
"""


def _candidate_repair_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["candidates"],
        "properties": {
            "candidates": {
                "type": "array",
                "minItems": 1,
                "maxItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["title", "thumbnail_text"],
                    "properties": {
                        "title": {"type": "string", "minLength": 1},
                        "thumbnail_text": dict(_THUMBNAIL_TEXT_SCHEMA),
                    },
                },
            },
        },
    }


def _run_candidate_repair(
    candidate: dict[str, Any], reasons: list[str], locked_titles: list[str],
    similar_source_title: str = "",
) -> dict[str, Any]:
    def validate_repair(payload):
        items = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            raise ValueError("Candidate Repair must return exactly one item in candidates.")
        item = items[0]
        title = item.get("title")
        thumbnail = item.get("thumbnail_text")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Candidate Repair returned an empty title.")
        if not isinstance(thumbnail, str) or not thumbnail.strip():
            raise ValueError("Candidate Repair returned empty thumbnail text.")
        return {
            **candidate,
            "title": _WHITESPACE_RE.sub(" ", title).strip(),
            "thumbnail_text": _normalize_thumbnail_copy(thumbnail),
        }

    repaired, _ = call_role(
        "candidate_repair",
        _candidate_repair_prompt(candidate, reasons, locked_titles, similar_source_title),
        validate_repair,
        0.1,
        220,
        response_schema=_candidate_repair_schema(),
    )
    return repaired


def _candidate_rank_key(row: dict[str, Any]) -> tuple[int, int, int, int]:
    evaluation = row.get("evaluation", {})
    score = evaluation.get("scores", {}).get("total", 0) if isinstance(evaluation, dict) else 0
    gates_pass = bool(evaluation.get("passed_hard_gates")) if isinstance(evaluation, dict) else False
    return (-int(gates_pass), -int(score or 0), -int(row.get("length_score", 0)), int(row.get("order_idx", 0)))


def run_pipeline() -> dict[str, Any]:
    source_payload = load_json(STEP01_CANDIDATES_PATH)
    source = trend_data(source_payload)
    source["tone_tag"] = str(source_payload.get("tone_tag") or "category-appropriate conversational").strip()
    source["tone_tag_source"] = "upstream" if source_payload.get("tone_tag") else "category_fallback"
    data: dict[str, Any] = {
        "schema_version": 2,
        "pipeline_version": "4.5",
        "created_at": stamp(),
        "status": "running",
        "source": {key: value for key, value in source.items() if key not in {"titles", "trend_evidence"}},
        "attempts": [],
        "candidates": [],
        "finalists": [],
        "final_selection": None,
    }
    count = len(source.get("titles", []))
    trend_percent, pattern_percent, band = source_mix(count)
    source.update({
        "usable_count": count,
        "band": band,
        "trend_percent": trend_percent,
        "general_pattern_percent": pattern_percent,
        "rejected_titles": [],
        "archetypes": [],
    })

    if count <= 4:
        archetypes, meta = call_role(
            "template_synthesizer",
            template_synthesizer_prompt(
                source["category_name"],
                source.get("category_description", ""),
                source.get("target_audience", "General US YouTube Shorts audience"),
                current_year=resolve_current_year(source),
            ),
            validate_template_synthesizer_output,
            0.2,
            800,
        )
        source["archetypes"] = archetypes
        data["attempts"].append({"phase": "template_synthesizer", "metadata": meta})

    title_types = ("direct", "curiosity")
    source_titles = [
        str(item.get("title", "")).strip()
        for item in source.get("titles", [])
        if isinstance(item, dict) and item.get("title")
    ]
    locked: dict[str, dict[str, Any]] = {}
    all_evaluated: list[dict[str, Any]] = []
    order_idx = 0
    round_feedback: dict[str, str] = {"direct": "", "curiosity": ""}

    def remember_candidates(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            data["candidates"].append({
                **row,
                "raw_title": row.get("title", ""),
                "raw_thumbnail_text": row.get("thumbnail_text", ""),
                "refiner_history": [],
            })

    def remember_refiner(
        phase: str, originals: list[dict[str, Any]], replacements: list[dict[str, Any]],
        rejections: list[dict[str, Any]],
    ) -> None:
        by_id = {row.get("candidate_id"): row for row in replacements}
        rejection_by_id: dict[str, list[dict[str, Any]]] = {}
        for item in rejections:
            rejection_by_id.setdefault(str(item.get("candidate_id")), []).append(item)
        stored_by_id = {row.get("candidate_id"): row for row in data["candidates"]}
        for original in originals:
            stored = stored_by_id.get(original["candidate_id"])
            if stored is None:
                continue
            item = {"phase": phase, "input": {
                "title": original.get("title", ""),
                "thumbnail_text": original.get("thumbnail_text", ""),
            }}
            replacement = by_id.get(original["candidate_id"])
            if replacement:
                item["output"] = {
                    "title": replacement.get("title", ""),
                    "thumbnail_text": replacement.get("thumbnail_text", ""),
                }
            if original["candidate_id"] in rejection_by_id:
                item["rejections"] = rejection_by_id[original["candidate_id"]]
            stored["refiner_history"].append(item)

    def annotate_evaluations(
        rows: list[dict[str, Any]], evaluation_map: dict[str, Any]
    ) -> list[dict[str, Any]]:
        annotated = []
        for original in rows:
            row = dict(original)
            evaluation = evaluation_map[row["candidate_id"]]
            semantic_duplicate = evaluation.get("semantic_duplicate") is True
            gate = thumbnail_gate(
                row["title"], row["thumbnail_text"],
                semantic_review_status=evaluation.get("hard_gates", {}).get("thumbnail_non_overlap"),
            )
            evaluation["hard_gates"]["thumbnail_non_overlap"] = gate["status"]
            evaluation["passed_hard_gates"] = (
                not semantic_duplicate
                and evaluation["hard_gates"].get("content_alignment") == "pass"
                and gate["status"] == "pass"
                and evaluation["hard_gates"].get("expectation_matching") == "pass"
            )
            evaluation["hard_gate_pass"] = evaluation["passed_hard_gates"]
            evaluation["score_pass"] = evaluation.get("scores", {}).get("total", 0) >= AUTO_PASS_MIN_SCORE
            row["thumbnail_gate"] = gate
            row["evaluation"] = evaluation
            annotated.append(row)
        return annotated

    def process_generation(
        rows: list[dict[str, Any]], locked_titles: list[str], round_number: int,
        already_accepted: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        remember_candidates(rows)
        existing = [dict(row) for row in (already_accepted or [])]
        existing_ids = {row["candidate_id"] for row in existing}
        accepted, rejected = apply_python_rules(
            rows, locked_title=locked_titles, source_titles=source_titles
        )
        existing_titles = {normalize_title(row["title"]) for row in existing}
        unique_accepted = []
        for row in accepted:
            key = normalize_title(row["title"])
            if key in existing_titles:
                rejected.append({
                    "candidate_id": row["candidate_id"], "title": row["title"],
                    "reasons": ["duplicate_of_accepted_candidate"],
                })
            else:
                unique_accepted.append(row)
                existing_titles.add(key)
        accepted = existing + unique_accepted
        accepted_ids = {row["candidate_id"] for row in accepted}
        by_id = {row["candidate_id"]: row for row in rows}
        rejection_by_id: dict[str, list[str]] = {}
        for item in rejected:
            cid = str(item.get("candidate_id") or "")
            rejection_by_id.setdefault(cid, []).extend(item.get("reasons", ["duplicate_candidate"]))
        repair_history = []
        for rejected_item in rejected:
            cid = str(rejected_item.get("candidate_id") or "")
            if cid not in by_id or cid in accepted_ids:
                continue
            original = by_id[cid]
            candidate = original
            reasons = rejection_by_id.get(cid, ["python_rule_failure"])
            for repair_number in range(1, 3):
                try:
                    repaired = _run_candidate_repair(
                        candidate, reasons, locked_titles,
                        str(rejected_item.get("similar_source_title") or ""),
                    )
                    repaired["attempt"] = round_number
                    repaired["order_idx"] = original["order_idx"]
                    individual, issues = apply_python_rules(
                        [repaired], locked_title=locked_titles, source_titles=source_titles
                    )
                    if individual:
                        duplicate = next(
                            (item for item in accepted if normalize_title(item["title"]) == normalize_title(individual[0]["title"])),
                            None,
                        )
                        if duplicate:
                            issues = [{"candidate_id": cid, "reasons": ["duplicate_of_accepted_candidate"]}]
                            individual = []
                    repair_history.append({
                        "candidate_id": cid, "repair_attempt": repair_number,
                        "input_title": candidate.get("title", ""),
                        "input_thumbnail_text": candidate.get("thumbnail_text", ""),
                        "output_title": repaired.get("title", ""),
                        "output_thumbnail_text": repaired.get("thumbnail_text", ""),
                        "passed": bool(individual),
                        "rejections": issues,
                    })
                    if individual:
                        candidate = individual[0]
                        accepted.append(candidate)
                        accepted_ids.add(cid)
                        stored = next(x for x in data["candidates"] if x["candidate_id"] == cid)
                        stored.setdefault("refiner_history", []).append({
                            "phase": "rule_repair",
                            "repair_attempt": repair_number,
                            "input": {"title": by_id[cid]["title"], "thumbnail_text": by_id[cid]["thumbnail_text"]},
                            "output": {"title": candidate["title"], "thumbnail_text": candidate["thumbnail_text"]},
                        })
                        stored["title"], stored["thumbnail_text"] = candidate["title"], candidate["thumbnail_text"]
                        stored["repair_history"] = [x for x in repair_history if x["candidate_id"] == cid]
                        break
                    candidate = repaired
                    reasons = []
                    for issue in issues:
                        reasons.extend(issue.get("reasons", []))
                    if not reasons:
                        reasons = ["duplicate_of_accepted_candidate"]
                except Exception as exc:
                    repair_history.append({
                        "candidate_id": cid, "repair_attempt": repair_number,
                        "passed": False,
                        "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    })
                    reasons = [f"repair_error:{type(exc).__name__}"]
        new_accepted = [row for row in accepted if row["candidate_id"] not in existing_ids]
        return new_accepted, rejected, repair_history

    def evaluate_round(
        rows: list[dict[str, Any]], locked_titles: list[str], round_number: int,
        source_for_round: dict[str, Any], phase: str = "initial",
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        refiner_rejections = []
        refined_rows = []
        try:
            proposed = _run_title_copy_refiner(
                rows,
                "\n".join(row_feedback for row_feedback in round_feedback.values() if row_feedback),
                resolve_current_year(source),
                tone_tag=source.get("tone_tag", "category-appropriate conversational"),
            )
            valid_refined, refiner_rejections = validate_post_refiner_candidates(
                proposed, locked_titles, source_titles=source_titles
            )
            remember_refiner(phase, rows, valid_refined, refiner_rejections)
            by_id = {row["candidate_id"]: row for row in valid_refined}
            for original in rows:
                candidate = by_id.get(original["candidate_id"], dict(original))
                candidate["visual_width"] = visual_width(candidate["title"])
                candidate["length_score"] = length_score(candidate["visual_width"])
                refined_rows.append(candidate)
        except Exception as exc:
            data["attempts"].append({
                "round": round_number, "phase": phase,
                "status": "refiner_fallback_to_validated_input",
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            })
            refined_rows = [dict(row) for row in rows]

        result = _run_candidate_evaluator(
            refined_rows, source_for_round, "\n".join(locked_titles)
        )
        evaluated = annotate_evaluations(refined_rows, result["evaluations"])
        for row in evaluated:
            row["round"] = round_number
            all_evaluated.append(row)
            stored = next(x for x in data["candidates"] if x["candidate_id"] == row["candidate_id"])
            stored.update({
                "title": row["title"],
                "thumbnail_text": row["thumbnail_text"],
                "visual_width": row["visual_width"],
                "length_score": row["length_score"],
                "thumbnail_gate": row["thumbnail_gate"],
                "evaluation": row["evaluation"],
                "round": round_number,
            })
        data["attempts"].append({
            "round": round_number,
            "phase": phase,
            "status": "evaluated",
            "evaluated_ids": [row["candidate_id"] for row in evaluated],
            "refiner_rejections": refiner_rejections,
            "scores": [
                {"candidate_id": row["candidate_id"], "type": row["type"],
                 "total": row["evaluation"]["scores"]["total"],
                 "hard_gates": row["evaluation"]["hard_gates"],
                 "passed_hard_gates": row["evaluation"]["passed_hard_gates"]}
                for row in evaluated
            ],
        })
        return evaluated

    round_number = 0
    while set(locked) != set(title_types):
        round_number += 1
        requested_types = [title_type for title_type in title_types if title_type not in locked]
        evidence_rows = source.get("trend_evidence", [])[:10]
        total_evidence = len(evidence_rows)
        if total_evidence == 0:
            evidence_window_count = 0
            focus_source_item = None
            focus_rank = None
            round_evidence = []
            exploration_mode = "category_archetype_rotation"
            angle_hint = _ANGLE_ROTATIONS[(round_number - 1) % len(_ANGLE_ROTATIONS)]
        elif round_number <= total_evidence:
            evidence_window_count = round_number
            focus_source_item = evidence_rows[round_number - 1]
            focus_rank = focus_source_item.get("rank", round_number)
            round_evidence = evidence_rows[:evidence_window_count]
            exploration_mode = "progressive_evidence"
            angle_hint = ""
        else:
            cycle_idx = (round_number - 1) % total_evidence
            focus_source_item = evidence_rows[cycle_idx]
            evidence_window_count = 1
            focus_rank = focus_source_item.get("rank", cycle_idx + 1)
            round_evidence = [focus_source_item]
            exploration_mode = "single_source_rotation"
            angle_index = ((round_number - 1) // total_evidence) % len(_ANGLE_ROTATIONS)
            angle_hint = _ANGLE_ROTATIONS[angle_index]
        angle_mode = (
            "progressive_evidence"
            if round_number <= total_evidence
            else ("category_archetype_rotation" if total_evidence == 0 else f"angle_{((round_number - 1) // max(1, total_evidence)) % len(_ANGLE_ROTATIONS) + 1}")
        )
        gen_temp = (
            0.65
            if round_number <= max(1, total_evidence)
            else min(0.85, 0.65 + (round_number - total_evidence) * 0.03)
        )
        focus_rank = focus_source_item.get("rank") if focus_source_item else None
        round_source = dict(source)
        round_source["trend_evidence"] = round_evidence
        round_source["titles"] = [{"title": item["title"]} for item in round_evidence]
        round_source["hook_patterns"] = title_pattern_summary(round_evidence)
        round_source["evidence_window_count"] = evidence_window_count
        round_source["focus_rank"] = focus_rank
        round_source["exploration_mode"] = exploration_mode
        round_source["angle_mode"] = angle_mode
        round_source["angle_instruction"] = angle_hint
        avoid_prior = []
        seen_prior = set()
        for previous in reversed(data["candidates"]):
            if previous.get("type") not in requested_types:
                continue
            title = str(previous.get("title") or "").strip()
            thumbnail = str(previous.get("thumbnail_text") or "").strip()
            key = normalize_title(title)
            if not key or key in seen_prior:
                continue
            seen_prior.add(key)
            avoid_prior.append({
                "type": previous.get("type"),
                "title": title[:100],
                "thumbnail_text": thumbnail[:50],
            })
            if len(avoid_prior) >= 8:
                break
        round_source["avoid_prior_candidates"] = list(reversed(avoid_prior))
        angle_label = angle_mode or "new-evidence-priority"
        print(
            f"[Step 02] === Round {round_number}; mode={exploration_mode}; "
            f"window={evidence_window_count}; focus_rank={focus_rank}; angle={angle_label}; "
            f"temp={gen_temp:.2f}; "
            f"requested={requested_types}; locked={sorted(locked)} ===",
            flush=True,
        )
        if not requested_types:
            break
        locked_titles = [row["title"] for row in locked.values()]
        feedback = "\n".join(
            f"{title_type}: {round_feedback[title_type]}"
            for title_type in requested_types if round_feedback.get(title_type)
        )
        generated: list[dict[str, Any]] = []
        generator_error = None
        try:
            generated = _run_combined_title_copy_generator(
                round_source, requested_types, feedback, locked_titles, round_number, order_idx,
                temperature=gen_temp, angle_hint=angle_hint,
            )
            order_idx += len(generated)
        except Exception as exc:
            generator_error = f"{type(exc).__name__}: {str(exc)[:500]}"

        if generated:
            accepted, rejected, repair_history = process_generation(
                generated, locked_titles, round_number
            )
        else:
            accepted, rejected, repair_history = [], [], []
        regenerated_types = []
        targeted_errors = []
        for title_type in requested_types:
            if any(row["type"] == title_type for row in accepted):
                continue
            # Two failed candidate-only repairs trigger one fresh generation for this type.
            try:
                regenerated = _run_combined_title_copy_generator(
                    round_source, [title_type],
                    f"Create a new {title_type} candidate for focus rank {focus_rank}. Prior attempt failed: "
                    + (generator_error or json.dumps(rejected, ensure_ascii=False)[:400]),
                    locked_titles, round_number, order_idx,
                    temperature=gen_temp, angle_hint=angle_hint,
                )
                order_idx += 1
                more_accepted, more_rejected, more_repairs = process_generation(
                    regenerated, locked_titles, round_number, already_accepted=accepted
                )
                accepted.extend(more_accepted)
                rejected.extend(more_rejected)
                repair_history.extend(more_repairs)
                regenerated_types.append(title_type)
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {str(exc)[:400]}"
                targeted_errors.append(error_text)
                data["attempts"].append({
                    "round": round_number, "type": title_type,
                    "phase": "targeted_regeneration",
                    "status": "failed",
                    "error": error_text,
                })

        if not accepted and not regenerated_types and (generator_error or targeted_errors):
            error_text = generator_error or targeted_errors[0]
            raise RuntimeError(
                f"Step 02 generation failed operationally in round {round_number}: {error_text}"
            )

        accepted = stable_candidate_sort(accepted)
        # Keep at most one row of each type from this round.
        round_rows = []
        seen_types = set()
        for row in accepted:
            if row["type"] not in seen_types and row["type"] not in locked:
                round_rows.append(row)
                seen_types.add(row["type"])

        evaluated = []
        evaluation_error = None
        try:
            evaluated = evaluate_round(round_rows, locked_titles, round_number, round_source)
        except Exception as exc:
            evaluation_error = f"{type(exc).__name__}: {str(exc)[:500]}"

        newly_locked = []
        for row in evaluated:
            title_type = row["type"]
            evaluation = row["evaluation"]
            if (
                title_type not in locked
                and evaluation.get("passed_hard_gates") is True
                and evaluation.get("scores", {}).get("total", 0) >= AUTO_PASS_MIN_SCORE
            ):
                locked[title_type] = dict(row)
                newly_locked.append(title_type)

        data["attempts"].append({
            "round": round_number,
            "phase": "generation_and_review",
            "evidence_window_count": evidence_window_count,
            "focus_source_rank": focus_rank,
            "exploration_mode": exploration_mode,
            "angle_mode": angle_mode,
            "generation_temperature": gen_temp,
            "requested_types": requested_types,
            "generated_count": len(generated),
            "generator_error": generator_error,
            "rule_rejections": rejected,
            "candidate_repairs": repair_history,
            "targeted_regenerations": regenerated_types,
            "accepted_count": len(accepted),
            "evaluated_count": len(evaluated),
            "evaluation_error": evaluation_error,
            "newly_locked_types": newly_locked,
            "locked_types": sorted(locked),
            "feedback": {key: value for key, value in round_feedback.items() if value},
        })
        for title_type in requested_types:
            latest = next((row for row in reversed(evaluated) if row["type"] == title_type), None)
            if latest and title_type not in locked:
                scores = latest["evaluation"]["scores"]
                gates = latest["evaluation"]["hard_gates"]
                round_feedback[title_type] = (
                    f"Previous total {scores.get('total')}; gates={gates}; "
                    f"{latest['evaluation'].get('feedback', '')}"
                )
        print(
            f"[Step 02] Round {round_number} finished: accepted={len(accepted)}, "
            f"evaluated={len(evaluated)}, newly_locked={newly_locked}.",
            flush=True,
        )
        if evaluation_error:
            raise RuntimeError(
                f"Step 02 Candidate Evaluator failed in round {round_number}: {evaluation_error}"
            )
        if set(locked) == set(title_types):
            print("[Step 02] Both title types are locked; skipping remaining rounds.", flush=True)
            break

    data["selection_mode"] = "all_types_locked"

    finalists = []
    finalist_titles: set[str] = set()
    for title_type in title_types:
        candidates = []
        if title_type in locked:
            candidates.append(dict(locked[title_type]))
        candidates.extend(
            sorted(
                [row for row in all_evaluated if row.get("type") == title_type],
                key=_candidate_rank_key,
            )
        )
        chosen = next(
            (
                row for row in candidates
                if normalize_title(row.get("title", "")) not in finalist_titles
            ),
            None,
        )
        if chosen is not None:
            finalists.append(dict(chosen))
            finalist_titles.add(normalize_title(chosen.get("title", "")))
    data["finalists"] = [
        {"candidate_id": row["candidate_id"], "type": row["type"],
         "source_rank": row.get("source_rank"),
         "title": row["title"], "thumbnail_text": row["thumbnail_text"],
         "score": row.get("evaluation", {}).get("scores", {}).get("total"),
         "hard_gates": row.get("evaluation", {}).get("hard_gates", {})}
        for row in finalists
    ]

    if len(finalists) == 2:
        locked_titles = [row["title"] for row in finalists]
        final_feedback = "\n".join(
            f"{row['type']} scored {row.get('evaluation', {}).get('scores', {}).get('total')}; "
            f"feedback: {row.get('evaluation', {}).get('feedback', '')}"
            for row in finalists
        )
        originals = [dict(row) for row in finalists]
        before_scores = {
            row["candidate_id"]: row.get("evaluation", {}).get("scores", {}).get("total")
            for row in originals
        }
        final_refiner_rejections = []
        try:
            revised = _run_title_copy_refiner(
                finalists, final_feedback, resolve_current_year(source),
                tone_tag=source.get("tone_tag", "category-appropriate conversational"),
                temperature=0.35,
            )
            valid_revised, final_refiner_rejections = validate_post_refiner_candidates(
                revised, "", source_titles=source_titles
            )
            remember_refiner("finalist", finalists, valid_revised, final_refiner_rejections)
            revised_by_id = {row["candidate_id"]: row for row in valid_revised}
            tuned = []
            occupied = set()
            for original in originals:
                candidate = revised_by_id.get(original["candidate_id"], original)
                key = normalize_title(candidate["title"])
                if key in occupied:
                    candidate = original
                    key = normalize_title(candidate["title"])
                if key in occupied:
                    continue
                occupied.add(key)
                candidate["visual_width"] = visual_width(candidate["title"])
                candidate["length_score"] = length_score(candidate["visual_width"])
                tuned.append(candidate)
            finalists = tuned if len(tuned) == 2 else originals
        except Exception as exc:
            data["attempts"].append({
                "phase": "finalist_refiner",
                "status": "fallback_to_unmodified_finalists",
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            })
            finalists = originals

        try:
            final_result = _run_candidate_evaluator(
                finalists, source, ""
            )
            final_evaluated = annotate_evaluations(finalists, final_result["evaluations"])
        except Exception as exc:
            data["attempts"].append({
                "phase": "final_candidate_evaluator",
                "status": "failed",
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            })
            final_evaluated = finalists

        original_by_id = {row["candidate_id"]: row for row in originals}
        finalist_refiner_fallbacks = []
        protected_evaluated = []
        for row in final_evaluated:
            original = original_by_id.get(row.get("candidate_id"))
            before_score = before_scores.get(row.get("candidate_id"))
            after_score = row.get("evaluation", {}).get("scores", {}).get("total")
            if (
                original is not None
                and isinstance(before_score, int)
                and isinstance(after_score, int)
                and after_score < before_score
            ):
                finalist_refiner_fallbacks.append({
                    "candidate_id": row["candidate_id"],
                    "before_score": before_score,
                    "refined_score": after_score,
                    "reason": "refined_score_decreased",
                })
                protected_evaluated.append(dict(original))
            else:
                protected_evaluated.append(row)
        final_evaluated = protected_evaluated
        data["finalist_refiner_fallbacks"] = finalist_refiner_fallbacks

        fallback_ids = {item["candidate_id"] for item in finalist_refiner_fallbacks}
        stored_by_id = {row.get("candidate_id"): row for row in data["candidates"]}
        for row in final_evaluated:
            stored = stored_by_id.get(row.get("candidate_id"))
            if stored is None:
                continue
            stored.update({
                "title": row["title"],
                "thumbnail_text": row["thumbnail_text"],
                "visual_width": row.get("visual_width", visual_width(row["title"])),
                "length_score": row.get("length_score", length_score(visual_width(row["title"]))),
                "evaluation": row.get("evaluation", stored.get("evaluation", {})),
                "finalist_refiner_status": (
                    "rolled_back_score_decrease"
                    if row["candidate_id"] in fallback_ids
                    else "kept_refined_candidate"
                ),
            })

        final_ranked = sorted(final_evaluated, key=_candidate_rank_key)
        if final_ranked and "evaluation" in final_ranked[0]:
            winner = final_ranked[0]
            data["final_selection"] = {
                "title": winner["title"],
                "thumbnail_text": winner["thumbnail_text"],
            }
            data["finalist_evaluations"] = [
                {
                    "candidate_id": row["candidate_id"],
                    "type": row["type"],
                    "source_rank": row.get("source_rank"),
                    "title": row["title"],
                    "thumbnail_text": row["thumbnail_text"],
                    "before_score": before_scores.get(row["candidate_id"]),
                    "total_score": row.get("evaluation", {}).get("scores", {}).get("total"),
                    "score_delta": (
                        row.get("evaluation", {}).get("scores", {}).get("total") - before_scores[row["candidate_id"]]
                        if isinstance(before_scores.get(row["candidate_id"]), int)
                        and isinstance(row.get("evaluation", {}).get("scores", {}).get("total"), int)
                        else None
                    ),
                    "hard_gates": row.get("evaluation", {}).get("hard_gates", {}),
                    "passed_hard_gates": row.get("evaluation", {}).get("passed_hard_gates"),
                    "feedback": row.get("evaluation", {}).get("feedback", ""),
                }
                for row in final_evaluated
            ]
            data["status"] = "selected"
        else:
            data["status"] = "generation_failed"
    else:
        data["status"] = "generation_failed"
        data["attempts"].append({
            "phase": "finalist_selection",
            "status": "missing_type",
            "found_types": [row.get("type") for row in finalists],
        })

    data["locked_types"] = sorted(locked)
    data["source"] = {key: value for key, value in source.items() if key != "titles"}
    data["ranked_candidates"] = [
        {
            "rank": rank,
            "candidate_id": row.get("candidate_id"),
            "type": row.get("type"),
            "source_rank": row.get("source_rank"),
            "title": row.get("title", ""),
            "thumbnail_text": row.get("thumbnail_text", ""),
            "total_score": row.get("evaluation", {}).get("scores", {}).get("total"),
            "length_score": row.get("length_score", 0),
            "hard_gates": row.get("evaluation", {}).get("hard_gates", {}),
            "passed_hard_gates": row.get("evaluation", {}).get("passed_hard_gates"),
            "feedback": row.get("evaluation", {}).get("feedback", ""),
        }
        for rank, row in enumerate(sorted(all_evaluated, key=_candidate_rank_key), 1)
    ]

    if data["status"] == "selected":
        atomic_save_json(
            OUTPUT,
            [data["final_selection"]["title"], data["final_selection"]["thumbnail_text"]],
            compact=True,
        )
    else:
        atomic_save_json(OUTPUT, {
            "status": "generation_failed",
            "attempts": data.get("attempts", []),
        })

    report_output = OUTPUT.with_name(f"{OUTPUT.stem}_report.json")
    try:
        atomic_save_json(report_output, data)
        print(f"[Step 02] Report saved: {report_output.name}", flush=True)
    except OSError as exc:
        print(f"[Step 02] Report could not be saved: {type(exc).__name__}: {exc}", flush=True)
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
    if result.get("status") == "generation_failed":
        raise SystemExit(1)



if __name__ == "__main__":
    from step_logging import run_with_report
    run_with_report("02", "Title_Generator", main)


