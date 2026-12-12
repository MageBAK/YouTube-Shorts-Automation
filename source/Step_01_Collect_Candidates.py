"""Candidate Collection: Search recent US YouTube Shorts with YouTube Data API v3.

Required GitHub Actions secrets:
- YOUTUBE_API_KEY

This module only reads public video metadata. It never uploads or modifies videos.
"""

from __future__ import annotations

import argparse
import html
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

STEP01_CANDIDATES_FILENAME = "Step_01_Collect_Candidates.json"
STEP99_UPLOAD_COMPLETED_FILENAME = "config/Step_99_Upload_Completed.json"
_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "source" else _SCRIPT_DIR
DEFAULT_OUTPUT = Path(os.getenv("RUN_DATA_DIR", str(ROOT_DIR))) / STEP01_CANDIDATES_FILENAME

_DATE_KEY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"(?<!\w)#([\w]+)", re.UNICODE)
_DESCRIPTION_NOISE_START_RE = re.compile(
    r"(?:copyright(?:\s+statement|\s+notice)?|all\s+rights\s+reserved|fair\s+use|"
    r"all\s+film\s+clips|exclusive\s+property\s+of|does\s+not\s+claim\s+any\s+ownership|"
    r"for\s+entertainment\s+purposes\s+only|do\s+not\s+repost|please\s+do\s+not\s+repost|"
    r"don['’]?t\s+forget\s+to\s+subscribe|subscribe(?:\s+to|\s+for\s+more)?|"
    r"follow(?:\s+me|\s+us)?\s+for\s+more|follow\s+me\s+on|stay\s+tuned|"
    r"more\s+content\s+coming|check\s+out\s+my\s+(?:channel|social)|"
    r"welcome\s+to\s+this\s+new\s+little\s+corner|welcome\s+to\s+(?:my|our)\s+channel)",
    re.IGNORECASE,
)
_GENERIC_TAGS = {
    "shorts", "youtubeshorts", "viral", "fyp", "foryou", "trending",
    "subscribe", "follow", "edit", "reels",
}

CATEGORY_NAMES = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
}


# ============================================================
# ① 실행 설정 로드
# ============================================================

def load_step01_settings(root_dir: Path = ROOT_DIR) -> tuple[dict[str, Any], Path]:
    """Load Candidate Collection settings and the category list path."""
    state_path = root_dir / STEP99_UPLOAD_COMPLETED_FILENAME
    step01: dict[str, Any] = {"region_code": "US", "max_results": 50}
    common_path = root_dir / "config" / "Common.json"
    if common_path.is_file():
        common = json.loads(common_path.read_text(encoding="utf-8"))
        configured = common.get("steps", {}).get("step_01", {}) if isinstance(common, dict) else {}
        if isinstance(configured, dict):
            step01.update(configured)
    return step01, state_path


# ============================================================
# ② 카테고리 데이터 읽기 및 다음 수집 카테고리 선택
# ============================================================

def load_category_data(path: Path) -> list[dict[str, Any]]:
    """Read and validate category arrays from Step 99 JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Category data not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        date_keys = sorted(
            key for key, value in payload.items()
            if _DATE_KEY_RE.fullmatch(str(key)) and isinstance(value, list)
        )
        if date_keys:
            categories = []
            for date in date_keys:
                for index, raw_id in enumerate(payload[date], start=1):
                    try:
                        category_id = int(raw_id)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid YouTube category ID under {date}: {raw_id!r}") from exc
                    categories.append({
                        "complete": date,
                        "rank": index,
                        "id": str(category_id),
                        "name": CATEGORY_NAMES.get(category_id, f"Category {category_id}"),
                    })
            if categories:
                return categories
        categories = payload.get("categories", [])
    elif isinstance(payload, list):
        categories = payload
    else:
        categories = None

    if not isinstance(categories, list) or not categories:
        raise ValueError("Step 01 JSON must contain date-keyed category ID arrays")
    for index, item in enumerate(categories, start=1):
        if not isinstance(item, dict) or "id" not in item or "name" not in item:
            raise ValueError("Each category must contain id and name")
        item.setdefault("rank", index)
    return categories


def select_next_category(categories: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the first category from the already date-sorted category list."""
    if not categories:
        raise ValueError("No category IDs are available in the Step 99 JSON.")
    return categories[0]


def video_category_id_exists(path: Path, video_category_id: str | int) -> bool:
    """Check whether output JSON already contains this videoCategoryId."""
    if not path.is_file():
        return False
    try:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return False
        payload = json.loads(content)
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(payload, dict) or str(payload.get("videoCategoryId") or "") != str(video_category_id):
        return False
    rows = payload.get("data")
    def valid_row(row: Any) -> bool:
        if isinstance(row, list):
            return len(row) == 2 and all(isinstance(value, str) for value in row)
        if not isinstance(row, dict):
            return False
        published_at = row.get("published_at")
        views, likes = row.get("views"), row.get("likes")
        return (
            isinstance(row.get("video_id"), str) and bool(row.get("video_id"))
            and isinstance(row.get("title"), str)
            and isinstance(row.get("context", ""), str)
            and isinstance(published_at, str)
            and (views is None or type(views) is int and views >= 0)
            and (likes is None or type(likes) is int and likes >= 0)
        )
    return isinstance(rows, list) and all(valid_row(row) for row in rows)


# ============================================================
# ③ 인기 동영상 수집 및 Shorts(48시간 이내, 180초 이하) 필터링
# ============================================================

def parse_timestamp(value: Any) -> datetime | None:
    """Parse ISO timestamp and normalize to UTC."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def parse_iso8601_duration_seconds(value: str) -> int:
    match = _DURATION_RE.fullmatch(str(value or ""))
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = float(match.group(3) or 0)
    return int(hours * 3600 + minutes * 60 + seconds)


class CategoryNotFoundError(RuntimeError):
    """Raised when YouTube does not recognize the requested video category."""


def _clean_title_and_title_hashtags(raw_title: Any) -> tuple[str, list[str]]:
    """Remove hashtag clutter from the visible title while retaining useful tags as context."""
    title = html.unescape(str(raw_title or "")).strip()
    title_hashtags = [match.group(1).strip() for match in _HASHTAG_RE.finditer(title)]
    title = _URL_RE.sub(" ", title)
    title = _HASHTAG_RE.sub(" ", title)
    title = _WHITESPACE_RE.sub(" ", title).strip(" \t\r\n|,;:-")
    return title, title_hashtags


def _clean_description(raw_description: Any, *, limit: int = 150) -> str:
    """Keep concise uploader context while removing common copyright/promo/hashtag noise."""
    text = html.unescape(str(raw_description or "")).replace("\r", " ").replace("\n", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    noise_match = _DESCRIPTION_NOISE_START_RE.search(text)
    if noise_match:
        text = text[:noise_match.start()].strip()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip(" \t\r\n|,;:-")
    if not text:
        return ""
    # Keep at most two short sentences; fall back to a word-boundary character cap.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    text = " ".join(sentences[:2]).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return text


def _context_with_tags(description: str, raw_tags: Any, title_hashtags: list[str]) -> str:
    candidates = list(title_hashtags)
    if isinstance(raw_tags, list):
        candidates.extend(str(tag) for tag in raw_tags)
    tags: list[str] = []
    seen: set[str] = set()
    for raw_tag in candidates:
        tag = _URL_RE.sub("", html.unescape(raw_tag))
        tag = _HASHTAG_RE.sub(r"\1", tag)
        tag = _WHITESPACE_RE.sub(" ", tag).strip(" \t\r\n,;|#")
        key = tag.casefold()
        if not tag or key in _GENERIC_TAGS or key in seen:
            continue
        seen.add(key)
        tags.append(tag[:80])
        if len(tags) >= 5:
            break
    parts = [description] if description else []
    if tags:
        parts.append("Tags: " + ", ".join(tags))
    return " ".join(parts)


def _optional_count(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def fetch_recent_shorts(
    category_id: str | int,
    *,
    region_code: str = "US",
    max_results: int = 50,
    youtube_client: Any | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent US Shorts with concise text context and public popularity counts."""
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")

    if youtube_client is None:
        from googleapiclient.discovery import build

        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing YouTube API key: YOUTUBE_API_KEY")
        youtube_client = build("youtube", "v3", developerKey=api_key, cache_discovery=False)

    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff = now_utc - timedelta(hours=48)

    try:
        response = (
            youtube_client.videos()
            .list(
                part="snippet,contentDetails,statistics",
                fields="items(id,snippet(title,description,publishedAt,tags),contentDetails(duration),statistics(viewCount,likeCount))",
                chart="mostPopular",
                regionCode=region_code,
                videoCategoryId=str(category_id),
                maxResults=max_results,
            )
            .execute()
        )
    except Exception as exc:
        from googleapiclient.errors import HttpError

        if not isinstance(exc, HttpError):
            raise
        status = getattr(exc.resp, "status", None)
        try:
            error_payload = json.loads(exc.content.decode("utf-8"))
            api_errors = error_payload.get("error", {}).get("errors", [])
            reasons = {str(item.get("reason", "")) for item in api_errors if isinstance(item, dict)}
        except Exception:
            reasons = set()

        if status in (401, 403):
            raise RuntimeError(
                f"YouTube API authentication/authorization failed (HTTP {status}); stopping Step 01."
            ) from exc

        detail = " ".join(reasons) + " " + str(exc)
        if status in (400, 404) and (
            "videoCategoryNotFound" in detail or ("videoCategory" in detail and "notFound" in detail)
        ):
            raise CategoryNotFoundError(str(category_id)) from exc
        raise

    videos: list[dict[str, Any]] = []
    seen_records: set[tuple[str, str]] = set()
    items = response.get("items", [])

    for item in items:
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet", {})
        details = item.get("contentDetails", {})
        statistics = item.get("statistics", {})

        duration_seconds = parse_iso8601_duration_seconds(str(details.get("duration") or ""))
        if duration_seconds <= 0 or duration_seconds > 180:
            continue

        published_utc = parse_timestamp(snippet.get("publishedAt"))
        if published_utc is None or not cutoff <= published_utc <= now_utc:
            continue

        title, title_hashtags = _clean_title_and_title_hashtags(snippet.get("title"))
        if title:
            description = _clean_description(snippet.get("description"))
            context = _context_with_tags(description, snippet.get("tags"), title_hashtags)
            record = (title.casefold(), context.casefold())
            if record not in seen_records:
                seen_records.add(record)
                video_id = str(item.get("id") or "").strip()
                videos.append({
                    "video_id": video_id,
                    "title": title,
                    "context": context,
                    "published_at": published_utc.isoformat(timespec="seconds").replace("+00:00", "Z"),
                    "views": _optional_count(statistics.get("viewCount")),
                    "likes": _optional_count(statistics.get("likeCount")),
                })

    return videos


# ============================================================
# ④ 결과 JSON 원자적(Atomic) 저장
# ============================================================

def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            meta_line = ", ".join(
                f"{json.dumps(key, ensure_ascii=False)}: {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
                for key, value in payload.items()
                if key != "data"
            )
            rows = payload["data"]
            lines = ["{" + meta_line + ",", '  "data": [']
            lines.extend(
                "    " + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                + ("," if index < len(rows) - 1 else "")
                for index, row in enumerate(rows)
            )
            lines.extend(["  ]", "}"])
            text = "\n".join(lines) + "\n"
        else:
            text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)



def save_collection(
    output_path: Path | str,
    selected: dict[str, Any],
    videos: list[dict[str, Any]],
    *,
    collected_at: str | None = None,
) -> None:
    payload = {
        "step_name": "Candidate Collection",
        "videoCategoryId": int(selected["id"]),
        "category_name": str(selected["name"]),
        "collected_at": collected_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": videos,
    }
    atomic_write_json(Path(output_path), payload)


# ============================================================
# ⑤ 메인 실행 진입점
# ============================================================

def main() -> None:
    step01_settings, categories_file = load_step01_settings()
    parser = argparse.ArgumentParser(
        description="Candidate Collection: collect US YouTube Shorts published within the latest 48 hours."
    )
    parser.add_argument("--category-id", help="Optional explicit YouTube video category ID")
    parser.add_argument("--region-code", default=step01_settings.get("region_code", "US"))
    parser.add_argument("--max-results", type=int, default=step01_settings.get("max_results", 50))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    categories = load_category_data(categories_file)
    if args.category_id:
        selected = next(
            (item for item in categories if str(item["id"]) == str(args.category_id)),
            None,
        )
        if selected is None:
            raise SystemExit(f"Unknown category ID: {args.category_id}")
    else:
        selected = select_next_category(categories)

    video_category_id = str(selected["id"])
    if video_category_id_exists(args.output, video_category_id):
        print(f"SKIP: category={video_category_id}")
        return

    try:
        videos = fetch_recent_shorts(
            video_category_id,
            region_code=args.region_code,
            max_results=args.max_results,
        )
    except CategoryNotFoundError:
        save_collection(args.output, selected, [])
        print(f"NOT_FOUND: category={video_category_id}")
        return

    save_collection(args.output, selected, videos)
    print(f"OK: category={video_category_id} shorts={len(videos)}")


if __name__ == "__main__":
    main()
