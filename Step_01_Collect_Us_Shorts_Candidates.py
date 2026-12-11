"""Step 01: Search recent US YouTube Shorts candidates with YouTube Data API v3.

Required GitHub Actions secrets:
- YOUTUBE_API_KEY

This module only reads public video metadata. It never uploads or modifies videos.
"""

from __future__ import annotations

# ============================================================
# ① 실행 설정
#    - 실행 시점에 공통 설정과 카테고리 회전 파일을 읽음
# ============================================================

from pathlib import Path
from typing import Any
import json
import os
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

RUN_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{3,})$")
STEP01_OUTPUT_NAME = "Step_01_Collect_Us_Shorts_Candidates.json"
DEFAULT_OUTPUT: Path | None = None
def _load_run_settings(data_root):
    settings_path = data_root.parent / "config" / "Models.json"
    if not settings_path.is_file():
        raise FileNotFoundError(f"Required shared settings not found: {settings_path}")
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    common = payload.get("common") if isinstance(payload, dict) else None
    if not isinstance(common, dict):
        raise ValueError("config/Models.json must contain a common object.")
    timezone_name = str(common.get("timezone") or "").strip()
    if not timezone_name:
        raise ValueError("common.timezone is required in config/Models.json.")
    try:
        return ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unsupported project timezone: {timezone_name}") from exc


def start_new_run(data_root):
    timezone = _load_run_settings(data_root)
    today = datetime.now(timezone).date().isoformat()
    data_root.mkdir(parents=True, exist_ok=True)
    used = []
    for path in data_root.iterdir():
        if not path.is_dir():
            continue
        match = RUN_NAME_RE.fullmatch(path.name)
        if match and match.group(1) == today:
            used.append(int(match.group(2)))
    run_dir = data_root / f"{today}_{max(used, default=0) + 1:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "source" else _SCRIPT_DIR
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
DEFAULT_OUTPUT = ROOT_DIR / STEP01_OUTPUT_NAME


def load_step01_settings(root_dir: Path = ROOT_DIR) -> tuple[dict[str, Any], Path]:
    """Load settings and category rotation state from the shared Step 01 JSON."""
    state_path = root_dir / STEP01_OUTPUT_NAME
    state: dict[str, Any] = {}
    if state_path.is_file():
        value = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            state = value

    step01: dict[str, Any] = {}
    common_path = root_dir / "config" / "Common.json"
    if common_path.is_file():
        common = json.loads(common_path.read_text(encoding="utf-8"))
        configured = common.get("steps", {}).get("step_01", {}) if isinstance(common, dict) else {}
        if isinstance(configured, dict):
            step01.update(configured)
    embedded = state.get("step01_settings", {})
    if isinstance(embedded, dict):
        step01.update(embedded)

    step01.setdefault("region_code", state.get("region_code", "US"))
    step01.setdefault("max_results", 50)
    step01.setdefault("minimum_valid_results_before_expansion", 5)
    # Category rotation and collection results intentionally share this one JSON.
    return step01, state_path


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass

# ============================================================
# ② 카테고리 데이터 읽기
#    - categories 배열을 검증하고 rank 순서로 정렬
# ============================================================

def load_category_data(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Category rotation state not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    categories = payload if isinstance(payload, list) else payload.get("categories", []) if isinstance(payload, dict) else None
    if not isinstance(categories, list) or not categories:
        raise ValueError("Category rotation state must contain a non-empty categories array")

    for item in categories:
        if not isinstance(item, dict) or "id" not in item or "rank" not in item:
            raise ValueError("Each category must contain id and rank")
    return sorted(categories, key=lambda item: int(item["rank"]))

# ============================================================
# ③ 다음 수집 카테고리 선택
#    - 직전 성공 실행 이후 내림차순 rank 순서로 다음 카테고리 선택
# ============================================================

def parse_timestamp(value):
    if not value:
        return None

    try:
        parsed = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed

    except (TypeError, ValueError):
        return None

# ============================================================
# ④ 인기 동영상 수집 및 YouTube 인증
#    - 선택된 카테고리 ID 하나만 사용해 API 1회 호출
#    - 해당 카테고리의 US recent-24h search 동영상 최대 50개 수집
#    - YOUTUBE_API_KEY를 사용해 공개 데이터 인증
#    - 조회수 내림차순 정렬
# ============================================================

def parse_iso8601_duration_seconds(value: str) -> int:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", str(value or ""))
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = float(match.group(3) or 0)
    return int(hours * 3600 + minutes * 60 + seconds)


def fetch_recent_shorts(
    category_id: str | int,
    *,
    region_code: str = "US",
    max_results: int = 50,
    youtube_client: Any | None = None,
    now: datetime | None = None,
    minimum_results: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect Shorts candidates with search.list, then enrich and verify them via videos.list.

    Search the latest 24 hours first and expand to 48 hours when fewer than
    minimum_results valid videos remain after duration and publication checks.
    """
    

    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")
    if minimum_results < 1:
        raise ValueError("minimum_results must be at least 1")

    if youtube_client is None:
        from googleapiclient.discovery import build
        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing YouTube API key: YOUTUBE_API_KEY")
        youtube_client = build(
            "youtube", "v3", developerKey=api_key, cache_discovery=False
        )

    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    def collect_window(window_hours):
        published_after = now_utc - timedelta(hours=window_hours)
        published_after_text = published_after.isoformat(timespec="seconds").replace("+00:00", "Z")
        try:
            search_response = (
                youtube_client.search()
                .list(
                    part="snippet",
                    type="video",
                    regionCode=region_code,
                    videoCategoryId=str(category_id),
                    publishedAfter=published_after_text,
                    order="viewCount",
                    videoDuration="short",
                    maxResults=max_results,
                )
                .execute()
            )
            video_ids = [
                str(item.get("id", {}).get("videoId", "")).strip()
                for item in search_response.get("items", [])
                if isinstance(item, dict) and item.get("id", {}).get("videoId")
            ]
            video_ids = list(dict.fromkeys(video_ids))
            if not video_ids:
                return [], {
                    "window_hours": window_hours,
                    "published_after": published_after_text,
                    "search_result_count": 0,
                    "detail_result_count": 0,
                    "duration_filtered_count": 0,
                }
            detail_response = (
                youtube_client.videos()
                .list(
                    part="snippet,contentDetails,statistics",
                    id=",".join(video_ids[:50]),
                    maxResults=min(50, len(video_ids)),
                )
                .execute()
            )
        except Exception as exc:
            from googleapiclient.errors import HttpError
            if isinstance(exc, HttpError):
                status = getattr(exc.resp, "status", None)
                if status in (401, 403):
                    raise RuntimeError(
                        f"YouTube API authentication/authorization failed (HTTP {status}); stopping Step 01."
                    ) from exc
                if status == 400:
                    try:
                        error_body = json.loads(exc.content.decode("utf-8"))
                        reasons = {
                            item.get("reason")
                            for item in error_body.get("error", {}).get("errors", [])
                        }
                    except Exception:
                        reasons = set()
                    if reasons.intersection({"keyInvalid", "authError", "invalidCredentials"}):
                        raise RuntimeError("YouTube API key is invalid or unauthorized; stopping Step 01.") from exc
            raise

        videos = []
        duration_filtered_count = 0
        for item in detail_response.get("items", []):
            if not isinstance(item, dict):
                continue
            snippet = item.get("snippet", {})
            details = item.get("contentDetails", {})
            statistics = item.get("statistics", {})
            if snippet.get("liveBroadcastContent", "none") != "none":
                continue
            published_at = parse_timestamp(snippet.get("publishedAt"))
            if published_at is None or not (
                published_after <= published_at.astimezone(timezone.utc) <= now_utc
            ):
                continue
            duration_iso = str(details.get("duration") or "")
            duration_seconds = parse_iso8601_duration_seconds(duration_iso)
            # search.list videoDuration=short means under four minutes, not Shorts-only.
            # Keep the project's <=180-second candidate boundary.
            if duration_seconds <= 0 or duration_seconds > 180:
                duration_filtered_count += 1
                continue
            videos.append({
                "video_id": str(item.get("id") or ""),
                "title": str(snippet.get("title") or "").strip(),
                "published_at": snippet.get("publishedAt"),
                "channel_title": str(snippet.get("channelTitle") or ""),
                "view_count": int(statistics.get("viewCount", 0) or 0),
                "like_count": int(statistics.get("likeCount", 0) or 0),
                "comment_count": int(statistics.get("commentCount", 0) or 0),
                "duration_iso": duration_iso,
                "duration_seconds": duration_seconds,
                "shorts_shape_status": "not_exposed_by_youtube_data_api",
                "category_id": str(category_id),
                "region_code": region_code,
            })
        videos.sort(key=lambda video: video["view_count"], reverse=True)
        return videos, {
            "window_hours": window_hours,
            "published_after": published_after_text,
            "search_result_count": len(video_ids),
            "detail_result_count": len(detail_response.get("items", [])),
            "duration_filtered_count": duration_filtered_count,
        }

    videos, stats = collect_window(24)
    stats["initial_24h_valid_count"] = len(videos)
    stats["fallback_used"] = False
    if len(videos) < minimum_results:
        expanded_videos, expanded_stats = collect_window(48)
        expanded_stats["initial_24h_valid_count"] = len(videos)
        expanded_stats["fallback_used"] = True
        videos, stats = expanded_videos, expanded_stats
    return videos, stats


def select_next_category(
    categories: list[dict[str, Any]],
    path: Path,
) -> dict[str, Any]:
    """Select the next category in descending rank order after the last success."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    ordered = sorted(categories, key=lambda item: int(item["rank"]), reverse=True)
    rotation = payload.get("rotation", {}) if isinstance(payload, dict) else {}
    last_id = str(
        rotation.get("last_successful_category_id")
        or payload.get("last_daily_category_id")
        or ""
    )
    last_index = next(
        (index for index, item in enumerate(ordered) if str(item["id"]) == last_id),
        -1,
    )
    return ordered[(last_index + 1) % len(ordered)]


def record_successful_category(
    path: Path,
    selected: dict[str, Any],
    collected_at: str,
    video_count: int,
) -> dict[str, Any]:
    """Advance rotation only after a collection has completed and its output is saved."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    categories = payload.get("categories", [])
    ordered = sorted(categories, key=lambda item: int(item["rank"]), reverse=True)
    selected_id = str(selected["id"])
    selected_index = next(
        (index for index, item in enumerate(ordered) if str(item["id"]) == selected_id),
        None,
    )
    if selected_index is None:
        raise ValueError(f"Selected category {selected_id} is missing from rotation state.")
    next_category = ordered[(selected_index + 1) % len(ordered)]
    for item in categories:
        if str(item["id"]) == selected_id:
            item["completed_at"] = collected_at
            break
    rotation = payload.get("rotation")
    if not isinstance(rotation, dict):
        rotation = {}
    rotation.update({
        "mode": "per_successful_execution",
        "direction": "descending_rank",
        "last_successful_category_id": selected_id,
        "last_successful_category_name": str(selected["name"]),
        "last_successful_at": collected_at,
        "last_successful_video_count": int(video_count),
        "successful_execution_count": int(rotation.get("successful_execution_count", 0)) + 1,
        "next_category_id": str(next_category["id"]),
        "next_category_name": str(next_category["name"]),
    })
    payload["rotation"] = rotation
    payload.pop("daily_assignment", None)
    payload.pop("daily_runs_per_category", None)
    payload.pop("last_daily_category_id", None)
    payload.pop("last_daily_assignment_date", None)
    payload["rotation_direction"] = "descending_rank"
    atomic_write_json(path, payload)
    return rotation


def save_collection(
    output_path,
    region_code,
    selected,
    videos,
    *,
    search_stats: dict[str, Any] | None = None,
    collected_at: str | None = None,
    minimum_results: int = 5,
) -> None:
    stats = search_stats or {}
    # Merge into the shared file so category rotation/settings survive collection refreshes.
    payload: dict[str, Any] = {}
    output_path = Path(output_path)
    if output_path.is_file():
        previous = json.loads(output_path.read_text(encoding="utf-8"))
        if isinstance(previous, dict):
            payload.update(previous)
    payload.update({
        "collected_at": collected_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "region_code": region_code,
        "rank": selected["rank"],
        "category_id": str(selected["id"]),
        "category_name": selected["name"],
        "window_hours": int(stats.get("window_hours", 24)),
        "search_method": "search.list",
        "detail_method": "videos.list",
        "search_order": "viewCount",
        "video_duration_filter": "short",
        "shorts_max_duration_seconds": 180,
        "minimum_valid_results_before_expansion": int(minimum_results),
        "search_stats": stats,
        "video_count": len(videos),
        "videos": videos,
    })
    atomic_write_json(output_path, payload)

def main() -> None:
    import argparse

    step01_settings, categories_file = load_step01_settings()
    minimum_results = int(step01_settings.get("minimum_valid_results_before_expansion", 5))
    if minimum_results < 1:
        raise ValueError("minimum_valid_results_before_expansion must be at least 1")

    parser = argparse.ArgumentParser(
        description="Collect US YouTube Shorts candidates from the latest 24 hours, expanding to 48 hours when needed."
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
        selected = select_next_category(categories, categories_file)

    print(
        f"NEXT_CATEGORY: category={selected['name']} "
        f"id={selected['id']} rank={selected['rank']}"
    )

    # Fetch first: failed API calls must not leave an empty run directory behind.
    videos, search_stats = fetch_recent_shorts(
        selected["id"],
        region_code=args.region_code,
        max_results=args.max_results,
        minimum_results=minimum_results,
    )

    if args.output is None:
        args.output = ROOT_DIR / STEP01_OUTPUT_NAME

    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_collection(
        args.output,
        args.region_code,
        selected,
        videos,
        search_stats=search_stats,
        collected_at=collected_at,
        minimum_results=minimum_results,
    )

    rotation_state = None
    if not args.category_id:
        rotation_state = record_successful_category(
            categories_file, selected, collected_at, len(videos)
        )

    print(
        f"COLLECTED: category={selected['id']} window={search_stats.get('window_hours', 24)}h "
        f"search={search_stats.get('search_result_count', 0)} valid_shorts={len(videos)} output={args.output}"
    )


if __name__ == "__main__":
    main()
