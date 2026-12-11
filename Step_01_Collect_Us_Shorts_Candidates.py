# Step 01: US YouTube Shorts 후보 수집 스크립트 (최적화 버전)

실행 흐름 순서(설정 로드 → 카테고리 읽기 및 다음 카테고리 선택 → 중복 검사 → API 수집 및 필터링 → 결과 저장 → 메인 진입점)에 맞춰 함수 배치를 재정렬하고, 불필요한 코드와 어긋난 주석을 제거한 최적화 코드입니다.

## 주요 개선 사항
1. **실행 흐름 순 함수 재배치:** 위에서 아래로 읽으면서 전체 파이프라인이 자연스럽게 파악되도록 함수 순서를 재구성했습니다.
2. **불필요한 코드 및 반환값 제거:** 미사용 통계 키(`detail_result_count`, `duration_filtered_count`, `not_found`), 불필요한 `sys.path` 조작, `video_category_id_exists()` 내 불필요한 날짜 키 분기를 제거했습니다.
3. **주석 현행화:** 실제 동작(60시간 이내 필터링, `mostPopular` 차트 기준 수집 등)과 주석 내용을 일치시켰습니다.

---

## 최적화 코드 (`step_01_collect_us_shorts.py`)

```python
"""Step 01: Search recent US YouTube Shorts candidates with YouTube Data API v3.

Required GitHub Actions secrets:
- YOUTUBE_API_KEY

This module only reads public video metadata. It never uploads or modifies videos.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

STEP01_OUTPUT_NAME = "Step_01_Collect_Us_Shorts_Candidates.json"
STEP01_RESULT_NAME = "Step_99_Upload_Completed.json"
_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "source" else _SCRIPT_DIR
DEFAULT_OUTPUT = ROOT_DIR / STEP01_OUTPUT_NAME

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
    """Load Step 01 settings and the category list path."""
    state_path = root_dir / STEP01_RESULT_NAME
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
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(key)) and isinstance(value, list)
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


def select_next_category(
    categories: list[dict[str, Any]],
    path: Path,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Select the category after the most recently collected ID in the oldest date group."""
    if not categories:
        raise ValueError("No category IDs are available in the Step 99 JSON.")

    payload = json.loads(path.read_text(encoding="utf-8"))
    date_keys = sorted(
        key for key, value in payload.items()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(key)) and isinstance(value, list)
    ) if isinstance(payload, dict) else []
    if not date_keys:
        raise ValueError("Step 99 JSON has no date-keyed category ID arrays.")

    ids = [str(value) for value in payload[date_keys[0]]]
    previous_id = ""
    if output_path.is_file():
        try:
            previous_output = json.loads(output_path.read_text(encoding="utf-8"))
            previous_id = str(previous_output.get("videoCategoryId") or "") if isinstance(previous_output, dict) else ""
        except (OSError, json.JSONDecodeError):
            previous_id = ""

    if previous_id in ids:
        next_id = ids[(ids.index(previous_id) + 1) % len(ids)]
    else:
        next_id = ids[0]

    return next(
        (item for item in categories if str(item["id"]) == next_id and item["complete"] == date_keys[0]),
        categories[0],
    )


def video_category_id_exists(path: Path, video_category_id: str | int) -> bool:
    """Check whether output JSON already contains this videoCategoryId."""
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    target = str(video_category_id)

    def contains(value: Any) -> bool:
        if isinstance(value, list):
            return any(contains(item) for item in value)
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"id", "category_id", "videoCategoryId"} and str(item) == target:
                    return True
                if isinstance(item, (dict, list)) and contains(item):
                    return True
        return False

    return contains(payload)


# ============================================================
# ③ 인기 동영상 수집 및 Shorts(60시간 이내, 180초 이하) 필터링
# ============================================================

def parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (TypeError, ValueError):
        return None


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
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fetch one mostPopular chart page and locally retain Shorts published within 60 hours."""
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")

    if youtube_client is None:
        from googleapiclient.discovery import build

        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing YouTube API key: YOUTUBE_API_KEY")
        youtube_client = build("youtube", "v3", developerKey=api_key, cache_discovery=False)

    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff = now_utc - timedelta(hours=60)

    try:
        response = (
            youtube_client.videos()
            .list(
                part="snippet,contentDetails,statistics",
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
            print(f"CATEGORY_NOT_FOUND: videoCategoryId={category_id}; saving empty data.")
            return [], {"window_hours": 60, "search_result_count": 0}
        raise

    videos = []
    for rank, item in enumerate(response.get("items", []), start=1):
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet", {})
        details = item.get("contentDetails", {})
        statistics = item.get("statistics", {})

        published_at = parse_timestamp(snippet.get("publishedAt"))
        if published_at is None:
            continue
        published_utc = published_at.astimezone(timezone.utc)
        if not cutoff <= published_utc <= now_utc:
            continue

        duration_seconds = parse_iso8601_duration_seconds(str(details.get("duration") or ""))
        if duration_seconds <= 0 or duration_seconds > 180:
            continue

        view_count = int(statistics.get("viewCount", 0) or 0)
        like_count = int(statistics.get("likeCount", 0) or 0)
        comment_count = int(statistics.get("commentCount", 0) or 0)
        age_hours = max((now_utc - published_utc).total_seconds() / 3600, 1 / 60)

        videos.append({
            "rank": rank,
            "title": str(snippet.get("title") or "").strip(),
            "published_at": snippet.get("publishedAt"),
            "view_count": view_count,
            "like_count": like_count,
            "comment_count": comment_count,
            "views_per_hour": round(view_count / age_hours, 2),
            "engagement_rate": round((like_count + comment_count) / view_count * 100, 4) if view_count else 0.0,
        })

    return videos, {
        "window_hours": 60,
        "search_result_count": len(response.get("items", [])),
    }


# ============================================================
# ④ 결과 JSON 원자적(Atomic) 저장
# ============================================================

def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            videos = payload.get("videos") if isinstance(payload, dict) else None
            if isinstance(videos, list):
                meta = {key: payload[key] for key in ("videoCategoryId", "category_name", "collected_at") if key in payload}
                meta_text = ", ".join(
                    json.dumps(key, ensure_ascii=False) + ": " + json.dumps(value, ensure_ascii=False)
                    for key, value in meta.items()
                )
                lines = ["{" + meta_text + ",", '  "videos": [']
                lines.extend(
                    "    " + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + ("," if index < len(videos) - 1 else "")
                    for index, row in enumerate(videos)
                )
                lines.extend(["  ]", "}"])
                text = "\n".join(lines)
            else:
                text = json.dumps(payload, ensure_ascii=False, indent=2)
            stream.write(text + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def save_collection(
    output_path: Path | str,
    selected: dict[str, Any],
    videos: list[dict[str, Any]],
    *,
    collected_at: str | None = None,
) -> None:
    payload = {
        "videoCategoryId": int(selected["id"]),
        "category_name": str(selected["name"]),
        "collected_at": collected_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "videos": videos,
    }
    atomic_write_json(Path(output_path), payload)


# ============================================================
# ⑤ 메인 실행 진입점
# ============================================================

def main() -> None:
    import argparse

    step01_settings, categories_file = load_step01_settings()
    parser = argparse.ArgumentParser(
        description="Collect US YouTube Shorts candidates published within the latest 60 hours."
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
        selected = select_next_category(categories, categories_file, args.output)

    video_category_id = str(selected["id"])
    if video_category_id_exists(args.output, video_category_id):
        print(f"DATA_EXISTS: videoCategoryId={video_category_id}; stopping without API lookup.")
        return

    print(
        f"NEXT_CATEGORY: category={selected['name']} "
        f"videoCategoryId={video_category_id} rank={selected['rank']}"
    )

    videos, search_stats = fetch_recent_shorts(
        video_category_id,
        region_code=args.region_code,
        max_results=args.max_results,
    )

    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_collection(
        args.output,
        selected,
        videos,
        collected_at=collected_at,
    )

    print(
        f"COLLECTED: category={selected['id']} window={search_stats.get('window_hours', 60)}h "
        f"search={search_stats.get('search_result_count', 0)} valid_shorts={len(videos)} output={args.output}"
    )


if __name__ == "__main__":
    main()
```
