"""Collect recent YouTube Shorts candidates using YouTube Data API v3.

Set YOUTUBE_API_KEY in the environment before running this script.
The script reads public video metadata only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any


_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")


def parse_duration_seconds(value: str) -> int:
    """Convert a YouTube ISO 8601 duration, such as PT1M20S, to seconds."""
    match = _DURATION_RE.fullmatch(value or "")
    if not match:
        return 0
    hours, minutes = int(match.group(1) or 0), int(match.group(2) or 0)
    seconds = float(match.group(3) or 0)
    return int(hours * 3600 + minutes * 60 + seconds)


def parse_published_at(value: str) -> datetime | None:
    """Parse an API timestamp and normalize it to UTC."""
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def fetch_recent_shorts(
    *,
    region_code: str = "US",
    category_id: str | None = None,
    max_results: int = 50,
    youtube_client: Any | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Fetch popular videos and retain those published within 48h and <=180s."""
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")

    if youtube_client is None:
        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing YouTube API key: set the YOUTUBE_API_KEY repository secret")
        from googleapiclient.discovery import build

        youtube_client = build("youtube", "v3", developerKey=api_key, cache_discovery=False)

    request_args: dict[str, Any] = {
        "part": "snippet,contentDetails,statistics",
        "fields": (
            "items(id,snippet(title,description,publishedAt),"
            "contentDetails(duration),statistics(viewCount,likeCount))"
        ),
        "chart": "mostPopular",
        "regionCode": region_code,
        "maxResults": max_results,
    }
    if category_id:
        request_args["videoCategoryId"] = str(category_id)

    response = youtube_client.videos().list(**request_args).execute()
    current_time = now or datetime.now(timezone.utc)
    current_time = current_time.astimezone(timezone.utc)
    cutoff = current_time - timedelta(hours=48)

    candidates = []
    for item in response.get("items", []):
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet") or {}
        details = item.get("contentDetails") or {}
        stats = item.get("statistics") or {}
        duration = parse_duration_seconds(str(details.get("duration") or ""))
        published = parse_published_at(snippet.get("publishedAt"))
        if duration <= 0 or duration > 180 or published is None:
            continue
        if not cutoff <= published <= current_time:
            continue

        candidates.append({
            "video_id": str(item.get("id") or ""),
            "title": str(snippet.get("title") or "").strip(),
            "description": str(snippet.get("description") or "").strip(),
            "published_at": published.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "duration_seconds": duration,
            "views": _optional_int(stats.get("viewCount")),
            "likes": _optional_int(stats.get("likeCount")),
        })
    return candidates


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect popular YouTube videos published in the last 48 hours and up to 180 seconds long."
    )
    parser.add_argument("--region-code", default="US", help="YouTube region code (default: US)")
    parser.add_argument("--category-id", help="Optional YouTube video category ID")
    parser.add_argument("--max-results", type=int, default=50, help="Number of API results (1–50)")
    parser.add_argument(
        "--output", type=Path, default=Path("YouTube-Shorts-Automation.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    videos = fetch_recent_shorts(
        region_code=args.region_code,
        category_id=args.category_id,
        max_results=args.max_results,
    )
    payload = {
        "category": [1, 2, 10, 15, 17, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29],
        "region_code": args.region_code,
        "category_id": args.category_id,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "candidate_count": len(videos),
        "videos": videos,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(videos)} candidates to {args.output}")


if __name__ == "__main__":
    main()
