"""Fetch and save recent YouTube Shorts candidate data."""

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from googleapiclient.discovery import build

OUTPUT_PATH = Path(os.getenv("RUN_DATA_DIR", ".")) / "YouTube-Shorts-Automation.json"
DURATION_RE = re.compile(r"PT(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+(?:\\.\\d+)?)S)?")


def duration_seconds(value):
    match = DURATION_RE.fullmatch(value or "")
    if not match:
        return 0
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)


def main():
    api = build(
        "youtube",
        "v3",
        developerKey=os.environ["YOUTUBE_API_KEY"],
        cache_discovery=False,
    )
    response = api.videos().list(
        part="snippet,contentDetails,statistics",
        fields="items(id,snippet(title,description,publishedAt,tags),contentDetails(duration),statistics(viewCount,likeCount))",
        chart="mostPopular",
        regionCode="US",
        maxResults=50,
    ).execute()

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=24)
    videos = []
    for item in response.get("items", []):
        snippet = item.get("snippet", {})
        try:
            published = datetime.fromisoformat(
                snippet["publishedAt"].replace("Z", "+00:00")
            ).astimezone(timezone.utc)
        except (KeyError, ValueError):
            continue
        duration = duration_seconds(item.get("contentDetails", {}).get("duration"))
        if cutoff <= published <= now and 0 < duration <= 180:
            videos.append(item)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps({"data": videos}, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
