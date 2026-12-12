"""Fetch YouTube Data API videos and save items with compact metadata."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from googleapiclient.discovery import build

OUTPUT_PATH = Path(__file__).resolve().parent / "YouTube-Shorts-Automation.json"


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

    items = response.get("items", [])
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    lines = ['{', '  "items": [']
    lines.extend(
        "    " + json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        + ("," if index < len(items) - 1 else "")
        for index, item in enumerate(items)
    )
    lines.extend([
        "  ],",
        '  "updated_at": ' + json.dumps(updated_at),
        '  "count": ' + str(len(items)),
        "}",
    ])
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
