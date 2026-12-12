"""Fetch the YouTube Data API response and save it with one video item per line."""

import json
import os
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

    lines = ['{', '  "items": [']
    items = response.get("items", [])
    lines.extend(
        "    " + json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        + ("," if index < len(items) - 1 else "")
        for index, item in enumerate(items)
    )
    lines.extend(["  ]", "}"])
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Step_01_Collect_Candidates] Saved {len(items)} items to {OUTPUT_PATH.name}.", flush=True)


if __name__ == "__main__":
    main()
