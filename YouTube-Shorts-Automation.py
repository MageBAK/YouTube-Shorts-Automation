"""Fetch the YouTube Data API response and save it unchanged as compact JSON."""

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

    OUTPUT_PATH.write_text(
        json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
