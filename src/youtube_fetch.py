"""
youtube_fetch.py
-----------------
Phase 3: fetches comments for a given YouTube video using the YouTube Data
API v3, and returns them in the schema needed for emotion classification.

Schema per comment:
    comment_id, video_id, text, parent_id, is_reply, like_count,
    published_at

Design decisions (per project spec):
- Reply comments ARE fetched (so nothing is silently dropped) but flagged
  with is_reply=True, so the aggregation step can exclude them.
- Fetch is capped (default 200) for demo responsiveness - YouTube live
  videos can have tens of thousands of comments, we don't need all of them
  for an aggregated "vibe check" dashboard.
"""

from googleapiclient.discovery import build


def fetch_comments(video_id: str, api_key: str, max_comments: int = 200) -> list:
    """
    Fetch up to `max_comments` comments (top-level + their replies) for a
    YouTube video. Returns a list of dicts matching the project schema.
    """
    youtube = build("youtube", "v3", developerKey=api_key)
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet,replies",
            videoId=video_id,
            maxResults=min(100, max_comments - len(comments)),  # API max is 100 per page
            pageToken=next_page_token,
            textFormat="plainText",
        )
        response = request.execute()

        for item in response.get("items", []):
            top_snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "comment_id": item["snippet"]["topLevelComment"]["id"],
                "video_id": video_id,
                "text": top_snippet["textDisplay"],
                "parent_id": None,
                "is_reply": False,
                "like_count": top_snippet.get("likeCount", 0),
                "published_at": top_snippet.get("publishedAt"),
            })

            # Replies (if present in this page's response) - included for
            # completeness, but flagged so aggregation can exclude them.
            if "replies" in item:
                for reply in item["replies"]["comments"]:
                    r_snippet = reply["snippet"]
                    comments.append({
                        "comment_id": reply["id"],
                        "video_id": video_id,
                        "text": r_snippet["textDisplay"],
                        "parent_id": r_snippet.get("parentId"),
                        "is_reply": True,
                        "like_count": r_snippet.get("likeCount", 0),
                        "published_at": r_snippet.get("publishedAt"),
                    })

            if len(comments) >= max_comments:
                break

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break  # no more comments available

    return comments[:max_comments]


def fetch_top_level_only(video_id: str, api_key: str, max_comments: int = 200) -> list:
    """Convenience wrapper: fetch and immediately filter out replies, since
    the aggregation dashboard only uses top-level comments."""
    all_comments = fetch_comments(video_id, api_key, max_comments)
    return [c for c in all_comments if not c["is_reply"]]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.youtube_fetch <video_id> <api_key>")
        sys.exit(1)

    video_id, api_key = sys.argv[1], sys.argv[2]
    results = fetch_top_level_only(video_id, api_key, max_comments=50)
    print(f"Fetched {len(results)} top-level comments")
    for c in results[:5]:
        print(f"  [{c['like_count']:3d} likes] {c['text'][:80]}")
