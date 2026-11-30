"""
pipeline.py
-----------
Phase 3: end-to-end pipeline. Give it a YouTube video ID, get back an
aggregated emotion breakdown - this is the exact function the Streamlit
dashboard (Phase 4) will call.

Usage:
    from src.pipeline import analyze_video
    result = analyze_video(video_id="dQw4w9WgXcQ", api_key=API_KEY)
    # result = {
    #   "video_id": ...,
    #   "num_comments_analyzed": ...,
    #   "emotion_breakdown": {"joy": 40.0, "anger": 8.3, ...},
    #   "comments_with_predictions": [...]
    # }
"""

from src.youtube_fetch import fetch_top_level_only
from src.inference import EmotionPredictor

# Module-level cache so the model only loads ONCE, not on every call -
# loading the model from disk takes a few seconds, we don't want to pay
# that cost every time the dashboard refreshes.
_predictor_cache = None


def get_predictor() -> EmotionPredictor:
    global _predictor_cache
    if _predictor_cache is None:
        print("Loading model (first call only, will be cached)...")
        _predictor_cache = EmotionPredictor()
    return _predictor_cache


def analyze_video(video_id: str, api_key: str, max_comments: int = 200) -> dict:
    """
    Full pipeline: fetch top-level comments for `video_id`, classify each
    with the trained emotion model, and return an aggregated breakdown.
    """
    print(f"Fetching up to {max_comments} comments for video {video_id}...")
    comments = fetch_top_level_only(video_id, api_key, max_comments=max_comments)
    print(f"Fetched {len(comments)} top-level comments.")

    if not comments:
        return {
            "video_id": video_id,
            "num_comments_analyzed": 0,
            "emotion_breakdown": {},
            "comments_with_predictions": [],
        }

    predictor = get_predictor()
    texts = [c["text"] for c in comments]
    predictions = predictor.predict(texts, show_progress=True)

    # Merge YouTube metadata (likes, published date) with model predictions
    comments_with_predictions = []
    for comment, pred in zip(comments, predictions):
        comments_with_predictions.append({
            **comment,
            "predicted_emotion": pred["emotion"],
            "confidence": pred["confidence"],
        })

    emotion_breakdown = predictor.aggregate_emotions(predictions)

    return {
        "video_id": video_id,
        "num_comments_analyzed": len(comments),
        "emotion_breakdown": emotion_breakdown,
        "comments_with_predictions": comments_with_predictions,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m src.pipeline <video_id> <api_key>")
        sys.exit(1)

    video_id, api_key = sys.argv[1], sys.argv[2]
    result = analyze_video(video_id, api_key, max_comments=100)

    print(f"\n=== Results for video {result['video_id']} ===")
    print(f"Comments analyzed: {result['num_comments_analyzed']}")
    print("Emotion breakdown:")
    for emotion, pct in sorted(result["emotion_breakdown"].items(), key=lambda x: -x[1]):
        print(f"  {emotion:10s} {pct:5.1f}%")
