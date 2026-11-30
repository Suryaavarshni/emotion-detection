"""
app.py
------
Phase 4: Streamlit dashboard for the YouTube comment emotion aggregator.

Run in Colab with:
    %cd /content/drive/MyDrive/emotion_project
    !python -m streamlit run app.py --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false &>/content/logs.txt &
    (then expose via localtunnel or cloudflared, same as your earlier demo)
"""

import re
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from src.pipeline import analyze_video, get_predictor

st.set_page_config(page_title="YouTube Comment Emotion Analyzer", page_icon="🎭", layout="wide")

EMOTION_COLORS = {
    "joy": "#FFD93D",
    "sadness": "#4A90D9",
    "anger": "#E74C3C",
    "fear": "#9B59B6",
    "disgust": "#27AE60",
    "surprise": "#F39C12",
    "neutral": "#95A5A6",
}


def extract_video_id(url_or_id: str) -> str:
    """Accepts a full YouTube URL or a bare video ID and returns the video ID."""
    url_or_id = url_or_id.strip()
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",   # watch?v=... or youtu.be/...
        r"^([0-9A-Za-z_-]{11})$",            # bare ID
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    return url_or_id  # fall back, let the API error out if truly invalid


# ---------------------------------------------------------------------------
# Sidebar - inputs
# ---------------------------------------------------------------------------
st.sidebar.title("🎭 Emotion Analyzer")
st.sidebar.markdown("Analyze the emotional tone of a YouTube video's comments.")

video_input = st.sidebar.text_input("YouTube video URL or ID", placeholder="https://youtube.com/watch?v=...")
api_key = st.sidebar.text_input("YouTube API Key", type="password")
max_comments = st.sidebar.slider("Max comments to analyze", min_value=50, max_value=200, value=150, step=25)
analyze_clicked = st.sidebar.button("Analyze", type="primary", use_container_width=True)

st.title("YouTube Comment Emotion Aggregation")
st.caption("Fetches live comments and classifies each into one of 7 emotions using a custom CNN-BiLSTM + RoBERTa fusion model.")

# ---------------------------------------------------------------------------
# Preload model once, so the FIRST analysis isn't slowed by model loading
# ---------------------------------------------------------------------------
if "model_loaded" not in st.session_state:
    with st.spinner("Loading model (first time only)..."):
        get_predictor()
    st.session_state["model_loaded"] = True

# ---------------------------------------------------------------------------
# Main analysis flow
# ---------------------------------------------------------------------------
if analyze_clicked:
    if not video_input or not api_key:
        st.error("Please provide both a video URL/ID and your YouTube API key.")
    else:
        video_id = extract_video_id(video_input)
        with st.spinner(f"Fetching and classifying up to {max_comments} comments..."):
            try:
                result = analyze_video(video_id, api_key, max_comments=max_comments)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                result = None

        if result and result["num_comments_analyzed"] > 0:
            st.session_state["last_result"] = result
        elif result:
            st.warning("No comments found for this video (comments may be disabled).")

# ---------------------------------------------------------------------------
# Display results (persists across reruns via session_state)
# ---------------------------------------------------------------------------
if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    breakdown = result["emotion_breakdown"]

    st.success(f"Analyzed {result['num_comments_analyzed']} comments for video `{result['video_id']}`")

    df = pd.DataFrame(
        [{"emotion": k, "percentage": v} for k, v in breakdown.items()],
    ).sort_values("percentage", ascending=False)

    st.subheader("Emotion breakdown")
    center_col = st.columns([1, 2, 1])[1]  # centers the pie chart, roughly half-width
    with center_col:
        fig, ax = plt.subplots()
        nonzero = df[df["percentage"] > 0]
        colors = [EMOTION_COLORS.get(e, "#CCCCCC") for e in nonzero["emotion"]]
        ax.pie(
            nonzero["percentage"],
            labels=nonzero["emotion"],
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
        )
        ax.axis("equal")
        st.pyplot(fig)

    st.divider()
    st.subheader("Example comments per emotion")

    comments = result["comments_with_predictions"]
    tabs = st.tabs([e for e in EMOTION_COLORS.keys() if breakdown.get(e, 0) > 0])
    visible_emotions = [e for e in EMOTION_COLORS.keys() if breakdown.get(e, 0) > 0]

    for tab, emotion in zip(tabs, visible_emotions):
        with tab:
            matching = [c for c in comments if c["predicted_emotion"] == emotion]
            matching.sort(key=lambda c: c["confidence"], reverse=True)
            for c in matching[:5]:
                st.markdown(f"**{c['confidence']:.0%} confidence** · 👍 {c['like_count']}  \n{c['text']}")
                st.divider()
else:
    st.info("Enter a YouTube video and click **Analyze** in the sidebar to get started.")