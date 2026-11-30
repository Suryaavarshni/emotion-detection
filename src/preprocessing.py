"""
preprocessing.py
-----------------
Text cleaning and emotion-label mapping for the emotion detection pipeline.

Key design decision (per project spec):
- The CNN-BiLSTM branch uses GloVe embeddings -> GloVe has no emoji vectors,
  so emoji must be converted to text tokens ("demojized") for that branch.
- The RoBERTa branch (cardiffnlp/twitter-roberta-base-emotion) was pretrained
  on raw tweets INCLUDING emoji as literal Unicode characters, so we must NOT
  demojize text going into RoBERTa - we keep it raw.
- Emoji are ALSO extracted separately as a lexicon-based auxiliary feature
  vector (see embeddings.py) that gets fused at the classification head.
"""

import re
import emoji

# ---------------------------------------------------------------------------
# GoEmotions (28 fine-grained labels) -> Ekman's 6 basic emotions + neutral
# This is the standard mapping introduced in the GoEmotions paper
# (Demszky et al., 2020) and is what your report should cite.
# ---------------------------------------------------------------------------
GOEMOTIONS_TO_EKMAN = {
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear", "nervousness": "fear",
    "joy": "joy", "amusement": "joy", "approval": "joy", "excitement": "joy",
    "gratitude": "joy", "love": "joy", "optimism": "joy", "relief": "joy",
    "pride": "joy", "admiration": "joy", "desire": "joy", "caring": "joy",
    "sadness": "sadness", "disappointment": "sadness", "embarrassment": "sadness",
    "grief": "sadness", "remorse": "sadness",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise",
    "curiosity": "surprise",
    "neutral": "neutral",
}

EKMAN_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
LABEL2ID = {label: idx for idx, label in enumerate(EKMAN_LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


def map_goemotions_to_ekman(fine_grained_label: str) -> str:
    """Map a single GoEmotions fine-grained label to one of the 7 Ekman classes."""
    return GOEMOTIONS_TO_EKMAN.get(fine_grained_label, "neutral")


# ---------------------------------------------------------------------------
# Base cleaning shared by both branches
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_MULTISPACE_RE = re.compile(r"\s+")


def _base_clean(text: str) -> str:
    """Lowercase, strip URLs/mentions, normalize whitespace. Keeps emoji intact."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = _URL_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    text = _MULTISPACE_RE.sub(" ", text)
    return text.strip()


def clean_for_cnn_bilstm(text: str) -> str:
    """
    Preprocessing for the GloVe + CNN-BiLSTM branch.
    Emoji are DEMOJIZED (e.g. "😂" -> ":face_with_tears_of_joy:") so they
    become tokens GloVe can (partially) handle, then lowercased.
    """
    text = _base_clean(text)
    text = emoji.demojize(text, delimiters=(" :", ": "))
    text = text.lower()
    text = _MULTISPACE_RE.sub(" ", text).strip()
    return text


def clean_for_roberta(text: str) -> str:
    """
    Preprocessing for the RoBERTa branch.
    Emoji are KEPT AS RAW UNICODE - do not demojize, do not lowercase
    (RoBERTa's tokenizer/casing handles this; forcing lowercase would
    mismatch the pretrained twitter-roberta-base-emotion vocabulary).
    """
    text = _base_clean(text)
    return text


def extract_emoji_chars(text: str) -> list:
    """Return the list of raw emoji characters present in a comment (used by
    embeddings.py to build the lexicon-guided auxiliary feature vector)."""
    if not isinstance(text, str):
        return []
    return [ch for ch in text if ch in emoji.EMOJI_DATA]
