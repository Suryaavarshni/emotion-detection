"""
embeddings.py
-------------
Three responsibilities:
1. Load GloVe 100d vectors and build a vocab/embedding matrix for the
   CNN-BiLSTM branch.
2. Wrap the RoBERTa tokenizer for the transformer branch.
3. Build the lexicon-guided emoji auxiliary feature vector - this is your
   key differentiator. Instead of retraining on emoji data (GoEmotions is
   ~2% emoji-dense), we map each emoji to an Ekman emotion via a lexicon and
   produce a fixed-size feature vector that gets concatenated at the fusion
   head alongside the CNN-BiLSTM and RoBERTa representations.
"""

import numpy as np
import torch
from transformers import AutoTokenizer
from src.preprocessing import EKMAN_LABELS, extract_emoji_chars

ROBERTA_CHECKPOINT = "cardiffnlp/twitter-roberta-base-emotion"

# ---------------------------------------------------------------------------
# 1. GloVe loading + vocab for CNN-BiLSTM branch
# ---------------------------------------------------------------------------
PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"


def load_glove(glove_path: str, embedding_dim: int = 100) -> dict:
    """Load GloVe vectors into a dict: word -> np.ndarray(embedding_dim,)."""
    embeddings_index = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.rstrip().split(" ")
            word = values[0]
            vec = np.asarray(values[1:], dtype="float32")
            embeddings_index[word] = vec
    print(f"Loaded {len(embeddings_index)} GloVe vectors (dim={embedding_dim}).")
    return embeddings_index


def build_vocab(tokenized_texts: list, min_freq: int = 2) -> dict:
    """Build word -> index vocab from a list of tokenized (already split) texts."""
    freq = {}
    for tokens in tokenized_texts:
        for tok in tokens:
            freq[tok] = freq.get(tok, 0) + 1

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, count in freq.items():
        if count >= min_freq:
            vocab[word] = len(vocab)
    print(f"Built vocab of size {len(vocab)} (min_freq={min_freq}).")
    return vocab


def build_embedding_matrix(vocab: dict, glove_index: dict, embedding_dim: int = 100) -> np.ndarray:
    """Build the embedding matrix aligned to `vocab` indices. OOV words get
    a random-normal init (better than all-zeros for gradient flow)."""
    matrix = np.random.normal(scale=0.6, size=(len(vocab), embedding_dim)).astype("float32")
    matrix[vocab[PAD_TOKEN]] = np.zeros(embedding_dim, dtype="float32")

    found = 0
    for word, idx in vocab.items():
        if word in glove_index:
            matrix[idx] = glove_index[word]
            found += 1
    print(f"{found}/{len(vocab)} vocab words found in GloVe.")
    return matrix


def texts_to_sequences(tokenized_texts: list, vocab: dict, max_len: int = 64) -> np.ndarray:
    """Convert tokenized texts to padded integer sequences for the CNN-BiLSTM branch."""
    sequences = np.full((len(tokenized_texts), max_len), vocab[PAD_TOKEN], dtype=np.int64)
    unk_idx = vocab[UNK_TOKEN]
    for i, tokens in enumerate(tokenized_texts):
        for j, tok in enumerate(tokens[:max_len]):
            sequences[i, j] = vocab.get(tok, unk_idx)
    return sequences


# ---------------------------------------------------------------------------
# 2. RoBERTa tokenizer wrapper
# ---------------------------------------------------------------------------
def get_roberta_tokenizer():
    return AutoTokenizer.from_pretrained(ROBERTA_CHECKPOINT)


def tokenize_for_roberta(texts: list, tokenizer, max_len: int = 64) -> dict:
    """Batch-tokenize raw-emoji text for the RoBERTa branch."""
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )


# ---------------------------------------------------------------------------
# 3. Lexicon-guided emoji auxiliary feature vector (your differentiator)
# ---------------------------------------------------------------------------
# A compact emoji -> Ekman emotion lexicon. Extend this as you find more
# emoji in your YouTube comment data - this is meant to grow iteratively.
EMOJI_EKMAN_LEXICON = {
    # joy
    "😂": "joy", "😀": "joy", "😃": "joy", "😄": "joy", "😁": "joy", "😆": "joy",
    "🙂": "joy", "😊": "joy", "😍": "joy", "🥰": "joy", "❤️": "joy", "❤": "joy",
    "👍": "joy", "🎉": "joy", "✨": "joy", "😻": "joy", "💕": "joy", "🥳": "joy",
    # sadness
    "😢": "sadness", "😭": "sadness", "😞": "sadness", "😔": "sadness",
    "☹️": "sadness", "💔": "sadness", "😥": "sadness", "😓": "sadness",
    # anger
    "😠": "anger", "😡": "anger", "🤬": "anger", "👿": "anger", "💢": "anger",
    # fear
    "😨": "fear", "😱": "fear", "😰": "fear", "😧": "fear",
    # disgust
    "🤢": "disgust", "🤮": "disgust", "😖": "disgust",
    # surprise
    "😮": "surprise", "😲": "surprise", "😯": "surprise", "🤯": "surprise",
    # neutral / ambiguous fall elsewhere; unmapped emoji contribute nothing
}


def emoji_feature_vector(text: str) -> np.ndarray:
    """
    Build a 7-dim auxiliary feature vector (aligned to EKMAN_LABELS order)
    from the emoji present in a single comment. Each emoji found in the
    lexicon votes for its mapped emotion; the vector is normalized so it
    represents an emoji-derived emotion DISTRIBUTION, not raw counts -
    this keeps its scale compatible with concatenation at the fusion head.
    """
    vec = np.zeros(len(EKMAN_LABELS), dtype="float32")
    emojis_found = extract_emoji_chars(text)
    if not emojis_found:
        return vec  # no emoji -> zero vector, branch contributes nothing

    for ch in emojis_found:
        emotion = EMOJI_EKMAN_LEXICON.get(ch)
        if emotion:
            vec[EKMAN_LABELS.index(emotion)] += 1.0

    total = vec.sum()
    if total > 0:
        vec = vec / total
    return vec


def batch_emoji_features(texts: list) -> torch.Tensor:
    """Vectorized helper: list[str] -> (N, 7) float tensor of emoji features."""
    feats = np.stack([emoji_feature_vector(t) for t in texts])
    return torch.tensor(feats, dtype=torch.float32)
