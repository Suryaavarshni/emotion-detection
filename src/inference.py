"""
inference.py
------------
Phase 2: fast, batched inference for already-trained model.
This is what the YouTube pipeline (Phase 3) will call - given a list of
raw comment strings, returns predicted emotion + confidence for each.

Usage:
    from src.inference import EmotionPredictor
    predictor = EmotionPredictor()
    results = predictor.predict(["I love this!", "This is terrible ..."])
    # -> [{"text": ..., "emotion": "joy", "confidence": 0.83, "all_probs": {...}}, ...]
"""

import json
import os
import time

import numpy as np
import torch

from src.preprocessing import clean_for_cnn_bilstm, clean_for_roberta, EKMAN_LABELS
from src.embeddings import (
    texts_to_sequences, get_roberta_tokenizer, tokenize_for_roberta,
    batch_emoji_features, PAD_TOKEN,
)
from src.model import EmotionFusionModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 64  # must match training MAX_LEN


class EmotionPredictor:
    def __init__(
        self,
        model_path: str = "emotion_fusion_model.pt",
        vocab_path: str = "vocab.json",
        embed_dim: int = 100,
        roberta_unfreeze_last_n: int = 4,  # must match the value used for the checkpoint you're loading
        batch_size: int = 64,
    ):
        self.batch_size = batch_size

        # ---- Vocab (REQUIRED to match training exactly) ----
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(
                f"{vocab_path} not found. Inference requires the exact vocab used "
                "during training - see the vocab regeneration step before using this class."
            )
        with open(vocab_path, "r") as f:
            self.vocab = json.load(f)

        # NOTE: per-class threshold gating removed. Reverted to the
        # single-label baseline (plain softmax argmax), which measured
        # 69.14% accuracy vs. 63.74% with threshold-gating enabled.
        # Threshold-gating was hurting precision on minority classes
        # (disgust, fear, surprise) by letting them win over the true
        # top class whenever they cleared their own low threshold.

        # ---- Model ----
        # Build a dummy embedding matrix of the right shape just to construct the
        # architecture - actual embedding WEIGHTS get overwritten by load_state_dict below.
        dummy_embedding_matrix = np.zeros((len(self.vocab), embed_dim), dtype="float32")
        self.model = EmotionFusionModel(
            embedding_matrix=dummy_embedding_matrix,
            roberta_unfreeze_last_n=roberta_unfreeze_last_n,
        ).to(DEVICE)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{model_path} not found.")
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.eval()  # inference mode: disables dropout

        self.roberta_tokenizer = get_roberta_tokenizer()

        print(f"EmotionPredictor ready on {DEVICE}. Vocab size={len(self.vocab)}, "
              f"mode=argmax (single-label baseline)")

    def _predict_batch(self, texts: list) -> list:
        """Run one batch through the model. Returns list of dicts."""
        cnn_texts = [clean_for_cnn_bilstm(t) for t in texts]
        roberta_texts = [clean_for_roberta(t) for t in texts]

        cnn_tokenized = [t.split() for t in cnn_texts]
        cnn_sequences = texts_to_sequences(cnn_tokenized, self.vocab, MAX_LEN)
        cnn_ids = torch.tensor(cnn_sequences, dtype=torch.long).to(DEVICE)

        roberta_enc = tokenize_for_roberta(roberta_texts, self.roberta_tokenizer, MAX_LEN)
        rob_ids = roberta_enc["input_ids"].to(DEVICE)
        rob_mask = roberta_enc["attention_mask"].to(DEVICE)

        emoji_feats = batch_emoji_features(roberta_texts).to(DEVICE)

        with torch.no_grad():  # critical for inference speed - no gradient tracking
            logits = self.model(cnn_ids, rob_ids, rob_mask, emoji_feats)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        results = []
        for i, text in enumerate(texts):
            class_probs = probs[i]

            # Plain argmax - single-label baseline behavior.
            pred_idx = int(np.argmax(class_probs))
            confidence = float(class_probs[pred_idx])

            results.append({
                "text": text,
                "emotion": EKMAN_LABELS[pred_idx],
                "confidence": float(confidence),
                "all_probs": {EKMAN_LABELS[j]: float(class_probs[j]) for j in range(len(EKMAN_LABELS))},
            })
        return results

    def predict(self, texts: list, show_progress: bool = True) -> list:
        """Predict emotions for a list of raw comment strings, batched for speed."""
        if not texts:
            return []

        start = time.time()
        all_results = []
        num_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            all_results.extend(self._predict_batch(batch))
            if show_progress:
                done = i // self.batch_size + 1
                print(f"  Batch {done}/{num_batches} done", end="\r")

        elapsed = time.time() - start
        if show_progress:
            print(f"\nPredicted {len(texts)} comments in {elapsed:.2f}s "
                  f"({len(texts)/elapsed:.1f} comments/sec)")
        return all_results

    def aggregate_emotions(self, results: list) -> dict:
        """Turn a list of prediction dicts into aggregated emotion percentages
        - this is what the Streamlit dashboard will display (Phase 4)."""
        if not results:
            return {label: 0.0 for label in EKMAN_LABELS}
        counts = {label: 0 for label in EKMAN_LABELS}
        for r in results:
            counts[r["emotion"]] += 1
        total = len(results)
        return {label: round(100 * count / total, 1) for label, count in counts.items()}


if __name__ == "__main__":
    # Quick smoke test
    predictor = EmotionPredictor()
    sample_comments = [
        "This video made my day, absolutely loved it!",
        "I can't believe how bad this was, waste of time.",
        "This is disgusting, how could they do this??",
        "omg I was not expecting that twist at all 😱",
        "meh, it was okay I guess",
    ]
    results = predictor.predict(sample_comments)
    for r in results:
        print(f"[{r['emotion']:8s}] ({r['confidence']:.2f}) {r['text']}")

    print("\nAggregated emotion breakdown:")
    print(predictor.aggregate_emotions(results))