"""
train.py
--------
End-to-end training entry point.
 
Run order for Colab:
    !pip install -q transformers datasets emoji torch scikit-learn
    !wget -q http://nlp.stanford.edu/data/glove.6B.zip -O glove.6B.zip && unzip -q glove.6B.zip
 
    python -m src.train
 
NOTE (multi-label rework): labels are now multi-hot vectors instead of a
single primary-label index, since many GoEmotions examples genuinely carry
more than one emotion. The model is trained with BCEWithLogitsLoss and
evaluated with a sigmoid + per-class threshold instead of softmax + argmax.
"""
 
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.metrics import f1_score, precision_recall_curve
from tqdm.auto import tqdm
 
from src.preprocessing import (
    clean_for_cnn_bilstm, clean_for_roberta, map_goemotions_to_ekman,
    EKMAN_LABELS, LABEL2ID,
)
from src.embeddings import (
    load_glove, build_vocab, build_embedding_matrix, texts_to_sequences,
    get_roberta_tokenizer, tokenize_for_roberta, batch_emoji_features,
)
from src.model import EmotionFusionModel
 
# ---------------------------------------------------------------------------
# Config - tune these
# ---------------------------------------------------------------------------
GLOVE_PATH = "glove.6B.100d.txt"
EMBED_DIM = 100
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 15
LR = 2e-5
WEIGHT_DECAY = 0.01           # L2 regularization - fights overfitting seen in the 15-epoch run
ROBERTA_UNFREEZE_LAST_N = 4   # bumped from 2 -> 4: more capacity to adapt, paired with regularization
EARLY_STOPPING_PATIENCE = 4   # stop if val macro F1 doesn't improve for this many epochs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
import os as _os
CHECKPOINT_PATH = _os.environ.get("BEST_CHECKPOINT_PATH", "emotion_fusion_model.pt")
 
 
# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class GoEmotionsFusionDataset(Dataset):
    def __init__(self, texts, labels, vocab, roberta_tokenizer, max_len=MAX_LEN):
        self.cnn_texts = [clean_for_cnn_bilstm(t) for t in texts]
        self.roberta_texts = [clean_for_roberta(t) for t in texts]
        self.labels = labels  # list of multi-hot np.float32 vectors, shape (num_classes,)
        self.vocab = vocab
        self.max_len = max_len
 
        cnn_tokenized = [t.split() for t in self.cnn_texts]
        self.cnn_sequences = texts_to_sequences(cnn_tokenized, vocab, max_len)
 
        roberta_enc = tokenize_for_roberta(self.roberta_texts, roberta_tokenizer, max_len)
        self.roberta_input_ids = roberta_enc["input_ids"]
        self.roberta_attention_mask = roberta_enc["attention_mask"]
 
        self.emoji_features = batch_emoji_features(self.roberta_texts)  # raw emoji, not demojized
 
    def __len__(self):
        return len(self.labels)
 
    def __getitem__(self, idx):
        return {
            "cnn_input_ids": torch.tensor(self.cnn_sequences[idx], dtype=torch.long),
            "roberta_input_ids": self.roberta_input_ids[idx],
            "roberta_attention_mask": self.roberta_attention_mask[idx],
            "emoji_features": self.emoji_features[idx],
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
 
 
# ---------------------------------------------------------------------------
# Data loading + Ekman mapping (multi-label)
# ---------------------------------------------------------------------------
def load_goemotions_ekman():
    """Loads GoEmotions (simplified config), maps EVERY label on each example
    to its Ekman class and builds a multi-hot vector. Examples with no
    labels at all are skipped (handled the same as before)."""
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    fine_grained_names = ds["train"].features["labels"].feature.names
 
    def map_split(split):
        texts, labels = [], []
        for ex in split:
            if not ex["labels"]:
                continue
            multi_hot = np.zeros(len(EKMAN_LABELS), dtype=np.float32)
            for label_id in ex["labels"]:
                fine_label = fine_grained_names[label_id]
                ekman_label = map_goemotions_to_ekman(fine_label)
                multi_hot[LABEL2ID[ekman_label]] = 1.0
            texts.append(ex["text"])
            labels.append(multi_hot)
        return texts, labels
 
    train_texts, train_labels = map_split(ds["train"])
    val_texts, val_labels = map_split(ds["validation"])
    test_texts, test_labels = map_split(ds["test"])
    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)
 
 
# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer=None, desc="train"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
 
    total_loss = 0.0
    all_preds, all_labels = [], []
 
    torch.set_grad_enabled(is_train)
    progress_bar = tqdm(loader, desc=desc, leave=False)
    for batch in progress_bar:
        cnn_ids = batch["cnn_input_ids"].to(DEVICE)
        rob_ids = batch["roberta_input_ids"].to(DEVICE)
        rob_mask = batch["roberta_attention_mask"].to(DEVICE)
        emoji_feats = batch["emoji_features"].to(DEVICE)
        labels = batch["label"].to(DEVICE)
 
        if is_train:
            optimizer.zero_grad()
 
        logits = model(cnn_ids, rob_ids, rob_mask, emoji_feats)
        loss = criterion(logits, labels)
 
        if is_train:
            loss.backward()
            optimizer.step()
 
        total_loss += loss.item() * labels.size(0)
        preds = (torch.sigmoid(logits) > 0.5).float()
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
 
    torch.set_grad_enabled(True)
    avg_loss = total_loss / len(loader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1, all_preds, all_labels
 
 
def tune_per_class_thresholds(model, loader):
    """
    Instead of a flat 0.5 sigmoid cutoff, find the probability threshold per
    class that maximizes that class's F1 on the validation set. Returns a
    dict {class_idx: threshold}. Use these thresholds at inference time.
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            cnn_ids = batch["cnn_input_ids"].to(DEVICE)
            rob_ids = batch["roberta_input_ids"].to(DEVICE)
            rob_mask = batch["roberta_attention_mask"].to(DEVICE)
            emoji_feats = batch["emoji_features"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
 
            logits = model(cnn_ids, rob_ids, rob_mask, emoji_feats)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
 
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
 
    thresholds = {}
    for class_idx in range(len(EKMAN_LABELS)):
        binary_labels = all_labels[:, class_idx].astype(int)
        class_probs = all_probs[:, class_idx]
        precision, recall, thresh_vals = precision_recall_curve(binary_labels, class_probs)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_thresh = thresh_vals[best_idx] if best_idx < len(thresh_vals) else 0.5
        thresholds[class_idx] = float(best_thresh)
        print(f"  {EKMAN_LABELS[class_idx]:10s} best_threshold={best_thresh:.3f}  f1={f1_scores[best_idx]:.3f}")
 
    return thresholds
 
 
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading GoEmotions and mapping to Ekman labels (multi-label)...")
    (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels) = load_goemotions_ekman()
    print(f"Train={len(train_texts)}  Val={len(val_texts)}  Test={len(test_texts)}")
 
    print("Loading GloVe + building vocab...")
    glove_index = load_glove(GLOVE_PATH, EMBED_DIM)
    tokenized_train = [clean_for_cnn_bilstm(t).split() for t in train_texts]
    vocab = build_vocab(tokenized_train, min_freq=2)
    embedding_matrix = build_embedding_matrix(vocab, glove_index, EMBED_DIM)
 
    import json
    vocab_path = _os.environ.get("VOCAB_PATH", "vocab.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)
    print(f"Saved vocab ({len(vocab)} words) to {vocab_path} - REQUIRED for inference, do not delete.")
 
    print("Loading RoBERTa tokenizer...")
    roberta_tokenizer = get_roberta_tokenizer()
 
    print("Building datasets...")
    train_ds = GoEmotionsFusionDataset(train_texts, train_labels, vocab, roberta_tokenizer)
    val_ds = GoEmotionsFusionDataset(val_texts, val_labels, vocab, roberta_tokenizer)
    test_ds = GoEmotionsFusionDataset(test_texts, test_labels, vocab, roberta_tokenizer)
 
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
 
    print("Building model...")
    model = EmotionFusionModel(
        embedding_matrix=embedding_matrix,
        roberta_unfreeze_last_n=ROBERTA_UNFREEZE_LAST_N,
    ).to(DEVICE)
 
    # Multi-label training: BCE loss with per-class pos_weight (inverse
    # positive-frequency) instead of single-label FocalLoss. train_labels
    # is a list of multi-hot vectors, so stack into a matrix first.
    train_labels_arr = np.stack(train_labels)
    class_pos_counts = train_labels_arr.sum(axis=0)
    num_samples = train_labels_arr.shape[0]
    pos_weight = torch.tensor(
        (num_samples - class_pos_counts) / (class_pos_counts + 1e-6),
        dtype=torch.float32,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(DEVICE)
 
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=WEIGHT_DECAY
    )
 
    # ---- Resume support -----------------------------------------------
    # RESUME_CHECKPOINT_PATH should point to Google Drive so it survives
    # Colab disconnects. Set via environment variable so this file doesn't
    # need editing each session - see the Colab cell that sets it before
    # calling `python -m src.train`.
    import os
    resume_path = os.environ.get("RESUME_CHECKPOINT_PATH", "last_checkpoint.pt")
    start_epoch = 1
    best_val_f1 = 0.0
 
    if os.path.exists(resume_path):
        print(f"\nFound existing checkpoint at {resume_path} - resuming...")
        ckpt = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        print(f"Resuming from epoch {start_epoch}, best_val_f1_so_far={best_val_f1:.4f}")
    else:
        print(f"\nNo checkpoint found at {resume_path} - starting fresh.")
    # ---------------------------------------------------------------------
 
    epochs_without_improvement = 0
 
    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss, train_f1, _, _ = run_epoch(model, train_loader, criterion, optimizer, desc=f"Epoch {epoch} [train]")
        val_loss, val_f1, _, _ = run_epoch(model, val_loader, criterion, optimizer=None, desc=f"Epoch {epoch} [val]")
        print(f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} train_macroF1={train_f1:.4f} "
              f"| val_loss={val_loss:.4f} val_macroF1={val_f1:.4f}")
 
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  -> new best model saved ({CHECKPOINT_PATH})")
        else:
            epochs_without_improvement += 1
            print(f"  -> no improvement for {epochs_without_improvement} epoch(s) "
                  f"(patience={EARLY_STOPPING_PATIENCE})")
 
        # Save a FULL resumable checkpoint every epoch, regardless of whether
        # it was the best - this is what lets us survive a disconnect.
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_f1": best_val_f1,
            "val_macro_f1": val_f1,
        }, resume_path)
        print(f"  -> checkpoint saved for resume ({resume_path})")
 
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered - no val F1 improvement in "
                  f"{EARLY_STOPPING_PATIENCE} epochs. Stopping at epoch {epoch}.")
            break
 
    print("\nLoading best checkpoint for final test evaluation...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    test_loss, test_f1, test_preds, test_labels_out = run_epoch(model, test_loader, criterion, optimizer=None)
    print(f"Test macro F1: {test_f1:.4f}")
 
    print("\nTuning per-class thresholds on validation set...")
    thresholds = tune_per_class_thresholds(model, val_loader)
    np.save("class_thresholds.npy", thresholds)
    print("Saved thresholds to class_thresholds.npy")
 
 
if __name__ == "__main__":
    main()