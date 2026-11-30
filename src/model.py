"""
model.py
--------
The core architecture: CNN-BiLSTM branch + RoBERTa branch, fused at the
classification head with a lexicon-guided emoji auxiliary feature vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from src.embeddings import ROBERTA_CHECKPOINT
from src.preprocessing import EKMAN_LABELS

NUM_CLASSES = len(EKMAN_LABELS)


class CNNBiLSTMBranch(nn.Module):
    def __init__(self, embedding_matrix, cnn_out_channels=128, lstm_hidden=128,
                 kernel_sizes=(3, 4, 5), dropout=0.3):
        super().__init__()
        vocab_size, embed_dim = embedding_matrix.shape
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(embedding_matrix, dtype=torch.float32),
            freeze=False,
            padding_idx=0,
        )
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, cnn_out_channels, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.bilstm = nn.LSTM(
            input_size=cnn_out_channels * len(kernel_sizes),
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_dim = lstm_hidden * 2

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = x.transpose(1, 2)

        conv_outs = [F.relu(conv(x)) for conv in self.convs]
        min_len = min(out.size(2) for out in conv_outs)
        conv_outs = [out[:, :, :min_len] for out in conv_outs]
        x = torch.cat(conv_outs, dim=1)
        x = x.transpose(1, 2)

        lstm_out, (h_n, _) = self.bilstm(x)
        forward_h, backward_h = h_n[0], h_n[1]
        pooled = torch.cat([forward_h, backward_h], dim=1)
        return self.dropout(pooled)


class RoBERTaBranch(nn.Module):
    def __init__(self, dropout=0.3, freeze_base=True, unfreeze_last_n=0):
        super().__init__()
        self.roberta = AutoModel.from_pretrained(ROBERTA_CHECKPOINT)
        self.output_dim = self.roberta.config.hidden_size

        if freeze_base:
            for param in self.roberta.parameters():
                param.requires_grad = False
            if unfreeze_last_n > 0:
                for layer in self.roberta.encoder.layer[-unfreeze_last_n:]:
                    for param in layer.parameters():
                        param.requires_grad = True

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = out.last_hidden_state[:, 0, :]
        return self.dropout(cls_embedding)


class EmotionFusionModel(nn.Module):
    def __init__(self, embedding_matrix, roberta_unfreeze_last_n=0,
                 fusion_hidden=256, dropout=0.3, num_classes=NUM_CLASSES):
        super().__init__()
        self.cnn_bilstm = CNNBiLSTMBranch(embedding_matrix, dropout=dropout)
        self.roberta = RoBERTaBranch(dropout=dropout, freeze_base=True,
                                      unfreeze_last_n=roberta_unfreeze_last_n)
        emoji_dim = num_classes
        emoji_hidden = 64
        self.emoji_proj = nn.Sequential(
            nn.Linear(emoji_dim, emoji_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        fusion_input_dim = self.cnn_bilstm.output_dim + self.roberta.output_dim + emoji_hidden
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, cnn_input_ids, roberta_input_ids, roberta_attention_mask, emoji_features):
        cnn_repr = self.cnn_bilstm(cnn_input_ids)
        roberta_repr = self.roberta(roberta_input_ids, roberta_attention_mask)
        emoji_repr = self.emoji_proj(emoji_features)
        fused = torch.cat([cnn_repr, roberta_repr, emoji_repr], dim=1)
        logits = self.classifier(fused)
        return logits


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        targets_onehot = F.one_hot(targets, num_classes=logits.size(1)).float()
        p_t = (probs * targets_onehot).sum(dim=1)
        log_p_t = (log_probs * targets_onehot).sum(dim=1)

        loss = -((1 - p_t) ** self.gamma) * log_p_t

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss