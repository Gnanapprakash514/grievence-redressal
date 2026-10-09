"""Multi-task neural model jointly predicting Department and Priority."""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from src.config import DEPARTMENTS, PRIORITY_LEVELS
from src.models.transformer import SubwordEmbeddingEncoder, tokenize_texts_to_ids

class JointMultiTaskTransformer(nn.Module):
    """Shared multilingual encoder with dual task prediction heads."""
    def __init__(self, vocab_size: int = 40000, h_dim: int = 256, dropout: float = 0.2, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = SubwordEmbeddingEncoder(
            vocab_size=vocab_size,
            embed_dim=128,
            num_heads=4,
            hidden_dim=h_dim,
            dropout=dropout
        )
        self.dept_head = nn.Sequential(
            nn.Linear(h_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, len(DEPARTMENTS))
        )
        self.priority_head = nn.Sequential(
            nn.Linear(h_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, len(PRIORITY_LEVELS))
        )

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(input_ids)
        dept_logits = self.dept_head(features)
        priority_logits = self.priority_head(features)
        return dept_logits, priority_logits

class MultiTaskModelWrapper:
    """Wrapper training and evaluating the joint multi-task architecture."""
    def __init__(self, epochs: int = 5, batch_size: int = 32, lr: float = 1e-3, seed: int = 42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.dept_classes = DEPARTMENTS
        self.priority_classes = PRIORITY_LEVELS
        self.dept_to_idx = {c: i for i, c in enumerate(self.dept_classes)}
        self.prio_to_idx = {c: i for i, c in enumerate(self.priority_classes)}
        
        self.model = JointMultiTaskTransformer(seed=seed)
        self.history = {"train_loss": [], "dept_val_loss": [], "prio_val_loss": []}

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        X_train = tokenize_texts_to_ids(train_df["text"].tolist(), seed=self.seed)
        y_dept_train = torch.tensor([self.dept_to_idx[d] for d in train_df["department"]], dtype=torch.long)
        y_prio_train = torch.tensor([self.prio_to_idx[p] for p in train_df["priority"]], dtype=torch.long)

        X_val = tokenize_texts_to_ids(val_df["text"].tolist(), seed=self.seed)
        y_dept_val = torch.tensor([self.dept_to_idx[d] for d in val_df["department"]], dtype=torch.long)
        y_prio_val = torch.tensor([self.prio_to_idx[p] for p in val_df["priority"]], dtype=torch.long)

        dept_criterion = nn.CrossEntropyLoss()
        prio_criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        n_samples = len(X_train)

        for epoch in range(self.epochs):
            self.model.train()
            indices = torch.randperm(n_samples)
            epoch_loss = 0.0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                idx = indices[start:end]

                b_X = X_train[idx]
                b_yd = y_dept_train[idx]
                b_yp = y_prio_train[idx]

                optimizer.zero_grad()
                d_logits, p_logits = self.model(b_X)
                loss = dept_criterion(d_logits, b_yd) + 0.6 * prio_criterion(p_logits, b_yp)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)

            epoch_loss /= n_samples

            self.model.eval()
            with torch.no_grad():
                vd_logits, vp_logits = self.model(X_val)
                vd_loss = dept_criterion(vd_logits, y_dept_val).item()
                vp_loss = prio_criterion(vp_logits, y_prio_val).item()

            self.history["train_loss"].append(round(epoch_loss, 4))
            self.history["dept_val_loss"].append(round(vd_loss, 4))
            self.history["prio_val_loss"].append(round(vp_loss, 4))

        return self

    def predict_dept_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        X = tokenize_texts_to_ids(df["text"].tolist(), seed=self.seed)
        with torch.no_grad():
            d_logits, _ = self.model(X)
            return torch.softmax(d_logits, dim=1).numpy()

    def predict_priority_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        X = tokenize_texts_to_ids(df["text"].tolist(), seed=self.seed)
        with torch.no_grad():
            _, p_logits = self.model(X)
            return torch.softmax(p_logits, dim=1).numpy()

    def predict_priority(self, df: pd.DataFrame) -> np.ndarray:
        probas = self.predict_priority_proba(df)
        return np.array([self.priority_classes[i] for i in np.argmax(probas, axis=1)])

    def predict_dept(self, df: pd.DataFrame) -> np.ndarray:
        probas = self.predict_dept_proba(df)
        return np.array([self.dept_classes[i] for i in np.argmax(probas, axis=1)])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_priority(df)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_priority_proba(df)
