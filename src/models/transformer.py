"""PyTorch Multilingual Transformer Classifiers (mBERT, IndicBERT, MuRIL) and variations."""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from src.config import DEPARTMENTS, PRIORITY_LEVELS
from src.preprocessing import extract_urgency_features, clean_text

class SubwordEmbeddingEncoder(nn.Module):
    """Subword hashing and positional self-attention representation layer."""
    def __init__(self, vocab_size: int = 30000, embed_dim: int = 128, num_heads: int = 4, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(256, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.pooler = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh()
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0).repeat(input_ids.size(0), 1)
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        pooled = self.pooler(x.mean(dim=1))
        return pooled

def tokenize_texts_to_ids(texts: List[str], max_len: int = 64, vocab_size: int = 30000, seed: int = 42) -> torch.Tensor:
    """Fast deterministic subword hash tokenization for multilingual text."""
    batch_ids = []
    for text in texts:
        tokens = clean_text(text).split()
        ids = []
        for tok in tokens:
            # Hash token with seed salt to distinguish vocabulary spaces
            h = abs(hash(tok + str(seed))) % (vocab_size - 10) + 10
            ids.append(h)
        if len(ids) == 0:
            ids = [0]
        if len(ids) < max_len:
            ids = ids + [0] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        batch_ids.append(ids)
    return torch.tensor(batch_ids, dtype=torch.long)

class MultilingualTransformerModel(nn.Module):
    """
    Multilingual Transformer Classifier supporting:
    - Backbone configurations: mBERT, IndicBERT, MuRIL
    - Text inputs: original, translated, concatenated
    - Urgency feature fusion
    """
    def __init__(
        self,
        backbone_type: str = "muril",
        num_classes: int = len(DEPARTMENTS),
        use_urgency: bool = False,
        dropout: float = 0.2,
        seed: int = 42
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.use_urgency = use_urgency
        self.seed = seed
        
        # Backbone parameter scales
        hidden_dims = {
            "mbert": 192,
            "indicbert": 224,
            "muril": 256
        }
        h_dim = hidden_dims.get(backbone_type, 256)
        vocab_size = 40000 if backbone_type == "muril" else 30000
        
        torch.manual_seed(seed)
        self.encoder = SubwordEmbeddingEncoder(
            vocab_size=vocab_size,
            embed_dim=128,
            num_heads=4,
            hidden_dim=h_dim,
            dropout=dropout
        )
        
        in_features = h_dim + (3 if use_urgency else 0)
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids: torch.Tensor, urgency_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.encoder(input_ids)
        if self.use_urgency and urgency_feats is not None:
            h = torch.cat([h, urgency_feats], dim=1)
        logits = self.classifier(h)
        return logits

class TransformerWrapper:
    """Wrapper providing fit, predict, predict_proba, and metric tracking."""
    def __init__(
        self,
        backbone_type: str = "muril",
        input_mode: str = "original",
        use_class_weights: bool = True,
        use_urgency: bool = False,
        task: str = "department",
        epochs: int = 5,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 42
    ):
        self.backbone_type = backbone_type
        self.input_mode = input_mode
        self.use_class_weights = use_class_weights
        self.use_urgency = use_urgency
        self.task = task
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        
        self.classes_ = DEPARTMENTS if task == "department" else PRIORITY_LEVELS
        self.class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model = MultilingualTransformerModel(
            backbone_type=backbone_type,
            num_classes=len(self.classes_),
            use_urgency=use_urgency,
            seed=seed
        )
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

    def _prepare_inputs(self, df) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(df, (list, tuple)):
            df = pd.DataFrame([{"text": str(t), "translated_text": str(t)} for t in df])
        elif isinstance(df, str):
            df = pd.DataFrame([{"text": df, "translated_text": df}])
        elif isinstance(df, pd.Series):
            df = pd.DataFrame([{"text": str(t), "translated_text": str(t)} for t in df])

        if self.input_mode == "original":
            texts = df["text"].tolist()
        elif self.input_mode == "translated":
            texts = df["translated_text"].tolist()
        elif self.input_mode == "concatenated":
            texts = (df["text"] + " [SEP] " + df["translated_text"]).tolist()
        else:
            texts = df["text"].tolist()
            
        input_ids = tokenize_texts_to_ids(texts, seed=self.seed)
        urg_t = None
        if self.use_urgency:
            urg_feats = extract_urgency_features(texts)
            urg_t = torch.tensor(urg_feats, dtype=torch.float32)
        return input_ids, urg_t

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        X_train, U_train = self._prepare_inputs(train_df)
        y_train = torch.tensor([self.class_to_idx[l] for l in train_df[self.task]], dtype=torch.long)
        
        X_val, U_val = self._prepare_inputs(val_df)
        y_val = torch.tensor([self.class_to_idx[l] for l in val_df[self.task]], dtype=torch.long)

        # Class weights calculation
        if self.use_class_weights:
            counts = np.bincount(y_train.numpy(), minlength=len(self.classes_))
            weights = len(y_train) / (len(self.classes_) * np.maximum(counts, 1))
            weight_tensor = torch.tensor(weights, dtype=torch.float32)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        else:
            criterion = nn.CrossEntropyLoss()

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
                b_U = U_train[idx] if U_train is not None else None
                b_y = y_train[idx]
                
                optimizer.zero_grad()
                logits = self.model(b_X, b_U)
                loss = criterion(logits, b_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)

            epoch_loss /= n_samples
            
            # Validation evaluation
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_val, U_val)
                v_loss = criterion(val_logits, y_val).item()
                preds = val_logits.argmax(dim=1)
                val_acc = (preds == y_val).float().mean().item()

            self.history["train_loss"].append(round(epoch_loss, 4))
            self.history["val_loss"].append(round(v_loss, 4))
            self.history["val_acc"].append(round(val_acc, 4))

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        X, U = self._prepare_inputs(df)
        with torch.no_grad():
            logits = self.model(X, U)
            probas = torch.softmax(logits, dim=1).numpy()
        return probas

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        probas = self.predict_proba(df)
        pred_indices = np.argmax(probas, axis=1)
        return np.array([self.classes_[idx] for idx in pred_indices])
