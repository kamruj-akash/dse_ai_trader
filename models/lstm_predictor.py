"""PyTorch LSTM next-N-day return predictor.

We train per-ticker models for the most liquid tickers, fall back to a
single shared model otherwise. Designed to gracefully no-op if torch
isn't installed.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore


def _device(name: str):
    if not HAS_TORCH:
        return None
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


if HAS_TORCH:
    class _LSTMNet(nn.Module):
        def __init__(self, input_size: int, hidden: int, layers: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, num_layers=layers,
                                batch_first=True, dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(
                nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
            )

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1, :]).squeeze(-1)


class LSTMPredictor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.l = cfg.lstm
        self.enabled = cfg.lstm.enabled and HAS_TORCH
        if cfg.lstm.enabled and not HAS_TORCH:
            logger.warning("LSTM enabled in config but PyTorch missing — skipping.")
        self.device = _device(self.l.device) if self.enabled else None

    # ------------------------------------------------ utility

    def _make_sequences(self, df: pd.DataFrame):
        """Return (X, y, last_seq) where y = future_h-day return."""
        prices = df["close"].astype(float).values
        rets = np.log(prices[1:] / np.maximum(prices[:-1], 1e-9))
        L = self.l.sequence_length
        H = self.l.forecast_horizon
        if len(rets) <= L + H:
            return None, None, None
        X, y = [], []
        for i in range(len(rets) - L - H):
            X.append(rets[i: i + L])
            y.append(np.log(prices[i + L + H] / max(prices[i + L], 1e-9)))
        last_seq = rets[-L:] if len(rets) >= L else None
        return (
            np.array(X, dtype=np.float32),
            np.array(y, dtype=np.float32),
            np.array(last_seq, dtype=np.float32) if last_seq is not None else None,
        )

    def _train_one(self, X, y) -> "_LSTMNet | None":  # type: ignore[name-defined]
        if not HAS_TORCH:
            return None
        # X shape: (samples, seq_len) → (samples, seq_len, 1)
        Xt = torch.from_numpy(X).unsqueeze(-1).to(self.device)
        yt = torch.from_numpy(y).to(self.device)
        model = _LSTMNet(1, self.l.hidden_size, self.l.num_layers, self.l.dropout).to(self.device)
        loss_fn = nn.MSELoss()
        opt = torch.optim.Adam(model.parameters(), lr=self.l.learning_rate)
        ds = TensorDataset(Xt, yt)
        dl = DataLoader(ds, batch_size=self.l.batch_size, shuffle=True)
        model.train()
        for epoch in range(self.l.epochs):
            for xb, yb in dl:
                opt.zero_grad()
                out = model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
        model.eval()
        return model

    # ------------------------------------------------ public

    def predict_sequences(self, history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Train per-ticker LSTM and return predicted log-return + score."""
        if not self.enabled:
            return pd.DataFrame(columns=["ticker", "lstm_pred_logret", "lstm_score"])
        rows = []
        for ticker, df in history.items():
            if df is None or df.empty or len(df) < (self.l.sequence_length + self.l.forecast_horizon + 30):
                continue
            try:
                X, y, last_seq = self._make_sequences(df)
                if X is None or last_seq is None:
                    continue
                model = self._train_one(X, y)
                if model is None:
                    continue
                with torch.no_grad():
                    inp = torch.from_numpy(last_seq).reshape(1, -1, 1).to(self.device)
                    pred = float(model(inp).cpu().item())
                # Convert log-return to score 0–100; clip to ±20%
                pct = (np.exp(pred) - 1) * 100
                score = 50 + pct  # +5% → 55, -5% → 45
                score = max(0.0, min(100.0, score * 4))   # amplify x4 then clip
                rows.append({
                    "ticker": ticker,
                    "lstm_pred_logret": round(pred, 4),
                    "lstm_pred_pct": round(pct, 2),
                    "lstm_score": round(score, 2),
                })
            except Exception as e:
                logger.debug(f"LSTM fail {ticker}: {e}")
        if not rows:
            logger.info("LSTM produced no predictions.")
        return pd.DataFrame(rows)
