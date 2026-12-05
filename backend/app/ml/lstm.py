"""PyTorch LSTM regressor with a scikit-learn style API.

Input is the same feature frame used by the tree models: columns named ``seq_<channel>_<k>`` hold the
value of ``channel`` at ``t - horizon - k`` (k=0 is the most recent observable hour). They are reshaped
to (n, seq_len, n_channels) in chronological order and fed through an LSTM; all other columns are
concatenated as static (target-time) features. Scaling/imputation are fitted on the training fold only.

PyTorch is OPTIONAL: if it is not installed the algorithm is reported as unavailable and skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

try:  # pragma: no cover - depends on environment
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None
    nn = None
    TORCH_AVAILABLE = False


def split_sequence_frame(X: pd.DataFrame, channels: tuple[str, ...], seq_len: int):
    """Returns (seq[n, seq_len, C] chronological, static[n, F], static_names)."""
    seq = np.stack([
        np.stack([X[f"seq_{ch}_{k}"].to_numpy(float) for k in range(seq_len - 1, -1, -1)], axis=1) for ch in channels
    ], axis=2)
    static_cols = [c for c in X.columns if not c.startswith("seq_")]
    return seq, X[static_cols].to_numpy(float), static_cols


class LSTMRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, channels=("price", "load"), seq_len=48, hidden=32, epochs=10, lr=2e-3, batch_size=256,
                 patience=3, seed=42):
        self.channels, self.seq_len, self.hidden, self.epochs = channels, seq_len, hidden, epochs
        self.lr, self.batch_size, self.patience, self.seed = lr, batch_size, patience, seed

    # -- internals
    def _prep(self, X, fit=False):
        seq, st, names = split_sequence_frame(X, tuple(self.channels), self.seq_len)
        if fit:
            self.static_names_ = names
            self.seq_med_ = np.nanmedian(seq.reshape(-1, seq.shape[2]), axis=0)
            self.st_med_ = np.nan_to_num(np.nanmedian(st, axis=0), nan=0.0)
        seq = np.where(np.isnan(seq), self.seq_med_, seq)
        st = np.where(np.isnan(st), self.st_med_, st)
        if fit:
            self.seq_mu_, self.seq_sd_ = seq.reshape(-1, seq.shape[2]).mean(0), seq.reshape(-1, seq.shape[2]).std(0) + 1e-6
            self.st_mu_, self.st_sd_ = st.mean(0), st.std(0) + 1e-6
        return ((seq - self.seq_mu_) / self.seq_sd_).astype(np.float32), ((st - self.st_mu_) / self.st_sd_).astype(np.float32)

    def _build(self, n_ch, n_static):
        class Net(nn.Module):
            def __init__(s, hidden):
                super().__init__()
                s.lstm = nn.LSTM(n_ch, hidden, batch_first=True)
                s.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

            def forward(s, seq, st):
                _, (h, _) = s.lstm(seq)
                return s.head(torch.cat([h[-1], st], dim=1)).squeeze(-1)
        return Net(self.hidden)

    def fit(self, X, y):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        yv = np.asarray(y, float)
        self.y_mu_, self.y_sd_ = float(yv.mean()), float(yv.std() + 1e-6)
        seq, st = self._prep(X, fit=True)
        yt = ((yv - self.y_mu_) / self.y_sd_).astype(np.float32)
        n_val = max(1, int(0.1 * len(yt)))  # chronological hold-out inside the fit window for early stopping
        tr, va = slice(0, len(yt) - n_val), slice(len(yt) - n_val, len(yt))
        self.net_ = self._build(seq.shape[2], st.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.HuberLoss()
        T = lambda a: torch.from_numpy(a)
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(yt) - n_val, generator=g).numpy()
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(T(seq[tr][b]), T(st[tr][b])), T(yt[tr][b]))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = float(loss_fn(self.net_(T(seq[va]), T(st[va])), T(yt[va])))
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X):
        seq, st = self._prep(X)
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(seq), 2048):
                out.append(self.net_(torch.from_numpy(seq[i:i + 2048]), torch.from_numpy(st[i:i + 2048])).numpy())
        return np.concatenate(out) * self.y_sd_ + self.y_mu_
