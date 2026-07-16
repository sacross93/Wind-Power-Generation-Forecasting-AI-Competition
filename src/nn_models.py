"""신경망 모델 (3라운드) — LightGBM과 다른 귀납 편향을 가진 앙상블 멤버.

  MLPQuantile        : 표 형태 피처 -> 3분위수(0.7/0.8/0.9) 동시 출력, pinball loss
  DayTransformer     : 발령 블록(24시간)을 시퀀스로 보는 소형 Transformer 인코더.
                       시간 간 상호작용(램프, 이벤트 형상)을 직접 모델링 — GBDT가 약한 부분.

공통: 타깃 = 이용률(cf), 그룹 임베딩, 결측은 학습 중앙값 대치 + 표준화.
점예측 = 3분위수 평균 (LGBM α블렌드와 동일한 규약).
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

QUANTILES = (0.7, 0.8, 0.9)
DEVICE = "cpu"


def pinball_loss(pred, y, mask=None):
    """pred: (N, K), y: (N,)"""
    losses = []
    for k, q in enumerate(QUANTILES):
        e = y - pred[:, k]
        l = torch.maximum(q * e, (q - 1) * e)
        losses.append(l)
    L = torch.stack(losses, dim=1).mean(dim=1)
    if mask is not None:
        L = L[mask]
    return L.mean()


class _Scaler:
    def fit(self, X):
        self.med = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), self.med, X)
        self.mu = Xf.mean(axis=0)
        self.sd = Xf.std(axis=0) + 1e-6
        return self

    def transform(self, X):
        Xf = np.where(np.isnan(X), self.med, X)
        return ((Xf - self.mu) / self.sd).astype(np.float32)


class MLPQuantile:
    def __init__(self, seed=42, hidden=(512, 256, 128), dropout=0.15, lr=1e-3,
                 epochs=80, batch=1024, patience=8):
        self.seed, self.hidden, self.dropout = seed, hidden, dropout
        self.lr, self.epochs, self.batch, self.patience = lr, epochs, batch, patience

    def fit(self, X, y, group_id, sample_weight=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler = _Scaler().fit(X)
        Xs = self.scaler.transform(X)
        g1h = np.eye(3, dtype=np.float32)[group_id]
        Xs = np.hstack([Xs, g1h])
        n = len(Xs)
        # 시간순 마지막 8%를 early-stop 검증으로
        n_val = int(n * 0.08)
        idx = np.arange(n)
        tr_i, va_i = idx[:-n_val], idx[-n_val:]

        layers, d = [], Xs.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, len(QUANTILES)))
        self.net = nn.Sequential(*layers).to(DEVICE)

        Xt = torch.tensor(Xs)
        yt = torch.tensor(y.astype(np.float32))
        wt = torch.tensor((sample_weight if sample_weight is not None else np.ones(n)).astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        best, best_state, bad = 1e9, None, 0
        for ep in range(self.epochs):
            self.net.train()
            perm = np.random.permutation(tr_i)
            for b in range(0, len(perm), self.batch):
                bi = perm[b:b + self.batch]
                opt.zero_grad()
                pred = self.net(Xt[bi])
                e = yt[bi][:, None] - pred
                q = torch.tensor(QUANTILES)[None, :]
                l = (torch.maximum(q * e, (q - 1) * e).mean(dim=1) * wt[bi]).mean()
                l.backward()
                opt.step()
            sched.step()
            self.net.eval()
            with torch.no_grad():
                vl = pinball_loss(self.net(Xt[va_i]), yt[va_i]).item()
            if vl < best - 1e-5:
                best, best_state, bad = vl, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, X, group_id):
        Xs = self.scaler.transform(X)
        g1h = np.eye(3, dtype=np.float32)[group_id]
        Xs = np.hstack([Xs, g1h])
        self.net.eval()
        with torch.no_grad():
            p = self.net(torch.tensor(Xs)).numpy()
        return p.mean(axis=1)  # 3분위수 평균


class DayTransformer:
    """발령 블록(24h) 시퀀스 모델. 입력: (일, 24, F) + 그룹 임베딩 -> (일, 24, K분위수)."""

    def __init__(self, seed=42, d_model=128, nhead=4, layers=2, ff=256, dropout=0.1,
                 lr=7e-4, epochs=120, batch=64, patience=12):
        self.seed, self.d_model, self.nhead, self.layers, self.ff = seed, d_model, nhead, layers, ff
        self.dropout, self.lr, self.epochs, self.batch, self.patience = dropout, lr, epochs, batch, patience

    def _build(self, F):
        torch.manual_seed(self.seed)
        self.inp = nn.Linear(F, self.d_model)
        self.pos = nn.Parameter(torch.randn(1, 24, self.d_model) * 0.02)
        self.gemb = nn.Embedding(3, self.d_model)
        enc = nn.TransformerEncoderLayer(self.d_model, self.nhead, self.ff,
                                         dropout=self.dropout, batch_first=True,
                                         activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, self.layers)
        self.head = nn.Linear(self.d_model, len(QUANTILES))
        self.params = (list(self.inp.parameters()) + [self.pos] + list(self.gemb.parameters())
                       + list(self.enc.parameters()) + list(self.head.parameters()))

    def _forward(self, xb, gb):
        h = self.inp(xb) + self.pos + self.gemb(gb)[:, None, :]
        return self.head(self.enc(h))  # (B, 24, K)

    def fit(self, X_days, y_days, g_days, w_days):
        """X_days: (D,24,F) float32(NaN 허용 전 대치), y_days: (D,24) NaN 가능, g_days: (D,), w_days: (D,)"""
        np.random.seed(self.seed)
        D = len(X_days)
        F = X_days.shape[2]
        self.scaler = _Scaler().fit(X_days.reshape(-1, F))
        Xs = self.scaler.transform(X_days.reshape(-1, F)).reshape(D, 24, F)
        self._build(F)
        Xt = torch.tensor(Xs)
        yt = torch.tensor(np.nan_to_num(y_days, nan=0.0).astype(np.float32))
        mt = torch.tensor(~np.isnan(y_days))
        gt = torch.tensor(g_days.astype(np.int64))
        wt = torch.tensor(w_days.astype(np.float32))
        n_val = max(int(D * 0.08), 30)
        tr_i, va_i = np.arange(D - n_val), np.arange(D - n_val, D)
        opt = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        q = torch.tensor(QUANTILES)[None, None, :]
        best, best_state, bad = 1e9, None, 0
        mods = nn.ModuleList([self.inp, self.gemb, self.enc, self.head])
        for ep in range(self.epochs):
            mods.train()
            perm = np.random.permutation(tr_i)
            for b in range(0, len(perm), self.batch):
                bi = perm[b:b + self.batch]
                opt.zero_grad()
                pred = self._forward(Xt[bi], gt[bi])
                e = yt[bi][:, :, None] - pred
                l = torch.maximum(q * e, (q - 1) * e).mean(dim=2)  # (B,24)
                l = (l * mt[bi]).sum(dim=1) / mt[bi].sum(dim=1).clamp(min=1)
                l = (l * wt[bi]).mean()
                l.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                opt.step()
            sched.step()
            mods.eval()
            with torch.no_grad():
                pv = self._forward(Xt[va_i], gt[va_i])
                e = yt[va_i][:, :, None] - pv
                lv = torch.maximum(q * e, (q - 1) * e).mean(dim=2)
                lv = ((lv * mt[va_i]).sum() / mt[va_i].sum()).item()
            if lv < best - 1e-5:
                best, bad = lv, 0
                best_state = {i: {k: v.clone() for k, v in m.state_dict().items()} for i, m in enumerate(mods)}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        for i, m in enumerate(mods):
            m.load_state_dict(best_state[i])
        self._mods = mods
        return self

    def predict(self, X_days, g_days):
        D, _, F = X_days.shape
        Xs = self.scaler.transform(X_days.reshape(-1, F)).reshape(D, 24, F)
        self._mods.eval()
        with torch.no_grad():
            p = self._forward(torch.tensor(Xs), torch.tensor(g_days.astype(np.int64))).numpy()
        return p.mean(axis=2)  # (D, 24)
