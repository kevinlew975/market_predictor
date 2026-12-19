"""Neural buy-rating model: 3 features in, probability of a positive 12-month return out."""
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from features import FEATURES


@dataclass
class Scaler:
    """Clips earnings yield to training percentiles, then standardizes each feature.

    Fitted on training rows only, so validation and test rows never shape it.
    """
    lo: list[float]
    hi: list[float]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Scaler":
        x = df[FEATURES].to_numpy(np.float64)
        lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        x = np.clip(x, lo, hi)
        return cls(lo.tolist(), hi.tolist(), x.mean(0).tolist(), x.std(0).tolist())

    def transform(self, df: pd.DataFrame) -> torch.Tensor:
        x = np.clip(df[FEATURES].to_numpy(np.float64), self.lo, self.hi)
        return torch.tensor((x - self.mean) / np.array(self.std), dtype=torch.float32)


class RatingNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (32, 16), dropout: float = 0.1):
        super().__init__()
        layers, width = [], len(FEATURES)
        for h in hidden:
            layers += [nn.Linear(width, h), nn.GELU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (32, 16)
    dropout: float = 0.1
    lr: float = 3e-3
    weight_decay: float = 1e-3
    epochs: int = 30
    batch_size: int = 512
    seeds: int = 5  # ensemble size


class RatingModel:
    """An ensemble of RatingNets sharing one scaler. Rating = 100 x mean P(up)."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.scaler: Scaler | None = None
        self.nets: list[RatingNet] = []

    def fit(self, train: pd.DataFrame) -> "RatingModel":
        self.scaler = Scaler.fit(train)
        x = self.scaler.transform(train)
        y = torch.tensor(train["up"].to_numpy(), dtype=torch.float32)
        self.nets = []
        for seed in range(self.cfg.seeds):
            torch.manual_seed(seed)
            net = RatingNet(self.cfg.hidden, self.cfg.dropout)
            opt = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
            loss_fn = nn.BCEWithLogitsLoss()
            for _ in range(self.cfg.epochs):
                net.train()
                for idx in torch.randperm(len(x)).split(self.cfg.batch_size):
                    opt.zero_grad()
                    loss_fn(net(x[idx]), y[idx]).backward()
                    opt.step()
            net.eval()
            self.nets.append(net)
        return self

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(df)
        return np.mean([torch.sigmoid(n(x)).numpy() for n in self.nets], axis=0)

    def rate(self, df: pd.DataFrame) -> np.ndarray:
        """Buy rating from 0 (expected to fall) to 100 (expected to rise)."""
        return 100 * self.predict_proba(df)

    def save(self, path) -> None:
        torch.save({"cfg": asdict(self.cfg), "scaler": asdict(self.scaler),
                    "nets": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path) -> "RatingModel":
        blob = torch.load(path)
        cfg = TrainConfig(**{**blob["cfg"], "hidden": tuple(blob["cfg"]["hidden"])})
        m = cls(cfg)
        m.scaler = Scaler(**blob["scaler"])
        for sd in blob["nets"]:
            net = RatingNet(cfg.hidden, cfg.dropout)
            net.load_state_dict(sd)
            net.eval()
            m.nets.append(net)
        return m
