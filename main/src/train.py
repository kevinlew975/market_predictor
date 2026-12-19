"""Walk-forward validation inside 2013-2020, then fit the final model on all of it.

Each fold trains on decision dates up to year Y-2, skips year Y-1 (its 12-month labels
run into year Y), and scores decision dates in year Y. No fold, and nothing here,
touches data after TRAIN_CUTOFF.
"""
import json

import numpy as np
import pandas as pd

from config import MODEL_DIR
from features import FEATURES, build_dataset
from model import RatingModel, TrainConfig

VALID_YEARS = [2016, 2017, 2018, 2019]


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Probability that a random riser is rated above a random faller."""
    ranks = pd.Series(p).rank().to_numpy()
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(df: pd.DataFrame, p: np.ndarray, base_rate: float) -> dict:
    """Score predictions on one validation set."""
    d = df.assign(p=p)
    y = d["up"].to_numpy()
    # Each month: average forward return of the top-rated fifth minus the bottom fifth,
    # and rank correlation between rating and forward return.
    q = d.groupby("date")["p"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    top = d[q == 4].groupby("date")["fwd_return"].mean()
    bottom = d[q == 0].groupby("date")["fwd_return"].mean()
    ic = d.groupby("date").apply(lambda g: g["p"].rank().corr(g["fwd_return"].rank()))
    return dict(
        n=len(d),
        up_rate=float(y.mean()),
        auc=auc(y, d["p"].to_numpy()),
        log_loss=log_loss(y, d["p"].to_numpy()),
        log_loss_base_rate=log_loss(y, np.full(len(y), base_rate)),
        top_minus_bottom_return=float((top - bottom).mean()),
        rank_ic=float(ic.mean()),
    )


def walk_forward(cfg: TrainConfig, df: pd.DataFrame) -> pd.DataFrame:
    year = df["date"].dt.year
    rows = []
    for y in VALID_YEARS:
        train, valid = df[year <= y - 2], df[year == y]
        model = RatingModel(cfg).fit(train)
        rows.append(dict(year=y, **evaluate(valid, model.predict_proba(valid), train["up"].mean())))
    return pd.DataFrame(rows).set_index("year")


def main() -> None:
    df = build_dataset()
    print(f"{len(df)} rows, {df['ticker'].nunique()} companies, "
          f"{df['date'].min().date()} to {df['date'].max().date()}\n")

    candidates = {
        "logistic (no hidden layer)": TrainConfig(hidden=(), dropout=0.0, epochs=20),
        "MLP 32-16": TrainConfig(),
        "MLP 64-32, more regularized": TrainConfig(hidden=(64, 32), dropout=0.2, weight_decay=1e-2),
    }
    summary = {}
    for name, cfg in candidates.items():
        res = walk_forward(cfg, df)
        summary[name] = res.mean()
        print(f"== {name}\n{res.round(3).to_string()}\n")
    summary = pd.DataFrame(summary).T
    print("== mean over validation years\n" + summary.round(4).to_string() + "\n")

    # Pick the neural model with the best mean validation log loss, then refit on
    # every decision date 2013-2019 (labels through 2020-12-31).
    neural = [n for n in candidates if n.startswith("MLP")]
    best = summary.loc[neural, "log_loss"].idxmin()
    final = RatingModel(candidates[best]).fit(df)
    MODEL_DIR.mkdir(exist_ok=True)
    final.save(MODEL_DIR / "rating_model.pt")
    (MODEL_DIR / "validation.json").write_text(json.dumps(
        {"chosen": best, "summary": summary.round(5).to_dict(orient="index")}, indent=2))
    print(f"Saved '{best}' trained on all {len(df)} rows to {MODEL_DIR / 'rating_model.pt'}")

    # How the final model's rating responds to each feature, others held at the median.
    med = df[FEATURES].median()
    for feat in FEATURES:
        grid = df[feat].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        probe = pd.DataFrame([med] * len(grid)).assign(**{feat: grid.to_numpy()})
        print(f"  {feat:15s} " + "  ".join(f"{v:9.3f}->{r:5.1f}" for v, r in zip(grid, final.rate(probe))))


if __name__ == "__main__":
    main()
