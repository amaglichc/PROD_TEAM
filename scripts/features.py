from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import yaml
from sklearn.preprocessing import StandardScaler
import joblib 


NUM_DTYPES = {
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
    pl.Boolean,
}

EXCLUDE_PCT_TAGS = {
    "pct_tag_discount_dept",
    "pct_tag_pharmacy",
    "pct_tag_public_transport",
    "pct_tag_marketplace",
    "pct_tag_fastfood",
    "pct_tag_telecom",
    "pct_tag_medical",
}

BASE_DIR = Path(__file__).resolve().parents[2]
SCALER_PATH = BASE_DIR / "src" / "ml" / "models" / "scaler.pkl"
scaler = joblib.load(SCALER_PATH)

def load_tag_rules(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("tags", {})


def add_tag_columns(df: pl.DataFrame, rules: dict) -> pl.DataFrame:
    for tag, rule in rules.items():
        mcc = rule.get("mcc", [])
        cats = rule.get("category", [])
        df = df.with_columns(
            (
                pl.col("merchant_type_code").is_in(mcc)
                | pl.col("category_nm").is_in(cats)
            )
            .cast(pl.Float32)
            .alias(f"tag_{tag}")
        )
    return df


def build_user_features(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    df = df.with_columns(
        pl.col("real_transaction_dttm").str.to_datetime().alias("dt")
    ).with_columns(
        [
            pl.col("dt").dt.hour().alias("hour"),
            pl.col("dt").dt.weekday().alias("weekday"),
        ]
    )

    df = df.with_columns([pl.col("merchant_type_code").cast(pl.Int32)])

    df = df.with_columns(
        [
            pl.col("hour").is_between(18, 22).alias("evening"),
            pl.col("hour").is_between(6, 10).alias("morning"),
            pl.col("hour").is_between(11, 17).alias("daytime"),
            ((pl.col("hour") >= 23) | (pl.col("hour") <= 5)).alias("night"),
            (pl.col("weekday") >= 5).alias("weekend"),
        ]
    )

    agg = df.group_by("party_rk").agg(
        [
            pl.len().alias("n_tx"),
            pl.col("evening").mean().alias("pct_evening"),
            pl.col("morning").mean().alias("pct_morning"),
            pl.col("daytime").mean().alias("pct_daytime"),
            pl.col("night").mean().alias("pct_night"),
            pl.col("weekend").mean().alias("pct_weekend"),
            pl.col("hour").std().alias("hour_std"),
            (pl.col("evening") & pl.col("weekend"))
            .mean()
            .alias("weekend_evening_ratio"),
            pl.col("category_nm").n_unique().alias("unique_categories"),
            (pl.col("merchant_nm").n_unique() / pl.len()).alias("merchant_diversity"),
            pl.col("weekday").std().alias("weekday_consistency"),
        ]
    )

    span = df.group_by("party_rk").agg(
        (pl.col("dt").max() - pl.col("dt").min()).dt.total_days().alias("days_span")
    )
    agg = agg.join(span, on="party_rk")
    agg = agg.with_columns(
        (pl.col("n_tx") / (pl.col("days_span") / 7 + 1)).alias("tx_per_week")
    )

    top_cat = (
        df.group_by(["party_rk", "category_nm"])
        .agg(pl.len().alias("cnt"))
        .sort(["party_rk", "cnt"], descending=True)
        .group_by("party_rk")
        .agg(
            (pl.col("cnt").first() / pl.col("cnt").sum()).alias(
                "top_category_dominance"
            )
        )
    )

    return agg.join(top_cat, on="party_rk", how="left")


def build_features(
    df: pl.DataFrame | pl.LazyFrame, rules: dict
) -> pl.DataFrame | pl.LazyFrame:
    df = add_tag_columns(df, rules)
    agg = build_user_features(df)
    tag_aggs = [pl.col(f"tag_{t}").mean().alias(f"pct_tag_{t}") for t in rules]
    user_tags = df.group_by("party_rk").agg(tag_aggs)
    return agg.join(user_tags, on="party_rk", how="left")


def add_user_tag_lists(features: pl.DataFrame, rules: dict) -> pl.DataFrame:
    if len(features) == 0:
        return features.with_columns(
            [
                pl.Series("top_category_tags", []),
                pl.Series("time_tags", []),
                pl.Series("user_tags", []),
            ]
        )

    tag_cols = [f"pct_tag_{t}" for t in rules]
    tag_cols = [c for c in tag_cols if c not in EXCLUDE_PCT_TAGS]
    for c in tag_cols:
        if c not in features.columns:
            features = features.with_columns(pl.lit(0.0).alias(c))

    if tag_cols:
        tag_values = features.select(tag_cols).fill_nan(0).fill_null(0).to_numpy()
        top_idx = np.argsort(-tag_values, axis=1)[:, :5]
        top_category_tags = [
            [tag_cols[i].replace("pct_tag_", "") for i in row] for row in top_idx
        ]
    else:
        top_category_tags = [[] for _ in range(len(features))]

    def _col_np(name: str) -> np.ndarray:
        return features[name].fill_nan(0).fill_null(0).to_numpy()

    pct_morning = _col_np("pct_morning")
    pct_daytime = _col_np("pct_daytime")
    pct_evening = _col_np("pct_evening")
    pct_night = _col_np("pct_night")
    pct_weekend = _col_np("pct_weekend")
    weekend_evening_ratio = _col_np("weekend_evening_ratio")
    hour_std = _col_np("hour_std")
    tx_per_week = _col_np("tx_per_week")
    days_span = _col_np("days_span")

    q33, q66 = (
        np.quantile(tx_per_week, [0.33, 0.66]) if len(tx_per_week) > 0 else (0.0, 0.0)
    )

    time_tags: list[list[str]] = []
    for i in range(len(features)):
        t: list[str] = []
        if pct_morning[i] >= 0.40:
            t.append("time_morning")
        if pct_daytime[i] >= 0.50:
            t.append("time_daytime")
        if pct_evening[i] >= 0.40:
            t.append("time_evening")
        if pct_night[i] >= 0.20:
            t.append("time_night")
        if pct_weekend[i] >= 0.35:
            t.append("time_weekend")
        if pct_weekend[i] <= 0.15:
            t.append("time_weekday")
        if weekend_evening_ratio[i] >= 0.20:
            t.append("time_weekend_evening")
        if hour_std[i] <= 3:
            t.append("time_regular_hours")
        if hour_std[i] >= 6:
            t.append("time_irregular_hours")
        if tx_per_week[i] <= q33:
            t.append("activity_low")
        elif tx_per_week[i] >= q66:
            t.append("activity_high")
        else:
            t.append("activity_medium")
        if days_span[i] <= 30:
            t.append("activity_new")
        if days_span[i] >= 180:
            t.append("activity_long_span")
        time_tags.append(t)

    user_tags = [cats + t for cats, t in zip(top_category_tags, time_tags)]
    return features.with_columns(
        [
            pl.Series("top_category_tags", top_category_tags),
            pl.Series("time_tags", time_tags),
            pl.Series("user_tags", user_tags),
        ]
    )


def compute_idf_weights(
    df: pl.DataFrame, feature_cols: list[str]
) -> tuple[dict, np.ndarray]:
    cat_cols = [c for c in feature_cols if c.startswith("pct_tag_")]
    n_users = len(df)
    idf_weights: dict[str, float] = {}
    for col in cat_cols:
        if col not in df.columns:
            continue
        n_with = int((df[col].fill_nan(0) > 0).sum())
        idf_weights[col] = float(np.log(n_users / (n_with + 1)) + 1)

    weights = np.ones(len(feature_cols), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        if col in idf_weights:
            weights[i] = idf_weights[col]
    return idf_weights, weights


NUM_EXTRA_ZERO_COLUMNS = 4


def prepare_feature_matrix(
    df: pl.DataFrame,
) -> tuple[np.ndarray, list[str], np.ndarray, dict]:
    feature_cols = [
        c
        for c, dt in zip(df.columns, df.dtypes)
        if c != "party_rk" and dt in NUM_DTYPES
    ]
    X = df.select(feature_cols).fill_nan(0).fill_null(0).to_numpy()
    idf_weights, feature_weights = compute_idf_weights(df, feature_cols)
    X_scaled = scaler.fit_transform(X)
    X_weighted = X_scaled * feature_weights

    n_rows = X_weighted.shape[0]
    extra_cols = np.zeros((n_rows, NUM_EXTRA_ZERO_COLUMNS), dtype=np.float32)
    X_weighted = np.hstack([X_weighted, extra_cols])
    extra_col_names = [f"extra_{i}" for i in range(NUM_EXTRA_ZERO_COLUMNS)]
    feature_cols = feature_cols + extra_col_names
    feature_weights = np.concatenate(
        [feature_weights, np.ones(NUM_EXTRA_ZERO_COLUMNS, dtype=np.float32)]
    )

    return (
        X_weighted.astype(np.float32),
        feature_cols,
        feature_weights,
        idf_weights,
    )
