# -*- coding: utf-8 -*-
"""
Programmatic dataset generators for the EDA Agent benchmark suite.
Each generator returns a pandas DataFrame with known, deterministic properties
so ground truth can be asserted against agent findings.

All generators use fixed random seeds for reproducibility.
"""
import numpy as np
import pandas as pd
from typing import Callable

# ---------------------------------------------------------------------------
# Registry of all 30 datasets
# ---------------------------------------------------------------------------
DATASET_REGISTRY: dict[str, Callable[[], pd.DataFrame]] = {}


def _register(name: str):
    """Decorator to register a generator function under `name`."""
    def wrapper(fn):
        DATASET_REGISTRY[name] = fn
        return fn
    return wrapper


# ═══════════════════════════════════════════════════════════════════════════
# CLEAN DATASETS (correctness baseline)
# ═══════════════════════════════════════════════════════════════════════════

@_register("clean_classification_balanced")
def gen_clean_classification_balanced() -> pd.DataFrame:
    """3-class balanced classification, 4 numeric features, no nulls."""
    rng = np.random.default_rng(42)
    n = 500
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.normal(5, 2, n),
        "feat_3": rng.uniform(0, 10, n),
        "feat_4": rng.exponential(1, n),
        "target": (["class_a"] * 167 + ["class_b"] * 167 + ["class_c"] * 166),
    })


@_register("clean_regression")
def gen_clean_regression() -> pd.DataFrame:
    """Continuous target, mixed numeric + categorical, no nulls."""
    rng = np.random.default_rng(43)
    n = 1000
    sqft = rng.normal(1500, 400, n).clip(500, 4000)
    bedrooms = rng.choice([1, 2, 3, 4, 5], n)
    neighborhood = rng.choice(["downtown", "suburbs", "rural"], n)
    price_target = 50000 + 100 * sqft + 15000 * bedrooms + rng.normal(0, 10000, n)
    return pd.DataFrame({
        "sqft": sqft.round(0).astype(int),
        "bedrooms": bedrooms,
        "neighborhood": neighborhood,
        "year_built": rng.integers(1950, 2023, n),
        "price_target": price_target.round(2),
    })


@_register("clean_binary")
def gen_clean_binary() -> pd.DataFrame:
    """50/50 binary target, 6 features, no nulls."""
    rng = np.random.default_rng(44)
    n = 800
    return pd.DataFrame({
        "feature_a": rng.normal(0, 1, n),
        "feature_b": rng.normal(2, 3, n),
        "feature_c": rng.integers(0, 100, n),
        "feature_d": rng.choice(["cat", "dog", "bird"], n),
        "feature_e": rng.uniform(-5, 5, n),
        "feature_f": rng.exponential(2, n),
        "label": [0] * 400 + [1] * 400,
    })


# ═══════════════════════════════════════════════════════════════════════════
# MISSING VALUE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("scattered_nulls_5pct")
def gen_scattered_nulls_5pct() -> pd.DataFrame:
    """Random 5% nulls in 3 numeric columns."""
    rng = np.random.default_rng(45)
    n = 1000
    df = pd.DataFrame({
        "col_a": rng.normal(10, 2, n),
        "col_b": rng.normal(50, 10, n),
        "col_c": rng.normal(100, 25, n),
        "col_clean": rng.integers(0, 50, n),
        "target": rng.choice(["yes", "no"], n),
    })
    for col in ["col_a", "col_b", "col_c"]:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan
    return df


@_register("scattered_nulls_30pct")
def gen_scattered_nulls_30pct() -> pd.DataFrame:
    """30% nulls in 2 numeric columns — triggers high_null_threshold in feature engineering."""
    rng = np.random.default_rng(46)
    n = 1000
    df = pd.DataFrame({
        "income": rng.normal(60000, 15000, n),
        "credit_score": rng.normal(700, 50, n),
        "age": rng.integers(18, 80, n),
        "target": rng.choice([0, 1], n),
    })
    for col in ["income", "credit_score"]:
        mask = rng.random(n) < 0.30
        df.loc[mask, col] = np.nan
    return df


@_register("high_null_columns")
def gen_high_null_columns() -> pd.DataFrame:
    """2 columns at 65%+ null — should recommend Drop Column in cleaning plan."""
    rng = np.random.default_rng(47)
    n = 1000
    df = pd.DataFrame({
        "reliable_col": rng.normal(0, 1, n),
        "mostly_null_a": rng.normal(0, 1, n),
        "mostly_null_b": rng.choice(["x", "y", "z"], n),
        "age": rng.integers(20, 70, n),
        "target": rng.choice([0, 1], n),
    })
    mask_a = rng.random(n) < 0.70
    df.loc[mask_a, "mostly_null_a"] = np.nan
    mask_b = rng.random(n) < 0.65
    df.loc[mask_b, "mostly_null_b"] = np.nan
    return df


@_register("all_nan_column")
def gen_all_nan_column() -> pd.DataFrame:
    """1 column 100% null — should trigger near_empty_column flag."""
    rng = np.random.default_rng(48)
    n = 500
    return pd.DataFrame({
        "good_col": rng.normal(0, 1, n),
        "all_null": [np.nan] * n,
        "age": rng.integers(18, 65, n),
        "target": rng.choice([0, 1], n),
    })


@_register("constant_column")
def gen_constant_column() -> pd.DataFrame:
    """1 column with single value — should trigger constant_column flag."""
    rng = np.random.default_rng(49)
    n = 500
    return pd.DataFrame({
        "normal_col": rng.normal(5, 2, n),
        "constant_val": [42] * n,
        "category": rng.choice(["a", "b", "c"], n),
        "target": rng.choice([0, 1], n),
    })


# ═══════════════════════════════════════════════════════════════════════════
# OUTLIER DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("iqr_outliers_clear")
def gen_iqr_outliers_clear() -> pd.DataFrame:
    """3 numeric columns with 5% IQR outliers injected."""
    rng = np.random.default_rng(50)
    n = 1000
    n_outliers = 50  # 5%
    df = pd.DataFrame({
        "metric_a": rng.normal(100, 10, n),
        "metric_b": rng.normal(50, 5, n),
        "metric_c": rng.normal(200, 20, n),
        "clean_col": rng.integers(1, 10, n),
        "target": rng.choice([0, 1], n),
    })
    for col in ["metric_a", "metric_b", "metric_c"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        outlier_indices = rng.choice(n, n_outliers, replace=False)
        df.loc[outlier_indices, col] = q3 + 3 * iqr + rng.exponential(iqr, n_outliers)
    return df


@_register("heavy_tail_lognormal")
def gen_heavy_tail_lognormal() -> pd.DataFrame:
    """Log-normal revenue column (legitimate heavy tail, not outliers)."""
    rng = np.random.default_rng(51)
    n = 1000
    return pd.DataFrame({
        "transaction_amount": rng.lognormal(mean=5, sigma=1.5, size=n).round(2),
        "customer_age": rng.integers(18, 80, n),
        "purchase_count": rng.integers(1, 50, n),
        "is_fraud": [0] * 980 + [1] * 20,
    })


@_register("impossible_values")
def gen_impossible_values() -> pd.DataFrame:
    """Negative ages, future dates — domain-impossible values."""
    rng = np.random.default_rng(52)
    n = 1000
    ages = rng.integers(18, 80, n).astype(float)
    ages[rng.choice(n, 20, replace=False)] = rng.integers(-10, -1, 20)  # negative ages
    return pd.DataFrame({
        "age": ages.astype(int),
        "salary": rng.normal(60000, 15000, n).round(2),
        "score": rng.uniform(0, 100, n).round(1),
        "target": rng.choice([0, 1], n),
    })


# ═══════════════════════════════════════════════════════════════════════════
# IMBALANCED DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("mild_imbalance_80_20")
def gen_mild_imbalance() -> pd.DataFrame:
    """Binary target 80/20 split — no sparse_target flag expected."""
    rng = np.random.default_rng(53)
    n = 1000
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.normal(3, 2, n),
        "feat_3": rng.integers(0, 100, n),
        "target": [0] * 800 + [1] * 200,
    })


@_register("severe_imbalance_99_1")
def gen_severe_imbalance() -> pd.DataFrame:
    """Binary 99/1 — should trigger sparse_target warning flag."""
    rng = np.random.default_rng(54)
    n = 2000
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.normal(10, 5, n),
        "feat_3": rng.uniform(0, 50, n),
        "is_fraud": [0] * 1980 + [1] * 20,
    })


@_register("extreme_imbalance_999_1")
def gen_extreme_imbalance() -> pd.DataFrame:
    """Binary 99.9/0.1 — should trigger anomaly detection framing."""
    rng = np.random.default_rng(55)
    n = 5000
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.exponential(5, n),
        "feat_3": rng.integers(0, 200, n),
        "target": [0] * 4995 + [1] * 5,
    })


# ═══════════════════════════════════════════════════════════════════════════
# DUPLICATE / LEAKAGE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("exact_duplicates_10pct")
def gen_exact_duplicates() -> pd.DataFrame:
    """10% exact duplicate rows."""
    rng = np.random.default_rng(56)
    n_unique = 900
    df_unique = pd.DataFrame({
        "col_a": rng.normal(0, 1, n_unique),
        "col_b": rng.choice(["x", "y", "z"], n_unique),
        "col_c": rng.integers(0, 100, n_unique),
        "target": rng.choice([0, 1], n_unique),
    })
    dup_indices = rng.choice(n_unique, 100, replace=True)
    df_dups = df_unique.iloc[dup_indices].copy()
    return pd.concat([df_unique, df_dups], ignore_index=True)


@_register("target_leakage_perfect")
def gen_target_leakage() -> pd.DataFrame:
    """One feature = target + tiny noise → correlation > 0.99."""
    rng = np.random.default_rng(57)
    n = 1000
    target = rng.normal(100, 20, n)
    leaked_feature = target + rng.normal(0, 0.1, n)  # near-perfect correlation
    return pd.DataFrame({
        "feat_normal": rng.normal(50, 10, n),
        "feat_leaked": leaked_feature,
        "feat_noise": rng.normal(0, 5, n),
        "target": target,
    })


@_register("identifier_leakage")
def gen_identifier_leakage() -> pd.DataFrame:
    """ID column with ~100% unique ratio — should suggest drop_identifier."""
    rng = np.random.default_rng(58)
    n = 1000
    return pd.DataFrame({
        "user_id": [f"USR_{i:06d}" for i in range(n)],
        "transaction_id": [f"TXN_{i:08d}" for i in range(n)],
        "amount": rng.normal(100, 30, n).round(2),
        "category": rng.choice(["food", "travel", "tech", "health"], n),
        "is_fraud": rng.choice([0, 1], n, p=[0.95, 0.05]),
    })


# ═══════════════════════════════════════════════════════════════════════════
# MIXED TYPE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("all_numeric")
def gen_all_numeric() -> pd.DataFrame:
    """8 numeric columns only."""
    rng = np.random.default_rng(59)
    n = 500
    return pd.DataFrame({
        f"num_{i}": rng.normal(i * 10, i + 1, n) for i in range(1, 8)
    } | {"target": rng.choice([0, 1], n)})


@_register("all_categorical")
def gen_all_categorical() -> pd.DataFrame:
    """5 categorical columns only."""
    rng = np.random.default_rng(60)
    n = 500
    return pd.DataFrame({
        "color": rng.choice(["red", "blue", "green", "yellow"], n),
        "size": rng.choice(["S", "M", "L", "XL"], n),
        "material": rng.choice(["cotton", "silk", "polyester"], n),
        "brand": rng.choice(["A", "B", "C", "D", "E"], n),
        "label": rng.choice(["positive", "negative"], n),
    })


@_register("mixed_types_full")
def gen_mixed_types_full() -> pd.DataFrame:
    """Numeric + categorical + datetime."""
    rng = np.random.default_rng(61)
    n = 1000
    base = pd.Timestamp("2020-01-01")
    dates = [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 1000, n)]
    return pd.DataFrame({
        "date": dates,
        "revenue": rng.normal(5000, 1500, n).round(2),
        "units": rng.integers(1, 200, n),
        "region": rng.choice(["NA", "EU", "APAC", "LATAM"], n),
        "channel": rng.choice(["online", "retail", "wholesale"], n),
        "target": rng.choice([0, 1], n),
    })


@_register("high_cardinality_cat")
def gen_high_cardinality_cat() -> pd.DataFrame:
    """Categorical column with 200+ unique values — should suggest target/frequency encoding."""
    rng = np.random.default_rng(62)
    n = 1000
    cities = [f"city_{i}" for i in range(250)]
    return pd.DataFrame({
        "city": rng.choice(cities, n),
        "population": rng.integers(1000, 10000000, n),
        "avg_income": rng.normal(50000, 20000, n).round(2),
        "target": rng.choice([0, 1], n),
    })


@_register("skewed_features")
def gen_skewed_features() -> pd.DataFrame:
    """3 columns with |skew| > 2.0 — should suggest skew transforms."""
    rng = np.random.default_rng(63)
    n = 1000
    return pd.DataFrame({
        "right_skewed": rng.exponential(5, n),          # skew > 2
        "very_right_skewed": rng.lognormal(2, 2, n),    # skew >> 2
        "mild_skewed": rng.exponential(1, n),            # skew ~2
        "normal_col": rng.normal(50, 10, n),             # skew ~0
        "target": rng.choice([0, 1], n),
    })


# ═══════════════════════════════════════════════════════════════════════════
# EDGE CASE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("single_row")
def gen_single_row() -> pd.DataFrame:
    """Edge case: single row."""
    return pd.DataFrame({
        "a": [1.0],
        "b": ["hello"],
        "target": [0],
    })


@_register("wide_200_cols")
def gen_wide_200_cols() -> pd.DataFrame:
    """200 columns, few rows."""
    rng = np.random.default_rng(64)
    n = 200
    data = {f"col_{i:03d}": rng.normal(0, 1, n) for i in range(199)}
    data["target"] = rng.choice([0, 1], n)
    return pd.DataFrame(data)


@_register("binary_keyword_target")
def gen_binary_keyword_target() -> pd.DataFrame:
    """Target column named 'is_fraud' (keyword match)."""
    rng = np.random.default_rng(65)
    n = 1000
    return pd.DataFrame({
        "amount": rng.normal(500, 200, n).round(2),
        "hour": rng.integers(0, 24, n),
        "merchant_id": rng.integers(1000, 9999, n),
        "is_fraud": rng.choice([0, 1], n, p=[0.95, 0.05]),
    })


@_register("no_obvious_target")
def gen_no_obvious_target() -> pd.DataFrame:
    """No column matches target keywords."""
    rng = np.random.default_rng(66)
    n = 500
    return pd.DataFrame({
        "temperature": rng.normal(20, 5, n),
        "humidity": rng.uniform(30, 90, n),
        "pressure": rng.normal(1013, 10, n),
        "wind_speed": rng.exponential(5, n),
    })


@_register("multi_target_candidates")
def gen_multi_target_candidates() -> pd.DataFrame:
    """Multiple columns match target keywords: 'target', 'label', 'is_fraud'."""
    rng = np.random.default_rng(67)
    n = 1000
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.integers(0, 100, n),
        "target": rng.choice([0, 1], n),
        "label": rng.choice(["pos", "neg"], n),
        "is_fraud": rng.choice([0, 1], n, p=[0.9, 0.1]),
    })


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN-SPECIFIC DATASETS
# ═══════════════════════════════════════════════════════════════════════════

@_register("fraud_detection_full")
def gen_fraud_detection_full() -> pd.DataFrame:
    """Sparse binary + heavy-tail amounts + nulls — full fraud scenario."""
    rng = np.random.default_rng(68)
    n = 2000
    df = pd.DataFrame({
        "transaction_amount": rng.lognormal(4, 1.5, n).round(2),
        "customer_age": rng.integers(18, 80, n).astype(float),
        "merchant_category": rng.choice(["grocery", "gas", "online", "travel", "atm"], n),
        "distance_from_home": rng.exponential(20, n).round(1),
        "is_weekend": rng.choice([0, 1], n),
        "is_fraud": [0] * 1960 + [1] * 40,  # 2% fraud
    })
    # Plant some nulls
    null_mask = rng.random(n) < 0.08
    df.loc[null_mask, "customer_age"] = np.nan
    return df


@_register("datetime_features")
def gen_datetime_features() -> pd.DataFrame:
    """Datetime columns that should suggest decomposition."""
    rng = np.random.default_rng(69)
    n = 1000
    base = pd.Timestamp("2022-01-01")
    order_dates = [base + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 365, n)]
    ship_dates = [d + pd.Timedelta(days=int(rng.integers(1, 14))) for d in order_dates]
    return pd.DataFrame({
        "order_date": order_dates,
        "ship_date": ship_dates,
        "quantity": rng.integers(1, 50, n),
        "revenue": rng.normal(200, 80, n).round(2),
        "target": rng.choice([0, 1], n),
    })


@_register("single_class_target")
def gen_single_class_target() -> pd.DataFrame:
    """Target has only 1 unique value — should trigger single_class flag."""
    rng = np.random.default_rng(70)
    n = 500
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.integers(0, 50, n),
        "target": ["always_yes"] * n,
    })


# ---------------------------------------------------------------------------
# Utility: materialize a dataset to CSV and return its path
# ---------------------------------------------------------------------------

def materialize_dataset(name: str, output_dir: str) -> str:
    """Generate dataset `name` and write it to `output_dir/name.csv`. Returns the CSV path."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    df = DATASET_REGISTRY[name]()
    path = os.path.join(output_dir, f"{name}.csv")
    df.to_csv(path, index=False)
    return path


def materialize_all(output_dir: str) -> dict[str, str]:
    """Generate all datasets and return {name: csv_path}."""
    return {name: materialize_dataset(name, output_dir) for name in DATASET_REGISTRY}
