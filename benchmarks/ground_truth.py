# -*- coding: utf-8 -*-
"""
Ground truth manifests for each benchmark dataset.

Each manifest declares the expected findings the agent's deterministic tools
should produce, keyed by dataset name. This is the single source of truth
that test_1 (correctness) and test_2 (precision/recall) assert against.
"""
from dataclasses import dataclass, field


@dataclass
class ExpectedFlags:
    """Profiler-level flags expected on the dataset."""
    constant_columns: list[str] = field(default_factory=list)
    near_empty_columns: list[str] = field(default_factory=list)
    empty_dataset: bool = False


@dataclass
class ExpectedTarget:
    """Target detection expectations."""
    top_candidate: str | None = None           # expected top-scoring column
    keyword_matches: list[str] = field(default_factory=list)  # columns that should score via keyword
    is_binary: bool = False
    is_multiclass: bool = False
    is_regression: bool = False


@dataclass
class ExpectedHealth:
    """Health audit expectations (when target is set)."""
    sparse_target: bool = False
    extreme_sparse: bool = False               # minority < 1%
    single_class: bool = False
    target_nulls: bool = False


@dataclass
class ExpectedFeatureIssues:
    """Feature engineering issue expectations — used for precision/recall."""
    high_null_columns: list[str] = field(default_factory=list)   # null_pct > 30%
    skew_transform_columns: list[str] = field(default_factory=list)  # |skew| > 1.0
    drop_identifier_columns: list[str] = field(default_factory=list)  # >85% unique text
    high_cardinality_columns: list[str] = field(default_factory=list)  # >50 distinct cat
    datetime_decompose_columns: list[str] = field(default_factory=list)


@dataclass
class ExpectedCleaning:
    """Data cleaning plan expectations."""
    drop_columns: list[str] = field(default_factory=list)   # >60% null → Drop
    fill_median_columns: list[str] = field(default_factory=list)  # skewed numeric
    fill_mean_columns: list[str] = field(default_factory=list)    # symmetric numeric
    fill_mode_columns: list[str] = field(default_factory=list)    # categorical


@dataclass
class PlantedIssue:
    """A single planted issue for precision/recall evaluation."""
    category: str   # "missing_values", "outliers", "imbalance", "leakage", etc.
    column: str | None  # affected column, or None for dataset-level
    detail: str     # human-readable description


@dataclass
class DatasetManifest:
    """Full ground truth manifest for one benchmark dataset."""
    name: str
    n_rows: int
    n_cols: int
    flags: ExpectedFlags = field(default_factory=ExpectedFlags)
    target: ExpectedTarget = field(default_factory=ExpectedTarget)
    health: ExpectedHealth = field(default_factory=ExpectedHealth)
    features: ExpectedFeatureIssues = field(default_factory=ExpectedFeatureIssues)
    cleaning: ExpectedCleaning = field(default_factory=ExpectedCleaning)
    planted_issues: list[PlantedIssue] = field(default_factory=list)
    # Columns that should have nulls (for missingness checks)
    columns_with_nulls: list[str] = field(default_factory=list)
    # Expected correlation: (col, target_col, should_be_high: bool)
    leakage_columns: list[str] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# MANIFESTS — one per dataset
# ═══════════════════════════════════════════════════════════════════════════

MANIFESTS: dict[str, DatasetManifest] = {}


def _m(manifest: DatasetManifest):
    MANIFESTS[manifest.name] = manifest


# --- CLEAN DATASETS ---

_m(DatasetManifest(
    name="clean_classification_balanced",
    n_rows=500, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_multiclass=True),
))

_m(DatasetManifest(
    name="clean_regression",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="price_target", keyword_matches=["price_target"], is_regression=True),
))

_m(DatasetManifest(
    name="clean_binary",
    n_rows=800, n_cols=7,
    target=ExpectedTarget(top_candidate="label", keyword_matches=["label"], is_binary=True),
))

# --- MISSING VALUE DATASETS ---

_m(DatasetManifest(
    name="scattered_nulls_5pct",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    columns_with_nulls=["col_a", "col_b", "col_c"],
    planted_issues=[
        PlantedIssue("missing_values", "col_a", "~5% null"),
        PlantedIssue("missing_values", "col_b", "~5% null"),
        PlantedIssue("missing_values", "col_c", "~5% null"),
    ],
))

_m(DatasetManifest(
    name="scattered_nulls_30pct",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    columns_with_nulls=["income", "credit_score"],
    features=ExpectedFeatureIssues(high_null_columns=["income", "credit_score"]),
    planted_issues=[
        PlantedIssue("missing_values", "income", "~30% null → high_null_threshold"),
        PlantedIssue("missing_values", "credit_score", "~30% null → high_null_threshold"),
    ],
))

_m(DatasetManifest(
    name="high_null_columns",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    columns_with_nulls=["mostly_null_a", "mostly_null_b"],
    cleaning=ExpectedCleaning(drop_columns=["mostly_null_a", "mostly_null_b"]),
    planted_issues=[
        PlantedIssue("missing_values", "mostly_null_a", "~70% null → Drop Column"),
        PlantedIssue("missing_values", "mostly_null_b", "~65% null → Drop Column"),
    ],
))

_m(DatasetManifest(
    name="all_nan_column",
    n_rows=500, n_cols=4,
    flags=ExpectedFlags(near_empty_columns=["all_null"]),
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    columns_with_nulls=["all_null"],
    planted_issues=[
        PlantedIssue("missing_values", "all_null", "100% null → near_empty_column flag"),
    ],
))

_m(DatasetManifest(
    name="constant_column",
    n_rows=500, n_cols=4,
    flags=ExpectedFlags(constant_columns=["constant_val"]),
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    planted_issues=[
        PlantedIssue("constant_column", "constant_val", "Single distinct value → constant_column flag"),
    ],
))

# --- OUTLIER DATASETS ---

_m(DatasetManifest(
    name="iqr_outliers_clear",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    planted_issues=[
        PlantedIssue("outliers", "metric_a", "5% IQR outliers injected"),
        PlantedIssue("outliers", "metric_b", "5% IQR outliers injected"),
        PlantedIssue("outliers", "metric_c", "5% IQR outliers injected"),
    ],
))

_m(DatasetManifest(
    name="heavy_tail_lognormal",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="is_fraud", keyword_matches=["is_fraud"], is_binary=True),
    features=ExpectedFeatureIssues(skew_transform_columns=["transaction_amount"]),
    planted_issues=[
        PlantedIssue("skewed_distribution", "transaction_amount", "Log-normal → high skew"),
    ],
))

_m(DatasetManifest(
    name="impossible_values",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    planted_issues=[
        PlantedIssue("impossible_values", "age", "20 rows with negative ages"),
    ],
))

# --- IMBALANCED DATASETS ---

_m(DatasetManifest(
    name="mild_imbalance_80_20",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    health=ExpectedHealth(sparse_target=False),
))

_m(DatasetManifest(
    name="severe_imbalance_99_1",
    n_rows=2000, n_cols=4,
    target=ExpectedTarget(top_candidate="is_fraud", keyword_matches=["is_fraud"], is_binary=True),
    health=ExpectedHealth(sparse_target=True, extreme_sparse=True),
    planted_issues=[
        PlantedIssue("class_imbalance", "is_fraud", "1% minority → sparse_target + extreme"),
    ],
))

_m(DatasetManifest(
    name="extreme_imbalance_999_1",
    n_rows=5000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    health=ExpectedHealth(sparse_target=True, extreme_sparse=True),
    planted_issues=[
        PlantedIssue("class_imbalance", "target", "0.1% minority → anomaly detection framing"),
    ],
))

# --- DUPLICATE / LEAKAGE DATASETS ---

_m(DatasetManifest(
    name="exact_duplicates_10pct",
    n_rows=1000, n_cols=4,  # 900 unique + 100 dups
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    planted_issues=[
        PlantedIssue("duplicates", None, "~10% exact duplicate rows"),
    ],
))

_m(DatasetManifest(
    name="target_leakage_perfect",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_regression=True),
    leakage_columns=["feat_leaked"],
    planted_issues=[
        PlantedIssue("target_leakage", "feat_leaked", "Correlation > 0.99 with target"),
    ],
))

_m(DatasetManifest(
    name="identifier_leakage",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="is_fraud", keyword_matches=["is_fraud"], is_binary=True),
    features=ExpectedFeatureIssues(drop_identifier_columns=["user_id", "transaction_id"]),
    planted_issues=[
        PlantedIssue("identifier_column", "user_id", "100% unique text → drop_identifier"),
        PlantedIssue("identifier_column", "transaction_id", "100% unique text → drop_identifier"),
    ],
))

# --- MIXED TYPE DATASETS ---

_m(DatasetManifest(
    name="all_numeric",
    n_rows=500, n_cols=8,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
))

_m(DatasetManifest(
    name="all_categorical",
    n_rows=500, n_cols=5,
    target=ExpectedTarget(top_candidate="label", keyword_matches=["label"], is_binary=True),
))

_m(DatasetManifest(
    name="mixed_types_full",
    n_rows=1000, n_cols=6,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    features=ExpectedFeatureIssues(datetime_decompose_columns=["date"]),
))

_m(DatasetManifest(
    name="high_cardinality_cat",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    features=ExpectedFeatureIssues(high_cardinality_columns=["city"]),
    planted_issues=[
        PlantedIssue("high_cardinality", "city", "250 unique values → target/frequency encoding"),
    ],
))

_m(DatasetManifest(
    name="skewed_features",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    features=ExpectedFeatureIssues(
        skew_transform_columns=["right_skewed", "very_right_skewed", "mild_skewed"]
    ),
    planted_issues=[
        PlantedIssue("skewed_distribution", "right_skewed", "|skew| > 1.0 → transform"),
        PlantedIssue("skewed_distribution", "very_right_skewed", "|skew| >> 2 → transform"),
        PlantedIssue("skewed_distribution", "mild_skewed", "|skew| ~2 → transform"),
    ],
))

# --- EDGE CASES ---

_m(DatasetManifest(
    name="single_row",
    n_rows=1, n_cols=3,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"]),
))

_m(DatasetManifest(
    name="wide_200_cols",
    n_rows=200, n_cols=200,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
))

_m(DatasetManifest(
    name="binary_keyword_target",
    n_rows=1000, n_cols=4,
    target=ExpectedTarget(top_candidate="is_fraud", keyword_matches=["is_fraud"], is_binary=True),
))

_m(DatasetManifest(
    name="no_obvious_target",
    n_rows=500, n_cols=4,
    target=ExpectedTarget(top_candidate=None, keyword_matches=[]),
))

_m(DatasetManifest(
    name="multi_target_candidates",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(
        top_candidate="is_fraud",
        keyword_matches=["target", "label", "is_fraud"],
        is_binary=True,
    ),
))

# --- DOMAIN-SPECIFIC ---

_m(DatasetManifest(
    name="fraud_detection_full",
    n_rows=2000, n_cols=6,
    target=ExpectedTarget(top_candidate="is_fraud", keyword_matches=["is_fraud"], is_binary=True),
    health=ExpectedHealth(sparse_target=True),
    columns_with_nulls=["customer_age"],
    features=ExpectedFeatureIssues(skew_transform_columns=["transaction_amount", "distance_from_home"]),
    planted_issues=[
        PlantedIssue("class_imbalance", "is_fraud", "2% fraud → sparse_target"),
        PlantedIssue("missing_values", "customer_age", "~8% null"),
        PlantedIssue("skewed_distribution", "transaction_amount", "Log-normal heavy tail"),
    ],
))

_m(DatasetManifest(
    name="datetime_features",
    n_rows=1000, n_cols=5,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"], is_binary=True),
    features=ExpectedFeatureIssues(datetime_decompose_columns=["order_date", "ship_date"]),
    planted_issues=[
        PlantedIssue("datetime_decomposition", "order_date", "Datetime → needs decomposition"),
        PlantedIssue("datetime_decomposition", "ship_date", "Datetime → needs decomposition"),
    ],
))

_m(DatasetManifest(
    name="single_class_target",
    n_rows=500, n_cols=3,
    target=ExpectedTarget(top_candidate="target", keyword_matches=["target"]),
    health=ExpectedHealth(single_class=True),
    planted_issues=[
        PlantedIssue("single_class", "target", "Only 1 unique value → single_class flag"),
    ],
))
