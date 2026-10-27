"""
Generate the bundled demo dataset `api/sample_data/churn.csv`.

Seeded so the committed CSV is reproducible. The data is shaped to exercise the
EDA tools: a unique id, dates, low/high-cardinality categoricals, a skewed
spend column with a few extreme outliers, nulls at two rates, a constant
column, and a rare (~8%) binary target correlated with a few features.

Run from the repo root: `python scripts/make_sample_dataset.py`
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 5_000
OUT_PATH = Path(__file__).resolve().parent.parent / "api" / "sample_data" / "churn.csv"


def make_sample(n: int = N_ROWS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    signup = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1460, n), unit="D")
    tenure = np.clip(((pd.Timestamp("2025-01-01") - signup).days / 30).astype(int)
                     + rng.integers(-2, 3, n), 0, None)

    spend = rng.lognormal(mean=4.0, sigma=0.6, size=n).round(2)
    outliers = rng.choice(n, size=5, replace=False)
    spend[outliers] = rng.uniform(8_000, 15_000, size=5).round(2)

    tickets = rng.poisson(1.5, n)
    satisfaction = rng.integers(1, 6, n)

    last_login = rng.integers(0, 90, n).astype(float)
    last_login[rng.random(n) < 0.12] = np.nan

    discount = np.array([f"PROMO{i:02d}" for i in rng.integers(0, 25, n)], dtype=object)
    discount[rng.random(n) < 0.70] = None

    # Logistic churn model: more tickets / lower tenure / lower satisfaction -> more churn.
    logit = -2.85 + 0.45 * tickets - 0.02 * tenure - 0.35 * (satisfaction - 3)
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    countries = np.array([f"C{i:02d}" for i in range(40)])
    return pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(1, n + 1)],
        "signup_date": signup.strftime("%Y-%m-%d"),
        "plan": rng.choice(["free", "basic", "pro", "enterprise"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "region": rng.choice(["AMER", "EU", "APAC", "LATAM", "MEA", "ANZ"], n),
        "monthly_spend": spend,
        "tenure_months": tenure,
        "support_tickets": tickets,
        "last_login_days": pd.array(last_login, dtype="Int64"),
        "discount_code": discount,
        "satisfaction_score": satisfaction,
        "referrals": rng.poisson(0.6, n),
        "staff_account": 0,
        "country_code": rng.choice(countries, n),
        "churned": churned,
    })


if __name__ == "__main__":
    df = make_sample()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH} ({len(df)} rows, churn rate {df['churned'].mean():.1%})")
