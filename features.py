
import pandas as pd
import numpy as np

# Observation cutoff date
CUTOFF_DATE = pd.Timestamp("2026-03-31")

# Numerical features used in Part B
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical features used in Part B
CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# All 16 model features
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_recharge_features(recharges):
    """
    Calculate each subscriber's successful and failed recharge
    counts and the number of days since their last successful
    recharge, using the observation cutoff date.
    """

    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Count successful and failed recharges
    recharge_counts = (
        recharges[
            recharges["status"].isin(["success", "failed"])
        ]
        .groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure both columns exist
    for status in ["success", "failed"]:
        if status not in recharge_counts.columns:
            recharge_counts[status] = 0

    # Rename columns
    recharge_counts = recharge_counts.rename(
        columns={
            "success": "n_success_6m",
            "failed": "n_failed_6m"
        }
    )

    # Find last successful recharge
    last_success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate recency
    recency = (
        CUTOFF_DATE - last_success
    ).dt.days

    recency = recency.rename("recency_days")

    # Combine recharge counts and recency
    recharge_features = recharge_counts.join(recency)

    return recharge_features


def build_model_table(subscribers, recharge_features):
    """
    Merge subscriber information with the engineered recharge
    features and replace missing recharge counts with zero.
    """

    model_df = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    # Missing recharge counts become zero
    model_df[
        ["n_success_6m", "n_failed_6m"]
    ] = model_df[
        ["n_success_6m", "n_failed_6m"]
    ].fillna(0)

    return model_df


def build_model_features(model_df):
    """
    Select the 16 model features, convert None values to NumPy
    NaN, and replace missing recharge counts with zero.
    """

    # Select exactly the 16 model features
    X = model_df[FEATURE_COLUMNS].copy()

    # Convert None values to NumPy NaN
    X = X.replace({None: np.nan})

    # Missing recharge counts become zero
    X[["n_success_6m", "n_failed_6m"]] = (
        X[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    return X
