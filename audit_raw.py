
import pandas as pd
df_subscribers = pd.read_csv("data/raw/subscribers.csv")
df_recharges = pd.read_csv("data/raw/recharges.csv")
def audit_dataset(dataset, dataset_name):
    """
    Audit a dataset by displaying its shape, column data types,
    and missing value counts and percentages.
    """
    print(f"\n{dataset_name}")
    print("\nDataset Shape:",dataset.shape)
    print("\nColumn Data Types:",dataset.dtypes)
    missing_value_count = dataset.isna().sum()
    missing_value_percentage = (missing_value_count / len(dataset)) * 100
    missing_value_report = pd.DataFrame({
        "Missing Count": missing_value_count,
        "Missing Percentage": missing_value_percentage
    })
    print("\nMissing Value Report:",missing_value_report.to_string())
audit_dataset(df_subscribers, "SUBSCRIBERS DATASET")
audit_dataset(df_recharges, "RECHARGES DATASET")
print("\nSUBSCRIBER DATA QUALITY CHECKS")
print("Total Rows:", len(df_subscribers))
print("Exact Duplicate Rows:", df_subscribers.duplicated().sum())
print("Distinct Subscriber IDs:", df_subscribers["subscriber_id"].nunique())
print("Missing Age Values:", df_subscribers["age"].isna().sum())
numeric_age_values = pd.to_numeric(df_subscribers["age"], errors="coerce")
invalid_age_count = (
    (numeric_age_values < 10) |
    (numeric_age_values > 100)
).sum()
print("Age Values Outside 10-100:", invalid_age_count)
print("Missing Payment Modes:", df_subscribers["payment_mode"].isna().sum())
print("Distinct Raw City Spellings:", df_subscribers["city"].nunique())
print("Distinct Raw Auto-Renew Spellings:", df_subscribers["auto_renew"].nunique())
print("Missing Next-Cycle Recharge Values:", df_subscribers["next_cycle_recharge_inr"].isna().sum())
print("\nRECHARGE DATA QUALITY CHECKS")
print("Total Rows:", len(df_recharges))
print("Exact Duplicate Rows:", df_recharges.duplicated().sum())
print("Distinct Recharge IDs:", df_recharges["recharge_id"].nunique())
recharge_amount_text = df_recharges["amount_inr"].astype("string").str.strip()
numeric_recharge_amounts = pd.to_numeric(
    recharge_amount_text,
    errors="coerce"
)
invalid_recharge_amounts = (
    recharge_amount_text.notna()
    & recharge_amount_text.ne("")
    & numeric_recharge_amounts.isna()
)
invalid_recharge_amount_count = invalid_recharge_amounts.sum()
print("Amounts That Are Not Plain Numbers:", invalid_recharge_amount_count)
print("Distinct Raw Status Spellings:", df_recharges["status"].nunique())
unknown_subscriber_rows = ~df_recharges["subscriber_id"].isin(
    df_subscribers["subscriber_id"]
)
print("Rows With Unknown Subscriber IDs:", unknown_subscriber_rows.sum())

