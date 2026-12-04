import pandas as pd
import os
df_recharges = pd.read_csv("data/raw/recharges.csv")
df_subscribers = pd.read_csv("data/clean/subscribers.csv")
df_plans = pd.read_csv("data/raw/plans.csv")
print("Original Recharge Dataset Shape:", df_recharges.shape)
# Step 1: Remove exact duplicate rows
original_recharge_rows = len(df_recharges)
df_recharges = df_recharges.drop_duplicates()
duplicate_rows_removed = original_recharge_rows - len(df_recharges)
print("\nDuplicate Rows Removed:", duplicate_rows_removed)
print("Remaining Rows:", len(df_recharges))
# Step 2: Remove rows with unknown subscriber IDs
original_rows_after_duplicates = len(df_recharges)
df_recharges = df_recharges[#checking for unknown subscriber IDs
    df_recharges["subscriber_id"].isin(df_subscribers["subscriber_id"])
].copy()
unknown_subscriber_rows_removed = original_rows_after_duplicates - len(df_recharges)
print("\nUnknown Subscriber Rows Removed:", unknown_subscriber_rows_removed)
print("Remaining Rows:", len(df_recharges))
# Step 3: Convert recharge amounts to numeric values
df_recharges["amount_inr"] = pd.to_numeric(
    df_recharges["amount_inr"],
    errors="coerce"
)
# Identify invalid recharge amounts
invalid_amount_values = df_recharges["amount_inr"].isna()
invalid_amount_count = invalid_amount_values.sum()
# Get monthly recharge amounts for each subscriber
subscriber_recharge_amounts = df_subscribers.set_index(
    "subscriber_id"#as index for lookup
)["monthly_recharge_inr"]
# Rebuild invalid amounts using monthly recharge amounts
df_recharges.loc[invalid_amount_values, "amount_inr"] = (#select and update the invalid_amount_values column
    df_recharges.loc[invalid_amount_values, "subscriber_id"]#find the subscriber id contains the  invalid amount vals 
    .map(subscriber_recharge_amounts)#find and match the value
)
print("\nInvalid Recharge Amounts Rebuilt:", invalid_amount_count)
# Step 4: Convert status values to lowercase
df_recharges["status"] = df_recharges["status"].str.strip().str.lower()
print("\nRecharge Status Counts:",df_recharges["status"].value_counts())
# Step 5: Convert recharge dates into dates
df_recharges["recharge_date"] = pd.to_datetime(
    df_recharges["recharge_date"],
    errors="coerce"
)
print("\nMissing Recharge Dates:", df_recharges["recharge_date"].isna().sum())
# Step 6: Total successful recharge amount
successful_recharge_amount = df_recharges.loc[
    df_recharges["status"] == "success",
    "amount_inr"#find the amounts where status=success
].sum()
print("\nTotal Successful Recharge Amount:", successful_recharge_amount)
# Step 7: Save cleaned datasets
os.makedirs("data/clean", exist_ok=True)
df_recharges.to_csv("data/clean/recharges.csv", index=False)
df_plans.to_csv("data/clean/plans.csv", index=False)
print("\nFinal Recharge Dataset Shape:", df_recharges.shape)
print("Cleaned Recharges Dataset Saved Successfully!")
print("Plans Dataset Copied Successfully!")
