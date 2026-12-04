import pandas as pd
import os
df = pd.read_csv("data/raw/subscribers.csv")
print("Original Dataset Shape:", df.shape)
# Remove exact duplicate rows
df = df.drop_duplicates()
print("\nAfter Removing Duplicates:", df.shape)
print("Remaining Duplicate Rows:", df.duplicated().sum())
# Standardise city names
df["city"] = df["city"].str.strip().str.lower().map({
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
})
print("\nCity names:",df["city"].value_counts())
# Standardise auto-renew values
df["auto_renew"] = df["auto_renew"].str.strip().str.lower().map({
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
})
print("\nAuto-Renew Counts:",df["auto_renew"].value_counts())
# Convert age to numeric values
df["age"] = pd.to_numeric(df["age"], errors="coerce")
# Replace invalid ages with missing values
invalid_age_values = (df["age"] < 10) | (df["age"] > 100)
invalid_age_count = invalid_age_values.sum()
df.loc[invalid_age_values, "age"] = pd.NA #Select rows where the condition is True
print("\nInvalid Age Values Changed to Missing:", invalid_age_count)
# Check cleaned dataset
print("\nFinal Dataset Shape:", df.shape)
print("Remaining Duplicate Rows:", df.duplicated().sum())
print("Missing Age Values:", df["age"].isna().sum())
print("Missing Payment Modes:", df["payment_mode"].isna().sum())
print("Missing Next-Cycle Recharge Values:", df["next_cycle_recharge_inr"].isna().sum())
print("\nFinal City Counts:",df["city"].value_counts())
print("\nFinal Auto-Renew Counts:",df["auto_renew"].value_counts())
# Checking for unmapped values
if df["city"].isna().any():
    raise ValueError("Some city values were not mapped.")
if df["auto_renew"].isna().any():
    raise ValueError("Some auto-renew values were not mapped.")
# Save cleaned subscribers dataset
os.makedirs("data/clean", exist_ok=True)
df.to_csv("data/clean/subscribers.csv", index=False)
print("\nCleaned subscribers dataset saved successfully!")
