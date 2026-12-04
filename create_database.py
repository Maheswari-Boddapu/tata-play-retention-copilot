
import pandas as pd
import sqlite3
import os
# Read cleaned CSV files
df_subscribers = pd.read_csv("data/clean/subscribers.csv")
df_recharges = pd.read_csv("data/clean/recharges.csv")
df_plans = pd.read_csv("data/clean/plans.csv")
# Create data folder if it does not exist
os.makedirs("data", exist_ok=True)
# Connect to SQLite database
conn = sqlite3.connect("data/tataplay.db")
# Store DataFrames as SQL tables
df_subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
df_recharges.to_sql("recharges", conn, if_exists="replace", index=False)
df_plans.to_sql("plans", conn, if_exists="replace", index=False)
# Function to execute SQL queries
def sql(query):
    """
    Execute a SQL query on the connected SQLite database
    and return the results as a pandas DataFrame.
    """
    return pd.read_sql_query(query, conn)
# Check available tables
result = sql("SELECT name FROM sqlite_master WHERE type='table'")
print("Tables in database:",result)
# Check number of rows in each table
for table in ["subscribers", "recharges", "plans"]:
    result = sql(f"SELECT COUNT(*) AS total_rows FROM {table}")
    print(f"\n{table}: {result.iloc[0, 0]} rows")
# Close database connection
conn.close()
print("\nDatabase created successfully!")

