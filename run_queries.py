import pandas as pd
import sqlite3
# Read cleaned CSV files
df = pd.read_csv("data/clean/subscribers.csv")
df_recharges = pd.read_csv("data/clean/recharges.csv")
df_plans = pd.read_csv("data/clean/plans.csv")
def sql(query):
    """
    Execute a SQL query using the connected SQLite database
    and return the query results as a pandas DataFrame.
    """
    return pd.read_sql_query(query, conn)
conn = sqlite3.connect("data/tataplay.db")
query = """
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS total_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
"""
result = sql(query)
print(result)
# Verify Premium plan revenue using pandas
premium = df_recharges[
    (df_recharges["status"] == "success")
]
premium = premium.merge(df, on="subscriber_id")
premium = premium.merge(df_plans, on="plan_id")
premium_data = premium[premium["plan_name"] == "Premium"]
print("\nPandas Verification:")
print("Total Revenue:", premium_data["amount_inr"].sum())
print("Average Recharge:", premium_data["amount_inr"].mean())
print("Unique Subscribers:", premium_data["subscriber_id"].nunique())
#query2
query2 = """
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;
"""
result2 = sql(query2)
print("\nQ2 - Subscribers who never successfully recharged:")
print(result2)
print("\nTotal Subscribers:", len(result2))
print("Subscribers with zero tenure:", (result2["tenure_months"] == 0).sum())
#query 3 
query3 = """
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total,
    RANK() OVER (
        PARTITION BY city ORDER BY total DESC
    ) AS rank_position,
    DENSE_RANK() OVER (
        PARTITION BY city ORDER BY total DESC
    ) AS dense_rank_position,
    ROW_NUMBER() OVER (
        PARTITION BY city ORDER BY total DESC, subscriber_id
    ) AS row_position
FROM subscriber_totals;
"""
result3 = sql(query3)
print("\nQ3 - Subscriber rankings:")
print(result3.head())
print("\nKolkata - First four subscribers:")
print(result3[result3["city"] == "Kolkata"].head(4))
print("\nQ3 - Number of top spenders in each city:")
print(result3[result3["rank_position"] == 1].groupby("city").size())
#query 4
query4 = """
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success'
ORDER BY recharge_date, recharge_id;
"""
result4 = sql(query4)
print("\nQ4 - Running total for TP00010:")
print(result4)