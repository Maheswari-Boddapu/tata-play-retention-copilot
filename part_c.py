import pandas as pd
import numpy as np
# Load Part A and Part B outputs
subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
print("Subscribers shape:", subscribers.shape)
print("Test scores shape:", test_scores.shape)
print("\nSubscriber columns:")
print(subscribers.columns.tolist())
print("\nTest scores preview:")
print(test_scores.head())
from sklearn.preprocessing import StandardScaler
# Select the three clustering features
cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]
X_cluster = subscribers[cluster_features]
# Create the scaler
cluster_scaler = StandardScaler()
# Standardise the features
X_scaled = cluster_scaler.fit_transform(X_cluster)
print("Original shape:", X_cluster.shape)
print("Scaled shape:", X_scaled.shape)
print("\nFirst 5 scaled rows:")
print(X_scaled[:5])
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
results = []
for k in range(2, 9):

    # Create K-means model
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    # Fit the model
    labels = kmeans.fit_predict(X_scaled)

    # Calculate inertia
    inertia = kmeans.inertia_

    # Calculate silhouette score
    silhouette = silhouette_score(X_scaled, labels)

    # Store results
    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })
# Convert results into a DataFrame
kmeans_results = pd.DataFrame(results)
print(kmeans_results.round(3))
"""import matplotlib.pyplot as plt
plt.figure(figsize=(7, 4))
plt.plot(
    kmeans_results["K"],
    kmeans_results["Inertia"],
    marker="o"
)
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("K-means Elbow Method")
plt.xticks(range(2, 9))
plt.grid(True)
plt.show()
plt.figure(figsize=(7, 4))
plt.plot(
    kmeans_results["K"],
    kmeans_results["Silhouette"],
    marker="o"
)
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores")
plt.xticks(range(2, 9))
plt.grid(True)
plt.show()"""
final_k = 4
kmeans = KMeans(
    n_clusters=final_k,
    n_init=10,
    random_state=42
)
cluster_labels = kmeans.fit_predict(X_scaled)
print("Selected K:", final_k)
print("Cluster labels:", np.unique(cluster_labels))
print("Centroid shape:", kmeans.cluster_centers_.shape)
# Add cluster labels to subscriber data
subscribers["segment_id"] = cluster_labels
# Calculate segment profiles
segment_profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()
# Convert churn rate into percentage
segment_profile["churn_rate"] = (
    segment_profile["churn_rate"] * 100
)
print(segment_profile.round(2))
segment_names = {
    0: "Casual Value Users",
    1: "Loyal Regular Viewers",
    2: "Premium Engaged Users",
    3: "At-Risk New Subscribers"
}

subscribers["segment_name"] = subscribers["segment_id"].map(
    segment_names
)

print(
    subscribers[
        ["subscriber_id", "segment_id", "segment_name"]
    ].head()
)
from scipy.spatial.distance import euclidean

# New subscriber details
new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})
# Scale using the existing fitted scaler
new_scaled = cluster_scaler.transform(new_subscriber)
# Calculate distance to each centroid
distances = []
for i, centroid in enumerate(kmeans.cluster_centers_):
    distance = euclidean(new_scaled[0], centroid)
    distances.append(distance)

    print(f"Cluster {i}: Distance = {distance:.4f}")
# Find nearest centroid manually
nearest_cluster = np.argmin(distances)
# Predict using KMeans
predicted_cluster = kmeans.predict(new_scaled)[0]
print("\nNearest cluster by hand:", nearest_cluster)
print("KMeans prediction:", predicted_cluster)
print("Segment name:", segment_names[nearest_cluster])
# Select the required columns
segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]
# Save the file
segments_output.to_csv(
    "outputs/segments.csv",
    index=False
)
print("Shape:", segments_output.shape)
print(segments_output.head())
print("\nSegments file saved successfully!")
correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]
correlation_matrix = subscribers[correlation_features].corr()
print(correlation_matrix.round(3))
for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                correlation_features[i],
                "and",
                correlation_features[j],
                "=", round(correlation, 3)
            )
from sklearn.model_selection import train_test_split
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]
target = "next_cycle_recharge_inr"
# Keep only subscribers who did not churn
spend_data = subscribers[subscribers["churned"] == 0].copy()
# Separate input features and target
X_spend = spend_data[spend_features]
y_spend = spend_data[target]
print("Dataset shape:", spend_data.shape)
print("Input shape:", X_spend.shape)
print("Target shape:", y_spend.shape)
print("Missing values:", X_spend.isna().sum().sum() + y_spend.isna().sum())
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
# Linear Regression pipeline
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
# Ridge Regression pipeline
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])
# Lasso Regression pipeline
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])
print("All three pipelines created successfully.")
from sklearn.model_selection import GridSearchCV
# Alpha values to test
alpha_grid = {
    "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
}
# Tune Ridge
ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)
ridge_grid.fit(X_train, y_train)
# Tune Lasso
lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)
lasso_grid.fit(X_train, y_train)
print("Best Ridge alpha:", ridge_grid.best_params_)
print("Best Ridge CV R2:", ridge_grid.best_score_)
print("Best Lasso alpha:", lasso_grid.best_params_)
print("Best Lasso CV R2:", lasso_grid.best_score_)
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
# Fit Linear Regression
lr_pipeline.fit(X_train, y_train)
# Get best tuned models
best_ridge = ridge_grid.best_estimator_
best_lasso = lasso_grid.best_estimator_
# Cross-validation R2 for Linear Regression
lr_cv_scores = cross_val_score(
    lr_pipeline, X_train, y_train,
    cv=5, scoring="r2"
)
# Store models
models = {
    "Linear Regression": lr_pipeline,
    "Ridge Regression": best_ridge,
    "Lasso Regression": best_lasso
}
results = []
for name, model in models.items():

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate metrics
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    # Cross-validation R2
    if name == "Linear Regression":
        cv_r2 = lr_cv_scores.mean()
    elif name == "Ridge Regression":
        cv_r2 = ridge_grid.best_score_
    else:
        cv_r2 = lasso_grid.best_score_

    results.append({
        "Model": name,
        "CV R2": cv_r2,
        "Test R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })
results_df = pd.DataFrame(results)
print(results_df.round(4))
# Get Lasso coefficients
lasso_coefficients = best_lasso.named_steps["model"].coef_
# Match coefficients with feature names
lasso_feature_results = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": lasso_coefficients
})
print(lasso_feature_results)
# Identify features with zero coefficients
zero_features = lasso_feature_results[
    np.isclose(lasso_feature_results["Coefficient"], 0, atol=1e-10)
]
print("\nFeatures with zero coefficients:")
print(zero_features["Feature"].tolist())
# Store coefficients from each experiment
lr_coefficients = []
ridge_coefficients = []
# Repeat experiment five times
for k in range(5):

    # Randomly select 80% of training data
    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    # Linear Regression
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr_model.fit(sample_X, sample_y)

    # Ridge Regression with alpha=30
    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(sample_X, sample_y)

    # Get hours_watched_per_week coefficient
    feature_index = spend_features.index("hours_watched_per_week")

    lr_coefficients.append(
        lr_model.named_steps["model"].coef_[feature_index]
    )

    ridge_coefficients.append(
        ridge_model.named_steps["model"].coef_[feature_index]
    )
# Calculate population standard deviation
lr_std = np.std(lr_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)
print("Linear Regression coefficients:", lr_coefficients)
print("Ridge Regression coefficients:", ridge_coefficients)
print("\nLinear Regression standard deviation:", lr_std)
print("Ridge Regression standard deviation:", ridge_std)
# Match the 480 test subscribers with their full subscriber records
test_subscribers = test_scores.merge(
    subscribers,
    on="subscriber_id",
    how="left"
)
print("Test subscribers shape:", test_subscribers.shape)
print(test_subscribers.columns.tolist())
test_subscribers = test_subscribers.rename(
    columns={"churned_x": "churned"}
)
print(test_subscribers[["subscriber_id", "churn_probability", "churned", "segment_name"]].head())
print("\nMissing values:")
print(test_subscribers[spend_features].isna().sum().sum())
# Select the seven input features
X_revenue = test_subscribers[spend_features]
# Predict next-cycle recharge
test_subscribers["predicted_next_recharge_inr"] = best_ridge.predict(
    X_revenue
)
print(test_subscribers[
    ["subscriber_id", "predicted_next_recharge_inr", "churned"]
].head())
print("\nNumber of predictions:", len(test_subscribers))
# Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"] *
    test_subscribers["predicted_next_recharge_inr"]
)
# Sort subscribers by revenue at risk (highest first)
retention_priority = test_subscribers.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
)
# Select the top 15 subscribers and required columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
].head(15)
print(retention_priority.round(2))
print(
    "Total revenue at risk (top 15): ₹",
    round(retention_priority["revenue_at_risk_inr"].sum(), 2)
)
print(
    "Number of actual churners in top 15:",
    retention_priority["churned"].sum()
)
# Save the top 15 retention priorities
retention_priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)
print("File saved successfully!")
# Verify the saved file
saved_priority = pd.read_csv(
    "outputs/retention_priority.csv"
)
print("Saved shape:", saved_priority.shape)
print(saved_priority.head())
segments_check = pd.read_csv("outputs/segments.csv")

print("Shape:", segments_check.shape)
print("Columns:", segments_check.columns.tolist())
print(segments_check.head())