import pandas as pd
import numpy as np
from features import (
    build_recharge_features,
    build_model_table,
    build_model_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
# Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
# Display shapes
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
# Display column names
print("\nSubscriber columns:")
print(subscribers.columns.tolist())
print("\nRecharge columns:")
print(recharges.columns.tolist())
# Check recharge status values
print("\nRecharge status counts:")
print(recharges["status"].value_counts(dropna=False))
# Check recharge date range
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)
print("\nEarliest recharge:", recharges["recharge_date"].min())
print("Latest recharge:", recharges["recharge_date"].max())
# Display first five recharge records
print("\nRecharge sample:")
print(recharges.head())
# Observation date
# Build recharge features using shared functions
recharge_features = build_recharge_features(recharges)

# Combine subscriber and recharge features
model_df = build_model_table(
    subscribers,
    recharge_features
)

print("\nFinal modelling table shape:", model_df.shape)

print("\nRecharge features:")
print(model_df[
    ["subscriber_id", "n_success_6m",
     "n_failed_6m", "recency_days"]
].head(10))

print("\nMissing recency values:", model_df["recency_days"].isna().sum())


# Subscribers with no recharge rows get zero counts
model_df[["n_success_6m", "n_failed_6m"]] = (
    model_df[["n_success_6m", "n_failed_6m"]].fillna(0)
)
print("\nFinal modelling table shape:", model_df.shape)
print("\nRecharge features:")
print(model_df[
    ["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
].head(10))
print("\nMissing recency values:", model_df["recency_days"].isna().sum())
# Target column
y = model_df["churned"]
# Remove target and leakage columns from features
X = build_model_features(model_df)
print("Features shape:", X.shape)
print("Target shape:", y.shape)
from sklearn.model_selection import train_test_split
# First split: 80% remaining data and 20% test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
# Second split: 75% training and 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)
# Display dataset sizes
print("Training:", X_train.shape, "Churners:", y_train.sum())
print("Validation:", X_val.shape, "Churners:", y_val.sum())
print("Test:", X_test.shape, "Churners:", y_test.sum())
print(model_df[
    ["closure_request_logged", "next_cycle_recharge_inr", "churned"]
].head(10))
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
numeric_features = NUMERIC_FEATURES
categorical_features = CATEGORICAL_FEATURES
# Dataset without leakage
X_train_clean = X_train.copy()
X_val_clean = X_val.copy()
# Dataset with leakage
X_train_leaky = X_train.copy()
X_val_leaky = X_val.copy()
# Add the two leakage columns
leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]
X_train_leaky[leakage_columns] = model_df.loc[
    X_train.index, leakage_columns
]
X_val_leaky[leakage_columns] = model_df.loc[
    X_val.index, leakage_columns
]
def create_preprocessor(numeric_cols, categorical_cols):
    """
    Create a preprocessing pipeline for numerical and categorical
    features. Numerical values are imputed with the median and
    scaled, while categorical values are imputed with the most
    frequent value and one-hot encoded.
    """
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    return preprocessor
preprocessor_clean = create_preprocessor(
    numeric_features,
    categorical_features
)
rf_clean = Pipeline([
    ("preprocessor", preprocessor_clean),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])
rf_clean.fit(X_train_clean, y_train)
clean_predictions = rf_clean.predict(X_val_clean)
clean_accuracy = accuracy_score(y_val, clean_predictions)
clean_f1 = f1_score(y_val, clean_predictions)
numeric_leaky = numeric_features + [
    "next_cycle_recharge_inr"
]
categorical_leaky = categorical_features + [
    "closure_request_logged"
]
preprocessor_leaky = create_preprocessor(
    numeric_leaky,
    categorical_leaky
)
rf_leaky = Pipeline([
    ("preprocessor", preprocessor_leaky),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])
rf_leaky.fit(X_train_leaky, y_train)
leaky_predictions = rf_leaky.predict(X_val_leaky)
leaky_accuracy = accuracy_score(y_val, leaky_predictions)
leaky_f1 = f1_score(y_val, leaky_predictions)
print("\nWITHOUT DATA LEAKAGE")
print("Accuracy:", round(clean_accuracy, 3))
print("Churn F1:", round(clean_f1, 3))
print("\nWITH DATA LEAKAGE")
print("Accuracy:", round(leaky_accuracy, 3))
print("Churn F1:", round(leaky_f1, 3))
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
# Combine both transformers
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])
# Fit preprocessing using training rows only
X_train_transformed = preprocessor.fit_transform(X_train)
# Transform validation and test data
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)
print("Test transformed shape:", X_test_transformed.shape)
print(
    "Missing values after transformation:",
    np.isnan(X_train_transformed).sum()
)
# Get the names of all transformed features
feature_names = preprocessor.get_feature_names_out()
print("Total features:", len(feature_names))
# Get the median age learned by the numeric imputer
age_median = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[1]
print("Median age:", age_median)
# Get the mean tenure learned by the scaler
tenure_mean = preprocessor.named_transformers_["num"].named_steps["scaler"].mean_[0]
print("Training tenure mean:", tenure_mean)
# Compare with the mean from the full dataset
full_tenure_mean = model_df["tenure_months"].mean()
print("Full dataset tenure mean:", full_tenure_mean)
#Bae Model
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
# Create the baseline model
baseline = DummyClassifier(strategy="most_frequent")
# Train using training data
baseline.fit(X_train, y_train)
# Predict validation data
baseline_predictions = baseline.predict(X_val)
# Evaluate
print("Accuracy:", accuracy_score(y_val, baseline_predictions))
print("Churn F1:", f1_score(y_val, baseline_predictions))
#Logistic regression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_val)
print("Accuracy:", accuracy_score(y_val, lr_predictions))
print("Precision:", precision_score(y_val, lr_predictions))
print("Recall:", recall_score(y_val, lr_predictions))
print("F1:", f1_score(y_val, lr_predictions))
#Decision Tree
from sklearn.tree import DecisionTreeClassifier
dt_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])
dt_model.fit(X_train, y_train)
dt_train_predictions = dt_model.predict(X_train)
dt_val_predictions = dt_model.predict(X_val)
print("Training Accuracy:", accuracy_score(y_train, dt_train_predictions))
print("Validation Accuracy:", accuracy_score(y_val, dt_val_predictions))
print("Training F1:", f1_score(y_train, dt_train_predictions))
print("Validation F1:", f1_score(y_val, dt_val_predictions))
#Random Forest
from sklearn.ensemble import RandomForestClassifier
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])
rf_model.fit(X_train, y_train)
rf_train_predictions = rf_model.predict(X_train)
rf_val_predictions = rf_model.predict(X_val)
print("Training Accuracy:", accuracy_score(y_train, rf_train_predictions))
print("Validation Accuracy:", accuracy_score(y_val, rf_val_predictions))
print("Training F1:", f1_score(y_train, rf_train_predictions))
print("Validation F1:", f1_score(y_val, rf_val_predictions))
#Max depth parameter tuning
for depth in range(1, 11):
    dt = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])
    dt.fit(X_train, y_train)
    train_pred = dt.predict(X_train)
    val_pred = dt.predict(X_val)
    train_f1 = f1_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred)
    print(
        f"Depth: {depth:2d} | "
        f"Training F1: {train_f1:.3f} | "
        f"Validation F1: {val_f1:.3f}"
    )
#Logistic regression patrameter tuning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
# Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])
# Values of C to test
lr_param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}
# Grid search
lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)
# Train using training data only
lr_grid.fit(X_train, y_train)
print("Best parameters:", lr_grid.best_params_)
print("Best CV F1:", lr_grid.best_score_)
#Random forest parameter tuning
from sklearn.model_selection import GridSearchCV, ParameterGrid
# Random Forest pipeline
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])
# Exact parameter grid from your assignment
rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}
# Count combinations
n_combinations = len(list(ParameterGrid(rf_param_grid)))
print("Number of combinations:", n_combinations)
print("Number of model fits:", n_combinations * 5)
# Grid search
rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)
# Fit using training data only
rf_grid.fit(X_train, y_train)
# Get standard deviation for the best combination
best_index = rf_grid.best_index_
rf_std = rf_grid.cv_results_["std_test_score"][best_index]
print("Best parameters:", rf_grid.best_params_)
print("Best mean CV F1:", rf_grid.best_score_)
print("Best CV F1 standard deviation:", rf_std)
lr_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
print("Logistic Regression best parameters:", lr_grid.best_params_)
print("Logistic Regression mean CV F1:", lr_grid.best_score_)
print("Logistic Regression CV F1 standard deviation:", lr_std)
# Get the best tuned models
best_lr = lr_grid.best_estimator_
best_rf = rf_grid.best_estimator_
# Predict churn probabilities
lr_val_probs = best_lr.predict_proba(X_val)[:, 1]
rf_val_probs = best_rf.predict_proba(X_val)[:, 1]
print("Logistic Regression probabilities:", lr_val_probs[:10])
print("Random Forest probabilities:", rf_val_probs[:10])
print("LR probability count:", len(lr_val_probs))
print("RF probability count:", len(rf_val_probs))
from sklearn.metrics import confusion_matrix
def evaluate_threshold(y_true, probabilities, threshold):
    """
    Evaluate model predictions at a given probability threshold.
    Calculate the confusion matrix, precision, recall, F1-score,
    and business cost based on false negatives and false positives.
    """

    # Convert probabilities into 0 or 1 predictions
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    # Calculate metrics
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)

    # Calculate business cost
    cost = (fn * 1200) + (fp * 300)

    return {
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost": cost
    }
thresholds = np.arange(0.10, 0.91, 0.05)
lr_results = []
rf_results = []
# Test Logistic Regression
for threshold in thresholds:
    result = evaluate_threshold(
        y_val, lr_val_probs, threshold
    )
    lr_results.append(result)
# Test Random Forest
for threshold in thresholds:
    result = evaluate_threshold(
        y_val, rf_val_probs, threshold
    )
    rf_results.append(result)
# Convert results into DataFrames
lr_results_df = pd.DataFrame(lr_results)
rf_results_df = pd.DataFrame(rf_results)
print("LOGISTIC REGRESSION")
print(lr_results_df.round(3).to_string(index=False))
print("\nRANDOM FOREST")
print(rf_results_df.round(3).to_string(index=False))
## Policy 1: Never offer anyone a deal
no_action_predictions = np.zeros(len(y_val), dtype=int)

# Policy 2: Offer everyone a deal
offer_everyone_predictions = np.ones(len(y_val), dtype=int)
#Compare against simple business policies
def calculate_policy_cost(y_true, predictions):
    """
    Calculate the business cost of a retention policy using
    false negative and false positive predictions.
    A false negative costs ₹1200 and a false positive costs ₹300.
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = (fn * 1200) + (fp * 300)

    return cost

no_action_cost = calculate_policy_cost(
    y_val, no_action_predictions
)

offer_everyone_cost = calculate_policy_cost(
    y_val, offer_everyone_predictions
)

print("No action cost:", no_action_cost)
print("Offer everybody cost:", offer_everyone_cost)
print("Best Random Forest cost:", 53100)
# Select the model and threshold chosen using validation data
selected_model = best_rf
selected_threshold = 0.30
# Predict churn probabilities on the test set
test_probs = selected_model.predict_proba(X_test)[:, 1]
# Convert probabilities into predictions
test_predictions = (test_probs >= selected_threshold).astype(int)
# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()
# Calculate evaluation metrics
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)
# Calculate business cost
test_cost = (fn * 1200) + (fp * 300)
print("Test Confusion Matrix")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)
print("\nTest Metrics")
print("Precision:", round(test_precision, 3))
print("Recall:", round(test_recall, 3))
print("F1-score:", round(test_f1, 3))
print("Business Cost: ₹", test_cost)
# Get feature importance values from the trained Random Forest
rf_importances = best_rf.named_steps["model"].feature_importances_
# Get the corresponding feature names
feature_names = best_rf.named_steps["preprocessor"].get_feature_names_out()

# Create a DataFrame
rf_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_importances
})

# Sort from highest to lowest importance
rf_importance_df = rf_importance_df.sort_values(
    by="importance", ascending=False
)
# Display the top 5 features
print(rf_importance_df.head(5))
# Get feature names from the fitted Logistic Regression pipeline
lr_feature_names = best_lr.named_steps["preprocessor"].get_feature_names_out()
# Get Logistic Regression coefficients
lr_coefficients = best_lr.named_steps["model"].coef_[0]
# Create a DataFrame
lr_coef_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})
# Sort coefficients
lr_coef_df = lr_coef_df.sort_values(
    by="coefficient", ascending=True
)
print("Top 5 negative coefficients:")
print(lr_coef_df.head(5))
print("\nTop 5 positive coefficients:")
print(lr_coef_df.tail(5))
#saving model
import os
import joblib
# Create outputs folder if it does not exist
os.makedirs("outputs", exist_ok=True)
# Save the selected trained model
joblib.dump(best_rf, "outputs/churn_model.joblib")
print("Model saved successfully!")
# Reload the saved model
loaded_model = joblib.load("outputs/churn_model.joblib")
# Generate test probabilities using the reloaded model
loaded_test_probs = loaded_model.predict_proba(X_test)[:, 1]
# Apply the selected threshold
loaded_test_predictions = (
    loaded_test_probs >= selected_threshold
).astype(int)
# Compare original and reloaded predictions
print(
    "Predictions identical:",
    np.array_equal(test_predictions, loaded_test_predictions)
)
# Create the test scores DataFrame
test_scores = pd.DataFrame({
    "subscriber_id": model_df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": loaded_test_probs,
    "churned": y_test.values
})
# Save to CSV
test_scores.to_csv("outputs/test_scores.csv", index=False)
# Verify the file
print(test_scores.shape)
print(test_scores.head())
print("\nFile saved successfully!")