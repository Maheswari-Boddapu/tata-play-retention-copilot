# Tata Play Subscriber Retention & Support Copilot

# 1. Overview

This project analyses Tata Play subscriber data to understand customer behaviour, predict subscriber churn, identify customer segments, classify support tickets, retrieve relevant policy information, and generate personalised retention recommendations.

The project combines:

- **Python and Pandas** for data cleaning and analysis.
- **SQL and SQLite** for database creation and business queries.
- **Machine Learning** for churn prediction, customer segmentation, and recharge prediction.
- **LangChain and Pydantic** for ticket classification and structured information extraction.
- **ChromaDB and ONNX MiniLM embeddings** for policy-based retrieval.
- **LLM integration** for support and retention assistance.

The final system produces churn predictions, customer segments, ticket classifications, policy-grounded answers, and retention briefs.

# 2. Reproduce

## 2.1 Project structure

```text
tata_play_capstone/
│
├── data/
│   │
│   ├── raw/
│   │   ├── few_shot_examples.csv
│   │   ├── plans.csv
│   │   ├── policy_eval.csv
│   │   ├── recharges.csv
│   │   ├── subscribers.csv
│   │   └── tickets.csv
│   │
│   ├── clean/
│   │   ├── plans.csv
│   │   ├── recharges.csv
│   │   └── subscribers.csv
│   │
│   ├── policies/
│   │   ├── cancellation_policy.txt
│   │   ├── plan_change_policy.txt
│   │   ├── recharge_and_refund_policy.txt
│   │   ├── retention_offers_policy.txt
│   │   └── technical_support_policy.txt
│   │
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── generate_data.py
├── audit_raw.py
├── clean_data.py
├── clean_recharges.py
├── create_database.py
├── run_queries.py
├── features.py
├── part_b.py
├── part_c.py
├── llm_client.py
├── mock_llm.py
├── part_d1.py
├── part_d2.py
├── part_d3.py
├── copilot.py
│
├── requirements.txt
├── project_structure.txt
├── README.md
└── .gitignore
```
## 2.2 Environment setup

Python 3.11.9 was used for this project.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The dependencies are recorded in `requirements.txt`.

## 2.3 Run the project

Run the scripts in the following order:

```powershell
python generate_data.py
python audit_raw.py
python clean_data.py
python clean_recharges.py
python create_database.py
python run_queries.py
python part_b.py
python part_c.py
python part_d1.py
python part_d2.py
python part_d3.py
python copilot.py
```

The generated datasets, cleaned datasets, SQLite database, trained model, and output files are saved in their respective folders.

## 2.4 Git and project files

The `.gitignore` file excludes the virtual environment, Python cache files, and environment files.

```text
.venv/
__pycache__/
.env
```

The supplied `generate_data.py` and `mock_llm.py` files are kept unmodified.

Every function written for the project includes a docstring describing its purpose.

# 3. Part A – Data Audit, Cleaning and SQL Analysis

## Q1. Raw data audit and data quality checks

The project starts with two raw datasets: subscribers and recharges.

**Subscribers dataset**

- Shape: **2,415 rows × 17 columns**
- Exact duplicate rows: **15**
- Distinct subscriber IDs: **2,400**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

Additional subscriber quality checks:

- Six age values were outside the accepted range of 10–100.
- There were 22 distinct raw city spellings.
- There were six distinct raw auto-renew spellings.
- There were 516 missing next-cycle recharge values.

**Recharges dataset**

- Shape: **13,055 rows × 6 columns**
- Exact duplicate rows: **60**
- Distinct recharge IDs: **12,995**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

Additional recharge quality checks:

- 366 recharge amounts were not plain numeric values.
- There were six distinct raw status spellings.
- Ten recharge rows contained subscriber IDs that did not exist in the subscribers dataset.

**Data quality observations**

The raw datasets contained duplicate records, inconsistent categorical values, invalid ages, non-numeric recharge amounts, and recharge records associated with unknown subscribers. These issues were addressed before analysis and modelling.

## Q2. Data cleaning and transformation

**Subscribers cleaning**

The following operations were performed:

1. Removed 15 exact duplicate rows.
2. Retained 2,400 unique subscribers.
3. Converted six invalid age values outside 10–100 into missing values.
4. Standardised city names by trimming spaces, correcting case, and mapping spelling variations to consistent city names.
5. Standardised auto-renew values into `Yes` and `No`.
6. Preserved missing values instead of filling them during Part A.

The cleaned subscriber dataset contains **2,400 rows and 17 columns**.

The final city distribution was:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

The cleaned subscriber dataset contains 104 missing age values, 114 missing payment modes, and 514 missing next-cycle recharge values.

**Recharges cleaning**

The following operations were performed:

1. Removed 60 exact duplicate rows.
2. Removed ten rows containing unknown subscriber IDs.
3. Standardised recharge status values to lowercase.
4. Converted recharge amounts into numeric values.
5. Rebuilt 364 non-numeric recharge amounts using the subscriber's monthly recharge amount.
6. Converted recharge dates into date values.

The cleaned recharge dataset contains **12,985 rows and 6 columns**.

Recharge status distribution:

| Status | Count |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| **Total** | **12,985** |

The recharge dates range from **2025-10-01 to 2026-03-28**.

The total successful recharge amount is **₹6,457,573**.

No missing-value imputation was performed during Part A. Missing-value handling was kept inside the machine-learning preprocessing pipeline in Part B, where the imputer was fitted only on training data.

## Q3. SQLite database and SQL queries

A SQLite database named `tataplay.db` was created.

The database contains:

| Table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

The SQL queries are stored in `sql/queries.sql` and executed through `run_queries.py`.

**Q3.1 – Revenue analysis by plan**

The query calculates total successful recharge revenue, average recharge amount, and the number of unique subscribers for each plan.

| Plan | Total revenue (₹) | Average recharge (₹) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Premium Plus has the highest average recharge amount at approximately ₹1,075.30. Premium has the highest total revenue at ₹1,471,199.

The Premium plan result was independently verified using Pandas:

- Total revenue: ₹1,471,199
- Average recharge: ₹860.35
- Unique subscribers: 339

**Q3.2 – Subscribers who never successfully recharged**

The query identifies subscribers who have no successful recharge records.

Results:

- Total subscribers who never successfully recharged: **76**
- Subscribers among them with zero tenure: **68**

An `INNER JOIN` would exclude subscribers without a matching successful recharge because it only returns rows with matches in both tables. A `LEFT JOIN` from the subscribers table, followed by an appropriate `NULL` check, is therefore useful for identifying subscribers without successful recharge records.

**Q3.3 – Top spender in each city using window functions**

The query compares `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()`.

The number of rows with rank 1 in each city was:

| City | Number of top-ranked subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata demonstrates how ties are handled:

| Subscriber ID | Total spend (₹) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` assigns the same rank to tied values and leaves gaps after ties. `DENSE_RANK()` also assigns the same rank to tied values but does not leave gaps. `ROW_NUMBER()` assigns a unique row number to every record.

For a requirement to return exactly one top spender per city, `ROW_NUMBER()` is the appropriate choice, with a consistent tie-breaker such as subscriber ID.

**Q3.4 – Running recharge total for subscriber TP00010**

A window function calculates the cumulative successful recharge amount, ordered by recharge date.

| Recharge ID | Recharge date | Amount (₹) | Running total (₹) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

The final cumulative successful recharge amount for this subscriber is **₹2,490**.

# 4. Part B – Churn Prediction

## Q1. Define the churn prediction problem

The target variable is `churned`, a binary variable:

- `1` represents a subscriber who churned.
- `0` represents a subscriber who did not churn.

The business objective is to identify subscribers who are likely to cancel so the retention team can contact them before they leave.

The assumed business costs are:

- False negative: ₹1,200, representing a missed churner.
- False positive: ₹300, representing an unnecessary retention offer.

The dataset contains 2,400 subscribers.

| Class | Count | Percentage |
|---|---:|---:|
| Stayed | 1,886 | 78.58% |
| Churned | 514 | 21.42% |

The target is imbalanced, so accuracy alone is not sufficient for evaluating the models. Churn-class precision, recall, F1-score, and business cost are also considered.

## Q2. Feature engineering and data leakage

The subscriber and recharge datasets were combined to create the modelling dataset.

The final modelling table contains **2,400 rows and 20 columns**, including the target.

The following recharge features were created using data up to **2026-03-31**:

- `n_success_6m`: number of successful recharges.
- `n_failed_6m`: number of failed recharges.
- `recency_days`: days since the most recent successful recharge.

Subscribers without successful recharges have zero successful recharge counts and missing recency values.

The feature engineering logic is shared through `features.py`, so Part B and the Part D copilot use the same feature calculations.

**Data leakage demonstration**

Two columns were identified as leakage features:

- `closure_request_logged`
- `next_cycle_recharge_inr`

These columns contain information that would not be reliably available at the time a churn prediction needs to be made.

The leakage demonstration produced:

| Model input | Accuracy | Churn F1 |
|---|---:|---:|
| Without leakage features | 0.823 | 0.514 |
| With leakage features | 0.983 | 0.961 |

The much higher score with leakage is misleading. It indicates that the model has access to information closely related to the outcome rather than learning patterns that can be used for genuine future predictions.

Both leakage columns were excluded from the final modelling features.

## Q3. Train, validation and test split

The data was divided using stratified splitting to preserve the churn proportion.

The test set was reserved first. The remaining data was then split into training and validation sets.

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |
| **Total** | **2,400** | **514** |

The split used a random state of 42.

The test set was kept separate from model fitting, preprocessing fitting, cross-validation, and threshold selection. It was used for the final model evaluation.

## Q4. Preprocessing and baseline models

The final modelling features contain 16 columns:

**Numerical features (12)**

- tenure_months
- age
- add_on_count
- monthly_recharge_inr
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d
- n_success_6m
- n_failed_6m
- recency_days

**Categorical features (4)**

- city
- plan_id
- payment_mode
- auto_renew

A `ColumnTransformer` was used:

- Numerical columns: median imputation followed by `StandardScaler`.
- Categorical columns: most-frequent imputation followed by `OneHotEncoder(handle_unknown="ignore")`.

The preprocessing pipeline was fitted on training data only.

Results:

- Training transformed shape: 1,440 × 31
- Validation transformed shape: 480 × 31
- Test transformed shape: 480 × 31
- Missing values after transformation: 0
- Median training age: 38
- Training tenure mean: 22.65 months
- Full dataset tenure mean: 22.46 months

The different training and full-dataset means demonstrate that the scaler learned its statistics from training data rather than the entire dataset.

**Baseline results**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.785 | – | – | 0.000 |
| Initial Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 |

The majority-class baseline predicts every subscriber as non-churned. It achieves reasonable accuracy because most subscribers did not churn, but it fails to identify churners.

## Q5. Decision Tree and Random Forest experiments

An unrestricted Decision Tree achieved perfect training scores but a lower validation F1-score, indicating overfitting.

| Model | Training accuracy | Validation accuracy | Training F1 | Validation F1 |
|---|---:|---:|---:|---:|
| Unrestricted Decision Tree | 1.000 | 0.750 | 1.000 | 0.459 |
| Default Random Forest | 1.000 | 0.823 | 1.000 | 0.514 |

A Decision Tree depth experiment was also conducted.

| Maximum depth | Training F1 | Validation F1 |
|---:|---:|---:|
| 1 | 0.484 | 0.434 |
| 2 | 0.442 | 0.413 |
| 3 | 0.487 | 0.408 |
| 4 | 0.499 | 0.422 |
| 5 | 0.640 | 0.529 |
| 6 | 0.706 | 0.545 |
| 7 | 0.757 | 0.488 |
| 8 | 0.822 | 0.489 |
| 9 | 0.858 | 0.468 |
| 10 | 0.896 | 0.440 |

Depth 6 produced the best validation F1-score of **0.545** in this experiment. Increasing tree depth beyond this point increased training F1 but reduced validation F1, suggesting overfitting.

*Note: The captured depth-sweep output reports training F1 and validation F1. It does not include training accuracy for each depth.*

## Q6. Hyperparameter tuning using cross-validation

`StratifiedKFold` with five splits, shuffling, and random state 42 was used for cross-validation.

Grid search optimised the churn-class F1-score using training data.

**Logistic Regression**

The parameter grid tested:

`C = [0.01, 0.1, 1, 10, 100]`

Results:

- Number of combinations: 5
- Number of fits: 25
- Best parameter: `C = 100`
- Mean CV F1: **0.5073**
- CV F1 standard deviation: **0.0352**

**Random Forest**

The parameter grid tested:

- `n_estimators`: 50, 100, 150
- `max_depth`: 3, 4, 5, 6, 8
- `max_features`: 3, 4, 5

Results:

- Number of combinations: 45
- Number of fits: 225
- Best parameters:
  - `max_depth = 8`
  - `max_features = 5`
  - `n_estimators = 100`
- Mean CV F1: **0.4385**
- CV F1 standard deviation: **0.0614**

Logistic Regression had a lower cross-validation standard deviation, indicating more consistent F1 scores across folds in this experiment.

## Q7. Threshold selection and business cost

The default classification threshold of 0.50 was not assumed to be optimal.

Different thresholds were evaluated using validation probabilities.

Business cost was calculated as:

`Business Cost = (False Negatives × ₹1,200) + (False Positives × ₹300)`

The validation results at the selected thresholds were:

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 265 | 112 | 19 | 84 | 0.429 | 0.816 | 0.562 | ₹56,400 |
| Random Forest | 0.30 | 308 | 69 | 27 | 76 | 0.524 | 0.738 | 0.613 | ₹53,100 |

The Random Forest at threshold 0.30 achieved the lower validation business cost.

For comparison:

- No-action cost: **₹123,600**
- Offering everyone a retention incentive: **₹113,100**
- Best validation Random Forest cost: **₹53,100**

Therefore, the Random Forest with threshold 0.30 was selected for final evaluation.

## Q8. Final test evaluation

The selected Random Forest model was evaluated once on the reserved test set.

**Test confusion matrix**

| | Predicted stayed | Predicted churned |
|---|---:|---:|
| Actual stayed | 310 | 67 |
| Actual churned | 29 | 74 |

**Test metrics**

| Metric | Result |
|---|---:|
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |
| Business cost | ₹54,900 |

The test business cost is approximately 44.4% of the no-action cost of ₹123,600. This is below the 60% comparison target.

The model identifies 74 of the 103 actual churners in the test set.

The captured output does not include the final Logistic Regression test confusion matrix and metrics. Its validation threshold results are reported above; no Logistic Regression test metrics have been assumed or invented.

## Q9. Model interpretation and saving

The Random Forest feature importance results show the following five most important features:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.1961 |
| recency_days | 0.0906 |
| tenure_months | 0.0818 |
| n_success_6m | 0.0786 |
| hd_hours_per_week | 0.0668 |

The number of support calls in the previous 90 days was the most important feature in the Random Forest model.

The Logistic Regression coefficients also provide information about the direction of the learned relationships.

**Five strongest negative coefficients**

| Feature | Coefficient |
|---|---:|
| auto_renew_Yes | -1.3237 |
| city_Kolkata | -0.5677 |
| payment_mode_NetBanking | -0.5278 |
| tenure_months | -0.5112 |
| payment_mode_UPI | -0.3500 |

**Five strongest positive coefficients**

| Feature | Coefficient |
|---|---:|
| city_Hyderabad | 0.0845 |
| n_failed_6m | 0.2111 |
| recency_days | 0.2727 |
| auto_renew_No | 0.2890 |
| support_calls_90d | 1.0747 |

The model was saved as:

`outputs/churn_model.joblib`

The saved model was reloaded and tested. Its predictions were identical to the original model's predictions.

The final test predictions were saved in:

`outputs/test_scores.csv`

The file contains 480 rows and three columns:

- `subscriber_id`
- `churn_probability`
- `churned`

# 5. Part C – Customer Segmentation and Revenue Analysis

## Q1. Customer segmentation using K-Means

K-Means clustering was performed using three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardised using `StandardScaler`.

Different values of K from 2 to 8 were evaluated using inertia and silhouette score.

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 3,728.219 | 0.420 |
| 3 | 2,812.958 | 0.346 |
| 4 | 2,193.933 | 0.340 |
| 5 | 1,781.092 | 0.343 |
| 6 | 1,502.476 | 0.344 |
| 7 | 1,292.830 | 0.364 |
| 8 | 1,191.417 | 0.336 |

**Selected K = 4.**

The elbow method and business interpretability supported choosing four clusters. Inertia always decreases as K increases because additional centroids reduce within-cluster distances. Although K=2 has the highest silhouette score, it creates only two broad groups and provides less useful business segmentation. Therefore, the choice of K=4 considers both the evaluation metrics and the usefulness of the resulting customer groups.

## Q2. Cluster profiling and business recommendations

The four clusters were profiled using their average tenure, weekly viewing hours, monthly recharge, and churn rate.

| Cluster | Subscribers | Mean tenure | Weekly hours | Monthly recharge (₹) | Churn rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 10.62% |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

The clusters were given business-friendly names:

| Cluster | Segment name | Suggested action |
|---:|---|---|
| 0 | Casual Value Users | Recommend relevant low-cost add-ons and encourage engagement. |
| 1 | Loyal Regular Viewers | Reward loyalty and maintain reliable service. |
| 2 | Premium Engaged Users | Protect high-value relationships with premium benefits and personalised offers. |
| 3 | At-Risk New Subscribers | Provide onboarding support and early retention interventions. |

**Business observations**

- Premium Engaged Users have the highest average monthly recharge.
- At-Risk New Subscribers have the highest churn rate at 32.78%.
- Loyal Regular Viewers have relatively long tenure and a lower churn rate.
- Casual Value Users have the lowest average monthly recharge.

Cluster numbers are machine-generated labels and do not represent a ranking.

Churn rate was used to describe and interpret the clusters after fitting; it was not used as an input feature for K-Means.

**New subscriber assignment**

A new subscriber was evaluated with:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: ₹520

The Euclidean distances from the scaled subscriber record to each cluster centroid were:

| Cluster | Distance |
|---:|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

Cluster 3 had the smallest distance.

The manual nearest-centroid calculation and `KMeans.predict()` both assigned the subscriber to:

**At-Risk New Subscribers (Cluster 3).**

The final segment assignments were saved in `outputs/segments.csv`, containing 2,400 rows and three columns: `subscriber_id`, `segment_id`, and `segment_name`.

## Q3. Correlation analysis

A correlation matrix was created for the viewing-related variables.

| Feature | Hours watched | HD hours | Sports hours | Channels watched |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

The following feature pairs have correlations greater than 0.90:

- Hours watched and HD hours: 0.979
- Hours watched and sports hours: 0.947
- Hours watched and channels watched: 0.938
- HD hours and sports hours: 0.927
- HD hours and channels watched: 0.921

These high correlations indicate that some viewing-related features contain overlapping information. This can make individual regression coefficients less stable, which motivates comparing regularised regression models.

## Q4. Predicting next-cycle recharge amount

The regression target was `next_cycle_recharge_inr`.

Only non-churned subscribers were used for this analysis.

Dataset details:

- Non-churned subscribers: 1,886
- Input features: 7
- Training rows: 1,508
- Test rows: 378
- Missing values in the regression input: 0

The seven input features were:

1. monthly_recharge_inr
2. tenure_months
3. hours_watched_per_week
4. hd_hours_per_week
5. sports_hours_per_week
6. channels_watched
7. support_calls_90d

Three regression models were compared:

- Linear Regression
- Ridge Regression
- Lasso Regression

Ridge and Lasso used cross-validation to select their regularisation parameter.

Best parameters:

- Ridge alpha: **0.01**
- Lasso alpha: **0.1**

**Model comparison**

| Model | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.9941 | 0.993 | 20.1567 | 24.7015 |
| Ridge Regression | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso Regression | 0.9941 | 0.993 | 20.1135 | 24.6488 |

All three models achieved similar test performance. Lasso had the lowest MAE and RMSE in this experiment, although the differences were small.

**Lasso feature selection**

The Lasso model produced the following coefficients:

| Feature | Coefficient |
|---|---:|
| monthly_recharge_inr | 269.599989 |
| tenure_months | 0.000000 |
| hours_watched_per_week | approximately 0 |
| hd_hours_per_week | 30.980261 |
| sports_hours_per_week | 23.867188 |
| channels_watched | 0.000000 |
| support_calls_90d | -0.930926 |

The following features had zero coefficients:

- tenure_months
- hours_watched_per_week
- channels_watched

Lasso uses L1 regularisation, which can shrink some coefficients to zero. This is useful for feature selection, particularly when some features are correlated. A zero coefficient does not necessarily prove that a feature has no relationship with the target; correlated features may contain overlapping information.

**Coefficient stability experiment**

Five 80% samples were used to compare the stability of the standardised hours-watched coefficient.

| Model | Coefficient standard deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

Ridge Regression produced a lower coefficient standard deviation. Regularisation reduces coefficient sensitivity when predictors are correlated, making the coefficient estimates more stable across samples.

## Q5. Revenue at risk and retention priority

The churn probabilities from the selected churn model were combined with predicted next-cycle recharge amounts from the Ridge regression model.

Revenue at risk was calculated as:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The 15 highest-priority subscribers were selected from the test subscribers.

Results:

- Top-priority subscribers: **15**
- Total predicted revenue at risk: **₹8,716.53**
- Actual churners among the 15: **12**

The results were saved in:

`outputs/retention_priority.csv`

The file contains 15 rows and six columns:

- `subscriber_id`
- `churn_probability`
- `predicted_next_recharge_inr`
- `revenue_at_risk_inr`
- `segment_name`
- `churned`

**Important evaluation note:** These 15 subscribers come from the held-out test set, whose actual churn outcomes are available for retrospective evaluation. The calculation demonstrates how to prioritise subscribers using churn probability and predicted recharge value. It should not be interpreted as a fully forward-looking business evaluation because the actual outcomes for these test subscribers are already known.

# 6. Part D – LLM-Based Support and Retention Copilot

## 6.1 LLM client and mock testing

The `llm_client.py` file provides a common function:

`call_llm(messages, temperature=0, max_tokens=300)`

It supports a mock mode for testing and a live mode for connecting to an LLM API.

The default configuration uses the supplied `mock_llm.py`.

The live mode can be selected using the environment variable:

```powershell
$env:LLM_MODE = "live"
```

The API key is read from the environment variable `OPENROUTER_API_KEY`. An optional `LLM_URL` environment variable can specify the API endpoint.

**No real API keys were used during project testing.** No API key is hardcoded or included in the project files. The live-mode switch is documented, but no live API call is required during grading.

The client includes:

- Request headers and payload preparation.
- Configurable temperature and maximum token count.
- Retry handling for HTTP 429 rate-limit responses.
- Exponential backoff between retries.
- Clear handling of HTTP 400, 401, and 404 errors.
- Handling of the response `finish_reason`, including `"length"`.

The supplied `mock_llm.py` file was not modified.

**Mock tests**

`mock_llm.reset()` was called before each independent test.

| Test | Test condition | Result |
|---|---|---|
| (a) Missing authentication | Request without an Authorization header | HTTP 401 |
| (a) Wrong URL | Request to an incorrect URL | HTTP 404 |
| (b) Token limit | Request with `max_tokens=3` | `finish_reason` is `"length"` |
| (c) No conversation history | Ask "What is my name?" alone | "I do not know your name." |
| (c) Conversation history included | Include "My name is Asha." and an assistant reply in the same messages list | "Your name is Asha." |
| (d) Rate-limit handling | Reset, then make 30 simple calls | Exactly 3 rate-limited responses recovered; 33 total POST calls |

The memory test demonstrates that the mock model does not retain information between independent calls. It can use previous information only when that information is included in the current `messages` list.

The rate-limit test demonstrates that the client successfully retries temporary HTTP 429 responses and completes all 30 intended calls.

## 6.2 Ticket classification using prompting and few-shot examples

The ticket classification task uses LangChain's `ChatPromptTemplate.from_messages` and the pipe operator.

The classification pipeline follows:

`prompt | your_function | StrOutputParser()`

The custom function receives the prompt value, converts it into messages using `.to_messages()`, and passes the messages to `call_llm`.

The classifier uses the following ticket categories:

- billing
- signal
- plan_change
- cancellation
- other

Four unreadable tickets containing `...` were removed, leaving **146 readable tickets**.

Three prompt approaches were evaluated:

| Approach | Valid classifications | Correct classifications | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0 | 0 | 0% |
| Strong zero-shot prompt | 146 | 123 | 84.25% |
| Few-shot prompt | 146 | 142 | 97.26% |

The few-shot prompt performed best because it included examples that demonstrated how tickets should be classified.

The four remaining few-shot classification errors were:

| Ticket ID | Expected category | Predicted category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

These tickets mention more than one intent, making it difficult to identify the primary reason for the ticket.

A possible improvement is to include more examples of multi-intent tickets and define a consistent primary-intent rule. When the primary intent is unclear, the system could ask for clarification rather than make an unsupported classification.

The mock was reset before each classification experiment. There were 18 rate-limit recoveries during the run.

**Chain-of-thought consideration**

Chain-of-thought prompting can help with complex tasks that require several reasoning steps. However, this ticket classification task is relatively straightforward. The few-shot prompt already achieved 97.26% accuracy, so additional reasoning tokens may increase cost and response time without providing enough benefit.

The results were saved in:

`outputs/ticket_classification.csv`

## 6.3 Structured ticket extraction using Pydantic

The ticket extraction task converts unstructured support tickets into structured records using Pydantic.

The `TicketRecord` model contains:

| Field | Type or validation |
|---|---|
| subscriber_id | Optional string |
| category | Literal: billing, signal, plan_change, cancellation, other |
| urgency | Integer from 1 to 5 |
| wants_refund | Boolean |

A `PydanticOutputParser` is used to validate the model output.

The parser's format instructions are inserted into the prompt. The prompt starts with `TICKET EXTRACTOR`, and the human message contains the ticket text.

**Validation examples**

| Input | Result |
|---|---|
| Urgency supplied as `"3"` | Successfully coerced to integer `3` |
| Urgency supplied as `9` | Validation error: `less_than_equal` |
| Category supplied as `refund` | Validation error: `literal_error` |

The extraction script processes the 150 tickets in file order.

If parsing fails, the system retries up to two times. The invalid assistant response and a validation-error message are included in the next attempt.

Four tickets were sent for manual review rather than causing the process to stop.

**Extraction results**

| Result | Count |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Sent for manual review | 4 |
| Total tickets | 150 |

The first-attempt failures included:

- 16 invalid JSON responses: 12 chatty responses and 4 unreadable tickets.
- 16 schema validation failures: 6 invalid urgency values and 10 invalid category values.

There were 23 recovered rate-limit responses.

Among the 146 valid extracted records:

- 31 records had `wants_refund = True`.
- 75 records had a missing `subscriber_id`.

Records requiring manual review should be routed to a human support agent. The system should not take an automated action when the required information cannot be extracted reliably.

The results were saved in:

`outputs/ticket_extractions.jsonl`

## 6.4 Policy retrieval using ChromaDB and embeddings

The policy retrieval system uses the policy documents stored in `data/policies/`.

Five policy documents were loaded and split into overlapping text chunks.

The chunking configuration was:

- Chunk size: 400 characters
- Overlap: 60 characters
- Starting positions: 0, 340, 680, and so on

The embedding function used was:

```python
embedding_fn = embedding_functions.ONNXMiniLM_L6_V2()
```

ChromaDB was configured to use cosine distance.

Each stored chunk includes its text, source filename, and chunk metadata. Unique chunk IDs are used to identify individual chunks.

A retrieval function searches the vector database and returns the top three matching chunks, including their source, similarity score, and text.

Similarity is calculated from cosine distance as:

`Similarity = 1 - Distance`

**Policy chunk distribution**

| Policy document | Number of chunks |
|---|---:|
| Cancellation | 2 |
| Plan change | 3 |
| Recharge/refund | 3 |
| Retention offers | 3 |
| Technical support | 2 |
| **Total** | **13** |

**Retrieval evaluation**

The evaluation dataset contained 16 questions:

- 12 answerable questions.
- 4 unanswerable questions.

Results:

- Top-three retrieval contained the expected policy information for 12/12 answerable questions.
- Top-one retrieval contained the expected policy information for 12/12 answerable questions.
- The keyword baseline retrieved the expected information for 9/12 answerable questions.

The semantic retrieval approach performed better than the keyword baseline because embeddings can identify similar meanings even when the wording differs.

For answerable questions, the top-one similarity scores ranged from approximately 0.334 to 0.637, with an average around 0.51.

The unanswerable questions had top-one similarity scores of:

- 0.069
- -0.047
- 0.295
- 0.304

**Similarity threshold**

A threshold of approximately **0.32** was selected.

The threshold is between the lowest observed answerable similarity (0.334) and the highest observed unanswerable similarity (0.304).

When the top result is below the threshold, the system returns the exact fallback response:

`I don't have enough information to answer that.`

The LLM is not called for questions that fail the retrieval threshold.

The system prompt begins with `POLICY ASSISTANT` and instructs the model to answer using only the supplied policy context.

The human message contains the retrieved context and question in the following structure:

```text
CONTEXT:
[policy_file_name]
retrieved policy chunk

QUESTION:
user question
```

The grounded system returned the expected policy facts for all 12 answerable questions and the fallback response for all four unanswerable questions.

The ungrounded comparison returned the same confident invented answer for all 16 questions, demonstrating why retrieval-grounded responses and a fallback mechanism are important.

**Chunk-size comparison**

A smaller configuration was also tested:

- Chunk size: 200
- Overlap: 30

| Configuration | Chunks | Top-three retrieval success | Grounded answer success |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12/12 | 12/12 |
| 200 / 30 | 25 | 11/12 | 8/12 |

The smaller chunks sometimes separated definitions and related policy information across chunk boundaries. The original 400/60 configuration performed better in this evaluation.

Results were saved in:

`outputs/rag_eval.csv`

## 6.5 Retention support copilot

The final component combines churn prediction, subscriber information, customer segmentation, policy retrieval, and structured LLM output.

The main function is:

`build_brief(subscriber_id)`

It generates retention briefs for the 15 priority subscribers in `retention_priority.csv`.

**Subscriber data and feature calculation**

For each subscriber, the copilot:

1. Reads subscriber tenure and failed recharge information from SQLite.
2. Uses the shared feature engineering logic in `features.py`.
3. Calculates successful and failed recharge counts and recency using the same as-of date, 2026-03-31.
4. Converts SQLite `None` values into `NaN` where required by the machine-learning pipeline.
5. Loads the saved churn model and re-scores the subscriber.
6. Retrieves the subscriber's segment from `segments.csv`.

The copilot compares its new churn probability with the probability already stored in the priority file.

The probabilities agreed to four decimal places for **15 out of 15 subscribers**.

**Policy retrieval and prompt**

The copilot retrieves the top three relevant policy chunks and includes them in the retention prompt.

The prompt starts with `RETENTION BRIEF`.

The requested output is a structured JSON response validated using a Pydantic `RetentionBrief` model.

The model contains:

- `subscriber_id`
- `risk_band`, restricted to High, Medium, or Low
- `recommended_action`
- `policy_source`

The system checks that the returned subscriber ID, risk band, and policy source match the expected values.

**Retention rules**

| Condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of at least 12 months | Loyalty discount of 15% |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |

**Copilot results**

| Result | Count |
|---|---:|
| Total briefs generated | 15 |
| Valid briefs | 15 |
| Invalid briefs | 0 |

Risk-band distribution:

| Risk band | Count |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |

Policy source distribution:

| Policy source | Count |
|---|---:|
| retention_offers_policy.txt | 15 |

Recommended actions:

| Recommended action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| Loyalty discount of 15% | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |

The final briefs were saved in:

`outputs/retention_briefs.jsonl`

The copilot combines predictive risk information with policy retrieval and structured output validation to produce consistent retention recommendations.

# 7. Limitations and Next Steps

## 7.1 Limitations

1. **Synthetic dataset:** The project uses generated data. Real subscriber behaviour may be more complex and less consistent than the patterns in the generated dataset.

2. **Limited historical period:** Recharge features are calculated using a fixed historical window and an as-of date of 2026-03-31. Model performance may change when newer data becomes available.

3. **Model generalisation:** The churn model was evaluated on one held-out test set. Further evaluation on data from a later period would provide stronger evidence of performance on future subscribers.

4. **Mock LLM testing:** The LLM workflows were tested using the supplied mock model. Real LLM responses may vary in accuracy, response time, cost, and formatting.

5. **RAG threshold margin:** The selected similarity threshold of approximately 0.32 has a narrow margin between the closest answerable and unanswerable examples. More evaluation questions and policy documents would help establish a more reliable threshold.

6. **Priority-list evaluation:** The top 15 retention subscribers were selected from the held-out test set, where actual churn outcomes are already known. A future evaluation should generate priorities before the actual churn outcomes are observed.

7. **In-memory vector database:** The ChromaDB collection is created in memory for this project. A production implementation should use persistent storage and an appropriate document-update process.

## 7.2 Next steps

- Evaluate churn prediction using newer subscriber and recharge data.
- Monitor precision, recall, F1-score, and business cost over time.
- Test the retention strategy through controlled experiments to measure whether offers actually reduce churn.
- Improve ticket classification with more multi-intent examples and clarification handling.
- Expand the policy retrieval evaluation dataset and refine the similarity threshold.
- Test the copilot with a real LLM through the live-mode configuration, using a securely stored API key.
- Add logging, monitoring, human review, and persistent vector storage before production deployment.

---

**Conclusion**

This project demonstrates an end-to-end subscriber retention and support workflow. It combines data cleaning, SQL analysis, churn prediction, customer segmentation, recharge forecasting, ticket classification, structured extraction, policy retrieval, and personalised retention recommendations.

The final copilot uses subscriber data, machine-learning predictions, and retrieved policy information to generate structured retention briefs while applying validation and fallback mechanisms to improve reliability.
# tata-play-retention-copilot
Tata Play Subscriber Retention and Support Copilot using Python, SQL, Machine Learning and RAG

