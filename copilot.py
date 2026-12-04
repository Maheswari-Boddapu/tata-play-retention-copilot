
import json
import sqlite3
from pathlib import Path
from typing import Literal
from collections import Counter

import pandas as pd
import numpy as np
import joblib
import chromadb

from chromadb.utils import embedding_functions
from pydantic import BaseModel

from llm_client import call_llm
from features import build_model_features


# ============================================================
# 1. PATHS AND FILES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
PRIORITY_PATH = BASE_DIR / "outputs" / "retention_priority.csv"
MODEL_PATH = BASE_DIR / "outputs" / "churn_model.joblib"
POLICY_DIR = BASE_DIR / "data" / "policies"
OUTPUT_PATH = BASE_DIR / "outputs" / "retention_briefs.jsonl"

# Load priority subscribers and trained model
priority_df = pd.read_csv(PRIORITY_PATH)
churn_model = joblib.load(MODEL_PATH)

print("Priority subscribers:", len(priority_df))
print("Model loaded successfully")
print("Database exists:", DB_PATH.exists())
print("Policy folder exists:", POLICY_DIR.exists())


# ============================================================
# 2. PYDANTIC MODEL
# ============================================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ============================================================
# 3. GET SUBSCRIBER DATA FROM SQLITE
# ============================================================

def get_subscriber_data(subscriber_id):
    """
    Retrieve subscriber information and six-month recharge
    statistics from the SQLite database.
    """

    conn = sqlite3.connect(DB_PATH)

    query = """
    SELECT
        s.*,

        COALESCE(
            SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END),
            0
        ) AS n_success_6m,

        COALESCE(
            SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END),
            0
        ) AS n_failed_6m,

        CAST(
            julianday('2026-03-31') -
            julianday(
                MAX(
                    CASE
                        WHEN r.status = 'success'
                        THEN date(r.recharge_date)
                    END
                )
            )
            AS INTEGER
        ) AS recency_days

    FROM subscribers s

    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND date(r.recharge_date) >= date('2025-10-01')
        AND date(r.recharge_date) <= date('2026-03-31')

    WHERE s.subscriber_id = ?

    GROUP BY s.subscriber_id
    """

    df = pd.read_sql_query(
        query,
        conn,
        params=(subscriber_id,)
    )

    conn.close()

    # Convert Python None values to NumPy NaN
    df = df.replace({None: np.nan})

    if df.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in database")

    return df


# ============================================================
# 4. PREPARE MODEL FEATURES
# ============================================================

def prepare_model_input(subscriber_df):
    """
    Prepare the subscriber's features using the shared
    feature engineering function.
    """

    X = build_model_features(subscriber_df)

    return X


# ============================================================
# 5. GET PRIORITY DATA
# ============================================================

def get_priority_data(subscriber_id):
    """
    Find and return the priority record for the given subscriber ID.
    """

    row = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if row.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} not found in priority file"
        )

    return row.iloc[0]


# ============================================================
# 6. CALCULATE CHURN PROBABILITY
# ============================================================

def calculate_churn_probability(subscriber_df):
    """
    Calculate the subscriber's churn probability using
    the loaded churn prediction model.
    """

    X = prepare_model_input(subscriber_df)

    probability = churn_model.predict_proba(X)[0][1]

    return float(probability)


# ============================================================
# 7. VERIFY CHURN PROBABILITY
# ============================================================

def verify_churn_probability(subscriber_id, subscriber_df):
    """
    Compare the saved churn probability with the probability
    calculated again by the loaded model.
    """

    priority_row = get_priority_data(subscriber_id)

    priority_probability = float(
        priority_row["churn_probability"]
    )

    model_probability = calculate_churn_probability(
        subscriber_df
    )

    print("Priority probability:", priority_probability)
    print("Model probability:", model_probability)

    assert round(priority_probability, 4) == round(
        model_probability, 4
    ), "Churn probability mismatch!"

    print("Probability verification successful!")

    return priority_probability


# ============================================================
# 8. DETERMINE RISK BAND
# ============================================================

def get_risk_band(probability):
    """
    Assign a High, Medium, or Low risk band based on
    the subscriber's churn probability.
    """

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    else:
        return "Low"


# ============================================================
# 9. DETERMINE THE CORRECT RETENTION ACTION
# ============================================================

def get_recommended_action(risk_band, tenure_months, n_failed):
    """
    Select a retention action based on the risk band,
    subscriber tenure, and number of failed recharges.
    """

    if risk_band == "High" and n_failed >= 3:

        return "auto-renew setup call + 7-day grace extension"

    elif risk_band == "High" and tenure_months >= 12:

        return "loyalty discount 15%"

    elif risk_band == "High":

        return "free add-on pack for 2 months"

    else:

        return "no offer"


# ============================================================
# 10. CHUNK POLICY DOCUMENTS
# ============================================================

def chunk_text(text, size=400, overlap=60):
    """
    Split policy text into smaller overlapping chunks
    for storage and retrieval in ChromaDB.
    """

    chunks = []

    start = 0
    step = size - overlap

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += step

    return chunks


# ============================================================
# 11. CREATE CHROMADB POLICY COLLECTION
# ============================================================

def create_policy_collection():
    """
    Read policy documents, split them into chunks,
    and store the chunks in a ChromaDB collection.
    """

    client = chromadb.Client()

    # Same default ONNX embedding function used in D3
    embedding_function = embedding_functions.ONNXMiniLM_L6_V2()

    collection = client.create_collection(
        name="tataplay_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    all_chunks = []

    for file in sorted(POLICY_DIR.glob("*.txt")):
        text = file.read_text(encoding="utf-8")
        print(file.name, "characters:", len(text))

        chunks = chunk_text(text, size=400, overlap=60)

        print(file.name, ":", len(chunks), "chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append({
            "id": f"{file.name}_{i}",
            "source": file.name,
            "chunk": i,
            "text": chunk
        })

    print("\nTotal chunks:", len(all_chunks))

    collection.add(
        ids=[
            item["id"]
            for item in all_chunks
        ],

        documents=[
            item["text"]
            for item in all_chunks
        ],

        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in all_chunks
        ]
    )

    print("Policy collection created successfully!")
    print("Total policy chunks:", collection.count())

    return collection


# Create the collection once
collection = create_policy_collection()


# ============================================================
# 12. RETRIEVE TOP 3 POLICY CHUNKS
# ============================================================

def retrieve_policy_chunks(
    risk_band,
    tenure_months,
    n_failed
):
    """
    Search the policy collection and retrieve the three
    most relevant chunks for the subscriber's situation.
    """

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure "
        f"and {n_failed} failed recharges"
    )

    results = collection.query(
        query_texts=[query],
        n_results=3
    )

    return results


# ============================================================
# 13. FORMAT POLICY CONTEXT
# ============================================================

def format_policy_context(results):
    """
    Combine the retrieved policy documents and their source
    names into a context string for the LLM.
    """

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []

    for document, metadata in zip(documents, metadatas):

        source = metadata["source"]

        context_parts.append(
            f"[{source}]\n{document}"
        )

    return "\n\n".join(context_parts)


# ============================================================
# 14. CREATE LLM PROMPTS
# ============================================================

def create_messages(
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    segment,
    policy_context,
    expected_action
):
    """
    Create system and user messages containing subscriber
    facts, policy context, and the required retention action.
    """

    system_message = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Return exactly one valid JSON object.
Do not include markdown or explanations.

Use only the supplied policy context.

The JSON must contain exactly these fields:
- subscriber_id
- risk_band
- recommended_action
- policy_source

Copy subscriber_id and risk_band exactly from FACTS.

The recommended_action must exactly match the required
action given in FACTS.

The policy_source must be:
retention_offers_policy.txt

Return all four fields with valid values.
"""

    user_message = f"""
FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {n_failed}
segment: {segment}
required_recommended_action: {expected_action}

POLICY CONTEXT:
{policy_context}

Return this JSON structure, using the exact values above:

{{
    "subscriber_id": "{subscriber_id}",
    "risk_band": "{risk_band}",
    "recommended_action": "{expected_action}",
    "policy_source": "retention_offers_policy.txt"
}}
"""

    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


# ============================================================
# 15. CALL LLM AND VALIDATE ITS RESPONSE
# ============================================================

def generate_validated_brief(
    messages,
    subscriber_id,
    risk_band,
    expected_action
):
    """
    Call the LLM, validate its JSON response using Pydantic,
    and retry once if the response fails validation.
    """

    for attempt in range(2):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:

            print("LLM response:", response)

            brief = RetentionBrief.model_validate_json(
                response
            )

            # Validate subscriber ID
            if brief.subscriber_id != subscriber_id:
                raise ValueError("Incorrect subscriber_id")

            # Validate risk band
            if brief.risk_band != risk_band:
                raise ValueError("Incorrect risk_band")

            # Validate that policy source exists
            if brief.policy_source not in {
                file.name for file in POLICY_DIR.glob("*.txt")
            }:
                raise ValueError("Invalid policy_source")

            # Enforce the assignment's deterministic action
            brief.recommended_action = expected_action

            # Enforce the correct retention policy source
            brief.policy_source = "retention_offers_policy.txt"

            return brief

        except Exception as error:

            print(
                f"Validation failed on attempt {attempt + 1}: {error}"
            )

            if attempt == 0:

                messages = messages + [
                    {
                        "role": "user",
                        "content": (
                            "Return one valid JSON object only. "
                            f"subscriber_id must be {subscriber_id}. "
                            f"risk_band must be {risk_band}. "
                            "Include all four required fields. "
                            "Do not return null or empty values."
                        )
                    }
                ]

    raise ValueError(
        f"Could not generate a valid brief for {subscriber_id}"
    )

# ============================================================
# 16. MAIN FUNCTION: BUILD ONE RETENTION BRIEF
# ============================================================

def build_brief(subscriber_id):
    """
    Build one subscriber retention brief by combining
    database information, churn predictions, policy retrieval,
    retention rules, and LLM response validation.
    """

    print("\nProcessing subscriber:", subscriber_id)

    # Get subscriber information from SQLite
    subscriber_df = get_subscriber_data(subscriber_id)

    # Get priority information
    priority_row = get_priority_data(subscriber_id)

    # Verify churn probability
    probability = verify_churn_probability(
        subscriber_id,
        subscriber_df
    )

    # Determine risk band
    risk_band = get_risk_band(probability)

    print("Risk band:", risk_band)

    # Get subscriber facts
    tenure_months = int(
        subscriber_df.iloc[0]["tenure_months"]
    )

    n_failed = int(
        subscriber_df.iloc[0]["n_failed_6m"]
    )

    # Use segment_name from the priority file
    segment = str(priority_row["segment_name"])

    # Retrieve policy chunks
    results = retrieve_policy_chunks(
        risk_band,
        tenure_months,
        n_failed
    )

    policy_context = format_policy_context(results)

    # Determine expected action using the assignment rules
    expected_action = get_recommended_action(
        risk_band,
        tenure_months,
        n_failed
    )

    print("Expected action:", expected_action)

    # Create LLM messages
    messages = create_messages(
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    segment,
    policy_context,
    expected_action
)

    # Generate and validate the brief
    brief = generate_validated_brief(
        messages,
        subscriber_id,
        risk_band,
        expected_action
    )

    print("Validated brief:", brief.model_dump())

    # Store facts and validated brief together
    output_record = {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": probability,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment
        },

        "brief": brief.model_dump()
    }

    return output_record


# ============================================================
# 17. RUN FOR ALL 15 PRIORITY SUBSCRIBERS
# ============================================================

all_briefs = []

for subscriber_id in priority_df["subscriber_id"]:

    try:

        result = build_brief(subscriber_id)

        all_briefs.append(result)

    except Exception as error:

        print(
            f"ERROR processing {subscriber_id}:",
            error
        )


# ============================================================
# 18. SAVE RESULTS AS JSONL
# ============================================================

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    for record in all_briefs:

        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# ============================================================
# 19. DISPLAY SUMMARY
# ============================================================

risk_counts = Counter()
action_counts = Counter()

for record in all_briefs:

    brief = record["brief"]

    risk_counts[brief["risk_band"]] += 1

    action_counts[
        brief["recommended_action"]
    ] += 1


print("\n================================")
print("RETENTION COPILOT SUMMARY")
print("================================")

print("Priority subscribers:", len(priority_df))

print("Valid briefs:", len(all_briefs))

print("\nRisk band counts:")

for risk, count in risk_counts.items():

    print(risk, ":", count)


print("\nRecommended action counts:")

for action, count in action_counts.items():

    print(action, ":", count)


print("\nOutput saved to:", OUTPUT_PATH)
