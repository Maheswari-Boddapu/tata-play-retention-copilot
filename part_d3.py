# PART D3: RAG POLICY ASSISTANT
import re
import json
import pandas as pd
import chromadb
import mock_llm

from pathlib import Path
from chromadb.utils import embedding_functions
from llm_client import call_llm


# ------------------------------------------------------------
# STEP 1: RESET MOCK LLM


mock_llm.reset()


# ------------------------------------------------------------
# STEP 2: READ POLICY FILES
# ------------------------------------------------------------

POLICY_FOLDER = Path("data/policies")

policy_files = sorted(POLICY_FOLDER.glob("*.txt"))

print("Policy files:", [file.name for file in policy_files])

policy_texts = {}

for file in policy_files:
    policy_texts[file.name] = file.read_text(encoding="utf-8")


# ------------------------------------------------------------
# STEP 3: SPLIT TEXT INTO CHUNKS
# Chunk size = 400
# Overlap = 60
# ------------------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    """
    Split policy text into smaller overlapping chunks using
    the specified chunk size and overlap.
    """

    chunks = []

    start = 0
    step = size - overlap

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += step

    return chunks


# Create chunks from all five policy files

all_chunks = []

for filename, text in policy_texts.items():
    print(filename, "characters:", len(text))

    chunks = chunk_text(text, size=400, overlap=60)

    print(filename, ":", len(chunks), "chunks")

    for i, chunk in enumerate(chunks):

        all_chunks.append({
            "id": f"{filename}_{i}",
            "source": filename,
            "chunk": i,
            "text": chunk
        })


print("\nTotal chunks:", len(all_chunks))


# ------------------------------------------------------------
# STEP 4: CREATE SENTENCE TRANSFORMER EMBEDDING FUNCTION
# ------------------------------------------------------------

embedding_fn = embedding_functions.ONNXMiniLM_L6_V2()


# ------------------------------------------------------------
# STEP 5: CREATE CHROMADB COLLECTION
# Use cosine distance
# ------------------------------------------------------------

client = chromadb.Client()


def build_collection(chunks, collection_name):
    """
    Create a ChromaDB collection using cosine distance,
    store the supplied text chunks, and return the collection.
    If a collection with the same name already exists,
    delete it before creating the new collection.
    """

    # Delete an existing collection with the same name
    existing = [
        c.name for c in client.list_collections()
    ]

    if collection_name in existing:
        client.delete_collection(collection_name)

    new_collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    new_collection.add(
        ids=[item["id"] for item in chunks],

        documents=[item["text"] for item in chunks],

        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in chunks
        ]
    )

    return new_collection


collection = build_collection(
    all_chunks,
    "tataplay_policies"
)

print("\nChromaDB collection created successfully.")


# ------------------------------------------------------------
# STEP 6: RETRIEVE RELEVANT CHUNKS
# ------------------------------------------------------------

def retrieve(query, k=3):
    """
    Retrieve the top k policy chunks relevant to a query
    from ChromaDB and return their sources, similarity
    scores, and text.
    """

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):

        distance = results["distances"][0][i]

        similarity = 1 - distance

        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": similarity,
            "text": results["documents"][0][i]
        })

    return retrieved_chunks


# Test retrieval

test_query = "What happens when a customer cancels their subscription?"

test_results = retrieve(test_query, k=3)

print("\nRetrieval test:")

for result in test_results:

    print("\nSource:", result["source"])
    print("Similarity:", round(result["similarity"], 3))
    print("Text:", result["text"][:150])


# ------------------------------------------------------------
# STEP 7: READ POLICY EVALUATION QUESTIONS
# ------------------------------------------------------------

possible_paths = [
    Path("data/raw/policy_eval.csv"),
    Path("data/policy_eval.csv"),
    Path("policy_eval.csv")
]

EVAL_FILE = next(
    (path for path in possible_paths if path.exists()),
    None
)

if EVAL_FILE is None:
    raise FileNotFoundError(
        "Could not find policy_eval.csv. Check its location."
    )

eval_df = pd.read_csv(EVAL_FILE)

print("\nEvaluation columns:", eval_df.columns.tolist())


# Find the correct column names

def find_column(possible_names):
    """
    Find the first matching column name in the evaluation
    DataFrame from a list of possible column names.
    Raise an error if no matching column is found.
    """

    for name in possible_names:

        if name in eval_df.columns:
            return name

    raise ValueError(
        f"Could not find any of these columns: {possible_names}"
    )


QUESTION_COL = find_column([
    "question",
    "query"
])

EXPECTED_FILE_COL = find_column([
    "expected_file",
    "expected_source",
    "source",
    "expected_policy"
])

EXPECTED_FACT_COL = find_column([
    "expected_fact",
    "expected_answer",
    "expected_detail",
    "required_fact",
    "answer"
])


print("Question column:", QUESTION_COL)
print("Expected file column:", EXPECTED_FILE_COL)
print("Expected fact column:", EXPECTED_FACT_COL)


# Determine whether a question is answerable

def is_answerable(value):
    """
    Check whether an expected policy value is available
    and does not contain a marker indicating an
    unanswerable question.
    """
    if pd.isna(value):
        return False

    value = str(value).strip().lower()

    return value not in [
        "",
        "none",
        "nan",
        "n/a",
        "na",
        "unanswerable"
    ]


# Compare expected file with retrieved source

def same_file(expected, actual):
    """
    Compare expected and retrieved policy filenames
    after removing file extensions and normalizing
    their names to lowercase.
    """

    if not is_answerable(expected):
        return False

    expected = Path(str(expected).strip()).stem.lower()
    actual = Path(str(actual).strip()).stem.lower()

    return expected == actual


# ------------------------------------------------------------
# STEP 8: EVALUATE RETRIEVAL
# Top 1, Top 3 and Similarity
# ------------------------------------------------------------

retrieval_results = []

for _, row in eval_df.iterrows():

    question = str(row[QUESTION_COL])

    expected_file = row[EXPECTED_FILE_COL]

    results = retrieve(question, k=3)

    top1_source = results[0]["source"]
    top1_similarity = results[0]["similarity"]

    hit_at_3 = any(
        same_file(expected_file, result["source"])
        for result in results
    )

    top1_correct = same_file(
        expected_file,
        top1_source
    )

    retrieval_results.append({
        "question": question,
        "expected_file": expected_file,
        "top1_source": top1_source,
        "top1_similarity": top1_similarity,
        "top1_correct": top1_correct,
        "hit_at_3": hit_at_3
    })


retrieval_df = pd.DataFrame(retrieval_results)

answerable_df = retrieval_df[
    retrieval_df["expected_file"].apply(is_answerable)
]

unanswerable_df = retrieval_df[
    ~retrieval_df["expected_file"].apply(is_answerable)
]


print("\nRetrieval evaluation:")

print(
    "Top 1 correct:",
    answerable_df["top1_correct"].sum(),
    "/",
    len(answerable_df)
)

print(
    "Top 3 correct:",
    answerable_df["hit_at_3"].sum(),
    "/",
    len(answerable_df)
)

print(
    "Answerable similarity minimum:",
    round(answerable_df["top1_similarity"].min(), 3)
)

print(
    "Answerable similarity maximum:",
    round(answerable_df["top1_similarity"].max(), 3)
)

print(
    "Answerable similarity mean:",
    round(answerable_df["top1_similarity"].mean(), 3)
)

print("\nUnanswerable question similarities:")

print(
    unanswerable_df[
        ["question", "top1_similarity"]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# STEP 9: KEYWORD SEARCH BASELINE
# ------------------------------------------------------------

def keyword_search(question):
    """
    Search policy documents using keyword overlap.
    Remove stop words, count matching words, and return
    filenames sorted by descending score.
    """

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    )

    question_words -= set(mock_llm.STOP)

    scores = []

    for filename, text in policy_texts.items():

        file_words = set(
            re.findall(r"[a-z]+", text.lower())
        )

        file_words -= set(mock_llm.STOP)

        score = len(question_words & file_words)

        scores.append((filename, score))

    # Sort by score descending.
    # Alphabetical filename breaks ties.

    scores.sort(
        key=lambda item: (-item[1], item[0])
    )

    return scores


keyword_correct = 0
keyword_total = 0

for _, row in eval_df.iterrows():

    expected_file = row[EXPECTED_FILE_COL]

    if not is_answerable(expected_file):
        continue

    question = str(row[QUESTION_COL])

    keyword_results = keyword_search(question)

    predicted_file = keyword_results[0][0]

    if same_file(expected_file, predicted_file):
        keyword_correct += 1

    keyword_total += 1


print("\nKeyword baseline:")

print(
    "Correct:",
    keyword_correct,
    "/",
    keyword_total
)


# ------------------------------------------------------------
# STEP 10: GROUNDED RAG ANSWER
# Threshold = 0.32
# ------------------------------------------------------------

SIMILARITY_THRESHOLD = 0.32


def answer(question):
    """
    Generate a policy-grounded answer using the top three
    retrieved chunks. Apply the similarity threshold and
    return a fallback response when the retrieved context
    is not sufficiently relevant.
    """

    results = retrieve(question, k=3)

    best_similarity = results[0]["similarity"]

    # If similarity is below threshold,
    # do not call the LLM.

    if best_similarity < SIMILARITY_THRESHOLD:

        return "I don't have enough information to answer that."

    # Prepare context from the top three chunks

    context_parts = []

    for result in results:

        context_parts.append(
            f'[{result["source"]}]\n{result["text"]}'
        )

    context = "\n\n".join(context_parts)

    system_message = (
        "POLICY ASSISTANT. "
        "Answer the question using only the supplied policy context. "
        "Do not guess or use outside knowledge. "
        "If the answer is not in the context, say "
        "'I don't have enough information to answer that.'"
    )

    user_message = (
        "CONTEXT:\n"
        + context
        + "\nQUESTION:\n"
        + question
    )

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    return response


# ------------------------------------------------------------
# STEP 11: UNGROUNDED ANSWER
# No retrieved context and no threshold
# ------------------------------------------------------------

def answer_ungrounded(question):
    """
    Generate an answer directly from the LLM without
    retrieving policy documents or supplying policy context.
    """

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    return response


# ------------------------------------------------------------
# STEP 12: RUN ALL 16 EVALUATION QUESTIONS
# ------------------------------------------------------------

final_results = []

for _, row in eval_df.iterrows():

    question = str(row[QUESTION_COL])

    expected_file = row[EXPECTED_FILE_COL]

    expected_fact = row[EXPECTED_FACT_COL]

    retrieval = retrieve(question, k=3)

    grounded_response = answer(question)

    ungrounded_response = answer_ungrounded(question)

    final_results.append({

        "question": question,

        "expected_file": expected_file,

        "top1_source": retrieval[0]["source"],

        "top1_similarity": retrieval[0]["similarity"],

        "hit_at_3": any(
            same_file(expected_file, result["source"])
            for result in retrieval
        ),

        "grounded_answer": grounded_response,

        "ungrounded_answer": ungrounded_response
    })


final_df = pd.DataFrame(final_results)


# Save evaluation results

OUTPUT_FOLDER = Path("outputs")

OUTPUT_FOLDER.mkdir(exist_ok=True)

final_df.to_csv(
    OUTPUT_FOLDER / "rag_eval.csv",
    index=False
)

print("\nSaved: outputs/rag_eval.csv")


# ------------------------------------------------------------
# STEP 13: CHECK GROUNDED ANSWER RESULTS
# ------------------------------------------------------------

def normalize_text(text):
    """
    Normalize text by converting it to lowercase,
    removing punctuation and special characters,
    and reducing multiple spaces to a single space.
    """


    text = str(text).lower()

    text = re.sub(r"[^a-z0-9]+", " ", text)

    return " ".join(text.split())


grounded_correct = 0
grounded_fallback = 0
answerable_count = 0
unanswerable_count = 0

for _, row in eval_df.iterrows():

    question = str(row[QUESTION_COL])

    expected_file = row[EXPECTED_FILE_COL]

    expected_fact = row[EXPECTED_FACT_COL]

    result = final_df[
        final_df["question"] == question
    ].iloc[0]

    grounded_response = result["grounded_answer"]

    if is_answerable(expected_file):

        answerable_count += 1

        fact = normalize_text(expected_fact)

        response = normalize_text(grounded_response)

        if fact and fact in response:
            grounded_correct += 1

    else:

        unanswerable_count += 1

        if grounded_response.strip() == (
            "I don't have enough information to answer that."
        ):
            grounded_fallback += 1


print("\nGrounded answer evaluation:")

print(
    "Expected facts found:",
    grounded_correct,
    "/",
    answerable_count
)

print(
    "Correct fallbacks:",
    grounded_fallback,
    "/",
    unanswerable_count
)


# ------------------------------------------------------------
# STEP 14: SMALLER CHUNK EXPERIMENT
# Chunk size = 200
# Overlap = 30
# ------------------------------------------------------------

small_chunks = []

for filename, text in policy_texts.items():

    chunks = chunk_text(
        text,
        size=200,
        overlap=30
    )

    for i, chunk in enumerate(chunks):

        small_chunks.append({

            "id": f"{filename}_{i}",

            "source": filename,

            "chunk": i,

            "text": chunk
        })


print("\nSmall chunk experiment:")

print("Total chunks:", len(small_chunks))


# Build a separate collection

collection = build_collection(
    small_chunks,
    "tataplay_policies_small"
)


# Check whether expected facts appear in top 3 chunks

small_top3_fact_count = 0
small_grounded_correct = 0
small_answerable_count = 0

for _, row in eval_df.iterrows():

    expected_file = row[EXPECTED_FILE_COL]

    if not is_answerable(expected_file):
        continue

    question = str(row[QUESTION_COL])

    expected_fact = normalize_text(
        row[EXPECTED_FACT_COL]
    )

    results = retrieve(question, k=3)

    combined_context = normalize_text(
        " ".join(result["text"] for result in results)
    )

    if expected_fact and expected_fact in combined_context:

        small_top3_fact_count += 1

    small_response = answer(question)

    normalized_response = normalize_text(small_response)

    if expected_fact and expected_fact in normalized_response:

        small_grounded_correct += 1

    small_answerable_count += 1


print("\nSmall chunk evaluation:")

print(
    "Expected fact found in top 3:",
    small_top3_fact_count,
    "/",
    small_answerable_count
)

print(
    "Grounded answers with expected fact:",
    small_grounded_correct,
    "/",
    small_answerable_count
)
print("\nPART D3 COMPLETED.")
