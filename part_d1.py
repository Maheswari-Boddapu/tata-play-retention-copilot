import pandas as pd
import mock_llm

from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


# Project paths
BASE_DIR = Path(__file__).resolve().parent

tickets = pd.read_csv(BASE_DIR / "data/raw/tickets.csv")
examples = pd.read_csv(BASE_DIR / "data/raw/few_shot_examples.csv")

# Remove unreadable tickets
tickets = tickets[tickets["text"] != "..."].copy()

print("Readable tickets:", len(tickets))
print("Few-shot examples:", len(examples))

def your_function(prompt_value):
    """
    Convert a LangChain prompt value into API messages,
    call the existing LLM client, and return its response.
    """

    # Convert LangChain prompt value into messages
    langchain_messages = prompt_value.to_messages()

    # Convert LangChain message types into API roles
    messages = []

    for message in langchain_messages:

        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content
        })

    # Call your existing LLM client
    response = call_llm(messages)

    return response

weak_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "{ticket}")
])

weak_chain = (
    weak_prompt
    | your_function
    | StrOutputParser()
)

strong_system = """
TICKET CLASSIFIER

You are an expert customer support ticket classification assistant.

Your task is to classify the customer's ticket into exactly one of the following four allowed labels:

billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels or use any labels outside the four allowed labels.
"""

zero_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system),
    ("human", "{ticket}")
])

zero_chain = (
    zero_prompt
    | your_function
    | StrOutputParser()
)

# Convert all 13 examples into the required format

example_text = ""

for _, row in examples.iterrows():

    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )


# Add examples to the strong system prompt
few_shot_system = strong_system + "\nHere are examples:\n\n" + example_text


few_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system),
    ("human", "{ticket}")
])

few_chain = (
    few_prompt
    | your_function
    | StrOutputParser()
)

# Function to run a classifier on all tickets

def run_classifier(chain):
    """
    Run the supplied classification chain on every readable
    support ticket and return the predicted labels.
    """

    predictions = []

    for ticket in tickets["text"]:

        result = chain.invoke({
            "ticket": ticket
        })

        predictions.append(result.strip())

    return predictions


# Run 1: Weak prompt
mock_llm.reset()

weak_predictions = run_classifier(weak_chain)

weak_calls = mock_llm._state["calls"]
weak_recovered = weak_calls - len(tickets)


# Run 2: Strong zero-shot prompt
mock_llm.reset()

zero_predictions = run_classifier(zero_chain)

zero_calls = mock_llm._state["calls"]
zero_recovered = zero_calls - len(tickets)


# Run 3: Few-shot prompt
mock_llm.reset()

few_predictions = run_classifier(few_chain)

few_calls = mock_llm._state["calls"]
few_recovered = few_calls - len(tickets)


print("Classification completed!")

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def evaluate_predictions(predictions):
    """
    Evaluate classification predictions by counting valid labels,
    calculating correct predictions, and computing accuracy.
    """

    valid_count = sum(
        prediction in VALID_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets) * 100

    return valid_count, correct_count, accuracy


weak_valid, weak_correct, weak_accuracy = evaluate_predictions(
    weak_predictions
)

zero_valid, zero_correct, zero_accuracy = evaluate_predictions(
    zero_predictions
)

few_valid, few_correct, few_accuracy = evaluate_predictions(
    few_predictions
)


print("\nCLASSIFICATION RESULTS")

print(
    f"Weak: {weak_valid}/146 valid labels, "
    f"{weak_correct} correct, accuracy={weak_accuracy:.2f}%, "
    f"recovered rate limits={weak_recovered}"
)

print(
    f"Zero-shot: {zero_valid}/146 valid labels, "
    f"{zero_correct} correct, accuracy={zero_accuracy:.2f}%, "
    f"recovered rate limits={zero_recovered}"
)

print(
    f"Few-shot: {few_valid}/146 valid labels, "
    f"{few_correct} correct, accuracy={few_accuracy:.2f}%, "
    f"recovered rate limits={few_recovered}"
)

results = pd.DataFrame({

    "ticket_id": tickets["ticket_id"].values,

    "true_category": tickets["true_category"].values,

    "zero_shot": zero_predictions,

    "few_shot": few_predictions
})


# Create outputs folder if it doesn't exist
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

# Save CSV
results.to_csv(
    output_dir / "ticket_classification.csv",
    index=False
)

print("Saved outputs/ticket_classification.csv")

wrong_tickets = results[
    results["few_shot"] != results["true_category"]
]

print("\nFOUR INCORRECTLY CLASSIFIED TICKETS")

print(wrong_tickets.to_string(index=False))

print("\nNumber of incorrect tickets:", len(wrong_tickets))

