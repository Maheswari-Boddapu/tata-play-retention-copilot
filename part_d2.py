import json
import pandas as pd
import mock_llm

from pathlib import Path
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.prompt_values import ChatPromptValue

from llm_client import call_llm


BASE_DIR = Path(__file__).resolve().parent

tickets = pd.read_csv(BASE_DIR / "data/raw/tickets.csv")

print("Total tickets:", len(tickets))
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool
test1 = TicketRecord(
    subscriber_id="SUB1001",
    category="billing",
    urgency="3",
    wants_refund=True
)

print(test1)
print("Urgency:", test1.urgency)
print("Urgency type:", type(test1.urgency))
try:
    TicketRecord(
        subscriber_id="SUB1002",
        category="signal",
        urgency=9,
        wants_refund=False
    )
except ValidationError as e:
    for error in e.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])
try:
    TicketRecord(
        subscriber_id="SUB1003",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as e:
    for error in e.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])
parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)
system_prompt = """
TICKET EXTRACTOR

You are a customer support ticket information extraction assistant.

Extract the subscriber ID, category, urgency and refund preference
from the customer's ticket.

Use only the allowed categories.
If the subscriber ID is unavailable, use null.
Urgency must be between 1 and 5.
Return the extracted information in the required JSON format.

{format_instructions}
"""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{ticket}")
])

prompt = prompt_template.partial(
    format_instructions=parser.get_format_instructions()
)

from langchain_core.messages import AIMessage, HumanMessage

last_call = {}

def your_function(prompt_value):
    """
    Convert a LangChain prompt value into API messages,
    call the LLM client, and save the conversation messages
    and raw response so they can be reused during retries.
    """
    langchain_messages = prompt_value.to_messages()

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

    response = call_llm(messages)

    # Save the messages and raw response for retry
    last_call["messages"] = langchain_messages
    last_call["response"] = response

    return response
chain = prompt | your_function | parser
mock_llm.reset()

results = []

first_failure_kinds = {
    "invalid_json": 0,
    "schema_invalid": 0
}

valid_first_attempt = 0
valid_after_retry = 0
manual_review = 0

total_attempts = 0

for _, row in tickets.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = row["text"]

    record = None
    status = "manual_review"
    attempts = 0

    # First attempt + up to 2 retries
    for attempt in range(1, 4):

        attempts = attempt
        total_attempts += 1

        try:
            if attempt == 1:
                # Run the complete chain for the first attempt
                record = chain.invoke({
                    "ticket": ticket_text
                })

            else:
                # Reuse the previous conversation
                retry_prompt = ChatPromptValue(
                    messages=retry_messages
                )

                raw_response = your_function(retry_prompt)

                # Validate the new response
                record = parser.invoke(raw_response)

            status = "valid"
            break

        except OutputParserException as e:

            bad_reply = last_call["response"]

            # Identify the kind of first-attempt failure
            if attempt == 1:
                try:
                    json.loads(bad_reply)
                    first_failure_kinds["schema_invalid"] += 1
                except (json.JSONDecodeError, TypeError):
                    first_failure_kinds["invalid_json"] += 1

            # Prepare conversation history for the next retry
            retry_messages = last_call["messages"] + [
                AIMessage(content=bad_reply),
                HumanMessage(
                    content=f"VALIDATION ERROR: {str(e)}"
                )
            ]

    # Count the final outcome
    if status == "valid":
        if attempts == 1:
            valid_first_attempt += 1
        else:
            valid_after_retry += 1
    else:
        manual_review += 1

    # Store one result for every ticket
    results.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": (
            json.loads(record.model_dump_json())
            if record is not None
            else None
        )
    })

    print(
        f"{ticket_id}: status={status}, attempts={attempts}"
    )
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "ticket_extractions.jsonl"

with open(output_file, "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item) + "\n")

print("Saved:", output_file)
valid_records = [
    item for item in results
    if item["status"] == "valid"
]

refund_count = sum(
    item["record"]["wants_refund"] is True
    for item in valid_records
)

null_subscriber_count = sum(
    item["record"]["subscriber_id"] is None
    for item in valid_records
)

# Every successful call_llm attempt makes one normal mock request.
# Additional mock requests are recovered rate-limit retries.
rate_limits_recovered = (
    mock_llm._state["calls"] - total_attempts
)

print("\nSTRUCTURED EXTRACTION RESULTS")
print("-----------------------------")

print("Total tickets:", len(tickets))
print("Valid on first attempt:", valid_first_attempt)
print("Valid after retry:", valid_after_retry)
print("Manual review:", manual_review)

print("\nFIRST-ATTEMPT FAILURE TYPES")
print("Invalid JSON:", first_failure_kinds["invalid_json"])
print("Valid JSON but schema invalid:",
      first_failure_kinds["schema_invalid"])

print("\nADDITIONAL STATISTICS")
print("Valid records:", len(valid_records))
print("Wants refund = True:", refund_count)
print("Null subscriber IDs:", null_subscriber_count)
print("Recovered rate-limit calls:", rate_limits_recovered)