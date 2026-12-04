
import os
import time
import warnings
import requests
import mock_llm


# Configuration
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the LLM and return its response text.

    Uses the offline mock by default.
    Set LLM_MODE=live to use the real OpenRouter API.
    Retries HTTP 429 errors up to three times.
    """

    # Check whether we are using offline or live mode
    mode = os.getenv("LLM_MODE", "offline").lower()

    # Prepare request headers and payload
    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is missing.")

        url = os.getenv("LLM_URL", mock_llm.URL)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    elif mode == "offline":
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer offline-test-key",
            "Content-Type": "application/json"
        }

    else:
        raise ValueError("LLM_MODE must be 'offline' or 'live'.")

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Try the request: 1 initial attempt + 3 retries
    for attempt in range(4):

        if mode == "live":
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=30
            )
        else:
            response = mock_llm.post(
                url,
                headers=headers,
                json=payload
            )

        # Successful response
        if response.status_code == 200:
            result = response.json()

            answer = result["choices"][0]["message"]["content"]
            finish_reason = result["choices"][0]["finish_reason"]

            if finish_reason == "length":
                warnings.warn(
                    "The response was shortened because max_tokens was reached."
                )

            return answer

        # Retry only when the server returns 429
        elif response.status_code == 429:

            if attempt < 3:
                delay = BASE_DELAY * (2 ** attempt)
                print(f"Rate limited. Retrying in {delay} seconds...")
                time.sleep(delay)

            else:
                raise RuntimeError(
                    "LLM request failed: rate limit exceeded after 3 retries."
                )

        # Do not retry other errors
        else:
            raise RuntimeError(
                f"LLM request failed with status code "
                f"{response.status_code}: {response.text}"
            )
