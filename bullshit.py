"""Chat with the model served by llama.cpp's OpenAI-compatible server.

Usage: python bullshit.py "your message here"
"""
import sys

import requests

from config import SYSTEM_PROMPT

BASE_URL = "http://127.0.0.1:8080/v1"

user_message = " ".join(sys.argv[1:]) or "yo what are you up to"

payload = {
    "model": "qwen3.5-2b local",
    "messages": [
        # Same system prompt the model was trained with
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ],
    "temperature": 0.7,
    "max_tokens": 512,
    # Disable thinking/reasoning mode via chat template arguments
    "chat_template_kwargs": {
        "enable_thinking": False
    }
}

print("Sending request to llama.cpp...")

try:
    response = requests.post(
        f"{BASE_URL}/chat/completions",
        json=payload,
        timeout=120
    )

    print("HTTP status:", response.status_code)
    response.raise_for_status()

    result = response.json()
    message = result["choices"][0]["message"]

    print("\nContent:")
    print(message.get("content"))

    # When thinking is disabled, reasoning_content will likely be None or empty
    print("\nReasoning content:")
    print(message.get("reasoning_content"))

except requests.exceptions.RequestException as e:
    print("Request failed:", repr(e))
