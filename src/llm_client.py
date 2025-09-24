import os
from typing import Dict, List, Optional

from litellm import completion

DEFAULT_MODEL = os.getenv("KIMI_MODEL", "moonshot-v1-8k")
DEFAULT_BASE_URL = os.getenv("KIMI_BASE_URL", os.getenv("NEXT_PUBLIC_KIMI_BASE_URL"))
DEFAULT_API_KEY = os.getenv("KIMI_API_KEY", os.getenv("NEXT_PUBLIC_KIMI_API_KEY"))


class LLMError(RuntimeError):
    pass


def _prepare_messages(user_prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def call_kimi(prompt: str, system_prompt: Optional[str] = None, max_output_tokens: int = 600) -> str:
    if not DEFAULT_API_KEY or not DEFAULT_BASE_URL:
        raise LLMError("KIMI_API_KEY and KIMI_BASE_URL environment variables are required")

    messages = _prepare_messages(prompt, system_prompt)
    response = completion(
        model=DEFAULT_MODEL,
        messages=messages,
        api_key=DEFAULT_API_KEY,
        api_base=DEFAULT_BASE_URL,
        max_tokens=max_output_tokens,
    )
    try:
        return response["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Unexpected response structure: {response}") from exc
