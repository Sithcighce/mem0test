import json
import logging
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from mem0 import MemoryClient

from .llm_client import LLMError, call_kimi
from .memory_pipeline import ConversationConfig, ConversationManager, Message
from .token_utils import truncate_tokens

logger = logging.getLogger(__name__)

DEFAULT_SUMMARY_TARGET = 200
DEFAULT_COMPRESSION_TARGET = 500
DEFAULT_MAX_OUTPUT_TOKENS = 800


def init_memory_client() -> MemoryClient:
    api_key = os.getenv("MEM0_API_KEY")
    if not api_key:
        logger.warning("MEM0_API_KEY not set. Using default local storage for mem0.")
    return MemoryClient(api_key=api_key)


def _summarize_window(messages: Sequence[Message], *, token_limit: int) -> str:
    text_block = "\n".join(f"{m.role}: {m.content}" for m in messages)
    prompt = (
        "Please summarize the following dialogue into at most 200 tokens. "
        "Retain key facts, decisions, goals, and user preferences.\n\n"
        f"{text_block}"
    )
    summary = call_kimi(prompt, system_prompt="You compress chat history segments.")
    return truncate_tokens(summary, token_limit)


def _compress_history(history_text: str, *, token_limit: int) -> str:
    prompt = (
        "Compress the following conversation history into <= 500 tokens. "
        "Keep irreversible decisions, facts, commitments, and unresolved items.\n\n"
        f"{history_text}"
    )
    compressed = call_kimi(prompt, system_prompt="You compress long chat histories.")
    return truncate_tokens(compressed, token_limit)


def _search_relevant_memories(query: str, limit: int) -> List[str]:
    client = init_memory_client()
    results = client.search_memory(query=query, limit=limit)
    memories: List[str] = []
    for item in results:
        memory_text = item.get("memory") if isinstance(item, dict) else item
        if memory_text:
            memories.append(memory_text)
    return memories


def _write_long_term_memory(text: str) -> str:
    client = init_memory_client()
    payload = {"memory": text}
    record = client.create_memory(payload)
    return json.dumps(record, ensure_ascii=False)


def _maybe_load_state(manager: ConversationManager, path: Optional[Path] = None) -> None:
    path = path or _get_preload_path()
    if not path:
        return
    if not path.exists():
        logger.warning("Preloaded state file %s not found.", path)
        return
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse preloaded state %s: %s", path, exc)
        return
    stripes = data.get("stripes", [])
    compressed = data.get("compressed", [])
    history = data.get("history", [])
    manager.load_state(stripes=stripes, compressed_segments=compressed, history=history)
    logger.info(
        "Loaded preloaded state: stripes=%d compressed=%d history=%d",
        len(manager.stripes),
        len(manager.compressed_segments),
        len(manager.history),
    )


def _get_preload_path() -> Optional[Path]:
    env_path = os.getenv("PRELOADED_STATE_FILE")
    if not env_path:
        return None
    return Path(env_path)


def create_conversation_manager() -> ConversationManager:
    summary_target = int(os.getenv("SUMMARY_TOKEN_TARGET", DEFAULT_SUMMARY_TARGET))
    compression_target = int(os.getenv("COMPRESSION_TOKEN_TARGET", DEFAULT_COMPRESSION_TARGET))

    config = ConversationConfig(
        system_prompt=os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful assistant who tracks memories carefully.",
        ),
        stripes_per_summary=int(os.getenv("STRIPES_PER_SUMMARY", 6)),
        max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", 12_000)),
        compression_window_tokens=int(os.getenv("COMPRESSION_WINDOW_TOKENS", 6000)),
        compression_target_tokens=compression_target,
        summary_token_target=summary_target,
        max_stripe_tokens=int(os.getenv("MAX_STRIPE_TOKENS", 1200)),
        max_long_term_tokens=int(os.getenv("MAX_LONG_TERM_TOKENS", 1800)),
    )

    def summarizer(window: Sequence[Message]) -> str:
        if not window:
            return ""
        return _summarize_window(window, token_limit=config.summary_token_target)

    def compressor(text: str) -> str:
        if not text:
            return ""
        return _compress_history(text, token_limit=config.compression_target_tokens)

    manager = ConversationManager(
        memory_client=init_memory_client(),
        summarizer=summarizer,
        compressor=compressor,
        relevance_search=_search_relevant_memories,
        write_to_long_term_memory=_write_long_term_memory,
        config=config,
    )

    _maybe_load_state(manager)
    return manager


def request_assistant_reply(context: dict, *, max_output_tokens: Optional[int] = None) -> str:
    max_tokens = max_output_tokens or int(
        os.getenv("ASSISTANT_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)
    )
    return call_kimi(
        prompt=context["full_context"],
        system_prompt=context["system_prompt"],
        max_output_tokens=max_tokens,
    )


__all__ = [
    "LLMError",
    "ConversationManager",
    "create_conversation_manager",
    "request_assistant_reply",
]
