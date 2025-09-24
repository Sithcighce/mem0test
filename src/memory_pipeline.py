import logging
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

from .token_utils import count_tokens, merge_texts, truncate_tokens

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str
    content: str


@dataclass
class MemoryStripe:
    identifier: str
    summary: str


@dataclass
class ConversationConfig:
    system_prompt: str
    stripes_per_summary: int = 6
    max_context_tokens: int = 12000
    compression_window_tokens: int = 6000
    compression_target_tokens: int = 500
    summary_token_target: int = 200
    max_stripe_tokens: int = 1200
    max_long_term_tokens: int = 1800


class ConversationManager:
    def __init__(
        self,
        memory_client,
        summarizer: Callable[[Sequence[Message]], str],
        compressor: Callable[[str], str],
        relevance_search: Callable[[str, int], List[str]],
        write_to_long_term_memory: Optional[Callable[[str], Optional[str]]] = None,
        config: Optional[ConversationConfig] = None,
    ) -> None:
        self.memory_client = memory_client
        self.summarizer = summarizer
        self.compressor = compressor
        self.relevance_search = relevance_search
        self.write_to_long_term_memory = write_to_long_term_memory
        self.config = config or ConversationConfig(system_prompt="You are a helpful assistant.")

        self.history: List[Message] = []
        self._buffer_for_summary: List[Message] = []
        self.stripes: List[MemoryStripe] = []
        self.compressed_segments: List[str] = []
        self.cached_long_term: List[str] = []

    @property
    def system_prompt(self) -> str:
        return self.config.system_prompt

    def ingest_exchange(self, user_message: str, assistant_message: str) -> None:
        user_msg = Message(role="user", content=user_message)
        assistant_msg = Message(role="assistant", content=assistant_message)

        self.history.extend([user_msg, assistant_msg])
        self._buffer_for_summary.extend([user_msg, assistant_msg])

        if len(self._buffer_for_summary) >= self.config.stripes_per_summary * 2:
            window = self._buffer_for_summary[: self.config.stripes_per_summary * 2]
            summary_text = self.summarizer(window)
            summary_text = truncate_tokens(summary_text, self.config.summary_token_target)
            stripe_id = f"stripe-{len(self.stripes) + 1}"
            logger.info("Created summary %s (%d messages)", stripe_id, len(window))
            self.stripes.append(MemoryStripe(identifier=stripe_id, summary=summary_text))
            self._buffer_for_summary = self._buffer_for_summary[self.config.stripes_per_summary * 2 :]

    def build_context(self, latest_user_query: str) -> dict:
        retrieved_memory = self._retrieve_relevant_memories(latest_user_query)
        long_term_entries = list(self.cached_long_term) + list(retrieved_memory)
        stripes_slice = list(self.stripes[-self.config.stripes_per_summary :])

        def compose_context() -> tuple:
            stripes_text = truncate_tokens(
                merge_texts(stripe.summary for stripe in stripes_slice),
                self.config.max_stripe_tokens,
            )
            long_term_context = truncate_tokens(
                merge_texts(long_term_entries),
                self.config.max_long_term_tokens,
            )
            compressed_block = merge_texts(self.compressed_segments)
            history_block = self._format_messages(self.history)
            context_segments = [
                self.system_prompt,
                long_term_context,
                stripes_text,
                compressed_block,
                history_block,
                latest_user_query,
            ]
            combined_context = merge_texts(context_segments, "\n\n")
            token_count = count_tokens(combined_context)
            return (
                combined_context,
                token_count,
                stripes_text,
                long_term_context,
                compressed_block,
                history_block,
            )

        combined_context, token_count, stripes_text, long_term_context, compressed_block, history_block = compose_context()

        compressed_flag = False
        while token_count > self.config.max_context_tokens:
            if self.history:
                logger.info(
                    "Context has %d tokens (limit %d). Compressing earliest history chunk.",
                    token_count,
                    self.config.max_context_tokens,
                )
                self._compress_history()
                compressed_flag = True
            elif self.compressed_segments:
                removed = self.compressed_segments.pop(0)
                logger.info("Dropping oldest compressed segment (tokens=%d)", count_tokens(removed))
                compressed_flag = True
            elif stripes_slice:
                removed_stripe = stripes_slice.pop(0)
                logger.info("Dropping stripe %s to fit context.", removed_stripe.identifier)
            elif long_term_entries:
                long_term_entries.pop(0)
                logger.info("Dropping oldest long-term memory snippet to fit context.")
            else:
                break

            combined_context, token_count, stripes_text, long_term_context, compressed_block, history_block = compose_context()

        if compressed_flag and not self.compressed_segments:
            fallback = self.compressor(history_block)
            self.compressed_segments.append(
                truncate_tokens(fallback, self.config.compression_target_tokens)
            )
            combined_context, token_count, stripes_text, long_term_context, compressed_block, history_block = compose_context()

        return {
            "system_prompt": self.system_prompt,
            "long_term_memory": long_term_context,
            "stripes": stripes_text,
            "compressed_history": compressed_block,
            "history": history_block,
            "latest_query": latest_user_query,
            "full_context": combined_context,
            "token_count": token_count,
        }

    def load_state(
        self,
        stripes: Iterable[str] = (),
        compressed_segments: Iterable[str] = (),
        history: Iterable[dict] = (),
    ) -> None:
        """Preload manager with historical artifacts from serialized state."""
        self.stripes = []
        for idx, summary in enumerate(stripes, start=1):
            truncated = truncate_tokens(summary, self.config.summary_token_target)
            identifier = f"preloaded-{idx}"
            self.stripes.append(MemoryStripe(identifier=identifier, summary=truncated))

        self.compressed_segments = [
            truncate_tokens(segment, self.config.compression_target_tokens)
            for segment in compressed_segments
            if segment
        ]

        loaded_history: List[Message] = []
        for item in history:
            role = item.get("role", "user") if isinstance(item, dict) else "user"
            content = item.get("content", "") if isinstance(item, dict) else str(item)
            if content:
                loaded_history.append(Message(role=role, content=content))
        self.history = loaded_history

    def evaluate_long_term_memory(self, text: str) -> Optional[str]:
        if not text or not self.write_to_long_term_memory:
            return None
        stored_record = self.write_to_long_term_memory(text)
        if stored_record:
            logger.info("Persisted long-term memory entry.")
            self.cached_long_term.append(stored_record)
        return stored_record

    def _retrieve_relevant_memories(self, query: str) -> List[str]:
        try:
            return self.relevance_search(query, self.config.stripes_per_summary)
        except Exception as exc:
            logger.exception("Failed to load relevant memories: %s", exc)
            return []

    def _merge_long_term(self, retrieved: Iterable[str]) -> str:
        combined = list(self.cached_long_term)
        combined.extend(retrieved)
        return merge_texts(combined)

    def _format_messages(self, messages: Iterable[Message]) -> str:
        return merge_texts(f"{msg.role}: {msg.content}" for msg in messages)

    def _compress_history(self) -> None:
        if not self.history:
            return

        collected: List[Message] = []
        collected_tokens = 0
        remaining: List[Message] = []

        for message in self.history:
            msg_tokens = count_tokens(message.content)
            if not remaining and (collected_tokens + msg_tokens <= self.config.compression_window_tokens or not collected):
                collected.append(message)
                collected_tokens += msg_tokens
            else:
                remaining.append(message)

        if not collected:
            return

        text_to_compress = self._format_messages(collected)
        compressed = self.compressor(text_to_compress)
        truncated_compressed = truncate_tokens(compressed, self.config.compression_target_tokens)
        if truncated_compressed:
            self.compressed_segments.append(truncated_compressed)
        self.history = remaining


__all__ = [
    "Message",
    "MemoryStripe",
    "ConversationConfig",
    "ConversationManager",
]
