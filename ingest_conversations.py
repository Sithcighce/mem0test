import argparse
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

import ijson

from src.memory_pipeline import ConversationConfig, ConversationManager, Message
from src.token_utils import count_tokens

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest OpenAI conversation export into ConversationManager")
    parser.add_argument("input", type=Path, help="Path to conversations.json export")
    parser.add_argument("output", type=Path, help="Path to write serialized stripes/compressed history")
    parser.add_argument("--system-prompt", dest="system_prompt", default="You are a helpful assistant.")
    parser.add_argument("--max-context", dest="max_context", type=int, default=12_000)
    parser.add_argument("--dry-run", action="store_true", help="Do not write output, only print stats")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of conversations to ingest")
    return parser.parse_args()


def iter_conversations(path: Path) -> Iterator[dict]:
    with path.open("rb") as f:
        parser = ijson.items(f, "item", multiple_values=True)
        for obj in parser:
            yield obj


def coerce_text(fragment) -> str:
    if fragment is None:
        return ""
    if isinstance(fragment, str):
        return fragment
    if isinstance(fragment, (int, float, Decimal)):
        return str(fragment)
    if isinstance(fragment, bool):
        return "true" if fragment else "false"
    if isinstance(fragment, (list, tuple)):
        return "\n".join(filter(None, (coerce_text(item) for item in fragment)))
    if isinstance(fragment, dict):
        try:
            return json.dumps(fragment, ensure_ascii=False)
        except TypeError:
            return str(fragment)
    return str(fragment)


def iter_messages(mapping: dict, node_id: str) -> Iterator[Message]:
    seen = set()
    while node_id:
        if node_id in seen:
            break
        seen.add(node_id)
        node = mapping.get(node_id)
        if not node:
            break
        message = node.get("message")
        if message:
            author = message.get("author", {}).get("role", "user")
            content = message.get("content", {})
            text = ""
            if content.get("content_type") == "text":
                parts = content.get("parts") or []
                text = "\n".join(filter(None, (coerce_text(p) for p in parts)))
            else:
                text = coerce_text(content)
            text = text.strip()
            if text:
                yield Message(role=author, content=text)
        parent = node.get("parent")
        if not parent or parent == "client-created-root":
            break
        node_id = parent


def build_manager(system_prompt: str, max_context: int) -> ConversationManager:
    config = ConversationConfig(
        system_prompt=system_prompt,
        max_context_tokens=max_context,
    )

    def summarizer(window: Iterable[Message]) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in window)

    def compressor(text: str) -> str:
        return text

    def search(query: str, limit: int) -> List[str]:
        return []

    def writer(text: str):  # type: ignore[return-type]
        return None

    return ConversationManager(
        memory_client=None,
        summarizer=summarizer,
        compressor=compressor,
        relevance_search=search,
        write_to_long_term_memory=writer,
        config=config,
    )


def ingest_conversation(conv: dict, manager: ConversationManager) -> Tuple[int, int]:
    mapping = conv.get("mapping", {})
    node_id = conv.get("current_node")
    if not node_id:
        return 0, 0
    chronological = list(reversed(list(iter_messages(mapping, node_id))))

    total = 0
    stripes_before = len(manager.stripes)
    pending_user: Optional[str] = None

    for message in chronological:
        if message.role == "user":
            pending_user = coerce_text(message.content)
        elif message.role == "assistant":
            user_text = pending_user or ""
            manager.ingest_exchange(user_text, coerce_text(message.content))
            pending_user = None
        else:
            # Treat tool/other roles as assistant continuation
            manager.ingest_exchange(pending_user or "", coerce_text(message.content))
            pending_user = None
        total += 1

    # If conversation ended with user text but no assistant response, record stub
    if pending_user:
        manager.ingest_exchange(pending_user, "")

    stripes_after = len(manager.stripes)
    return total, stripes_after - stripes_before


def main() -> None:
    args = _parse_args()
    manager = build_manager(args.system_prompt, args.max_context)

    total_messages = 0
    total_stripes = 0

    for idx, conv in enumerate(iter_conversations(args.input), start=1):
        messages, new_stripes = ingest_conversation(conv, manager)
        total_messages += messages
        total_stripes += new_stripes
        if total_messages and total_messages % 1000 == 0:
            logger.info("Processed %d messages, stripes=%d, history_tokens=%d", total_messages, total_stripes, count_tokens(manager._format_messages(manager.history)))
        if args.limit and idx >= args.limit:
            break

    logger.info(
        "Finished ingest: messages=%d, stripes=%d, compressed=%d, history_tokens=%d",
        total_messages,
        total_stripes,
        len(manager.compressed_segments),
        count_tokens(manager._format_messages(manager.history)),
    )

    if not args.dry_run:
        payload = {
            "system_prompt": manager.system_prompt,
            "stripes": [stripe.summary for stripe in manager.stripes],
            "compressed": manager.compressed_segments,
            "history": [
                {"role": msg.role, "content": msg.content} for msg in manager.history
            ],
        }
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        logger.info("Saved state to %s", args.output)


if __name__ == "__main__":
    main()
