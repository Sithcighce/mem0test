import json
import logging
from collections import deque

from .llm_client import LLMError
from .runtime import create_conversation_manager, request_assistant_reply

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('demo')


def main() -> None:
    manager = create_conversation_manager()
    recent_queries = deque(maxlen=6)

    print('Enter messages. Type /quit to exit, /ltm <text> to store long-term memory manually.')
    while True:
        user_input = input('User: ').strip()
        if user_input == '/quit':
            break
        if user_input.startswith('/ltm '):
            text = user_input[len('/ltm '):]
            stored = manager.evaluate_long_term_memory(text)
            print(f'Stored long-term memory: {stored}')
            continue

        recent_queries.append(user_input)
        context = manager.build_context(user_input)
        print('\n--- Context Snapshot ---')
        print(json.dumps(context, indent=2, ensure_ascii=False))
        print('------------------------\n')

        try:
            assistant_reply = request_assistant_reply(context)
        except LLMError as exc:
            assistant_reply = f'[LLM error: {exc}]'

        manager.ingest_exchange(user_input, assistant_reply)
        manager.evaluate_long_term_memory(assistant_reply)
        print(f'Assistant: {assistant_reply}')


if __name__ == '__main__':
    main()
