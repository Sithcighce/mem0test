import math
from typing import Iterable

from tiktoken import get_encoding

_DEFAULT_ENCODER = get_encoding('cl100k_base')


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_DEFAULT_ENCODER.encode(text))


def truncate_tokens(text: str, max_tokens: int) -> str:
    if not text:
        return text
    tokens = _DEFAULT_ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated = _DEFAULT_ENCODER.decode(tokens[:max_tokens])
    return truncated


def merge_texts(texts: Iterable[str], separator: str = '\n') -> str:
    return separator.join(filter(None, texts))


def approx_tokens_from_chars(char_count: int, ratio: float = 4.0) -> int:
    return math.ceil(char_count / ratio)

