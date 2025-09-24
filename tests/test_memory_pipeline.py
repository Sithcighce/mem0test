from src.memory_pipeline import ConversationConfig, ConversationManager, Message


def stub_summarizer(messages):
    return " | ".join(f"{m.role}:{m.content}" for m in messages)


def stub_compressor(text: str) -> str:
    return f"COMPRESSED:{text[:50]}"


def stub_search(query: str, limit: int):
    return [f"mem-{query}-{i}" for i in range(limit)]


def stub_write(text: str):
    return f"LTM:{text[:30]}"


def make_manager(**kwargs) -> ConversationManager:
    config = ConversationConfig(
        system_prompt="system",
        stripes_per_summary=6,
        max_context_tokens=200,
        compression_window_tokens=80,
        compression_target_tokens=40,
    )
    return ConversationManager(
        memory_client=None,
        summarizer=kwargs.get("summarizer", stub_summarizer),
        compressor=kwargs.get("compressor", stub_compressor),
        relevance_search=kwargs.get("search", stub_search),
        write_to_long_term_memory=kwargs.get("writer", stub_write),
        config=config,
    )


def test_summary_created_after_six_pairs():
    manager = make_manager()
    for idx in range(6):
        manager.ingest_exchange(f"user {idx}", f"assistant {idx}")
    assert len(manager.stripes) == 1
    assert "user 0" in manager.stripes[0].summary
    assert "assistant 5" in manager.stripes[0].summary


def test_context_includes_expected_sections():
    manager = make_manager()
    for idx in range(3):
        manager.ingest_exchange(f"hello {idx}", f"reply {idx}")
    ctx = manager.build_context("latest question")
    assert ctx["system_prompt"] == "system"
    assert "mem-latest question" in ctx["long_term_memory"]
    assert "user: hello" in ctx["history"]
    assert ctx["latest_query"] == "latest question"
    assert ctx["token_count"] > 0


def test_history_compression_reduces_history():
    manager = make_manager(
        summarizer=stub_summarizer,
        compressor=stub_compressor,
    )
    for idx in range(20):
        text = "message " + str(idx) + " " + ("lorem ipsum " * 10)
        manager.ingest_exchange(text, text)
    ctx = manager.build_context("trigger compression")
    assert manager.compressed_segments, "Expected compressed history chunks"
    assert len(manager.history) < 40, "History should be trimmed after compression"
    assert ctx["token_count"] <= manager.config.max_context_tokens


def test_long_term_memory_writer_appends_cache():
    manager = make_manager()
    result = manager.evaluate_long_term_memory("persistent fact")
    assert result.startswith("LTM:persistent")
    assert result in manager.cached_long_term


def test_load_state_preloads_artifacts():
    manager = make_manager()
    stripes = ["summary one", "summary two"]
    compressed = ["comp1", "comp2"]
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    manager.load_state(stripes=stripes, compressed_segments=compressed, history=history)
    assert len(manager.stripes) == 2
    assert manager.stripes[0].identifier == "preloaded-1"
    assert manager.compressed_segments
    assert len(manager.history) == 2
    ctx = manager.build_context("new question")
    assert "summary one" in ctx["stripes"]
