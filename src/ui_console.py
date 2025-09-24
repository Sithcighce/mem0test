import json
from typing import Dict, Tuple

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .llm_client import LLMError
from .runtime import create_conversation_manager, request_assistant_reply
from .token_utils import count_tokens

console = Console()
MAX_SECTION_CHARS = int(1_500)


def _shorten(text: str, limit: int = MAX_SECTION_CHARS) -> str:
    if not text:
        return "[dim]- empty -[/dim]"
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[dim]... truncated ({len(text) - limit} chars omitted) ...[/dim]"


def _section_tokens(sections: Dict[str, str]) -> Dict[str, int]:
    return {name: count_tokens(value) for name, value in sections.items()}


def _render_context(context: dict) -> Tuple[Table, Panel, Panel, Panel, Panel, Panel]:
    sections = {
        "System Prompt": context.get("system_prompt", ""),
        "Long-term Memory": context.get("long_term_memory", ""),
        "Stripes": context.get("stripes", ""),
        "Compressed History": context.get("compressed_history", ""),
        "History": context.get("history", ""),
        "Latest Query": context.get("latest_query", ""),
        "Full Context": context.get("full_context", ""),
    }
    tokens = _section_tokens(sections)

    table = Table(title="Token Usage per Section", box=box.SIMPLE_HEAVY)
    table.add_column("Section")
    table.add_column("Tokens", justify="right")
    for key in ["System Prompt", "Long-term Memory", "Stripes", "Compressed History", "History", "Latest Query"]:
        table.add_row(key, str(tokens.get(key, 0)))
    table.add_row("[bold]Full Context[/bold]", f"[bold]{tokens.get('Full Context', 0)}[/bold]")

    stripes_panel = Panel(
        _shorten(context.get("stripes", "")),
        title=f"Stripes (tokens={tokens.get('Stripes', 0)})",
        border_style="cyan",
    )
    ltm_panel = Panel(
        _shorten(context.get("long_term_memory", "")),
        title=f"Long-term Memory (tokens={tokens.get('Long-term Memory', 0)})",
        border_style="magenta",
    )
    compressed_panel = Panel(
        _shorten(context.get("compressed_history", "")),
        title=f"Compressed History (tokens={tokens.get('Compressed History', 0)})",
        border_style="yellow",
    )
    history_panel = Panel(
        _shorten(context.get("history", "")),
        title=f"Recent History (tokens={tokens.get('History', 0)})",
        border_style="green",
    )
    system_panel = Panel(
        _shorten(context.get("system_prompt", "")),
        title=f"System Prompt (tokens={tokens.get('System Prompt', 0)})",
        border_style="blue",
    )

    return table, stripes_panel, ltm_panel, compressed_panel, history_panel, system_panel


def run_console() -> None:
    manager = create_conversation_manager()
    console.print("[bold cyan]Interactive Memory Console[/bold cyan]")
    console.print("Commands: /quit, /ltm <text>")

    while True:
        user_input = console.input("[bold green]You> [/bold green]").strip()
        if user_input == "/quit":
            break
        if user_input.startswith("/ltm "):
            text = user_input[len("/ltm "):]
            stored = manager.evaluate_long_term_memory(text)
            console.print(f"[cyan]Stored long-term memory:[/] {stored}")
            continue

        context = manager.build_context(user_input)
        table, stripes_panel, ltm_panel, compressed_panel, history_panel, system_panel = _render_context(context)

        try:
            assistant_reply = request_assistant_reply(context)
        except LLMError as exc:
            assistant_reply = f"[LLM error: {exc}]"

        manager.ingest_exchange(user_input, assistant_reply)
        manager.evaluate_long_term_memory(assistant_reply)

        console.rule("[bold blue]Context Breakdown[/bold blue]")
        console.print(table)
        console.print(system_panel)
        console.print(stripes_panel)
        console.print(ltm_panel)
        console.print(compressed_panel)
        console.print(history_panel)
        console.print(Panel(_shorten(assistant_reply, limit=800), title="Assistant Reply", border_style="white"))

    console.print("[bold]Goodbye![/bold]")


if __name__ == "__main__":
    run_console()
