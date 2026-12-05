"""Persistent strip shown when this checkout's llama.cpp is behind or incomplete."""

from __future__ import annotations

from textual.widgets import Static


class LlamaUpdateBanner(Static):
    """Hidden until llama.cpp needs a pull or rebuild. Stays up until quit."""

    DEFAULT_CSS = """
    LlamaUpdateBanner {
        height: 0;
        overflow: hidden;
        padding: 0;
        border: none;
    }

    LlamaUpdateBanner.visible {
        height: auto;
        padding: 0 1;
        color: $warning;
        background: #3a2e14;
        border-bottom: solid $warning;
    }
    """

    def show_lines(self, lines: tuple[str, ...] | list[str]) -> None:
        text = "\n".join(lines).strip()
        if not text:
            self.update("")
            self.remove_class("visible")
            return
        self.update(text)
        self.add_class("visible")
