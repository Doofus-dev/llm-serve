"""Translated llama.cpp event feed."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.geometry import Size
from textual.reactive import reactive
from textual.widgets import RichLog
from textual.app import ComposeResult
from textual.widgets import Static

from tui.data.server_log import LogEvent, LogTailer, is_unformatted_event, render_event
from tui.data.throughput_history import PromptProgressTracker
from tui.paths import MAX_LOG_EVENTS


class LogPanel(RichLog):
    """Translated llama.cpp events plus consecutive-run counters for leftover lines.

    Collapsible drawer: ``g`` toggles a one-line summary strip (last event,
    +N unseen, red dot on error). The feed stays mounted, so the tailer and
    event buffer survive while collapsed.
    """

    collapsed: reactive[bool] = reactive(False)

    def __init__(self, **kwargs):
        super().__init__(
            markup=True,
            wrap=True,
            highlight=False,
            max_lines=MAX_LOG_EVENTS * 2,  # headroom over the event list budget
            auto_scroll=False,
            **kwargs,
        )
        self._tailer = LogTailer()
        self._polled_path: Path | None = None
        self._prompt_progress = PromptProgressTracker()
        self._events: list[LogEvent] = []
        self._show_info = False
        self._empty_shown = False
        self._last_strip_count = 0
        self._line_count_label: str | None = None
        self._unseen = 0
        self._has_error = False

    @property
    def prompt_progress(self) -> PromptProgressTracker:
        """Real prefill progress from the log ``progress =`` lines."""
        return self._prompt_progress

    def compose(self) -> ComposeResult:
        yield Static("LOGS", classes="card-title", id="logs-title")
        yield Static("", classes="log-summary", id="logs-summary")

    def watch_collapsed(self, value: bool) -> None:
        self.set_class(value, "collapsed")
        if not value:
            self._unseen = 0
        self._render_summary()
        self.refresh()

    def toggle_collapsed(self) -> bool:
        self.collapsed = not self.collapsed
        return self.collapsed

    def _summary_event(self) -> LogEvent | None:
        if self._events:
            return self._events[-1]
        return None

    def _render_summary(self) -> None:
        try:
            summary = self.query_one("#logs-summary", Static)
        except Exception:
            return
        if not self.collapsed:
            summary.remove_class("log-summary")
            summary.add_class("log-hidden")
            summary.renderable = ""
            return
        summary.remove_class("log-hidden")
        summary.add_class("log-summary")
        text = Text()
        event = self._summary_event()
        if event is None:
            text.append("logs collapsed", style="dim")
        else:
            if self._has_error:
                text.append("● ", style="red")
            last = render_event(event)
            plain = str(last)
            if len(plain) > 44:
                plain = "…" + plain[-43:]
            text.append(plain, style="dim")
            if self._unseen:
                text.append(f"  +{self._unseen}", style="yellow")
        summary.renderable = text

    def on_click(self, event) -> None:
        if self.collapsed:
            self.toggle_collapsed()

    def on_mount(self) -> None:
        if self.collapsed:
            self.set_class(True, "collapsed")
            self._render_summary()

    def _render_line_count(self) -> None:
        """Show a faint line counter when the log is scrolled."""
        count = len(self.lines)
        if self.scroll_offset.y > 0 and count > 0:
            self._line_count_label = f"{count} lines"
        else:
            self._line_count_label = None

    def _should_follow(self) -> bool:
        if self.is_vertical_scrollbar_grabbed:
            return False
        return self.is_vertical_scroll_end

    def _is_visible(self, event: LogEvent) -> bool:
        return self._show_info or not is_unformatted_event(event)

    def poll_file(self, path: Path) -> None:
        if self._polled_path != path:
            self._polled_path = path
            self._tailer.reset()
            self._prompt_progress.clear()
            self._events.clear()
            self._last_strip_count = 0
            self._empty_shown = False
        try:
            exists = path.exists()
            new_events, full_reload = self._tailer.poll(path)
        except OSError as e:
            self._tailer.reset()
            self._prompt_progress.clear()
            self._events.clear()
            self._last_strip_count = 0
            self.clear()
            self.write(f"[$error]log read error: {e}[/]", scroll_end=True)
            self._empty_shown = False
            return

        if not exists:
            if not self._empty_shown:
                self.clear()
                self._events.clear()
                self._last_strip_count = 0
                self.write("[dim]no log file yet[/]", scroll_end=True)
                self._empty_shown = True
            return

        for event in new_events:
            if event.kind == "prefill" and event.progress is not None:
                self._prompt_progress.note(
                    event.id_task,
                    event.progress,
                    event.prompt_tokens or 0,
                    event.prompt_tps or 0.0,
                )

        if not new_events:
            if not self._events and not self._empty_shown:
                self._show_empty()
            return

        if full_reload:
            self._events = list(new_events[-MAX_LOG_EVENTS:])
            self._rerender(follow=True)
            return

        follow = self._should_follow()
        replaced = False
        appended: list[LogEvent] = []
        for event in new_events:
            if event.replace_last and self._events:
                self._events[-1] = event
                replaced = True
            else:
                self._events.append(event)
                appended.append(event)
        trimmed = False
        if len(self._events) > MAX_LOG_EVENTS:
            self._events = self._events[-MAX_LOG_EVENTS:]
            trimmed = True

        if trimmed:
            self._rerender(follow=follow)
            return
        if replaced and appended:
            self._rerender(follow=follow)
            return
        if replaced:
            last = self._events[-1]
            if self._is_visible(last):
                self._rewrite_last(follow=follow)
            return
        self._empty_shown = False
        for event in appended:
            written = self._write_event(event, follow=follow)
            if written:
                self._last_strip_count = written
        self._note_new_events(appended)

    def _note_new_events(self, appended: list[LogEvent]) -> None:
        if not appended:
            return
        if any(event.kind in ("error", "warn") for event in appended):
            self._has_error = True
        if self.collapsed:
            self._unseen += len(appended)
            self._render_summary()

    def _show_empty(self) -> None:
        self.clear()
        self._last_strip_count = 0
        self.write("[dim center]○ no events yet[/]\n[dim bold center]Press L to launch[/]", scroll_end=True)
        self._empty_shown = True

    def _write_event(self, event: LogEvent, *, follow: bool) -> int:
        if not self._is_visible(event):
            return 0
        before = len(self.lines)
        self.write(render_event(event), scroll_end=follow)
        return max(0, len(self.lines) - before)

    def _drop_last_strips(self, count: int) -> None:
        if count <= 0 or count > len(self.lines):
            return
        del self.lines[-count:]
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        self.refresh()

    def _rewrite_last(self, *, follow: bool) -> None:
        if not self._events:
            self._show_empty()
            return
        self._empty_shown = False
        if self._last_strip_count:
            self._drop_last_strips(self._last_strip_count)
        self._last_strip_count = self._write_event(self._events[-1], follow=follow)

    def _rerender(self, *, follow: bool | None = None) -> None:
        if follow is None:
            follow = self._should_follow()
        pinned_y = self.scroll_y
        self.clear()
        self._last_strip_count = 0
        if not self._events:
            self._show_empty()
            return
        self._empty_shown = False
        last_written = 0
        for event in self._events:
            written = self._write_event(event, follow=False)
            if written:
                last_written = written
        self._last_strip_count = last_written
        if follow:
            self.scroll_end(animate=False, immediate=True, x_axis=False)
        else:
            self.scroll_to(y=pinned_y, animate=False, immediate=True)
        self._render_line_count()

    def toggle_info(self) -> bool:
        self._show_info = not self._show_info
        self._rerender()
        return self._show_info
