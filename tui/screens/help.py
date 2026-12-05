"""F1 help modal — keys, panels, and tips."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Label, Static


HELP_BINDINGS = [
    Binding("escape", "close_help", "Close"),
    Binding("f1", "close_help", "Close"),
]


class HelpScreen(ModalScreen[None]):
    """Full-screen help overlay with keys, panel descriptions, and tips."""

    CSS = """\
    HelpScreen {
        align: center middle;
    }
    #help-modal {
        width: 90%;
        height: 85%;
        background: $surface;
        border: round $primary;
        padding: 1 2;
    }
    #help-modal .help-title {
        height: 1;
        margin: 0;
        padding: 0 1;
        color: $foreground;
        text-style: bold;
        border-bottom: solid $border;
        background: $panel;
    }
    #help-scroll {
        height: 1fr;
        overflow-y: auto;
        padding: 1 1;
    }
    .help-section {
        color: $accent;
        text-style: bold;
        margin-top: 2;
        margin-bottom: 0;
    }
    .help-section:first-child {
        margin-top: 0;
    }
    .help-row {
        color: $foreground;
        margin-left: 2;
    }
    .help-key {
        color: $primary;
    }
    .help-desc {
        color: $text-muted;
    }
    .help-tip {
        color: $text-muted;
        margin-left: 2;
    }
    """

    BINDINGS = HELP_BINDINGS

    def compose(self) -> ComposeResult:
        with Vertical(id="help-modal"):
            yield Label("llm-serve — Help", classes="help-title")
            with Vertical(id="help-scroll"):
                # --- Keys section ---
                yield Label("Keys", classes="help-section")
                yield Static(
                    "Navigation\n"
                    "  Tab        Models ↔ Aliases\n"
                    "  ↑↓         Move selection\n"
                    "  1-5        Activate preset (or pin it on an alias)",
                    classes="help-row",
                )
                yield Static(
                    "Run (models or aliases pane)\n"
                    "  L          Launch (several at once)\n"
                    "  S          Stop selected, or the tracked server",
                    classes="help-row",
                )
                yield Static(
                    "Models pane (model or preset selected)\n"
                    "  E          Edit profile / preset\n"
                    "  P          Pick quantization\n"
                    "  N          New preset\n"
                    "  C          Compare two presets\n"
                    "  D          Delete",
                    classes="help-row",
                )
                yield Static(
                    "Aliases pane\n"
                    "  E          Rename alias\n"
                    "  Esc        Cancel rename dialog\n"
                    "  N          New alias\n"
                    "  D          Delete alias\n"
                    "  ←→         Change target model",
                    classes="help-row",
                )
                yield Static(
                    "Next launch / logs\n"
                    "  R          Remote on/off (STATUS switch + next launch)\n"
                    "  V          Log verbosity (next launch)\n"
                    "  O          Extra info lines on/off",
                    classes="help-row",
                )
                yield Static(
                    "App\n"
                    "  H          Hub (browse/download models)\n"
                    "  B          Benchmark (Prompt t/s / Gen t/s on local GGUFs)\n"
                    "  T          Cycle theme\n"
                    "  F1         This help\n"
                    "  Q          Quit",
                    classes="help-row",
                )

                # --- Panels section ---
                yield Label("Panels", classes="help-section")
                yield Static(
                    "Top bar\n"
                    "  Live port, PID, and uptime; several models show N running.",
                    classes="help-row",
                )
                yield Static(
                    "STATUS panel (right)\n"
                    "  Server state, model name, device memory total and gauge\n"
                    "  with health label, then a per-process table (name, PID,\n"
                    "  VRAM, RAM). * marks the tracked llama-server; leftover\n"
                    "  or extra GPU clients appear when present. Green =\n"
                    "  healthy, yellow = warning, red = critical.",
                    classes="help-row",
                )
                yield Static(
                    "Throughput (inside STATUS)\n"
                    "  Tokens/sec sparkline in the THROUGHPUT column. New\n"
                    "  samples enter on the right; a faint fill appears under\n"
                    "  the line after enough ticks. Captions below: rolling\n"
                    "  average, then peak / min / trend for the visible window.\n"
                    "  While generating: live t/s, health, and ms/token.",
                    classes="help-row",
                )
                yield Static(
                    "Log panel (bottom)\n"
                    "  Server output in real time. Cycle verbosity with V:\n"
                    "  TRACE → INFO → WARN → ERROR. Toggle extra info lines\n"
                    "  with O (context length, cache hits, etc.).",
                    classes="help-row",
                )
                yield Static(
                    "Model nav (left, top)\n"
                    "  List of models and presets. Green dot = has baseline,\n"
                    "  dim dot = no baseline yet. Select a model or preset\n"
                    "  to launch it.",
                    classes="help-row",
                )
                yield Static(
                    "Alias nav (left, bottom)\n"
                    "  Named launch shortcuts pointing at a model + preset.\n"
                    "  Use ←→ to change the target model for an alias.",
                    classes="help-row",
                )

                # --- Tips section ---
                yield Label("Tips", classes="help-section")
                yield Static(
                    "• Switch presets with 1-5 while a model is selected —\n"
                    "  the server restarts with the new preset's parameters.",
                    classes="help-tip",
                )
                yield Static(
                    "• Press L to launch, S to stop.",
                    classes="help-tip",
                )
                yield Static(
                    "• A yellow bar at the top means this llama.cpp is behind\n"
                    "  upstream or cannot load a local model's architecture.\n"
                    "  Quit (q), then run:  llm-serve update",
                    classes="help-tip",
                )
                yield Static(
                    "• Press E on a model or preset to edit its parameters.\n"
                    "  Use F2 inside the editor for parameter help beside the field.",
                    classes="help-tip",
                )
                yield Static(
                    "• Press H to open the Hub and browse/download models\n"
                    "  from Hugging Face. Caps chips show vision/audio\n"
                    "  (mmproj projector), MTP (mtp- draft), and tools.\n"
                    "  File rows label those add-ons. Downloading a quant\n"
                    "  also pulls missing projector and MTP files. Enable\n"
                    "  vision/MTP on the main list or the edit page.",
                    classes="help-tip",
                )
                yield Static(
                    "• Press B for Benchmark: Run selected (cursor if none) or Run all, one at a time\n"
                    "  llama-bench (pp 512 / tg 128 / 5 reps) on this machine.\n"
                    "  Results save in tui-benchmarks.json with a hardware\n"
                    "  fingerprint so another host's numbers can sit beside\n"
                    "  yours. This is not the live STATUS t/s sampler.",
                    classes="help-tip",
                )
                yield Static(
                    "• Remote mode (R) launches the server on a remote host\n"
                    "  instead of locally. Configure in settings.",
                    classes="help-tip",
                )

    def action_close_help(self) -> None:
        self.dismiss(None)
