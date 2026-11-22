"""Rolling throughput history, live rate computation, and sparkline rendering."""

from __future__ import annotations

import time
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Literal

from rich.text import Text

from tui.data.stats import Metrics
from tui.theme import (
    ACCENT,
    ACCENT_STYLE,
    DIM_STYLE,
    ERR,
    ERR_STYLE,
    OK_STYLE,
    WARN,
    WARN_STYLE,
)

# Unicode block steps for the sparkline line and optional fill row.
_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"
_FILL_BLOCKS = " ░▒▓█"
_PREFILL_BLOCKS = "░█"

# Fixed display width — must fit the THROUGHPUT column without wrapping.
SPARKLINE_WIDTH = 40
PREFILL_BAR_WIDTH = 12
# Visible samples before the sparkline grows a fill row under the line.
_AREA_MIN_SAMPLES = 20
_TREND_UP = 1.10
_TREND_DOWN = 0.90

ThroughputSource = Literal["slots", "metrics_delta", "metrics_gauge", "idle"]
RequestStage = Literal["idle", "queued", "prefill", "generating"]

_STAGE_STRIP = (
    ("idle", "idle"),
    ("queue", "queued"),
    ("cache", "cache"),
    ("prefill", "prefill"),
    ("generate", "generating"),
)
_ACTIVE_STAGES = frozenset({"prefill", "generating"})


@dataclass
class SlotSnapshot:
    n_decoded: int = 0
    n_prompt_processed: int = 0
    n_prompt_total: int = 0
    n_prompt_cache: int = 0
    is_processing: bool = False
    id_task: int | None = None

    @property
    def in_prefill(self) -> bool:
        """True while a slot is processing prompt tokens but has not generated yet."""
        if not self.is_processing or self.n_decoded > 0:
            return False
        if self.n_prompt_total > 0:
            return self.n_prompt_processed < self.n_prompt_total
        return True


@dataclass
class LastRequest:
    prompt_tokens: int = 0
    cache_tokens: int = 0
    gen_tokens: int = 0
    gen_tps: float = 0.0


@dataclass
class PromptProgress:
    """Real prefill progress for the current in-flight prompt.

    ``n_prompt_tokens`` on ``/slots`` is the in-progress ``-b`` buffer, which
    jumps by one batch before ``n_prompt_tokens_processed`` catches up, so it
    is not the prompt total. The log ``prompt processing ... progress =`` line
    is ``prompt.n_tokens() / task->n_tokens()`` and is the only fraction with
    the real total, so it drives the percent here.
    """

    task_id: int | None = None
    frac: float = 0.0
    processed: int = 0
    total: int = 0
    tps: float = 0.0
    finished: bool = False


class PromptProgressTracker:
    """Track the latest prompt-processing log line per slot task.

    Fed from the log events the TUI already parses (``LogEvent.progress`` on
    ``kind="prefill"``). The in-flight task is the most recent one that has
    not finished, or the most recent one overall within ``FINISH_HOLD_S``
    (prefill may end before the final ``progress = 1.00`` line is flushed).
    """

    FINISH_HOLD_S = 2.0

    def __init__(self) -> None:
        self._by_task: dict[int, PromptProgress] = {}
        self._last_update: float | None = None
        self._next_anon = 0

    def clear(self) -> None:
        self._by_task.clear()
        self._last_update = None
        self._next_anon = 0

    def note(self, task_id: int | None, frac: float, processed: int, tps: float) -> None:
        if task_id is None:
            task_id = self._next_anon
            self._next_anon += 1
        if not (0.0 <= frac <= 1.0):
            return
        if task_id not in self._by_task:
            self._by_task[task_id] = PromptProgress(
                task_id=task_id, frac=frac, processed=processed, tps=tps
            )
        progress = self._by_task[task_id]
        progress.frac = max(progress.frac, frac)
        progress.processed = max(progress.processed, processed)
        if tps > 0:
            progress.tps = tps
        if frac >= 1.0:
            progress.finished = True
        if processed > 0:
            total = round(processed / frac) if 0.0 < frac < 1.0 else processed
            progress.total = max(progress.total, total)
        self._last_update = time.monotonic()
        if len(self._by_task) > 64:
            for key in list(self._by_task)[: len(self._by_task) - 64]:
                del self._by_task[key]

    def current(self) -> PromptProgress | None:
        if not self._by_task:
            return None
        now = time.monotonic()
        if self._last_update is not None and now - self._last_update > self.FINISH_HOLD_S:
            return None
        unfinished = [p for p in self._by_task.values() if not p.finished]
        pool = unfinished or list(self._by_task.values())
        return max(pool, key=lambda p: p.processed)


@dataclass
class LiveThroughput:
    gen_tps: float = 0.0
    prompt_tps: float = 0.0
    source: ThroughputSource = "idle"
    stage: RequestStage = "idle"
    n_prompt_processed: int = 0
    n_prompt_total: int = 0
    n_prompt_cache: int = 0
    n_decoded: int = 0
    requests_deferred: int = 0
    last_request: LastRequest | None = None


def summarize_slots(slots: list | None) -> SlotSnapshot | None:
    """Aggregate token progress across active slots."""
    if not slots:
        return None

    snap = SlotSnapshot()
    for slot in slots:
        if not slot.get("is_processing"):
            continue
        snap.is_processing = True
        snap.n_prompt_processed += int(slot.get("n_prompt_tokens_processed", 0) or 0)
        snap.n_prompt_total += int(slot.get("n_prompt_tokens", 0) or 0)
        snap.n_prompt_cache += int(slot.get("n_prompt_tokens_cache", 0) or 0)
        task_id = slot.get("id_task")
        if isinstance(task_id, int) and task_id >= 0:
            snap.id_task = task_id

        next_token = slot.get("next_token")
        if isinstance(next_token, list) and next_token:
            snap.n_decoded += int(next_token[0].get("n_decoded", 0) or 0)
        elif isinstance(next_token, dict):
            snap.n_decoded += int(next_token.get("n_decoded", 0) or 0)

    return snap


def _direct_slot_rates(slots: list | None) -> tuple[float, float]:
    """Read tg_tps / pp_tps when present on newer llama-server builds."""
    if not slots:
        return 0.0, 0.0

    tg_vals: list[float] = []
    pp_vals: list[float] = []
    for slot in slots:
        if not slot.get("is_processing"):
            continue
        if slot.get("tg_tps") is not None:
            tg_vals.append(float(slot["tg_tps"]))
        if slot.get("pp_tps") is not None:
            pp_vals.append(float(slot["pp_tps"]))

    return (max(tg_vals) if tg_vals else 0.0, max(pp_vals) if pp_vals else 0.0)


def _metrics_rate(
    requests_processing: float,
    derived: float,
    gauge: float,
) -> tuple[float, ThroughputSource]:
    # While a request is in flight, only counter deltas are instantaneous.
    # The gauge is averaged since the last /metrics scrape and goes stale fast.
    if requests_processing > 0:
        if derived > 0:
            return derived, "metrics_delta"
        return 0.0, "idle"
    if gauge > 0:
        return gauge, "metrics_gauge"
    return 0.0, "idle"


def _pick_rate(
    slot_rate: float,
    metrics_rate: float,
    metrics_source: ThroughputSource,
) -> tuple[float, ThroughputSource]:
    if slot_rate > 0:
        return slot_rate, "slots"
    if metrics_rate > 0:
        return metrics_rate, metrics_source
    return 0.0, "idle"


def _infer_stage(
    gen_tps: float,
    prompt_tps: float,
    requests_processing: float,
    requests_deferred: float,
    slot_snap: SlotSnapshot | None,
) -> RequestStage:
    processing = requests_processing > 0 or (
        slot_snap is not None and slot_snap.is_processing
    )
    if not processing:
        if requests_deferred > 0:
            return "queued"
        return "idle"
    if slot_snap is not None and slot_snap.in_prefill:
        return "prefill"
    if slot_snap is not None and slot_snap.n_decoded > 0:
        return "generating"
    if gen_tps > 0:
        return "generating"
    if prompt_tps > 0:
        return "prefill"
    if slot_snap is not None and slot_snap.n_decoded == 0:
        return "prefill"
    return "generating"


def _copy_snap(live: LiveThroughput, snap: SlotSnapshot | None) -> None:
    if snap is None:
        return
    live.n_prompt_processed = snap.n_prompt_processed
    live.n_prompt_total = snap.n_prompt_total
    live.n_prompt_cache = snap.n_prompt_cache
    live.n_decoded = snap.n_decoded


MIN_BASELINE_GEN_TOKENS = 16
MIN_BASELINE_SAMPLES = 8
# Last ~8s of generation at METRICS_POLL_INTERVAL=0.5s. A faster stretch
# must be able to beat the first window or Hub Act. t/s never ticks up.
ROLLING_AVG_SAMPLES = 16
# Slot tg_tps sometimes reports a one-tick 1000+ t/s glitch at decode start.
_SPIKE_MULTIPLE = 2.5


def _active_samples(samples: list[float]) -> list[float]:
    return [sample for sample in samples if sample > 0]


def _spike_filtered(samples: list[float]) -> list[float]:
    """Drop idle zeros and one-tick decode-start spikes."""
    active = _active_samples(samples)
    if not active:
        return []
    median = statistics.median(sorted(active))
    if median <= 0:
        return active
    typical = [sample for sample in active if sample <= median * _SPIKE_MULTIPLE]
    if len(typical) >= max(1, len(active) // 2):
        return typical
    return active


def rolling_gen_average(
    history: list[float] | None,
    *,
    min_samples: int = 1,
) -> float | None:
    """Mean of the latest generation samples, ignoring idle zeros and spikes."""
    if not history:
        return None
    active = _active_samples(history)
    if len(active) < min_samples:
        return None
    window = _spike_filtered(active[-ROLLING_AVG_SAMPLES:])
    if not window:
        return None
    return sum(window) / len(window)


def _average_gen_tps(history: list[float] | None) -> float | None:
    return rolling_gen_average(history, min_samples=MIN_BASELINE_SAMPLES)


def baseline_speed(
    live: LiveThroughput | None,
    history: list[float] | None = None,
) -> tuple[float | None, float | None, float]:
    """Recent generation average from the status bar, for a durable Hub actual.

    Uses the last few seconds of decode samples, not the whole-session mean
    (that sticks at the first value) and not live / last-request peaks
    (those include 1000 t/s decode-start spikes). The store keeps a
    high-water mark of these window averages.
    """
    prompt: float | None = None
    tokens = 0.0
    if live is not None:
        if live.prompt_tps > 0 and live.stage == "prefill":
            prompt = live.prompt_tps
        last = live.last_request
        if last and last.gen_tokens >= MIN_BASELINE_GEN_TOKENS:
            tokens = float(last.gen_tokens)
        elif live.stage == "generating" and live.n_decoded >= MIN_BASELINE_GEN_TOKENS:
            tokens = float(live.n_decoded)
    gen = _average_gen_tps(history)
    if gen is None:
        return None, prompt, tokens
    if tokens <= 0:
        tokens = float(sum(1 for sample in history or () if sample > 0))
    return gen, prompt, tokens


def sample_tps_for_history(live: LiveThroughput) -> float:
    """Pick the generation tok/s sample to record for sparkline / rolling average.

    Prefill is a different unit of work and must not share this scale.
    """
    if live.stage != "generating":
        return 0.0
    if live.source not in ("slots", "metrics_delta"):
        return 0.0
    return live.gen_tps


def compute_live_tps(
    metrics: Metrics | None,
    slots: list | None,
    *,
    last_slot_snap: SlotSnapshot | None = None,
    last_slot_t: float | None = None,
    now: float | None = None,
) -> tuple[LiveThroughput, SlotSnapshot | None, float | None]:
    """Compute live tok/s from metrics and optional slot progress snapshots."""
    if not metrics:
        return LiveThroughput(), None, None

    tick = time.monotonic() if now is None else now
    slot_snap = summarize_slots(slots)
    direct_gen, direct_prompt = _direct_slot_rates(slots)

    slot_gen_tps = direct_gen
    slot_prompt_tps = direct_prompt

    if (
        slot_snap is not None
        and last_slot_snap is not None
        and last_slot_t is not None
        and slot_snap.is_processing
    ):
        dt = tick - last_slot_t
        if dt > 0:
            if slot_gen_tps <= 0:
                d_decoded = slot_snap.n_decoded - last_slot_snap.n_decoded
                if d_decoded > 0:
                    slot_gen_tps = d_decoded / dt
            if slot_prompt_tps <= 0:
                d_prompt = slot_snap.n_prompt_processed - last_slot_snap.n_prompt_processed
                if d_prompt > 0:
                    slot_prompt_tps = d_prompt / dt

    metrics_gen, metrics_gen_src = _metrics_rate(
        metrics.requests_processing,
        metrics.gen_tps_derived,
        metrics.predicted_tokens_seconds,
    )
    metrics_prompt, metrics_prompt_src = _metrics_rate(
        metrics.requests_processing,
        metrics.prompt_tps_derived,
        metrics.prompt_tokens_seconds,
    )

    gen_tps, gen_src = _pick_rate(slot_gen_tps, metrics_gen, metrics_gen_src)
    prompt_tps, prompt_src = _pick_rate(slot_prompt_tps, metrics_prompt, metrics_prompt_src)
    stage = _infer_stage(
        gen_tps,
        prompt_tps,
        metrics.requests_processing,
        metrics.requests_deferred,
        slot_snap,
    )

    source: ThroughputSource = gen_src
    if prompt_tps > gen_tps and prompt_src != "idle":
        source = prompt_src

    live = LiveThroughput(
        gen_tps=gen_tps,
        prompt_tps=prompt_tps,
        source=source,
        stage=stage,
        requests_deferred=int(metrics.requests_deferred),
    )
    _copy_snap(live, slot_snap)

    next_snap = slot_snap if slot_snap is not None else last_slot_snap
    next_t = tick if slot_snap is not None else last_slot_t
    return live, next_snap, next_t


def live_tps_from_metrics(metrics: Metrics) -> LiveThroughput:
    """Metrics-only fallback when slots are unavailable."""
    live, _, _ = compute_live_tps(metrics, None)
    return live


class ThroughputReader:
    """Stateful reader that tracks slot snapshots and stage stability."""

    # Hold last active stage briefly to avoid idle flicker between poll windows.
    PHASE_HOLD_S = 1.5

    def __init__(self) -> None:
        self._last_slot_snap: SlotSnapshot | None = None
        self._last_slot_t: float | None = None
        self._held_stage: RequestStage = "idle"
        self._last_active_t: float | None = None
        self._in_flight: LastRequest | None = None
        self._last_request: LastRequest | None = None
        self._prompt_progress: PromptProgressTracker | None = None

    def set_prompt_progress(self, tracker: PromptProgressTracker | None) -> None:
        self._prompt_progress = tracker

    def clear(self) -> None:
        self._last_slot_snap = None
        self._last_slot_t = None
        self._held_stage = "idle"
        self._last_active_t = None
        self._in_flight = None
        self._last_request = None

    def _stabilize_stage(self, live: LiveThroughput, slots: list | None) -> LiveThroughput:
        now = time.monotonic()
        slot_snap = summarize_slots(slots)
        busy = live.stage in _ACTIVE_STAGES or (
            slot_snap is not None and slot_snap.is_processing
        )
        if self._in_flight is not None:
            # Keep the in-flight recap on the real prompt total while the
            # request runs; the /slots -b buffer alone would undercount it.
            if self._prompt_progress is not None:
                progress = self._prompt_progress.current()
                if progress is not None and progress.total > 0:
                    self._in_flight.prompt_tokens = max(
                        self._in_flight.prompt_tokens, progress.total
                    )

        if live.stage in _ACTIVE_STAGES:
            self._held_stage = live.stage
            self._last_active_t = now
            return live

        if (
            self._held_stage in _ACTIVE_STAGES
            and self._last_active_t is not None
            and (now - self._last_active_t) < self.PHASE_HOLD_S
        ):
            live.stage = self._held_stage
            _copy_snap(live, self._last_slot_snap)
            return live

        if not busy:
            self._held_stage = live.stage
            self._last_active_t = None
        return live

    def _track_request(self, live: LiveThroughput) -> None:
        if live.stage in _ACTIVE_STAGES:
            gen_tps = live.gen_tps if live.stage == "generating" and live.gen_tps > 0 else 0.0
            if self._in_flight is not None and gen_tps <= 0:
                gen_tps = self._in_flight.gen_tps
            progress = self._prompt_progress.current() if self._prompt_progress else None
            if progress is not None and progress.total > 0:
                prompt_tokens = progress.total
            else:
                prompt_tokens = max(live.n_prompt_total, live.n_prompt_processed)
            self._in_flight = LastRequest(
                prompt_tokens=prompt_tokens,
                cache_tokens=live.n_prompt_cache,
                gen_tokens=live.n_decoded,
                gen_tps=gen_tps,
            )
            return
        if self._in_flight is not None:
            self._last_request = self._in_flight
            self._in_flight = None

    def update(self, metrics: Metrics | None, slots: list | None) -> LiveThroughput:
        live, self._last_slot_snap, self._last_slot_t = compute_live_tps(
            metrics,
            slots,
            last_slot_snap=self._last_slot_snap,
            last_slot_t=self._last_slot_t,
        )
        live = self._stabilize_stage(live, slots)
        self._track_request(live)
        live.last_request = self._last_request
        return live


class ThroughputHistory:
    """Fixed-size rolling window of generation tok/s samples."""

    def __init__(self, max_samples: int = 120) -> None:
        self._samples: deque[float] = deque(maxlen=max_samples)

    def push(self, tps: float) -> None:
        self._samples.append(max(0.0, tps))

    def clear(self) -> None:
        self._samples.clear()

    @property
    def samples(self) -> list[float]:
        return list(self._samples)

    @property
    def average(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    @property
    def count(self) -> int:
        return len(self._samples)


def sparkline_trend(samples: list[float], *, width: int = SPARKLINE_WIDTH) -> str | None:
    """Compare the latest visible sample to the prior window: rising, falling, or steady."""
    if width <= 0:
        width = SPARKLINE_WIDTH
    visible = _spike_filtered(samples[-width:])
    if len(visible) < 4:
        return None
    last = visible[-1]
    prior = visible[:-1]
    base = sum(prior[-ROLLING_AVG_SAMPLES:]) / len(prior[-ROLLING_AVG_SAMPLES:])
    if base <= 0:
        return None
    if last > base * _TREND_UP:
        return "▲"
    if last < base * _TREND_DOWN:
        return "▼"
    return "→"


def _append_fitted_fields(line: Text, fields: list[tuple[str, str]], width: int) -> None:
    used = 0
    started = False
    for text, style in fields:
        piece = text
        if len(piece) > width:
            piece = piece[: width - 1] + "…" if width > 1 else piece[:width]
        gap = 2 if started else 0
        if started and used + gap + len(piece) > width:
            line.append("\n")
            used = 0
            gap = 0
            started = False
        if gap:
            line.append("  ")
        line.append(piece, style=style)
        used += gap + len(piece)
        started = True


def format_avg_line(
    samples: list[float],
    poll_interval: float,
    width: int = SPARKLINE_WIDTH,
) -> Text | None:
    """Rolling avg on one line; peak/min/trend on a sparkline-width line below."""
    active = _active_samples(samples)
    if not active:
        return None
    if width <= 0:
        width = SPARKLINE_WIDTH
    avg = rolling_gen_average(samples)
    line = Text()
    if avg is None:
        _append_fitted_fields(line, [("avg —", DIM_STYLE)], width)
    else:
        window_s = min(len(active), ROLLING_AVG_SAMPLES) * poll_interval
        _append_fitted_fields(
            line,
            [
                (f"avg {avg:.1f} tok/s", ACCENT_STYLE),
                (f"({window_s:.0f}s rolling)", DIM_STYLE),
            ],
            width,
        )
    visible = _spike_filtered(samples[-width:])
    if not visible:
        return line
    stats: list[tuple[str, str]] = [
        (f"peak {max(visible):.1f}", DIM_STYLE),
        (f"min {min(visible):.1f}", DIM_STYLE),
    ]
    trend = sparkline_trend(samples, width=width)
    if trend == "▲":
        stats.append(("▲", OK_STYLE))
    elif trend == "▼":
        stats.append(("▼", ERR_STYLE))
    elif trend == "→":
        stats.append(("→", DIM_STYLE))
    line.append("\n")
    _append_fitted_fields(line, stats, width)
    return line


def fmt_compact_tps(tps: float) -> str:
    """Format a rate, using k for prefill-scale numbers."""
    if tps >= 1000:
        return f"{tps / 1000:.1f}k t/s"
    return f"{tps:.1f} t/s"


def format_last_request(last: LastRequest | None) -> Text | None:
    """One-line recap of the request that just finished."""
    if last is None or (last.prompt_tokens <= 0 and last.gen_tokens <= 0):
        return None
    line = Text()
    line.append("last: ", style="dim")
    line.append(f"{last.prompt_tokens:,} prompt", style="dim")
    if last.prompt_tokens > 0:
        pct = last.cache_tokens / last.prompt_tokens * 100
        line.append(f" cache {pct:.0f}%", style="dim")
    line.append(" · ", style="dim")
    line.append(f"{last.gen_tokens:,} gen", style="dim")
    if last.gen_tps > 0:
        line.append(f" @ {last.gen_tps:.0f} t/s", style="dim")
    return line


def _stage_lit(live: LiveThroughput, key: str) -> bool:
    if key == "idle":
        return live.stage == "idle" and live.requests_deferred <= 0
    if key == "queued":
        return live.requests_deferred > 0 or live.stage == "queued"
    if key == "cache":
        return live.n_prompt_cache > 0 and live.stage == "prefill"
    if key == "prefill":
        return live.stage == "prefill"
    if key == "generating":
        return live.stage == "generating"
    return False


def _stage_style(key: str) -> str:
    if key == "queued":
        return WARN_STYLE
    if key == "cache":
        return ACCENT_STYLE
    if key == "prefill":
        return ACCENT_STYLE
    if key == "generating":
        return OK_STYLE
    return "bold"


def render_stage_strip(live: LiveThroughput) -> Text:
    """Always-visible request pipeline: idle queue cache prefill generate."""
    line = Text(no_wrap=True)
    for index, (label, key) in enumerate(_STAGE_STRIP):
        if index:
            line.append("  ", style="dim")
        if _stage_lit(live, key):
            line.append(label.upper(), style=_stage_style(key))
        else:
            line.append(label, style="dim")
    return line


def _slots_prompt_done(live: LiveThroughput) -> int:
    """Prompt tokens read per the /slots counters (processed + cache).

    ``n_prompt_tokens`` on ``/slots`` is the in-progress ``-b`` buffer, not
    the prompt total, so the ratio of these counters must never be shown as
    a percent; it only bounds the amount between log ``progress =`` lines.
    """
    done = live.n_prompt_cache + live.n_prompt_processed
    return done


def _prefill_fraction(
    live: LiveThroughput, progress: PromptProgress | None
) -> tuple[float | None, int]:
    """Percent of the real prompt completed, and the processed-token count.

    The percent comes from the log ``progress =`` fraction when available —
    it is the only figure with the real prompt total. The amount is
    ``processed + cache`` clamped to the real total. Before the first log
    line (or after the last, within the finish hold) there is no fraction
    with the real denominator: ``/slots`` alone is the ``-b`` buffer, which
    would flash 100% at every batch boundary and rewind, so the bar shows
    only the amount then.
    """
    if progress is not None and progress.total > 0:
        done = min(progress.processed + live.n_prompt_cache, progress.total)
        frac = min(1.0, max(0.0, progress.frac))
        # The log fraction lags the /slots processed counter by up to one
        # batch. Never display a smaller amount than the slots already
        # report, or the bar rewinds on every log line.
        slots_done = min(_slots_prompt_done(live), progress.total)
        done = max(done, slots_done)
        if frac >= 1.0:
            return 1.0, done
        # If the slots counter is already ahead of the log's processed count,
        # the true fraction is at least done / total; using it keeps the bar
        # monotonic between log lines without ever reaching 100% early.
        if done < progress.total:
            frac = max(frac, done / progress.total)
        return min(1.0, frac), done
    done = _slots_prompt_done(live)
    return None, done


def render_prefill_progress(
    live: LiveThroughput,
    progress: PromptProgress | None = None,
    width: int = PREFILL_BAR_WIDTH,
) -> Text:
    """Progress bar of prompt tokens read, with cache called out."""
    if width <= 0:
        width = PREFILL_BAR_WIDTH

    frac, done = _prefill_fraction(live, progress)
    if frac is None:
        filled = width if done > 0 else 0
        total: int | None = None
        pct: int | None = None
    else:
        filled = min(width, round(width * frac))
        total = progress.total if progress is not None else live.n_prompt_total
        pct = round(100 * frac)

    line = Text(no_wrap=True)
    line.append(_PREFILL_BLOCKS[1] * filled, style=ACCENT_STYLE)
    line.append(_PREFILL_BLOCKS[0] * (width - filled), style="dim")
    if pct is not None:
        line.append(f"  {pct:>3d}%", style=ACCENT_STYLE)
        if total and total > 0:
            line.append(f"  {min(done, total):,}/{total:,}", style="dim")
        else:
            line.append(f"  {done:,}", style="dim")
    elif done > 0:
        line.append(f"  {done:,}", style="dim")
    if live.prompt_tps > 0:
        line.append(f"  {fmt_compact_tps(live.prompt_tps)}", style="dim")
    if live.n_prompt_cache > 0:
        line.append(f"  cache {live.n_prompt_cache:,}", style=ACCENT)
    return line


def _bar_style(tps: float) -> str:
    if tps <= 0:
        return DIM_STYLE
    if tps >= 20:
        return OK_STYLE
    if tps >= 5:
        return WARN
    return ERR


def _spark_char(frac: float) -> str:
    if frac <= 0:
        return " "
    levels = len(_SPARK_BLOCKS) - 1
    level = min(levels, max(0, round(frac * levels)))
    return _SPARK_BLOCKS[level]


def _fill_char(frac: float) -> str:
    if frac <= 0:
        return " "
    levels = len(_FILL_BLOCKS) - 1
    level = min(levels, max(1, round(frac * levels)))
    return _FILL_BLOCKS[level]


def _axis_row(width: int) -> str:
    if width <= 1:
        return "─" * width
    return "└" + "─" * (width - 2) + "┘"


def _pad_left(view: list[float], width: int) -> list[float | None]:
    return [None] * (width - len(view)) + list(view)


def render_tps_sparkline(
    samples: list[float],
    width: int = SPARKLINE_WIDTH,
) -> Text:
    """Render recent tok/s as a fixed-width, right-aligned sparkline.

    New samples appear on the right; once full, older samples scroll off the left
    (btop-style). Each plot row is always exactly ``width`` characters so the
    line never wraps or shifts the layout. A baseline axis renders below the bars.

    When the visible history has 20 or more samples, a faint fill row sits
    between the line and the axis (one cell per sample, never wider than
    ``width``).
    """
    if width <= 0:
        width = SPARKLINE_WIDTH

    line = Text(no_wrap=True)
    if not samples:
        line.append("▁" * width, style=DIM_STYLE)
        line.append("\n")
        line.append(_axis_row(width), style=DIM_STYLE)
        return line

    view = samples[-width:]
    scale = max(max(view), 1.0)
    cells = _pad_left(view, width)
    fill = len(view) >= _AREA_MIN_SAMPLES

    for tps in cells:
        if tps is None or tps <= 0:
            line.append(" ", style=DIM_STYLE)
        else:
            line.append(_spark_char(tps / scale), style=_bar_style(tps))

    if fill:
        line.append("\n")
        for tps in cells:
            if tps is None or tps <= 0:
                line.append(" ", style=DIM_STYLE)
            else:
                line.append(_fill_char(tps / scale), style=f"dim {ACCENT}")

    line.append("\n")
    line.append(_axis_row(width), style=DIM_STYLE)
    return line
