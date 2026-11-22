"""Tests for throughput history, live rate computation, and sparkline rendering."""

from __future__ import annotations

import io
import unittest

from rich.console import Console

from tui.data.stats import Metrics
from tui.data.throughput_history import (
    LastRequest,
    LiveThroughput,
    PromptProgress,
    PromptProgressTracker,
    SPARKLINE_WIDTH,
    ThroughputHistory,
    ThroughputReader,
    baseline_speed,
    compute_live_tps,
    format_avg_line,
    format_last_request,
    live_tps_from_metrics,
    _prefill_fraction,
    render_prefill_progress,
    render_stage_strip,
    render_tps_sparkline,
    sample_tps_for_history,
    sparkline_trend,
    summarize_slots,
)


def render_text(renderable) -> str:
    output = io.StringIO()
    Console(file=output, width=100, color_system=None).print(renderable)
    return output.getvalue()


class ThroughputHistoryTests(unittest.TestCase):
    def test_metrics_delta_preferred_when_processing(self) -> None:
        metrics = Metrics(
            requests_processing=1,
            predicted_tokens_seconds=10.0,
            gen_tps_derived=48.0,
        )
        live = live_tps_from_metrics(metrics)
        self.assertAlmostEqual(live.gen_tps, 48.0)
        self.assertEqual(live.source, "metrics_delta")

    def test_metrics_gauge_used_when_idle(self) -> None:
        metrics = Metrics(
            requests_processing=0,
            predicted_tokens_seconds=42.0,
            gen_tps_derived=0.0,
        )
        live = live_tps_from_metrics(metrics)
        self.assertAlmostEqual(live.gen_tps, 42.0)
        self.assertEqual(live.source, "metrics_gauge")

    def test_slot_n_decoded_delta_produces_tps(self) -> None:
        metrics = Metrics(requests_processing=1)
        slots_before = [
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 10,
                "next_token": [{"n_decoded": 5}],
            }
        ]
        slots_after = [
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 10,
                "next_token": [{"n_decoded": 15}],
            }
        ]

        _, snap, t0 = compute_live_tps(metrics, slots_before, now=0.0)
        live, _, _ = compute_live_tps(
            metrics,
            slots_after,
            last_slot_snap=snap,
            last_slot_t=t0,
            now=0.5,
        )

        self.assertAlmostEqual(live.gen_tps, 20.0)
        self.assertEqual(live.source, "slots")
        self.assertEqual(live.stage, "generating")

    def test_slot_prompt_delta_sets_prefill_phase(self) -> None:
        metrics = Metrics(requests_processing=1)
        slots_before = [
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 0,
                "next_token": [{"n_decoded": 0}],
            }
        ]
        slots_after = [
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 50,
                "next_token": [{"n_decoded": 0}],
            }
        ]

        _, snap, t0 = compute_live_tps(metrics, slots_before, now=1.0)
        live, _, _ = compute_live_tps(
            metrics,
            slots_after,
            last_slot_snap=snap,
            last_slot_t=t0,
            now=1.5,
        )

        self.assertAlmostEqual(live.prompt_tps, 100.0)
        self.assertEqual(live.stage, "prefill")

    def test_direct_tg_tps_from_slots(self) -> None:
        metrics = Metrics(requests_processing=1)
        slots = [{"is_processing": True, "tg_tps": 51.2, "pp_tps": 120.0}]
        live, _, _ = compute_live_tps(metrics, slots)
        self.assertAlmostEqual(live.gen_tps, 51.2)
        self.assertAlmostEqual(live.prompt_tps, 120.0)
        self.assertEqual(live.source, "slots")

    def test_slot_prefill_detected_without_rate_delta(self) -> None:
        metrics = Metrics(requests_processing=1)
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens": 1000,
                "n_prompt_tokens_processed": 200,
                "next_token": [{"n_decoded": 0}],
            }
        ]
        live, _, _ = compute_live_tps(metrics, slots)
        self.assertEqual(live.stage, "prefill")
        self.assertEqual(live.gen_tps, 0.0)
        self.assertEqual(live.n_prompt_processed, 200)
        self.assertEqual(live.n_prompt_total, 1000)

    def test_metrics_gauge_not_used_while_processing(self) -> None:
        metrics = Metrics(
            requests_processing=1,
            predicted_tokens_seconds=293.9,
            gen_tps_derived=0.0,
        )
        live = live_tps_from_metrics(metrics)
        self.assertEqual(live.gen_tps, 0.0)
        self.assertEqual(live.source, "idle")

    def test_sample_tps_ignores_stale_gauge(self) -> None:
        live = LiveThroughput(
            gen_tps=293.9,
            prompt_tps=0.0,
            stage="generating",
            source="metrics_gauge",
        )
        self.assertEqual(sample_tps_for_history(live), 0.0)

    def test_sample_tps_ignores_prefill_rate(self) -> None:
        live = LiveThroughput(
            gen_tps=0.0,
            prompt_tps=3800.0,
            stage="prefill",
            source="slots",
        )
        self.assertEqual(sample_tps_for_history(live), 0.0)

    def test_sample_tps_uses_gen_rate_during_generation(self) -> None:
        live = LiveThroughput(gen_tps=42.0, prompt_tps=0.0, stage="generating", source="slots")
        self.assertAlmostEqual(sample_tps_for_history(live), 42.0)

    def test_phase_hold_prevents_idle_flicker(self) -> None:
        reader = ThroughputReader()
        reader.PHASE_HOLD_S = 2.0
        metrics_busy = Metrics(requests_processing=1)
        metrics_idle = Metrics(requests_processing=0)
        slots_prefill = [
            {
                "is_processing": True,
                "n_prompt_tokens": 500,
                "n_prompt_tokens_processed": 50,
                "next_token": [{"n_decoded": 0}],
            }
        ]

        live_busy = reader.update(metrics_busy, slots_prefill)
        self.assertEqual(live_busy.stage, "prefill")

        live_idle = reader.update(metrics_idle, [])
        self.assertEqual(live_idle.stage, "prefill")

    def test_format_avg_line_ignores_idle_samples(self) -> None:
        self.assertIsNone(format_avg_line([0.0, 0.0], 0.5))
        line = format_avg_line([0.0, 20.0, 0.0, 40.0], 0.5)
        assert line is not None
        self.assertIn("avg 30.0 tok/s", line.plain)
        self.assertIn("1s rolling", line.plain)

    def test_history_average_includes_zeros(self) -> None:
        history = ThroughputHistory(max_samples=10)
        history.push(0.0)
        history.push(20.0)
        history.push(0.0)
        history.push(40.0)
        self.assertAlmostEqual(history.average, 15.0)

    def test_summarize_slots_aggregates_processing_slots(self) -> None:
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 10,
                "next_token": [{"n_decoded": 3}],
            },
            {
                "is_processing": False,
                "n_prompt_tokens_processed": 99,
                "next_token": [{"n_decoded": 99}],
            },
            {
                "is_processing": True,
                "n_prompt_tokens_processed": 5,
                "next_token": [{"n_decoded": 2}],
            },
        ]
        snap = summarize_slots(slots)
        assert snap is not None
        self.assertTrue(snap.is_processing)
        self.assertEqual(snap.n_prompt_processed, 15)
        self.assertEqual(snap.n_decoded, 5)
        self.assertEqual(snap.n_prompt_cache, 0)

    def test_summarize_slots_reads_cache_tokens(self) -> None:
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens": 4096,
                "n_prompt_tokens_processed": 200,
                "n_prompt_tokens_cache": 1200,
                "next_token": [{"n_decoded": 0}],
            }
        ]
        snap = summarize_slots(slots)
        assert snap is not None
        self.assertEqual(snap.n_prompt_cache, 1200)
        self.assertEqual(snap.n_prompt_total, 4096)
        self.assertTrue(snap.in_prefill)

    def test_deferred_without_processing_is_queued(self) -> None:
        metrics = Metrics(requests_processing=0, requests_deferred=2)
        live, _, _ = compute_live_tps(metrics, [])
        self.assertEqual(live.stage, "queued")
        self.assertEqual(live.requests_deferred, 2)

    def test_prefill_with_cache_keeps_prefill_stage(self) -> None:
        metrics = Metrics(requests_processing=1)
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens": 4096,
                "n_prompt_tokens_processed": 2431,
                "n_prompt_tokens_cache": 1200,
                "next_token": [{"n_decoded": 0}],
            }
        ]
        live, _, _ = compute_live_tps(metrics, slots)
        self.assertEqual(live.stage, "prefill")
        self.assertEqual(live.n_prompt_cache, 1200)
        self.assertEqual(live.n_prompt_processed, 2431)
        self.assertEqual(live.n_prompt_total, 4096)

    def test_stage_strip_highlights_prefill_and_cache(self) -> None:
        live = LiveThroughput(
            stage="prefill",
            n_prompt_cache=1200,
            n_prompt_processed=2431,
            n_prompt_total=4096,
            source="slots",
        )
        rendered = render_text(render_stage_strip(live))
        self.assertIn("PREFILL", rendered)
        self.assertIn("CACHE", rendered)
        self.assertIn("idle", rendered)
        self.assertNotIn("IDLE", rendered)
        self.assertNotIn("GENERATE", rendered)

    def test_stage_strip_lights_queue_while_generating(self) -> None:
        live = LiveThroughput(stage="generating", requests_deferred=1, source="slots")
        rendered = render_text(render_stage_strip(live))
        self.assertIn("QUEUE", rendered)
        self.assertIn("GENERATE", rendered)
        self.assertNotIn("PREFILL", rendered)

    def test_prefill_progress_without_log_shows_amount_only(self) -> None:
        # No log progress available: /slots alone is the -b buffer (it would
        # flash 100% at every batch boundary), so the bar shows the amount
        # without a percent until the first log progress line arrives.
        live = LiveThroughput(
            stage="prefill",
            prompt_tps=3800.0,
            n_prompt_processed=2431,
            n_prompt_total=4096,
            n_prompt_cache=1200,
            source="slots",
        )
        rendered = render_text(render_prefill_progress(live))
        self.assertIn("3,631", rendered)
        self.assertNotIn("%", rendered)
        self.assertNotIn("4,096", rendered)
        self.assertIn("cache 1,200", rendered)
        self.assertIn("3.8k t/s", rendered)
        self.assertTrue(any(ch in rendered for ch in "█░"))

    def test_prefill_progress_uses_log_fraction(self) -> None:
        # The /slots buffer shows 4,098/8,196 (50% of the batch buffer) right
        # after the first -b batch decodes, but the log progress line says
        # 0.19 of the real 22,025-token prompt. The bar must follow the log.
        live = LiveThroughput(
            stage="prefill",
            prompt_tps=384.0,
            n_prompt_processed=4098,
            n_prompt_total=8196,
            n_prompt_cache=0,
            source="slots",
        )
        progress = PromptProgress(task_id=1, frac=0.19, processed=4098, total=21568, tps=384.0)
        rendered = render_text(render_prefill_progress(live, progress))
        self.assertIn("  19%", rendered)
        self.assertIn("4,098/21,568", rendered)
        self.assertNotIn("8,196", rendered)

    def test_prefill_progress_never_rewinds_across_batch_fills(self) -> None:
        # Replay of the 22k capture: the /slots buffer grows 4098 -> 8196 ->
        # 12294 while processed lags; the log fraction is monotonic. The old
        # formula flashed 100% then dropped to 50/67/75/80%; the meter must
        # never show a lower percent or amount than the previous tick.
        live = LiveThroughput(
            stage="prefill",
            prompt_tps=384.0,
            n_prompt_cache=0,
            source="slots",
        )
        # (n_prompt_processed, n_prompt_total buffer, log line or None)
        # The first log line (0.19 at 4,096) lands ~5s after the first batch
        # completes, so the early ticks run with no log progress at all.
        ticks = [
            (0, 4098, None),
            (4098, 4098, None),  # old meter: 100% flash
            (4098, 8196, None),  # old meter: 50%
            (8196, 8196, (0.37, 8196)),
            (8196, 12294, (0.37, 8196)),  # old meter: 67%
            (12294, 12294, (0.56, 12294)),
            (12294, 16392, (0.56, 12294)),  # old meter: 75%
            (16392, 20490, (0.74, 16392)),  # old meter: 80%
            (20490, 20490, (0.93, 20490)),
            (20490, 21509, (0.93, 20490)),
            # Final -b fill: the log shows 21,581 processed (98%); the /slots
            # counters lag behind the log, as they do every batch.
            (21581, 21581, (0.98, 21581)),
            (22021, 22021, (1.0, 22021)),
        ]
        tracker = PromptProgressTracker()
        pcts: list[int] = []
        amounts: list[int] = []
        for processed, total, log in ticks:
            live.n_prompt_processed = processed
            live.n_prompt_total = total
            tracker.clear()
            if log is not None:
                tracker.note(None, log[0], log[1], 384.0)
            progress = tracker.current()
            frac_used, done = _prefill_fraction(live, progress)
            pcts.append(round(100 * frac_used) if frac_used is not None else 0)
            amounts.append(done)
            # Sanity: the rendered bar agrees with the fraction it was built
            # from, and the -b buffer is never the displayed denominator.
            plain = render_text(render_prefill_progress(live, progress))
            if frac_used is not None:
                self.assertIn(f"{pcts[-1]:>3d}%", plain)
                if progress is not None and progress.total != total:
                    self.assertNotIn(f"/{total:,}", plain)
            else:
                # No log line yet: amount only, no percent.
                self.assertNotIn("%", plain)
        self.assertEqual(pcts, sorted(pcts), f"percent must be monotonic: {pcts}")
        self.assertEqual(amounts, sorted(amounts), f"amount must be monotonic: {amounts}")
        self.assertEqual(pcts[0], 0)
        self.assertEqual(pcts[-1], 100)
        # The 100% flash at the first batch boundary (4,098/4,098 buffer) must
        # be gone: no 100% before the final tick.
        self.assertEqual([p for p in pcts if p == 100], [100])

    def test_format_last_request_recap(self) -> None:
        line = format_last_request(
            LastRequest(prompt_tokens=4096, cache_tokens=1200, gen_tokens=142, gen_tps=41.2)
        )
        assert line is not None
        self.assertIn("last: 4,096 prompt cache 29% · 142 gen @ 41 t/s", line.plain)

    def test_prompt_progress_tracker_derives_total_and_keeps_max(self) -> None:
        tracker = PromptProgressTracker()
        tracker.note(7, 0.19, 4098, 384.0)
        tracker.note(7, 0.19, 4098, 384.0)  # duplicate line, must not regress
        progress = tracker.current()
        assert progress is not None
        self.assertEqual(progress.frac, 0.19)
        self.assertEqual(progress.processed, 4098)
        # 4098 / 0.19 -> 21,568, the real task total (not the 4,098 buffer).
        self.assertEqual(progress.total, 21568)
        self.assertFalse(progress.finished)

    def test_prompt_progress_tracker_finishes_at_one(self) -> None:
        tracker = PromptProgressTracker()
        tracker.note(7, 0.98, 21581, 384.0)
        tracker.note(7, 1.0, 22025, 384.0)
        progress = tracker.current()
        assert progress is not None
        self.assertTrue(progress.finished)
        self.assertEqual(progress.total, 22025)

    def test_prompt_progress_tracker_expires_after_hold(self) -> None:
        tracker = PromptProgressTracker()
        tracker.FINISH_HOLD_S = 0.0
        tracker.note(7, 0.5, 1000, 384.0)
        import time as _time

        _time.sleep(0.01)
        self.assertIsNone(tracker.current())

    def test_prompt_progress_tracker_prefers_furthest_unfinished(self) -> None:
        tracker = PromptProgressTracker()
        tracker.note(1, 0.98, 21581, 384.0)  # previous task still running
        tracker.note(2, 0.19, 4098, 384.0)  # new task just started
        progress = tracker.current()
        assert progress is not None
        # Both unfinished: the one furthest along is the current display.
        self.assertEqual(progress.task_id, 1)
        self.assertEqual(progress.frac, 0.98)

    def test_prompt_progress_tracker_prefers_unfinished_over_finished(self) -> None:
        # The finished task has a larger processed count; it must not be
        # shown while an unfinished task is still in flight.
        tracker = PromptProgressTracker()
        tracker.note(1, 1.0, 4098, 384.0)  # previous task, finished
        tracker.note(2, 0.19, 3000, 384.0)  # new task just started
        progress = tracker.current()
        assert progress is not None
        self.assertEqual(progress.task_id, 2)
        self.assertEqual(progress.frac, 0.19)

    def test_throughput_reader_freezes_last_request(self) -> None:
        reader = ThroughputReader()
        reader.PHASE_HOLD_S = 0.0
        busy = Metrics(requests_processing=1)
        idle = Metrics(requests_processing=0)
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens": 4096,
                "n_prompt_tokens_processed": 2896,
                "n_prompt_tokens_cache": 1200,
                "next_token": [{"n_decoded": 142}],
                "tg_tps": 41.0,
            }
        ]
        live_busy = reader.update(busy, slots)
        self.assertEqual(live_busy.stage, "generating")
        self.assertIsNone(live_busy.last_request)

        live_idle = reader.update(idle, [])
        self.assertEqual(live_idle.stage, "idle")
        assert live_idle.last_request is not None
        # No log progress available: recap falls back to the /slots buffer.
        self.assertEqual(live_idle.last_request.prompt_tokens, 4096)
        self.assertEqual(live_idle.last_request.cache_tokens, 1200)
        self.assertEqual(live_idle.last_request.gen_tokens, 142)
        self.assertAlmostEqual(live_idle.last_request.gen_tps, 41.0)

    def test_throughput_reader_last_request_uses_log_total(self) -> None:
        # The /slots buffer (4,096) undercounts the real prompt (22,025); the
        # recap must use the log-derived total when available.
        reader = ThroughputReader()
        reader.PHASE_HOLD_S = 0.0
        tracker = PromptProgressTracker()
        tracker.note(None, 1.0, 22021, 384.0)
        reader.set_prompt_progress(tracker)
        busy = Metrics(requests_processing=1)
        idle = Metrics(requests_processing=0)
        slots = [
            {
                "is_processing": True,
                "n_prompt_tokens": 4096,
                "n_prompt_tokens_processed": 2896,
                "n_prompt_tokens_cache": 1200,
                "next_token": [{"n_decoded": 142}],
                "tg_tps": 41.0,
            }
        ]
        reader.update(busy, slots)
        live_idle = reader.update(idle, [])
        assert live_idle.last_request is not None
        self.assertEqual(live_idle.last_request.prompt_tokens, 22021)
        self.assertEqual(live_idle.last_request.cache_tokens, 1200)
        self.assertEqual(live_idle.last_request.gen_tokens, 142)

    def test_throughput_reader_tracks_state(self) -> None:
        reader = ThroughputReader()
        metrics = Metrics(requests_processing=1)
        slots_a = [{"is_processing": True, "n_prompt_tokens_processed": 0, "next_token": [{"n_decoded": 0}]}]
        slots_b = [{"is_processing": True, "n_prompt_tokens_processed": 0, "next_token": [{"n_decoded": 10}]}]

        reader.update(metrics, slots_a)
        live = reader.update(metrics, slots_b)
        self.assertGreater(live.gen_tps, 0.0)
        self.assertEqual(live.source, "slots")

        reader.clear()
        idle = reader.update(metrics, slots_b)
        self.assertEqual(idle.gen_tps, 0.0)

    def test_history_tracks_average(self) -> None:
        history = ThroughputHistory(max_samples=10)
        history.push(10.0)
        history.push(20.0)
        history.push(30.0)
        self.assertAlmostEqual(history.average, 20.0)
        self.assertEqual(history.count, 3)

    def test_history_respects_max_samples(self) -> None:
        history = ThroughputHistory(max_samples=3)
        for value in (1.0, 2.0, 3.0, 4.0):
            history.push(value)
        self.assertEqual(history.samples, [2.0, 3.0, 4.0])

    def test_sparkline_renders_block_chars(self) -> None:
        samples = [1.0, 5.0, 10.0, 20.0, 40.0]
        line = render_tps_sparkline(samples, width=5)
        rendered = render_text(line)
        self.assertEqual(len(line.plain), 5 + 1 + 5)
        self.assertIn("█", rendered)
        self.assertTrue(any(ch in rendered for ch in "▁▂▃▄▅▆▇"))
        self.assertIn("─", rendered)

    def test_sparkline_is_always_fixed_width(self) -> None:
        short = render_tps_sparkline([10.0, 20.0], width=8)
        full = render_tps_sparkline([float(x) for x in range(20)], width=8)
        empty = render_tps_sparkline([], width=8)
        self.assertEqual(len(short.plain), 8 + 1 + 8)
        self.assertEqual(len(full.plain), 8 + 1 + 8)
        self.assertEqual(len(empty.plain), 8 + 1 + 8)

    def test_sparkline_right_aligns_partial_history(self) -> None:
        line = render_tps_sparkline([5.0, 10.0], width=6)
        self.assertTrue(line.plain.startswith("    "))
        self.assertFalse(line.plain.split("\n")[0].rstrip().endswith(" "))

    def test_sparkline_scrolls_oldest_off_left(self) -> None:
        samples = [float(x) for x in range(1, 9)]
        line = render_tps_sparkline(samples, width=4)
        sparkline_row = line.plain.split("\n")[0]
        self.assertEqual(len(sparkline_row), 4)
        self.assertNotEqual(sparkline_row[-1], " ")

    def test_sparkline_empty_renders_flat_line(self) -> None:
        line = render_tps_sparkline([], width=SPARKLINE_WIDTH)
        sparkline_row = line.plain.split("\n")[0]
        self.assertEqual(len(sparkline_row), SPARKLINE_WIDTH)
        self.assertEqual(sparkline_row, "▁" * SPARKLINE_WIDTH)
        self.assertIn("─", line.plain)

    def test_sparkline_area_fill_stays_fixed_width(self) -> None:
        samples = [float(i % 40) for i in range(24)]
        line = render_tps_sparkline(samples, width=20)
        rows = line.plain.split("\n")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(len(row), 20)
        self.assertTrue(any(ch in rows[1] for ch in "░▒▓█"))

    def test_format_avg_line_includes_peak_min_trend(self) -> None:
        samples = [10.0, 20.0, 25.0, 30.0]
        line = format_avg_line(samples, 0.5)
        assert line is not None
        rows = line.plain.split("\n")
        self.assertEqual(len(rows), 2)
        self.assertIn("avg 21.2 tok/s", rows[0])
        self.assertIn("rolling", rows[0])
        self.assertNotIn("peak", rows[0])
        self.assertIn("peak 30.0", rows[1])
        self.assertIn("min 10.0", rows[1])
        self.assertIn("▲", rows[1])
        for row in rows:
            self.assertLessEqual(len(row), SPARKLINE_WIDTH)
        self.assertEqual(sparkline_trend(samples), "▲")
        falling = [40.0, 38.0, 36.0, 20.0]
        self.assertEqual(sparkline_trend(falling), "▼")

    def test_format_avg_line_peak_min_match_visible_sparkline(self) -> None:
        samples = [60.0] + [0.0] * 80 + [10.0, 20.0, 25.0, 30.0]
        line = format_avg_line(samples, 0.5)
        assert line is not None
        rows = line.plain.split("\n")
        self.assertGreaterEqual(len(rows), 2)
        self.assertIn("peak 30.0", rows[1])
        self.assertIn("min 10.0", rows[1])
        self.assertNotIn("60.0", line.plain)
        self.assertEqual(sparkline_trend(samples), "▲")

    def test_format_avg_line_strips_decode_start_spike(self) -> None:
        spiked = [80.0] * 10 + [1000.0]
        line = format_avg_line(spiked, 0.5)
        assert line is not None
        self.assertIn("peak 80.0", line.plain)
        self.assertNotIn("1000", line.plain)
        self.assertEqual(sparkline_trend(spiked), "→")
        after = spiked + [80.0]
        after_line = format_avg_line(after, 0.5)
        assert after_line is not None
        self.assertEqual(sparkline_trend(after), "→")
        self.assertNotIn("▼", after_line.plain)

    def test_baseline_speed_uses_history_average_not_peak(self) -> None:
        samples = [40.0, 92.0, 70.0, 55.0, 80.0, 78.0, 76.0, 74.0]
        live = LiveThroughput(
            gen_tps=1000.0,
            stage="generating",
            n_decoded=40,
            last_request=LastRequest(gen_tokens=80, gen_tps=1000.0),
        )
        gen, prompt, tokens = baseline_speed(live, samples)
        self.assertAlmostEqual(gen, sum(samples) / len(samples))
        self.assertIsNone(prompt)
        self.assertAlmostEqual(tokens, 80.0)

    def test_baseline_speed_uses_recent_window_so_later_faster_stretch_wins(self) -> None:
        samples = [70.0] * 20 + [90.0] * 16
        gen, _, _ = baseline_speed(None, samples)
        self.assertAlmostEqual(gen, 90.0)

    def test_baseline_speed_ignores_thousand_token_spikes(self) -> None:
        samples = [80.0] * 8 + [1000.0]
        gen, _, _ = baseline_speed(None, samples)
        self.assertAlmostEqual(gen, 80.0)

    def test_baseline_speed_needs_enough_samples(self) -> None:
        gen, _, _ = baseline_speed(None, [80.0, 82.0, 79.0])
        self.assertIsNone(gen)

    def test_baseline_speed_ignores_live_spike_without_history(self) -> None:
        live = LiveThroughput(gen_tps=1000.0, stage="generating", n_decoded=40)
        gen, _, _ = baseline_speed(live)
        self.assertIsNone(gen)

    def test_baseline_speed_ignores_short_blips(self) -> None:
        live = LiveThroughput(gen_tps=200.0, stage="generating", n_decoded=3)
        gen, _, _ = baseline_speed(live)
        self.assertIsNone(gen)


if __name__ == "__main__":
    unittest.main()
