"""llama.cpp currency: architecture gaps and the banner text."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.test_gguf import _pack_kv_string, _pack_kv_u32, write_gguf
from tui.data.llama_status import (
    ArchGap,
    LlamaCurrency,
    describe_currency,
    inspect_llama,
    parse_arch_names,
)
from tui.paths import AppPaths


ARCH_TABLE = """
static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {
    { LLM_ARCH_LLAMA,            "llama"            },
    { LLM_ARCH_QWEN35,           "qwen35"           },
};
"""


def _paths(root: Path) -> AppPaths:
    return AppPaths(
        root=root,
        data=root,
        models_json=root / "models.json",
        presets_json=root / "presets.json",
        models_dir=root / "models",
        llama_dir=root / "llama.cpp",
        llama_server=root / "llama.cpp" / "build" / "bin" / "llama-server",
        llama_bench=root / "llama.cpp" / "build" / "bin" / "llama-bench",
        log_dir=root / "logs",
        log_file=root / "logs" / "llm-serve.log",
        pid_file=root / "logs" / ".llm-serve.pid",
        settings_json=root / "tui-settings.json",
        baselines_json=root / "tui-baselines.json",
        benchmarks_json=root / "tui-benchmarks.json",
    )


class ArchNameTests(unittest.TestCase):
    def test_parse_arch_names(self) -> None:
        self.assertEqual(parse_arch_names(ARCH_TABLE), {"llama", "qwen35"})


class BannerTests(unittest.TestCase):
    def test_current_checkout_is_quiet(self) -> None:
        report = LlamaCurrency(
            checkout=True,
            local_commit="abc1234fff",
            upstream_commit="abc1234fff",
            built_commit="abc1234fff",
            server_present=True,
        )
        self.assertEqual(describe_currency(report), ())

    def test_behind_tells_the_user_to_quit_and_update(self) -> None:
        report = LlamaCurrency(
            checkout=True,
            local_commit="b96806d96aaaa",
            upstream_commit="7f6ead10dbbbb",
            commits_behind=2267,
            built_commit="b96806d96aaaa",
            server_present=True,
            missing=(
                ArchGap("inkling2_loop", ("Inkling 2",), True),
            ),
            patch_applies=True,
        )
        text = "\n".join(describe_currency(report))
        self.assertIn("2267 commits behind", text)
        self.assertIn("b96806d", text)
        self.assertIn("7f6ead1", text)
        self.assertIn("Inkling 2", text)
        self.assertIn("inkling2_loop", text)
        self.assertIn("Upstream llama.cpp includes it.", text)
        self.assertIn("llm-serve update", text)

    def test_upstream_without_the_architecture_does_not_promise_a_fix(self) -> None:
        report = LlamaCurrency(
            checkout=True,
            local_commit="abc1234fff",
            upstream_commit="abc1234fff",
            built_commit="abc1234fff",
            server_present=True,
            missing=(ArchGap("inkling2_loop", ("Inkling 2",), False),),
        )
        text = "\n".join(describe_currency(report))
        self.assertIn("does not include it yet", text)
        self.assertIn("will not make this model load", text)
        self.assertNotIn("Quit (q)", text)

    def test_patch_mismatch_refuses_the_update(self) -> None:
        report = LlamaCurrency(
            checkout=True,
            local_commit="b96806d96aaaa",
            upstream_commit="7f6ead10dbbbb",
            commits_behind=10,
            built_commit="b96806d96aaaa",
            server_present=True,
            patch_applies=False,
        )
        text = "\n".join(describe_currency(report))
        self.assertIn("does not apply to upstream", text)
        self.assertIn("Refresh patches/llama.cpp/", text)
        self.assertNotIn("Quit (q)", text)

    def test_non_checkout_is_quiet(self) -> None:
        self.assertEqual(describe_currency(LlamaCurrency(checkout=False)), ())


class InspectTests(unittest.TestCase):
    def test_missing_architecture_without_a_network_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llama = root / "llama.cpp"
            (llama / "src").mkdir(parents=True)
            (llama / ".git").mkdir()
            (llama / "src" / "llama-arch.cpp").write_text(ARCH_TABLE)
            server = llama / "build" / "bin" / "llama-server"
            server.parent.mkdir(parents=True)
            server.write_text("#!/bin/sh\n")
            (llama / "build" / ".llm-serve-build").write_text(
                "type=cpu\ncommit=deadbeef\n"
            )
            models = root / "models" / "unsloth"
            models.mkdir(parents=True)
            write_gguf(
                models / "Inkling.gguf",
                [
                    _pack_kv_string("general.architecture", "inkling2_loop"),
                    _pack_kv_u32("inkling2_loop.block_count", 24),
                    _pack_kv_u32("inkling2_loop.context_length", 1024),
                ],
            )
            (root / "models.json").write_text(
                json.dumps(
                    {
                        "models": {
                            "inkling": {
                                "display": "Inkling 2",
                                "file": "unsloth/Inkling.gguf",
                                "active_quant": "IQ3",
                                "quants": {
                                    "IQ3": {
                                        "filename": "Inkling.gguf",
                                        "file": "unsloth/Inkling.gguf",
                                    }
                                },
                            }
                        },
                        "aliases": {},
                    }
                )
            )
            report = inspect_llama(_paths(root), fetch=False)
            self.assertTrue(report.checkout)
            self.assertEqual(len(report.missing), 1)
            self.assertEqual(report.missing[0].architecture, "inkling2_loop")
            self.assertEqual(report.missing[0].models, ("Inkling 2",))
            self.assertIsNone(report.missing[0].upstream_has)
            self.assertIn("Inkling 2", "\n".join(report.banner_lines()))
