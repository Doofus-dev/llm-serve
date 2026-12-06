"""Launch argv, env overrides, and pidfile-only stop."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tui.launch import (
    LaunchError,
    allocate_port,
    apply_env_overrides,
    build_server_args,
    instance_log_path,
    launch_background,
    prepare_launch,
    quant_file_rel,
    resolve_mtp_draft,
    rotate_log,
    status_text,
    stop_server,
)
from tui.data.gpu import query_pid_vram_mb
from tui.data.models_json import ModelConfig, Registry, load_registry
from tui.data.pidfile import list_instances, write_pid_file
from tui.data.preset_template import DEFAULT_PRESET_PARAMS
from tui.data.presets import PARAM_TO_ENV, PresetStore

from tests.support import DISPLAY, MODEL_SLUG, OTHER_SLUG, QUANT, Harness

FLASH_SLUG = "flash-next"
FLASH_QUANT = "Q4_0"
FLASH_SHARDS = [
    "author/Flash-Q4_0-00001-of-00003.gguf",
    "author/Flash-Q4_0-00002-of-00003.gguf",
    "author/Flash-Q4_0-00003-of-00003.gguf",
]


def _core_params() -> dict:
    return {
        **DEFAULT_PRESET_PARAMS,
        "n_cpu_moe": "",
        "reasoning_format": "",
        "mtp": 0,
        "checkpoint_every": -1,
    }


def _install_sharded_model(harness: Harness, *, skip: str | None = None) -> None:
    author_dir = harness.paths.models_dir / "author"
    author_dir.mkdir(parents=True, exist_ok=True)
    for rel in FLASH_SHARDS:
        path = harness.paths.models_dir / rel
        if skip is None or not rel.endswith(skip):
            path.write_bytes(b"GGUF-shard")
    data = json.loads(harness.paths.models_json.read_text())
    data["models"][FLASH_SLUG] = {
        "display": "Flash Next",
        "host": "127.0.0.1",
        "port": 8083,
        "notes": "sharded fixture",
        "file": FLASH_SHARDS[0],
        "active_quant": FLASH_QUANT,
        "total_layers": 48,
        "context_length": 32768,
        "quants": {
            FLASH_QUANT: {
                "filename": Path(FLASH_SHARDS[0]).name,
                "files": list(FLASH_SHARDS),
            }
        },
    }
    harness.paths.models_json.write_text(json.dumps(data, indent=2) + "\n")
    presets = json.loads(harness.paths.presets_json.read_text())
    presets.setdefault("_active", {})[FLASH_SLUG] = {FLASH_QUANT: 1}
    presets[FLASH_SLUG] = {
        FLASH_QUANT: {
            "1": {"name": "default", "params": dict(DEFAULT_PRESET_PARAMS)},
        }
    }
    harness.paths.presets_json.write_text(json.dumps(presets, indent=2) + "\n")


class EnvOverrideTests(unittest.TestCase):
    def test_param_to_env_covers_preset_keys(self) -> None:
        for key in DEFAULT_PRESET_PARAMS:
            self.assertIn(key, PARAM_TO_ENV, msg=key)

    def test_context_size_env_overrides_ctx(self) -> None:
        merged = apply_env_overrides({"ctx": 32768, "gpu_layers": 99}, {"CONTEXT_SIZE": "4096"})
        self.assertEqual(merged["ctx"], "4096")
        self.assertEqual(merged["gpu_layers"], 99)


class ArgvTests(unittest.TestCase):
    def test_core_flags_and_optional_skip_empty(self) -> None:
        from pathlib import Path

        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="127.0.0.1",
            port=8081,
            params={
                **DEFAULT_PRESET_PARAMS,
                "n_cpu_moe": "",
                "reasoning_format": "",
                "mtp": 0,
                "checkpoint_every": -1,
            },
            log_verbosity=4,
        )
        self.assertEqual(args[0:6], ["-m", "/tmp/m.gguf", "--host", "127.0.0.1", "--port", "8081"])
        self.assertIn("-ngl", args)
        self.assertIn("-c", args)
        self.assertIn("--jinja", args)
        self.assertIn("--metrics", args)
        self.assertNotIn("--n-cpu-moe", args)
        self.assertNotIn("--spec-type", args)
        self.assertNotIn("-md", args)
        self.assertNotIn("--checkpoint-min-step", args)
        self.assertNotIn("--reasoning-format", args)
        self.assertNotIn("--defrag-thold", args)
        self.assertNotIn("--load-mode", args)
        self.assertNotIn("--typical-p", args)
        self.assertNotIn("--device", args)
        self.assertIn("--kv-offload", args)

    def test_deprecated_defrag_is_not_passed(self) -> None:
        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="127.0.0.1",
            port=8081,
            params={**DEFAULT_PRESET_PARAMS, "defrag": 0.1},
            log_verbosity=4,
        )
        self.assertNotIn("--defrag-thold", args)

    def test_advanced_optional_flags(self) -> None:
        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="127.0.0.1",
            port=8081,
            params={
                **DEFAULT_PRESET_PARAMS,
                "device": "CUDA0",
                "load_mode": "mmap",
                "lazy_mode": "auto",
                "typical_p": 0.9,
                "kv_offload": "off",
                "numa": "isolate",
            },
            log_verbosity=4,
        )
        self.assertEqual(args[args.index("--device") + 1], "CUDA0")
        self.assertEqual(args[args.index("--load-mode") + 1], "mmap")
        self.assertEqual(args[args.index("--lazy-mode") + 1], "auto")
        self.assertEqual(args[args.index("--typical-p") + 1], "0.9")
        self.assertEqual(args[args.index("--numa") + 1], "isolate")
        self.assertIn("--no-kv-offload", args)
        self.assertNotIn("--defrag-thold", args)

    def test_mtp_and_thinking_flags(self) -> None:
        from pathlib import Path

        draft = Path("/tmp/mtp-m-Q8_0.gguf")
        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="0.0.0.0",
            port=9000,
            params={
                **DEFAULT_PRESET_PARAMS,
                "mtp": 1,
                "thinking": "off",
                "checkpoint_every": 256,
            },
            log_verbosity=3,
            draft_path=draft,
        )
        self.assertIn("--spec-type", args)
        self.assertIn("draft-mtp", args)
        md = args.index("-md")
        self.assertEqual(args[md + 1], str(draft))
        i = args.index("--reasoning")
        self.assertEqual(args[i + 1], "off")
        self.assertIn("--checkpoint-min-step", args)

    def test_mtp_extra_knobs(self) -> None:
        draft = Path("/tmp/mtp-m-Q8_0.gguf")
        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="127.0.0.1",
            port=8081,
            params={
                **DEFAULT_PRESET_PARAMS,
                "mtp": 1,
                "spec_draft_p_min": 0.5,
                "gpu_layers_draft": 20,
            },
            log_verbosity=4,
            draft_path=draft,
        )
        self.assertEqual(args[args.index("--spec-draft-p-min") + 1], "0.5")
        self.assertEqual(args[args.index("--gpu-layers-draft") + 1], "20")

    def test_mtp_on_without_draft_raises(self) -> None:
        with self.assertRaises(LaunchError) as ctx:
            build_server_args(
                model_path=Path("/tmp/m.gguf"),
                host="127.0.0.1",
                port=8081,
                params={**DEFAULT_PRESET_PARAMS, "mtp": 1},
                log_verbosity=4,
            )
        self.assertIn("mtp-", str(ctx.exception).lower())

    def test_mtp_off_never_passes_draft_flags(self) -> None:
        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="127.0.0.1",
            port=8081,
            params={**DEFAULT_PRESET_PARAMS, "mtp": 0},
            log_verbosity=4,
            draft_path=Path("/tmp/mtp-m-Q8_0.gguf"),
        )
        self.assertNotIn("-md", args)
        self.assertNotIn("--spec-type", args)
        self.assertNotIn("draft-mtp", args)

    def test_mtp_draft_model_flag(self) -> None:
        from pathlib import Path

        args = build_server_args(
            model_path=Path("/tmp/m.gguf"),
            host="0.0.0.0",
            port=9000,
            params={**DEFAULT_PRESET_PARAMS, "mtp": 1},
            log_verbosity=3,
            draft_path=Path("/tmp/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"),
        )
        self.assertIn("-md", args)
        self.assertEqual(
            args[args.index("-md") + 1],
            "/tmp/mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
        )
        self.assertIn("draft-mtp", args)

    def test_single_file_list_is_byte_identical_to_path(self) -> None:
        kwargs = {
            "host": "127.0.0.1",
            "port": 8081,
            "params": _core_params(),
            "log_verbosity": 4,
        }
        from_path = build_server_args(model_path=Path("/tmp/m.gguf"), **kwargs)
        from_list = build_server_args(model_path=[Path("/tmp/m.gguf")], **kwargs)
        self.assertEqual(from_path, from_list)
        self.assertEqual(from_path.count("-m"), 1)
        self.assertEqual(from_path[0:6], ["-m", "/tmp/m.gguf", "--host", "127.0.0.1", "--port", "8081"])

    def test_multi_shard_emits_one_m_flag_for_first_shard(self) -> None:
        shards = [
            Path("/tmp/m-00001-of-00003.gguf"),
            Path("/tmp/m-00002-of-00003.gguf"),
            Path("/tmp/m-00003-of-00003.gguf"),
        ]
        args = build_server_args(
            model_path=shards,
            host="127.0.0.1",
            port=8081,
            params=_core_params(),
            log_verbosity=4,
        )
        m_values = [args[i + 1] for i, flag in enumerate(args) if flag == "-m"]
        self.assertEqual(m_values, [str(shards[0])])
        self.assertEqual(
            args[0:6],
            [
                "-m",
                str(shards[0]),
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
            ],
        )


class QuantFileRelTests(unittest.TestCase):
    def test_legacy_file_string_returns_one_path(self) -> None:
        cfg = ModelConfig(
            name="demo",
            params={
                "file": "demo/Demo-Q4_K_M.gguf",
                "quants": {
                    QUANT: {
                        "filename": "Demo-Q4_K_M.gguf",
                        "file": "demo/Demo-Q4_K_M.gguf",
                    }
                },
            },
        )
        self.assertEqual(quant_file_rel(cfg, QUANT), ["demo/Demo-Q4_K_M.gguf"])

    def test_files_array_returns_ordered_shards(self) -> None:
        cfg = ModelConfig(
            name=FLASH_SLUG,
            params={
                "file": FLASH_SHARDS[0],
                "quants": {
                    FLASH_QUANT: {
                        "filename": Path(FLASH_SHARDS[0]).name,
                        "files": list(reversed(FLASH_SHARDS)),
                    }
                },
            },
        )
        self.assertEqual(quant_file_rel(cfg, FLASH_QUANT), FLASH_SHARDS)

    def test_file_array_returns_ordered_shards(self) -> None:
        cfg = ModelConfig(
            name=FLASH_SLUG,
            params={
                "quants": {
                    FLASH_QUANT: {
                        "file": list(FLASH_SHARDS),
                    }
                },
            },
        )
        self.assertEqual(quant_file_rel(cfg, FLASH_QUANT), FLASH_SHARDS)


class PrepareLaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = Harness()

    def tearDown(self) -> None:
        self.harness.cleanup()

    def test_resolves_display_name_and_remote_host(self) -> None:
        plan = prepare_launch(DISPLAY, remote=True, paths=self.harness.paths)
        self.assertEqual(plan.model_key, MODEL_SLUG)
        self.assertEqual(plan.host, "0.0.0.0")
        self.assertTrue(plan.remote)
        self.assertEqual(plan.quant, QUANT)
        self.assertIn("-c", plan.args)

    def test_env_overrides_context(self) -> None:
        env = {**os.environ, "CONTEXT_SIZE": "8192", "PORT": "9090"}
        plan = prepare_launch(MODEL_SLUG, env=env, paths=self.harness.paths)
        idx = plan.args.index("-c")
        self.assertEqual(plan.args[idx + 1], "8192")
        self.assertEqual(plan.port, 9090)

    def test_unknown_model(self) -> None:
        with self.assertRaises(LaunchError):
            prepare_launch("no-such-model", paths=self.harness.paths)

    def test_single_file_plan_keeps_legacy_fields(self) -> None:
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertEqual(plan.model_file, "demo/Demo-Q4_K_M.gguf")
        self.assertEqual(plan.model_files, ["demo/Demo-Q4_K_M.gguf"])
        self.assertEqual(plan.model_paths, [plan.model_path])
        self.assertEqual(plan.args.count("-m"), 1)
        self.assertIn(f"  File:         {plan.model_file}", plan.banner_lines)

    def test_multi_shard_plan_passes_first_shard_only(self) -> None:
        _install_sharded_model(self.harness)
        plan = prepare_launch(FLASH_SLUG, paths=self.harness.paths)
        self.assertEqual(plan.model_file, FLASH_SHARDS[0])
        self.assertEqual(plan.model_files, FLASH_SHARDS)
        self.assertEqual(len(plan.model_paths), 3)
        m_values = [plan.args[i + 1] for i, flag in enumerate(plan.args) if flag == "-m"]
        self.assertEqual(m_values, [str(plan.model_paths[0])])
        for rel in FLASH_SHARDS:
            self.assertTrue(any(rel in line for line in plan.banner_lines), rel)

    def test_missing_shard_names_the_first_gap(self) -> None:
        _install_sharded_model(self.harness, skip="00002-of-00003.gguf")
        with self.assertRaises(LaunchError) as ctx:
            prepare_launch(FLASH_SLUG, paths=self.harness.paths)
        self.assertIn("00002-of-00003.gguf", str(ctx.exception))

    def test_mtp_on_with_draft_file_passes_md(self) -> None:
        draft = self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf"
        draft.write_bytes(b"GGUF-mtp")
        presets = json.loads(self.harness.paths.presets_json.read_text())
        presets[MODEL_SLUG][QUANT]["1"]["params"]["mtp"] = 1
        self.harness.paths.presets_json.write_text(json.dumps(presets, indent=2) + "\n")
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        md = plan.args.index("-md")
        self.assertEqual(plan.args[md + 1], str(draft))
        self.assertEqual(plan.args[plan.args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(plan.draft_path, draft)
        self.assertTrue(any(str(draft) in line for line in plan.banner_lines))

    def test_mtp_on_without_draft_file_raises(self) -> None:
        presets = json.loads(self.harness.paths.presets_json.read_text())
        presets[MODEL_SLUG][QUANT]["1"]["params"]["mtp"] = 1
        self.harness.paths.presets_json.write_text(json.dumps(presets, indent=2) + "\n")
        with self.assertRaises(LaunchError) as ctx:
            prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("mtp-", str(ctx.exception))

    def test_enable_mtp_env_uses_same_draft_rules(self) -> None:
        draft = self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf"
        draft.write_bytes(b"GGUF-mtp")
        env = {**os.environ, "ENABLE_MTP": "1"}
        plan = prepare_launch(MODEL_SLUG, env=env, paths=self.harness.paths)
        self.assertEqual(plan.args[plan.args.index("-md") + 1], str(draft))

    def test_enable_mtp_env_without_draft_raises(self) -> None:
        env = {**os.environ, "ENABLE_MTP": "1"}
        with self.assertRaises(LaunchError):
            prepare_launch(MODEL_SLUG, env=env, paths=self.harness.paths)

    def test_mtp_off_plan_omits_draft_flags(self) -> None:
        draft = self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf"
        draft.write_bytes(b"GGUF-mtp")
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertNotIn("-md", plan.args)
        self.assertNotIn("--spec-type", plan.args)

    def test_resolve_mtp_draft_prefers_family_and_quant(self) -> None:
        folder = self.harness.paths.models_dir / "demo"
        other = folder / "mtp-OtherFamily-Q4_K_M.gguf"
        match = folder / "mtp-Demo-Q4_K_M.gguf"
        other.write_bytes(b"a")
        match.write_bytes(b"b")
        picked = resolve_mtp_draft(folder / "Demo-Q4_K_M.gguf")
        self.assertEqual(picked, match)


class RegistryShardTests(unittest.TestCase):
    def test_load_registry_keeps_files_array_as_one_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "models.json"
            path.write_text(json.dumps({
                "models": {
                    FLASH_SLUG: {
                        "display": "Flash Next",
                        "active_quant": FLASH_QUANT,
                        "file": FLASH_SHARDS[0],
                        "quants": {
                            FLASH_QUANT: {
                                "filename": Path(FLASH_SHARDS[0]).name,
                                "files": list(FLASH_SHARDS),
                            }
                        },
                    }
                },
                "aliases": {},
            }) + "\n")
            reg = load_registry(path, migrate=False)
            self.assertEqual(list(reg.models), [FLASH_SLUG])
            self.assertEqual(quant_file_rel(reg.models[FLASH_SLUG], FLASH_QUANT), FLASH_SHARDS)

    def test_model_nav_renders_one_entry_for_sharded_model(self) -> None:
        from tui.widgets.nav import ModelNav

        cfg = ModelConfig(
            name=FLASH_SLUG,
            params={
                "display": "Flash Next",
                "active_quant": FLASH_QUANT,
                "file": FLASH_SHARDS[0],
                "quants": {
                    FLASH_QUANT: {
                        "filename": Path(FLASH_SHARDS[0]).name,
                        "files": list(FLASH_SHARDS),
                    }
                },
            },
        )
        nav = ModelNav(Registry(models={FLASH_SLUG: cfg}), PresetStore(), Path("/tmp"))
        _items, option_data, option_order = nav._build_entries()
        model_entries = [data for data in option_data.values() if data[0] == "model"]
        self.assertEqual(model_entries, [("model", FLASH_SLUG)])
        labels = [
            str(option.prompt)
            for option in option_order
            if option_data.get(option.id or "", ("",))[0] == "model"
        ]
        self.assertTrue(any("Flash Next" in label for label in labels), labels)


class ProcessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = Harness()

    def tearDown(self) -> None:
        from tui.data.pidfile import read_pid_file

        for info in list_instances(
            pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
        ):
            if info.pid != os.getpid() and info.alive:
                stop_server(info.model, paths=self.harness.paths)
        leftover = read_pid_file(self.harness.paths.pid_file)
        if leftover is not None and leftover.pid != os.getpid() and leftover.alive:
            stop_server(paths=self.harness.paths)
        self.harness.cleanup()

    def test_background_launch_writes_pid_and_stop_only_that_pid(self) -> None:
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid = launch_background(plan, paths=self.harness.paths, failfast_seconds=0.2)
        self.assertGreater(pid, 0)
        text, code = status_text(paths=self.harness.paths)
        self.assertEqual(code, 0)
        self.assertIn(MODEL_SLUG, text)

        killed: list[tuple[int, int]] = []
        real_kill = os.kill

        def tracking_kill(sig_pid: int, sig: int) -> None:
            killed.append((sig_pid, sig))
            real_kill(sig_pid, sig)

        with patch("tui.launch.os.kill", tracking_kill):
            message = stop_server(paths=self.harness.paths)
        self.assertIn("Stopped", message)
        self.assertTrue(all(sig_pid == pid for sig_pid, _ in killed))
        self.assertFalse(self.harness.paths.pid_file.exists())

    def test_stop_without_pidfile(self) -> None:
        self.assertEqual(stop_server(paths=self.harness.paths), "No model running")

    def test_stop_unknown_model(self) -> None:
        write_pid_file(
            self.harness.paths.pid_file,
            pid=os.getpid(),
            model=MODEL_SLUG,
            port=8081,
            quant=QUANT,
            preset_slot=1,
            remote=False,
        )
        with self.assertRaises(LaunchError):
            stop_server("no-such-model", paths=self.harness.paths)
        self.assertTrue(self.harness.paths.pid_file.exists())
        self.harness.paths.pid_file.unlink()

    def test_concurrent_launch_tracks_two_ports(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid1 = launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        second = prepare_launch(OTHER_SLUG, paths=self.harness.paths)
        pid2 = launch_background(second, paths=self.harness.paths, failfast_seconds=0.2)
        self.assertNotEqual(pid1, pid2)
        self.assertNotEqual(first.port, second.port)
        instances = list_instances(
            pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
        )
        models = {info.model for info in instances}
        ports = {info.port for info in instances}
        self.assertEqual(models, {MODEL_SLUG, OTHER_SLUG})
        self.assertEqual(ports, {first.port, second.port})
        text, code = status_text(paths=self.harness.paths)
        self.assertEqual(code, 0)
        self.assertIn(MODEL_SLUG, text)
        self.assertIn(OTHER_SLUG, text)

    def test_stop_one_instance_leaves_the_other(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid1 = launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        second = prepare_launch(OTHER_SLUG, paths=self.harness.paths)
        pid2 = launch_background(second, paths=self.harness.paths, failfast_seconds=0.2)
        message = stop_server(OTHER_SLUG, paths=self.harness.paths)
        self.assertIn("Stopped", message)
        self.assertIn(OTHER_SLUG, message)
        remaining = list_instances(
            pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
        )
        self.assertEqual([info.pid for info in remaining], [pid1])
        self.assertTrue(any(info.model == MODEL_SLUG for info in remaining))
        self.assertFalse(any(info.pid == pid2 for info in remaining))

    def test_stop_without_args_only_stops_tracked(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid1 = launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        second = prepare_launch(OTHER_SLUG, paths=self.harness.paths)
        pid2 = launch_background(second, paths=self.harness.paths, failfast_seconds=0.2)
        message = stop_server(paths=self.harness.paths)
        self.assertIn(MODEL_SLUG, message)
        remaining = list_instances(
            pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
        )
        self.assertEqual([info.pid for info in remaining], [pid2])
        self.assertFalse(self.harness.paths.pid_file.exists())

    def test_repeated_stop_without_args_reaches_untracked_instance(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        second = prepare_launch(OTHER_SLUG, paths=self.harness.paths)
        pid2 = launch_background(second, paths=self.harness.paths, failfast_seconds=0.2)
        stop_server(paths=self.harness.paths)
        message = stop_server(paths=self.harness.paths)
        self.assertIn("Stopped", message)
        self.assertIn(str(pid2), message)
        self.assertEqual(
            list_instances(
                pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
            ),
            [],
        )
        self.assertEqual(stop_server(paths=self.harness.paths), "No model running")

    def test_each_instance_logs_to_its_own_file(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid1 = launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        second = prepare_launch(OTHER_SLUG, paths=self.harness.paths)
        pid2 = launch_background(second, paths=self.harness.paths, failfast_seconds=0.2)
        log1 = instance_log_path(pid1, first.port, self.harness.paths)
        log2 = instance_log_path(pid2, second.port, self.harness.paths)
        self.assertEqual(log1, self.harness.paths.log_file)
        self.assertNotEqual(log1, log2)
        text1 = log1.read_text()
        text2 = log2.read_text()
        self.assertIn(f"PID {pid1}", text1)
        self.assertNotIn(f"PID {pid2}", text1)
        self.assertIn(f"PID {pid2}", text2)
        self.assertNotIn(f"PID {pid1}", text2)

    def test_port_allocation_skips_running_instance_port(self) -> None:
        first = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        launch_background(first, paths=self.harness.paths, failfast_seconds=0.2)
        again = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertNotEqual(again.port, first.port)
        pid = launch_background(again, paths=self.harness.paths, failfast_seconds=0.2)
        instances = list_instances(
            pid_file=self.harness.paths.pid_file, log_dir=self.harness.paths.log_dir
        )
        self.assertEqual(len(instances), 2)
        self.assertEqual({info.port for info in instances}, {first.port, again.port})
        self.assertTrue(any(info.pid == pid for info in instances))

    def test_status_vram_from_nvidia_smi_and_degrades(self) -> None:
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        pid = launch_background(plan, paths=self.harness.paths, failfast_seconds=0.2)
        with patch("tui.launch.query_pid_vram_mb", return_value={pid: 8192.0}):
            text, code = status_text(paths=self.harness.paths)
        self.assertEqual(code, 0)
        self.assertIn("VRAM", text)
        self.assertIn("8.0G", text)
        with patch("tui.launch.query_pid_vram_mb", return_value=None):
            text, _ = status_text(paths=self.harness.paths)
        self.assertIn("n/a", text)
        with patch("tui.launch.query_pid_vram_mb", return_value={}):
            text, _ = status_text(paths=self.harness.paths)
        self.assertIn("n/a", text)


class PortAllocationTests(unittest.TestCase):
    def test_allocate_port_skips_taken(self) -> None:
        port = allocate_port(8081, {8081}, "127.0.0.1")
        self.assertNotEqual(port, 8081)
        self.assertGreater(port, 8081)


class VramQueryTests(unittest.TestCase):
    def test_query_pid_vram_sums_rows_and_degrades_when_missing(self) -> None:
        csv = (
            "pid, process_name, used_memory [MiB]\n"
            "10, /usr/bin/llama-server, 8192 MiB\n"
            "10, /usr/bin/llama-server, 1024 MiB\n"
        )
        result = Mock(returncode=0, stdout=csv)
        with patch("tui.data.gpu.subprocess.run", return_value=result):
            by_pid = query_pid_vram_mb()
        self.assertEqual(by_pid[10], 9216.0)
        with patch("tui.data.gpu.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(query_pid_vram_mb())
        failed = Mock(returncode=1, stdout="")
        with patch("tui.data.gpu.subprocess.run", return_value=failed):
            self.assertIsNone(query_pid_vram_mb())


class RotateLogTests(unittest.TestCase):
    def test_truncates_to_half_max_when_over_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm-serve.log"
            path.write_text("".join(f"{i}\n" for i in range(20)))
            rotate_log(path, max_lines=10)
            lines = path.read_text().splitlines()
            self.assertEqual(lines, [str(i) for i in range(15, 20)])

    def test_leaves_short_file_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm-serve.log"
            path.write_text("".join(f"{i}\n" for i in range(5)))
            rotate_log(path, max_lines=10)
            self.assertEqual(path.read_text(), "".join(f"{i}\n" for i in range(5)))


if __name__ == "__main__":
    unittest.main()


class QuantFilenameTests(unittest.TestCase):
    def test_ud_quant_id_from_filename(self) -> None:
        from tui.data.quant import quant_from_filename
        self.assertEqual(
            quant_from_filename("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
            "UD-Q4_K_XL",
        )
        self.assertEqual(quant_from_filename("Qwen3.8-27B-Q4_K_M.gguf"), "Q4_K_M")

    def test_mtp_is_draft_not_sidecar(self) -> None:
        from tui.data.quant import is_draft_gguf, is_sidecar_gguf
        self.assertTrue(is_draft_gguf("mtp-Qwen3.8-Flash-Next-Q8_0.gguf"))
        self.assertFalse(is_sidecar_gguf("mtp-Qwen3.8-Flash-Next-Q8_0.gguf"))
        self.assertTrue(is_sidecar_gguf("mmproj-BF16.gguf"))


class DimensionGateTests(unittest.TestCase):
    """Quant-agnostic projector / draft dimension gates in prepare_launch."""

    def setUp(self) -> None:
        self.harness = Harness()

    def tearDown(self) -> None:
        self.harness.cleanup()

    def _write_gguf(self, path: Path, kvs: list[bytes]) -> None:
        from tests.test_gguf import write_gguf

        write_gguf(path, kvs)

    def _model_gguf(self, embedding: int = 4096) -> Path:
        from tests.test_gguf import _pack_kv_string, _pack_kv_u32

        path = self.harness.paths.models_dir / "demo" / "Demo-Q4_K_M.gguf"
        self._write_gguf(
            path,
            [
                _pack_kv_string("general.architecture", "qwen3"),
                _pack_kv_u32("qwen3.embedding_length", embedding),
                _pack_kv_u32("qwen3.block_count", 32),
                _pack_kv_u32("qwen3.context_length", 32768),
            ],
        )
        return path

    def _mmproj_gguf(self, projection: int = 4096) -> Path:
        from tests.test_gguf import _pack_kv_string, _pack_kv_u32

        path = self.harness.paths.models_dir / "demo" / "mmproj-Demo-f16.gguf"
        self._write_gguf(
            path,
            [
                _pack_kv_string("general.architecture", "clip"),
                _pack_kv_u32("clip.vision.projection_dim", projection),
            ],
        )
        return path

    def _draft_gguf(self, embedding: int = 4096) -> Path:
        from tests.test_gguf import _pack_kv_string, _pack_kv_u32

        path = self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf"
        self._write_gguf(
            path,
            [
                _pack_kv_string("general.architecture", "qwen3"),
                _pack_kv_u32("qwen3.embedding_length", embedding),
                _pack_kv_u32("qwen3.block_count", 32),
                _pack_kv_u32("qwen3.context_length", 32768),
            ],
        )
        return path

    def _enable_vision(self, mmproj_path: Path) -> None:
        from tui.data.models_json import save_registry

        app = self.harness.app()
        cfg = app.registry.models[MODEL_SLUG]
        cfg.params["vision_enabled"] = True
        cfg.params["mmproj"] = f"demo/{mmproj_path.name}"
        save_registry(self.harness.paths.models_json, app.registry)

    def _enable_mtp(self, draft_path: Path) -> None:
        presets = json.loads(self.harness.paths.presets_json.read_text())
        presets[MODEL_SLUG][QUANT]["1"]["params"]["mtp"] = 1
        self.harness.paths.presets_json.write_text(json.dumps(presets, indent=2) + "\n")

    def test_matching_projector_passes(self) -> None:
        self._model_gguf(embedding=4096)
        self._mmproj_gguf(projection=4096)
        self._enable_vision(self.harness.paths.models_dir / "demo" / "mmproj-Demo-f16.gguf")
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("--mmproj", plan.args)

    def test_mismatched_projector_raises(self) -> None:
        self._model_gguf(embedding=4096)
        self._mmproj_gguf(projection=2048)
        self._enable_vision(self.harness.paths.models_dir / "demo" / "mmproj-Demo-f16.gguf")
        with self.assertRaises(LaunchError) as ctx:
            prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("projection_dim", str(ctx.exception))
        self.assertIn("2048", str(ctx.exception))

    def test_matching_draft_passes(self) -> None:
        self._model_gguf(embedding=4096)
        self._draft_gguf(embedding=4096)
        self._enable_mtp(self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf")
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("-md", plan.args)

    def test_mismatched_draft_raises(self) -> None:
        self._model_gguf(embedding=4096)
        self._draft_gguf(embedding=2048)
        self._enable_mtp(self.harness.paths.models_dir / "demo" / "mtp-Demo-Q8_0.gguf")
        with self.assertRaises(LaunchError) as ctx:
            prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("embedding_length", str(ctx.exception))
        self.assertIn("2048", str(ctx.exception))

    def test_unreadable_projector_is_not_blocked(self) -> None:
        # If the projector header is unreadable, the gate cannot verify the
        # dims and must not block the launch.
        self._model_gguf(embedding=4096)
        mmproj = self.harness.paths.models_dir / "demo" / "mmproj-Demo-f16.gguf"
        mmproj.write_bytes(b"not a gguf")
        self._enable_vision(mmproj)
        plan = prepare_launch(MODEL_SLUG, paths=self.harness.paths)
        self.assertIn("--mmproj", plan.args)
