"""llm-serve TUI — config editor, hub, and live dashboard."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingsMap
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches, QueryError
from textual.events import Blur, Focus
from textual.widgets import Footer, Label, Switch
from textual.theme import Theme

from tui.bindings import HELP_TEXT, SELECTION_ACTIONS, build_app_bindings, selection_supports_action
from tui.data.baselines import (
    RunBaseline,
    load_baselines,
    record_baseline,
)
from tui.data.downloads import DownloadJob, DownloadManager
from tui.data.gpu import query_gpu
from tui.data.capabilities import (
    apply_mmproj_identity,
    apply_mtp_identity,
    extra_download_files,
    identity_capability_inputs,
    is_vision_enabled,
    local_mmproj_path,
    pick_mmproj_filename,
    pick_mtp_filename,
)
from tui.data.quant import is_draft_gguf, is_mmproj_gguf
from tui.data.hf import HubFile, build_source_metadata, fmt_size, prepare_hub_download
from tui.data.models_json import (
    AliasTarget,
    add_or_update_quant,
    clamp_preset_contexts,
    coerce_rel_paths,
    delete_model,
    load_registry,
    quant_rel_paths,
    remap_alias_preset_slots,
    save_registry,
    set_active_quant,
    sync_gguf_architecture,
    unshared_model_file_paths,
    update_model,
)
from tui.data.pidfile import list_instances, read_pid_file, remap_all_preset_slots
from tui.data.presets import (
    MAX_PRESETS_PER_MODEL,
    compact_preset_slots,
    delete_all_presets_for_model,
    delete_preset,
    get_active_slot,
    get_preset,
    list_presets_for_quant,
    load_presets,
    merge_identity_and_preset,
    next_free_slot,
    save_presets,
    set_active_preset,
    set_preset,
    Preset,
)
from tui.data.quant import quant_from_filename
from tui.data.settings import (
    cycle_log_verbosity,
    load_settings,
    log_verbosity_label,
    save_settings,
)
from tui.data.stats import ServerClient
from tui.data.throughput_history import (
    PromptProgressTracker,
    ThroughputHistory,
    ThroughputReader,
    baseline_speed,
    sample_tps_for_history,
)
from tui.launch import (
    LaunchError,
    instance_log_path,
    instance_matches,
    launch_background,
    prepare_launch,
    stop_server,
)
from tui.paths import METRICS_HISTORY_SAMPLES, METRICS_POLL_INTERVAL, AppPaths, default_paths
from tui.screens.editors import (
    ConfirmDialog,
    CreateAliasDialog,
    EditAliasDialog,
    ParamFocused,
    ParamHelpPanel,
    ParamInput,
    ParamSelect,
    PresetEditor,
    ProfileEditor,
)
from tui.screens.hub import HubScreen
from tui.screens.help import HelpScreen
from tui.screens.benchmark import BenchmarkScreen
from tui.data.compare_metrics import (
    compare_column_label,
    compare_preset_knobs,
    compare_presets_metrics,
    estimate_preset_kv,
    format_metrics_table_three_column,
    resolve_baseline,
    resolve_default_preset,
    selected_delta_vs_own_best,
)
from tui.screens.compare import PresetCompareScreen
from tui.screens.preset_compare_page import (
    PresetComparePage,
    PresetCompareSide,
    identity_for_quant,
)
from tui.screens.preset_picker import PresetPickerScreen
from tui.screens.quant_picker import QuantPickerScreen
from tui.widgets.config import ConfigPanel
from tui.widgets.download_bar import DownloadBar
from tui.widgets.llama_banner import LlamaUpdateBanner
from tui.widgets.log_panel import LogPanel
from tui.widgets.nav import AliasNav, ModelNav
from tui.widgets.status import StatusHeader, StatusPanel, format_preset_display


class LLMServeApp(App):
    TITLE = "llm-serve"
    CSS_PATH = Path(__file__).with_name("app.tcss")
    CSS = """\
    Footer {
        border-top: solid $border;
    }
    Footer FooterKey .footer-key--key {
        color: $accent;
    }
    Footer FooterKey .footer-key--description {
        color: $text-muted;
    }
    Footer FooterLabel {
        color: $text-muted;
    }
    """
    def __init__(self, paths: AppPaths | None = None):
        super().__init__()
        self.paths = paths or default_paths()
        self.registry = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
        self.preset_store = load_presets(self.paths.presets_json)
        self.settings = load_settings(self.paths.settings_json)
        self.download_manager = DownloadManager()
        self.client: ServerClient | None = None
        self.remote_launch: bool = self.settings.remote_launch
        self.log_verbosity: int = self.settings.log_verbosity
        self._editor_mode: bool = False
        self._editor_widget: ProfileEditor | PresetEditor | None = None
        self._help_visible: bool = False
        self._focused_param: str | None = None
        self._gen_history = ThroughputHistory(max_samples=METRICS_HISTORY_SAMPLES)
        self._throughput_reader = ThroughputReader()
        self._prompt_progress = PromptProgressTracker()
        self._throughput_reader.set_prompt_progress(self._prompt_progress)
        self.register_theme(
            Theme(
                name="llm-serve",
                primary="#4db3c4",
                secondary="#3a4046",
                accent="#4db3c4",
                error="#d9534f",
                success="#58c06d",
                warning="#d8a63f",
                foreground="#d0d4d8",
                background="#101214",
                surface="#101214",
                panel="#1a1d21",
                variables={
                    "border": "#3a4046",
                    "text-muted": "#8a929c",
                    "ok": "#58c06d",
                    "warn": "#d8a63f",
                    "err": "#d9534f",
                },
            )
        )
        self.theme = "llm-serve"

    def compose(self) -> ComposeResult:
        yield StatusHeader(id="status-header")
        with Vertical(id="app-body"):
            yield LlamaUpdateBanner(id="llama-update-banner")
            yield DownloadBar(id="download-bar")
            with Horizontal(id="main"):
                with Vertical(id="left"):
                    yield Label("MODELS  n new preset", classes="nav-heading")
                    yield ModelNav(self.registry, self.preset_store, self.paths.models_dir)
                    yield Label("ALIASES  Tab · 1-5 preset · n new", classes="nav-heading")
                    yield AliasNav(self.registry)
                with Vertical(id="right"):
                    yield StatusPanel(id="status")
                    yield ConfigPanel(id="config")
            yield LogPanel(id="logs")
            yield Label("F1 Help", id="help-hint")
        yield Footer()

    def _selection_kind(self) -> str | None:
        data = self._selected_data()
        return data[0] if data else None

    def _models_section_focused(self) -> bool:
        return isinstance(self.focused, ModelNav)

    def _log_panel_focused(self) -> bool:
        return isinstance(self.focused, LogPanel)

    def _action_available(self, action: str) -> bool:
        if not self.is_mounted:
            return False
        try:
            return selection_supports_action(
                action,
                self._selection_kind(),
                models_section=self._models_section_focused(),
                log_section=self._log_panel_focused(),
            )
        except (QueryError, NoMatches):
            return False

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in SELECTION_ACTIONS:
            return False if self._editor_mode else self._action_available(action)
        return True

    def on_focus(self, event: Focus) -> None:
        self._update_footer()

    def on_blur(self, event: events.Blur) -> None:
        self._update_footer()

    def _update_footer(self) -> None:
        """Refresh footer bindings for editor mode, labels, and selection."""
        if self._editor_mode:
            self._bindings = BindingsMap(
                [
                    Binding("ctrl+s", "save_edit", "Save"),
                    Binding("escape", "cancel_edit", "Cancel"),
                ]
            )
        else:
            info_label = "Info"
            if self.is_mounted:
                try:
                    info_label = self._info_log_label()
                except (QueryError, NoMatches):
                    pass
            logs_collapsed = False
            if self.is_mounted:
                try:
                    logs_collapsed = self.query_one(LogPanel).collapsed
                except (QueryError, NoMatches):
                    pass
            self._bindings = BindingsMap(
                build_app_bindings(
                    remote_on=self.remote_launch,
                    log_label=log_verbosity_label(self.log_verbosity),
                    info_label=info_label,
                    logs_collapsed=logs_collapsed,
                    in_models_section=self._models_section_focused(),
                )
            )
        if self.is_mounted:
            self.refresh_bindings()

    def on_mount(self) -> None:
        saved_theme = self.settings.theme
        if saved_theme and saved_theme in self.available_themes:
            self.theme = saved_theme
        nav = self.query_one(ModelNav)
        nav.focus()
        self.query_one(LogPanel).collapsed = self.settings.logs_collapsed
        cfg = self.query_one(ConfigPanel)
        cfg.models_dir = self.paths.models_dir
        cfg.registry = self.registry
        cfg.preset_store = self.preset_store
        first = next(iter(self.registry.models), None)
        if first:
            cfg.selected = first
        self._refresh_pid()
        self.set_interval(METRICS_POLL_INTERVAL, self._poll_metrics)
        self.set_interval(5.0, self._poll_gpu)
        self.set_interval(3.0, self._poll_log)
        self.call_later(self._poll_log)
        self.query_one(StatusPanel).next_remote = self.remote_launch
        self.query_one(StatusPanel).next_log_verbosity = self.log_verbosity
        self._update_footer()
        self.download_manager.subscribe(self._on_download_state)
        self._reload_registry(notify_gguf=True)
        self._check_llama_currency()

    @work(thread=True, exclusive=True)
    def _check_llama_currency(self) -> None:
        """Look up llama.cpp vs upstream and the architectures of local models."""
        from tui.data.llama_status import inspect_llama

        try:
            report = inspect_llama(self.paths)
        except Exception:
            return
        self.call_from_thread(self._show_llama_currency, report)

    def _show_llama_currency(self, report) -> None:
        lines = report.banner_lines()
        try:
            self.query_one(LlamaUpdateBanner).show_lines(lines)
        except (QueryError, NoMatches):
            return
        if lines:
            self.notify("\n".join(lines), title="llama.cpp", severity="warning", timeout=12)

    def _on_download_state(self, state) -> None:
        """Apply download progress on the UI thread."""

        def apply() -> None:
            try:
                self.query_one("#download-bar", DownloadBar).apply_state(state)
            except (QueryError, NoMatches):
                return

        self.call_later(apply)

    @work(exclusive=False)
    async def _run_download_job(self, job: DownloadJob) -> None:
        ok, message = await self.download_manager.run(job)
        if ok:
            if job.on_success:
                job.on_success()
        elif job.on_error:
            job.on_error(message)

    def _model_active_quant(self, model_name: str) -> str:
        cfg = self.registry.models.get(model_name)
        if not cfg:
            return "LOCAL"
        if cfg.active_quant:
            return cfg.active_quant
        return quant_from_filename(cfg.file)

    def _switch_quant(self, model_name: str, quant_id: str) -> None:
        if set_active_quant(self.paths.models_json, model_name, quant_id, models_dir=self.paths.models_dir):
            self._reload_registry()
            self.notify(f"Switched to quant {quant_id}")
        else:
            self.notify(f"Quant {quant_id} not available", severity="error")

    def start_model_download(
        self,
        *,
        plan,
        filename: str,
        expected_bytes: int,
        clone_from: str,
        display: str | None = None,
        hf_context: int | None = None,
        on_complete=None,
        on_error=None,
    ) -> bool:
        repo = plan.repo_id

        def _after_download() -> None:
            from tui.data.gguf import read_gguf_architecture
            from tui.data.hf import sha256_file
            from tui.data.models_json import find_model_by_repo, load_registry, save_registry
            from tui.data.sidecar_manifest import ensure_dedup_file, record_sidecar

            if is_mmproj_gguf(filename):
                reg = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
                slug = find_model_by_repo(reg, repo)
                if slug is None and clone_from in reg.models:
                    source = reg.models[clone_from].params.get("source")
                    if isinstance(source, dict) and source.get("repo") == repo:
                        slug = clone_from
                cfg = reg.models.get(slug) if slug else None
                if cfg is not None:
                    apply_mmproj_identity(
                        cfg.params,
                        author=plan.author,
                        mmproj_filename=Path(filename).name,
                    )
                    save_registry(self.paths.models_json, reg)
                # Content-hash dedup: copy to _mmproj/<sha256>.gguf and record.
                downloaded = plan.local_dir / filename
                if downloaded.is_file():
                    sha = sha256_file(downloaded)
                    if sha:
                        ensure_dedup_file(self.paths.models_dir, "mmproj", sha, downloaded)
                        if slug:
                            record_sidecar(self.paths.models_dir, slug, "mmproj", sha)
                self._reload_registry()
                self.notify(f"Downloaded vision projector {Path(filename).name}")
                if on_complete:
                    on_complete()
                return

            if is_draft_gguf(filename):
                reg = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
                slug = find_model_by_repo(reg, repo)
                if slug is None and clone_from in reg.models:
                    source = reg.models[clone_from].params.get("source")
                    if isinstance(source, dict) and source.get("repo") == repo:
                        slug = clone_from
                cfg = reg.models.get(slug) if slug else None
                if cfg is not None:
                    apply_mtp_identity(
                        cfg.params,
                        author=plan.author,
                        mtp_filename=filename,
                    )
                    save_registry(self.paths.models_json, reg)
                # Content-hash dedup: copy to _mtp/<sha256>.gguf and record.
                downloaded = plan.local_dir / filename
                if downloaded.is_file():
                    sha = sha256_file(downloaded)
                    if sha:
                        ensure_dedup_file(self.paths.models_dir, "mtp", sha, downloaded)
                        if slug:
                            record_sidecar(self.paths.models_dir, slug, "mtp", sha)
                self._reload_registry()
                self.notify(f"Downloaded MTP draft {Path(filename).name}")
                if on_complete:
                    on_complete()
                return

            base_params = (
                dict(self.registry.models[clone_from].params)
                if clone_from in self.registry.models
                else {}
            )
            source = build_source_metadata(plan, filename)
            gguf_path = plan.local_dir / filename
            slug, quant_id = add_or_update_quant(
                self.paths.models_json,
                repo_id=repo,
                filename=filename,
                file_rel=plan.relative_file,
                source=source,
                base_params=base_params,
                gguf_path=gguf_path,
                models_dir=self.paths.models_dir,
                display=display,
                hf_context=hf_context,
            )
            mmproj_name = pick_mmproj_filename(plan.filenames, quant_filename=filename)
            mtp_name = pick_mtp_filename(plan.filenames, quant_filename=filename)
            if mmproj_name or mtp_name:
                reg = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
                cfg = reg.models.get(slug)
                if cfg is not None:
                    if mmproj_name:
                        apply_mmproj_identity(
                            cfg.params,
                            author=plan.author,
                            mmproj_filename=mmproj_name,
                        )
                    if mtp_name:
                        apply_mtp_identity(
                            cfg.params,
                            author=plan.author,
                            mtp_filename=mtp_name,
                        )
                    save_registry(self.paths.models_json, reg)
                # Content-hash dedup for any sidecars downloaded alongside the main quant.
                for kind, sidecar_name in (("mmproj", mmproj_name), ("mtp", mtp_name)):
                    if not sidecar_name:
                        continue
                    sidecar_path = plan.local_dir / sidecar_name
                    if not sidecar_path.is_file():
                        continue
                    sha = sha256_file(sidecar_path)
                    if not sha:
                        continue
                    ensure_dedup_file(self.paths.models_dir, kind, sha, sidecar_path)
                    if slug:
                        record_sidecar(self.paths.models_dir, slug, kind, sha)
            self._reload_registry()
            extra = ""
            info = read_gguf_architecture(gguf_path)
            if info.block_count is not None:
                extra = f" layers={info.block_count}"
            self.notify(f"Registered {slug} quant {quant_id}{extra}")
            if on_complete:
                on_complete()

        def _on_error(message: str) -> None:
            self.notify(message[:200], severity="error")
            if on_error:
                on_error(message)

        job = DownloadJob(
            plan=plan,
            filename=filename,
            expected_bytes=expected_bytes,
            model_slug=clone_from,
            clone_from=clone_from,
            display=display,
            on_success=_after_download,
            on_error=_on_error,
        )
        result = self.download_manager.enqueue(job)
        if result == "duplicate":
            self.notify(f"{filename} is already downloading", severity="warning")
            return False
        n = self.download_manager.active_count
        extra = f" ({n} in progress)" if n > 1 else ""
        self.notify(f"Downloading {filename}{extra}…", timeout=4)
        self._run_download_job(job)
        return True

    def action_pick_quant(self) -> None:
        model_name = self._selected_model()
        if not model_name:
            self.notify("Select a model first", severity="warning")
            return
        if model_name not in self.registry.models:
            return
        cfg = self.registry.models[model_name]

        def on_download(
            model: str,
            filename: str,
            expected_bytes: int = 0,
            files: list[HubFile] | None = None,
        ) -> None:
            source = cfg.params.get("source")
            if not isinstance(source, dict) or not source.get("repo"):
                self.notify("No Hub repo for this model", severity="error")
                return
            clone_from = model_name if model_name in self.registry.models else next(iter(self.registry.models))
            listing = list(files or [])
            extra_files = extra_download_files(
                listing or identity_capability_inputs(cfg.params)[0],
                quant_filename=filename,
                models_dir=self.paths.models_dir,
                author=str(source.get("author") or ""),
                params=cfg.params,
                slug=model_name,
            )
            if not listing:
                listing = [HubFile(path=filename, size=expected_bytes)]
            plan, expected = prepare_hub_download(
                source["repo"],
                filename,
                self.paths.models_dir,
                listing,
                extra_files=extra_files,
            )
            self.start_model_download(
                plan=plan,
                filename=filename,
                expected_bytes=expected or expected_bytes,
                clone_from=clone_from,
                display=cfg.display,
            )

        def handle(result: str | None) -> None:
            if result:
                self._switch_quant(model_name, result)
            else:
                try:
                    self.query_one(ModelNav).refresh_cards()
                except (QueryError, NoMatches):
                    pass

        preferred_ctx = None
        params = self._effective_model_params(model_name) or {}
        try:
            ctx = int(float(str(params.get("ctx") or 0)))
        except (TypeError, ValueError):
            ctx = 0
        if ctx > 0:
            preferred_ctx = ctx

        self.push_screen(
            QuantPickerScreen(
                model_name,
                cfg,
                self.registry,
                self.paths.models_dir,
                self.paths.models_json,
                baselines_path=self.paths.baselines_json,
                preferred_ctx=preferred_ctx,
                on_download=on_download,
                download_manager=self.download_manager,
            ),
            handle,
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if not isinstance(event.option_list, AliasNav):
            return
        self._activate_nav_selection(event.option_list.selected_data)

    def on_list_view_selected(self, event) -> None:
        if not isinstance(event.list_view, ModelNav):
            return
        self._activate_nav_selection(event.list_view.selected_data)

    def _activate_nav_selection(self, data: tuple | None) -> None:
        if data and data[0] == "author":
            nav = self.query_one(ModelNav)
            nav.toggle_author(data[1])
            nav.refresh_cards()
            return
        if data and data[0] == "preset":
            _, model_name, quant, slot = data
            set_active_preset(self.preset_store, model_name, quant, slot)
            save_presets(self.paths.presets_json, self.preset_store)
            self._reload_registry()

    def watch_theme(self, theme_name: str) -> None:
        """Persist theme choice and refresh panels that use theme colors."""
        if theme_name and theme_name in self.available_themes:
            self.settings.theme = theme_name
            save_settings(self.paths.settings_json, self.settings)
        self.call_after_refresh(self._refresh_themed_widgets)

    def _refresh_themed_widgets(self) -> None:
        """Re-render custom panels so theme markup/CSS picks up the new palette."""
        if self._editor_mode:
            return
        for selector in (StatusPanel, ConfigPanel):
            try:
                self.query_one(selector).refresh()
            except (QueryError, NoMatches):
                continue

    def _model_key_for_instance(self, info) -> str | None:
        running_alias = self.registry.aliases.get(info.model)
        running_key = running_alias.model if running_alias else info.model
        if running_key not in self.registry.models:
            running_key = next(
                (
                    key
                    for key, model in self.registry.models.items()
                    if model.display == info.model
                ),
                None,
            )
        return running_key

    def _preset_name_for(
        self,
        model_key: str | None,
        quant: str | None,
        slot: int | None,
    ) -> str | None:
        if not model_key or not quant or slot is None:
            return None
        preset = get_preset(self.preset_store, model_key, quant, slot)
        if preset is None:
            return None
        name = (preset.name or "").strip()
        return name or None

    @staticmethod
    def _uptime_for(info) -> float:
        try:
            return max(time.time() - int(info.ts), 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _refresh_pid(self) -> None:
        instances = list_instances(pid_file=self.paths.pid_file, log_dir=self.paths.log_dir)
        tracked = read_pid_file(self.paths.pid_file)
        info = tracked if tracked and tracked.alive else (instances[0] if instances else None)
        alive = bool(info and info.alive)
        running_keys = {
            key
            for item in instances
            if (key := self._model_key_for_instance(item))
        }
        labels = {}
        preset_names = {}
        for item in instances:
            key = self._model_key_for_instance(item)
            labels[item.pid] = (
                self.registry.models[key].display
                if key in self.registry.models
                else item.model
            )
            name = self._preset_name_for(key, item.quant, item.preset_slot)
            if name:
                preset_names[item.pid] = name
        if not self._editor_mode:
            try:
                panel = self.query_one(StatusPanel)
            except (QueryError, NoMatches):
                panel = None
            if panel is not None:
                prev = panel.pid_info
                switched = bool(
                    alive
                    and info
                    and prev
                    and (info.pid != prev.pid or info.model != prev.model)
                )
                if not alive or switched:
                    self._gen_history.clear()
                    self._throughput_reader.clear()
                    self._prompt_progress.clear()
                    panel.gen_tps_history = []
                    panel.live_throughput = None
                    panel.prompt_progress = None
                    panel.metrics = None
                    panel.props = None
                panel.pid_info = info if alive else None
                panel.instances = list(instances)
                panel.instance_labels = labels
                panel.instance_preset_names = preset_names
                running_key = self._model_key_for_instance(info) if info else None
                panel.model_display = (
                    self.registry.models[running_key].display
                    if running_key in self.registry.models
                    else None
                )
                try:
                    nav = self.query_one(ModelNav)
                except (QueryError, NoMatches):
                    nav = None
                if nav is not None and nav.running_models != running_keys:
                    nav.running_models = set(running_keys)
                    nav.refresh_cards()
                self._refresh_selected_compare()
                panel.quant_display = None
                panel.preset_display = None
                if alive and info:
                    quant = info.quant
                    slot = info.preset_slot
                    if running_key in self.registry.models:
                        quant = quant or self._model_active_quant(running_key)
                        if slot is None:
                            slot = get_active_slot(self.preset_store, running_key, quant)
                    panel.quant_display = quant or None
                    if slot is not None:
                        name = None
                        if info is not None:
                            name = preset_names.get(info.pid)
                        if name is None:
                            name = self._preset_name_for(running_key, quant, slot)
                        panel.preset_display = format_preset_display(slot, name)
                if alive and info:
                    if self.client is None or self.client.base != f"http://127.0.0.1:{info.port}":
                        if self.client:
                            old = self.client

                            async def _safe_close() -> None:
                                try:
                                    await old.close()
                                except Exception:
                                    pass

                            asyncio.ensure_future(_safe_close())
                        self.client = ServerClient("127.0.0.1", info.port)
                panel.uptime = self._uptime_for(info) if alive else 0.0
        try:
            header = self.query_one(StatusHeader)
        except (QueryError, NoMatches):
            return
        header.pid_info = info if alive else None
        header.instances = list(instances)
        header.uptime = self._uptime_for(info) if alive else 0.0

    async def _poll_metrics(self) -> None:
        self._refresh_pid()
        try:
            panel = self.query_one(StatusPanel)
        except (QueryError, NoMatches):
            return
        if self.client and panel.pid_info:
            metrics, slots = await asyncio.gather(
                self.client.metrics(),
                self.client.slots(),
            )
            panel.metrics = metrics
            if metrics:
                live = self._throughput_reader.update(metrics, slots)
                panel.live_throughput = live
                self._gen_history.push(sample_tps_for_history(live))
                panel.gen_tps_history = self._gen_history.samples
                if panel.pid_info and panel.pid_info.alive:
                    try:
                        tracker = self.query_one(LogPanel).prompt_progress
                    except (QueryError, NoMatches):
                        tracker = None
                    if tracker is not None:
                        progress = tracker.current()
                        if progress is not None:
                            panel.prompt_progress = progress
            if panel.props is None:
                panel.props = await self.client.props()
            self._record_baseline(panel)
            self._refresh_selected_compare()

    def _poll_gpu(self) -> None:
        try:
            panel = self.query_one(StatusPanel)
        except (QueryError, NoMatches):
            return
        tracked = [item.pid for item in panel.instances if item.alive]
        if panel.pid_info and panel.pid_info.alive and panel.pid_info.pid not in tracked:
            tracked.append(panel.pid_info.pid)
        panel.gpu = query_gpu(tracked)
        self._record_baseline(panel)

    def _poll_log(self) -> None:
        try:
            panel = self.query_one(StatusPanel)
            info = panel.pid_info
            log_file = (
                instance_log_path(info.pid, info.port, self.paths)
                if info is not None
                else self.paths.log_file
            )
            self.query_one(LogPanel).poll_file(log_file)
        except (QueryError, NoMatches):
            return

    def _effective_model_params(self, model_name: str) -> dict | None:
        if model_name not in self.registry.models:
            return None
        identity = dict(self.registry.models[model_name].params)
        quant = self._model_active_quant(model_name)
        slot = get_active_slot(self.preset_store, model_name, quant)
        if slot is not None:
            preset = get_preset(self.preset_store, model_name, quant, slot)
            if preset:
                return merge_identity_and_preset(identity, preset)
        return identity

    def _record_baseline(self, panel: StatusPanel) -> None:
        """Persist observed VRAM / tok/s for the running model on this GPU."""
        info = panel.pid_info
        gpu = panel.gpu
        if not info or not info.alive or not gpu or not gpu.available:
            return
        if gpu.vram_used_mb <= 0:
            return
        model_key = self._model_key_for_instance(info) or info.model
        cfg = self.registry.models.get(model_key)
        if cfg is None:
            return
        quant = info.quant or self._model_active_quant(model_key)
        slot = info.preset_slot
        if slot is None:
            slot = get_active_slot(self.preset_store, model_key, quant)
        preset = get_preset(self.preset_store, model_key, quant, slot) if slot is not None else None
        identity = dict(cfg.params)
        params = merge_identity_and_preset(identity, preset) if preset else identity

        rels = quant_rel_paths(cfg, quant) if cfg else []
        if not rels:
            rels = coerce_rel_paths(params.get("files")) or coerce_rel_paths(params.get("file"))
        file_rel = rels[0] if rels else ""
        file_size = 0
        for rel in rels:
            path = self.paths.models_dir / rel
            try:
                if path.is_file():
                    file_size += path.stat().st_size
            except OSError:
                continue

        gen_tps, prompt_tps, tokens = baseline_speed(
            panel.live_throughput,
            panel.gen_tps_history,
        )
        metrics = panel.metrics
        if prompt_tps is None and metrics and metrics.avg_prompt_tps > 0:
            prompt_tps = metrics.avg_prompt_tps

        def as_int(value: object, default: int = 0) -> int:
            try:
                return int(float(str(value)))
            except (TypeError, ValueError):
                return default

        ctx = as_int(params.get("ctx"), 0)
        if ctx <= 0:
            return
        cache_hit = None
        live = panel.live_throughput
        last = getattr(live, "last_request", None) if live else None
        if last is not None and getattr(last, "prompt_tokens", 0) > 0:
            cache_hit = last.cache_tokens / last.prompt_tokens * 100
        kv_mb = None
        headroom_mb = None
        total_layers = as_int(params.get("total_layers"), 0)
        ngl = as_int(params.get("gpu_layers"), 99)
        ratio = 1.0
        if total_layers > 0 and 0 < ngl < 99:
            ratio = max(0.0, min(1.0, ngl / total_layers))
        elif ngl == 0:
            ratio = 0.0
        if file_size > 0:
            from tui.data.vram import estimate_vram_calibrated

            total_mb = estimate_vram_calibrated(
                file_size,
                ctx * max(as_int(params.get("parallel"), 1), 1),
                ratio,
                gpu_name=gpu.name,
                filename=Path(file_rel).name if file_rel else "",
            )
            weights_mb = (file_size / 1_000_000) * ratio
            kv_mb = max(0.0, total_mb - weights_mb - 640.0 * ratio)
            headroom_mb = gpu.vram_total_mb - total_mb
        try:
            changed = record_baseline(
                self.paths.baselines_json,
                RunBaseline(
                    model=info.model,
                    file=file_rel,
                    file_size=file_size,
                    gpu_name=gpu.name,
                    ctx=ctx,
                    gpu_layers=ngl,
                    total_layers=total_layers,
                    cache_k=str(params.get("cache_k") or "q4_0"),
                    cache_v=str(params.get("cache_v") or "q4_0"),
                    vram_used_mb=gpu.vram_used_mb,
                    vision_enabled=bool(
                        is_vision_enabled(params)
                        and local_mmproj_path(params, self.paths.models_dir, slug=model_key)
                    ),
                    gen_tps=gen_tps,
                    prompt_tps=prompt_tps,
                    tokens_predicted=tokens,
                    preset_slot=slot,
                    preset_name=preset.name if preset else "",
                    cache_hit_pct=cache_hit,
                    queue_busy=float(metrics.requests_processing) if metrics else None,
                    queue_deferred=float(metrics.requests_deferred) if metrics else None,
                    kv_mb=kv_mb,
                    headroom_mb=headroom_mb,
                ),
            )
        except OSError:
            return
        if changed:
            self._refresh_measured_columns()

    def _refresh_measured_columns(self) -> None:
        """Push new Act. VRAM / t/s into an open Hub or quant picker."""
        for screen in self.screen_stack:
            refresh = getattr(screen, "refresh_measured_columns", None)
            if callable(refresh):
                refresh()

    def _reload_registry(self, *, notify_gguf: bool = False) -> None:
        """Reload models.json and presets.json, refresh UI."""
        changes = sync_gguf_architecture(self.paths.models_json, self.paths.models_dir)
        clamped = clamp_preset_contexts(self.paths.models_json, self.paths.presets_json, models_dir=self.paths.models_dir)
        self.registry = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
        self.preset_store = load_presets(self.paths.presets_json)
        nav = self.query_one(ModelNav)
        nav.registry = self.registry
        nav.preset_store = self.preset_store
        nav.refresh_cards()
        aliases = self.query_one(AliasNav)
        aliases.registry = self.registry
        aliases.refresh_aliases()
        cfg = self.query_one(ConfigPanel)
        cfg.registry = self.registry
        cfg.preset_store = self.preset_store
        cfg.models_dir = self.paths.models_dir
        if notify_gguf and changes:
            bits = ", ".join(
                f"{name} {field} {old}→{new}" for name, field, old, new in changes
            )
            self.notify(f"Updated from GGUF: {bits}")
        if clamped:
            bits = ", ".join(
                f"{model}/{quant}[{slot}] {old}→{new}"
                for model, quant, slot, old, new in clamped[:3]
            )
            extra = f" (+{len(clamped) - 3} more)" if len(clamped) > 3 else ""
            self.notify(f"Capped preset context: {bits}{extra}", severity="warning")
        for screen in self.screen_stack:
            if isinstance(screen, PresetComparePage):
                screen.store = self.preset_store
                screen.registry = self.registry
                screen.refresh_measured_columns()
        self._update_footer()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if not isinstance(event.option_list, AliasNav):
            return
        self._apply_nav_highlight(event.option_list.selected_data)

    def on_list_view_highlighted(self, event) -> None:
        if not isinstance(event.list_view, ModelNav):
            return
        self._apply_nav_highlight(event.list_view.selected_data)

    def _apply_nav_highlight(self, data: tuple | None) -> None:
        try:
            cfg = self.query_one(ConfigPanel)
        except (QueryError, NoMatches):
            return
        if data and data[0] in ("model", "preset"):
            cfg.selected = data[1]
        elif data and data[0] == "alias":
            target = self.registry.aliases.get(data[1])
            cfg.selected = target.model if target else None
        cfg.registry = self.registry
        cfg.preset_store = self.preset_store
        self._update_footer()
        self._refresh_selected_compare()

    def _selected_identity(self) -> tuple[str | None, str | None, int | None, Preset | None]:
        """(model, quant, slot, preset) for the current selection.

        Matches the launch path: ``("preset", model)`` rows pin the model's
        active slot; only explicit nav preset sub-rows pin their own slot.
        """
        data = self._selected_data()
        if data is None:
            return None, None, None, None
        if data[0] == "model":
            model_name = data[1]
            quant = self._model_active_quant(model_name)
            slot = get_active_slot(self.preset_store, model_name, quant)
        elif data[0] == "preset":
            if len(data) == 4:
                _, model_name, quant, slot = data
            else:
                model_name = data[1]
                quant = self._model_active_quant(model_name)
                slot = get_active_slot(self.preset_store, model_name, quant)
        elif data[0] == "alias":
            target = self.registry.aliases.get(data[1])
            if target is None:
                return None, None, None, None
            model_name = target.model
            quant = (
                target.quant
                if target.quant is not None
                else self._model_active_quant(model_name)
            )
            slot = (
                target.preset_slot
                if target.preset_slot is not None
                else get_active_slot(self.preset_store, model_name, quant)
            )
        else:
            return None, None, None, None
        preset = get_preset(self.preset_store, model_name, quant, slot)
        return model_name, quant, slot, preset

    def _fill_kv_headroom(
        self,
        run: RunBaseline | None,
        identity: dict,
        preset,
        quant: str,
        baselines: list,
        gpu_name: str,
        gpu_total_mb: float | None,
    ) -> None:
        if run is None:
            return
        kv_mb, headroom = estimate_preset_kv(
            identity,
            preset,
            models_dir=self.paths.models_dir,
            gpu_total_mb=gpu_total_mb,
            gpu_name=gpu_name,
            baselines=baselines,
            quant=quant,
        )
        if run.kv_mb is None and kv_mb is not None:
            run.kv_mb = kv_mb
        if run.headroom_mb is None and headroom is not None:
            run.headroom_mb = headroom

    def _refresh_selected_compare(self) -> None:
        """Front-page 3-column compare: running vs selected, no SELECTED recap."""
        try:
            panel = self.query_one(StatusPanel)
        except (QueryError, NoMatches):
            return
        model_name, quant, slot, preset = self._selected_identity()
        if model_name is None or model_name not in self.registry.models:
            panel.compare_markup = ""
            return

        cfg = self.registry.models[model_name]
        identity = identity_for_quant(cfg, quant or "")
        baselines = load_baselines(self.paths.baselines_json)
        gpu_name = panel.gpu.name if panel.gpu else ""
        gpu_total = panel.gpu.vram_total_mb if panel.gpu else None

        sel_run = resolve_baseline(
            model_name,
            quant or "",
            slot,
            self.paths.models_dir,
            baselines,
            identity=identity,
            preset=preset,
            gpu_name=gpu_name,
        )
        estimated = False
        if sel_run is None:
            from tui.data.vram import estimate_gen_tps_calibrated

            rels = quant_rel_paths(cfg, quant or "")
            file_size = 0
            for rel in rels:
                try:
                    file_size += (self.paths.models_dir / rel).stat().st_size
                except OSError:
                    continue
            ctx = 0
            ngl = 0
            if preset is not None:
                ctx = int(float(str(preset.params.get("ctx") or 0)))
                ngl = int(float(str(preset.params.get("gpu_layers") or 0)))
            total_layers = int(cfg.params.get("total_layers") or 0)
            ratio = 1.0
            if total_layers > 0 and 0 < ngl < 99:
                ratio = max(0.0, min(1.0, ngl / total_layers))
            elif ngl == 0:
                ratio = 0.0
            if panel.gpu and file_size > 0 and ctx > 0:
                gen = estimate_gen_tps_calibrated(
                    file_size, ctx, panel.gpu, ratio,
                    runs=baselines,
                    filename=Path(rels[0]).name if rels else "",
                    gpu_name=gpu_name,
                )
                if gen:
                    sel_run = RunBaseline(
                        model=model_name,
                        file=rels[0] if rels else "",
                        file_size=file_size,
                        gpu_name=gpu_name,
                        ctx=ctx,
                        gpu_layers=ngl,
                        total_layers=total_layers,
                        cache_k="",
                        cache_v="",
                        vram_used_mb=0.0,
                        gen_tps=gen,
                        preset_slot=slot,
                    )
                    estimated = True

        self._fill_kv_headroom(
            sel_run, identity, preset, quant or "", baselines, gpu_name, gpu_total
        )

        info = panel.pid_info
        running_run = None
        running_preset = None
        running_slot = None
        running_label = "idle"
        if info is not None and info.alive:
            running_key = self._model_key_for_instance(info)
            if running_key and running_key in self.registry.models:
                running_quant = info.quant or self._model_active_quant(running_key)
                running_slot = info.preset_slot
                if running_slot is None:
                    running_slot = get_active_slot(self.preset_store, running_key, running_quant)
                running_preset = get_preset(
                    self.preset_store, running_key, running_quant, running_slot
                )
                running_identity = identity_for_quant(
                    self.registry.models[running_key], running_quant
                )
                running_run = resolve_baseline(
                    running_key,
                    running_quant,
                    running_slot,
                    self.paths.models_dir,
                    baselines,
                    identity=running_identity,
                    preset=running_preset,
                    gpu_name=gpu_name,
                    live=panel.live_throughput,
                    history=list(panel.gen_tps_history or []),
                )
                self._fill_kv_headroom(
                    running_run,
                    running_identity,
                    running_preset,
                    running_quant,
                    baselines,
                    gpu_name,
                    gpu_total,
                )
                running_label = compare_column_label("running", running_slot)

        rows = compare_presets_metrics(running_run, sel_run)
        rows.extend(compare_preset_knobs(running_preset, preset))
        if not estimated and sel_run is not None and sel_run.gen_tps:
            stored_peak = None
            for run in baselines:
                if run.preset_slot == slot and run.gen_tps:
                    if not sel_run.file or Path(run.file).name == Path(sel_run.file).name:
                        stored_peak = run.gen_tps
                        break
            delta = selected_delta_vs_own_best(sel_run.gen_tps, stored_peak)
            if delta is not None:
                rows.append(
                    {
                        "name": "Δ vs own peak",
                        "left_value": None,
                        "right_value": delta,
                        "winner": None,
                        "format": "delta",
                    }
                )
        panel.compare_markup = format_metrics_table_three_column(
            rows,
            left_label=running_label,
            right_label=compare_column_label("selected", slot),
        )

    def on_screen_resume(self) -> None:
        """Pick up Hub/quant-picker vision_enabled and download changes."""
        if self._editor_mode:
            return
        try:
            nav = self.screen.query_one(ModelNav)
            self.screen.query_one(ConfigPanel)
        except (QueryError, NoMatches):
            return
        nav.registry = self.registry
        nav.preset_store = self.preset_store
        nav.refresh_cards()

    def _selected_model(self) -> str | None:
        data = self._selected_data()
        if not data:
            return None
        if data[0] == "alias":
            target = self.registry.aliases.get(data[1])
            return target.model if target else None
        if data[0] in ("model", "preset"):
            return data[1]
        return None

    def _selected_data(self) -> tuple | None:
        if isinstance(self.focused, AliasNav):
            return self.query_one(AliasNav).selected_data
        return self.query_one(ModelNav).selected_data

    def action_launch(self) -> None:
        selected = self._selected_data()
        model = self._selected_model()
        if not model:
            self.notify("Select a model first", severity="warning")
            return

        if model not in self.registry.models:
            self.notify(f"Model '{model}' not found", severity="error")
            return

        cfg = self.registry.models[model]
        alias_name = selected[1] if selected and selected[0] == "alias" else None
        alias_target = self.registry.aliases.get(alias_name) if alias_name else None
        quant = (
            alias_target.quant
            if alias_target and alias_target.quant is not None
            else self._model_active_quant(model)
        )
        slot = (
            alias_target.preset_slot
            if alias_target and alias_target.preset_slot is not None
            else get_active_slot(self.preset_store, model, quant)
        )
        if slot is None:
            self.notify(
                f"No active preset for {cfg.display} ({quant}). Create and apply one first.",
                severity="error",
            )
            return

        preset = get_preset(self.preset_store, model, quant, slot)
        if not preset:
            self.notify(
                f"Active preset slot {slot} is missing for {cfg.display} ({quant})",
                severity="error",
            )
            return

        launch_name = alias_name or cfg.display
        access = "remote" if self.remote_launch else "local"
        self.notify(
            f"Launching {launch_name} ({quant}) preset [{slot}] {preset.name} — {access}"
        )
        self._launch_worker(launch_name)

    @work
    async def _launch_worker(self, launch_name: str) -> None:
        def _run():
            plan = prepare_launch(
                launch_name,
                remote=self.remote_launch,
                log_verbosity=self.log_verbosity,
                paths=self.paths,
                registry=self.registry,
            )
            launch_background(plan, paths=self.paths)
            return plan

        try:
            await asyncio.to_thread(_run)
        except LaunchError as exc:
            self.notify(f"Launch failed: {str(exc)[:200]}", severity="error")
            return
        self.notify(f"Launched {launch_name}")
        self._reload_registry()
        self._refresh_pid()

    def _info_log_label(self) -> str:
        try:
            showing = self.query_one(LogPanel)._show_info
        except (QueryError, NoMatches):
            showing = False
        return "Info ON" if showing else "Info"

    def action_toggle_log_source(self) -> None:
        if self._editor_mode:
            return
        self.query_one(LogPanel).toggle_info()
        self._update_footer()

    def action_toggle_log_panel(self) -> None:
        """Collapse / expand the log drawer (sticky across restarts)."""
        if self._editor_mode:
            return
        panel = self.query_one(LogPanel)
        panel.collapsed = not panel.collapsed
        self.settings.logs_collapsed = panel.collapsed
        save_settings(self.paths.settings_json, self.settings)
        self._update_footer()

    def action_toggle_remote(self) -> None:
        """Toggle Meshnet/LAN binding for the next launch."""
        self._set_remote_launch(not self.remote_launch)

    def _set_remote_launch(self, remote: bool) -> None:
        self.remote_launch = bool(remote)
        self.settings.remote_launch = self.remote_launch
        save_settings(self.paths.settings_json, self.settings)
        self.query_one(StatusPanel).next_remote = self.remote_launch
        self._update_footer()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.switch.id != "remote-switch":
            return
        if bool(event.value) == self.remote_launch:
            return
        self._set_remote_launch(bool(event.value))

    def action_cycle_log_verbosity(self) -> None:
        """Cycle llama.cpp log verbosity for the next launch (info/trace/debug)."""
        if self._editor_mode:
            return
        self.log_verbosity = cycle_log_verbosity(self.log_verbosity)
        self.settings.log_verbosity = self.log_verbosity
        save_settings(self.paths.settings_json, self.settings)
        self.query_one(StatusPanel).next_log_verbosity = self.log_verbosity
        self._update_footer()

    def action_stop(self) -> None:
        model = self._selected_model()
        instances = list_instances(pid_file=self.paths.pid_file, log_dir=self.paths.log_dir)
        target = None
        if model:
            cfg = self.registry.models.get(model)
            display = cfg.display if cfg else None
            if any(instance_matches(item, model, display) for item in instances):
                target = model
        self._stop_worker(target)

    @work
    async def _stop_worker(self, model: str | None = None) -> None:
        try:
            message = await asyncio.to_thread(
                lambda: stop_server(model, paths=self.paths)
            )
        except LaunchError as exc:
            self.notify(f"Stop error: {exc}", severity="error")
            return
        self.notify(message)
        self._refresh_pid()

    def on_param_focused(self, event: ParamFocused) -> None:
        self._focused_param = event.param
        self._sync_param_help()

    def _sync_param_help(self) -> None:
        editor = self._editor_widget
        if editor is None:
            return
        ParamHelpPanel.apply_visibility(
            editor,
            visible=self._help_visible,
            param=self._focused_param if self._help_visible else None,
            near=self.focused,
        )

    def _enter_param_editor(self, editor: ProfileEditor | PresetEditor) -> None:
        """Show model/preset editor; F2 help sits under the focused field."""
        self.query_one("#status").display = False
        self.query_one("#config").display = False
        self.query_one("#logs").display = False

        editor.id = "param-editor"

        right = self.query_one("#right")
        right.mount(editor)

        self._editor_widget = editor
        self._help_visible = False
        self._focused_param = None
        self._editor_mode = True
        self._update_footer()

    def _current_focused_param(self) -> str | None:
        """Read the param name from whichever field is focused in the editor."""
        focused = self.focused
        if isinstance(focused, (ParamInput, ParamSelect)):
            return focused.param_name
        return self._focused_param

    def action_toggle_param_help(self) -> None:
        if isinstance(self.screen, PresetCompareScreen):
            self.screen.action_toggle_param_help()
            return
        if not self._editor_mode or not self._editor_widget:
            return
        self._help_visible = not self._help_visible
        if self._help_visible:
            param = self._current_focused_param()
            if param:
                self._focused_param = param
        self._sync_param_help()
        self._update_footer()

    def action_edit(self) -> None:
        if self._editor_mode:
            self.notify("Already in edit mode", severity="warning")
            return
        
        data = self._selected_data()
        if data is None:
            self.notify("Select a model, preset, or alias first", severity="warning")
            return

        # Check if it's a preset
        if data[0] == "preset":
            _, model_name, quant, slot = data
            self._edit_preset(model_name, quant, slot)
            return
        
        # Check if it's an alias
        if data[0] == "alias":
            alias_name = data[1]

            def handle_rename(new_name: str | None) -> None:
                if not new_name or new_name == alias_name:
                    return
                target = self.registry.aliases.pop(alias_name)
                self.registry.aliases[new_name] = target
                save_registry(self.paths.models_json, self.registry)
                self._reload_registry()
                nav = self.query_one(AliasNav)
                nav.focus()
                for index in range(nav.option_count):
                    option = nav.get_option_at_index(index)
                    if nav._option_data.get(option.id or "") == ("alias", new_name):
                        nav.highlighted = index
                        break
                self.notify(f"Renamed alias {alias_name} → {new_name}")

            self.push_screen(EditAliasDialog(self.registry, alias_name), handle_rename)
            return
        
        # Otherwise it's a model
        model = self._selected_model()
        if not model:
            self.notify("Select a model first", severity="warning")
            return
        if model not in self.registry.models:
            self.notify(f"Model '{model}' not found", severity="error")
            return

        self._reload_registry()
        cfg = self.registry.models[model]
        
        def on_save(new_params: dict) -> None:
            update_model(self.paths.models_json, model, new_params)
            self._reload_registry()
            self._exit_editor()
            self.notify(f"Saved profile {cfg.display}")

        def on_cancel() -> None:
            self._exit_editor()
            self.notify("Edit cancelled")

        editor = ProfileEditor(model, cfg.params, self.registry, on_save, on_cancel)
        self._enter_param_editor(editor)

    def _edit_preset(self, model_name: str, quant: str, slot: int) -> None:
        """Edit a preset."""
        self._reload_registry()
        identity = self.registry.models[model_name].params
        preset = get_preset(self.preset_store, model_name, quant, slot)
        is_new = preset is None

        def on_save(name: str, params: dict) -> None:
            set_preset(self.preset_store, model_name, quant, slot, name, params)
            if is_new or get_active_slot(self.preset_store, model_name, quant) is None:
                set_active_preset(self.preset_store, model_name, quant, slot)
            save_presets(self.paths.presets_json, self.preset_store)
            update_model(self.paths.models_json, model_name, editor.identity)
            self._reload_registry()
            self._exit_editor()
            self.notify(f"Saved preset {model_name}/{quant} [{slot}] {name}")

        def on_cancel() -> None:
            self._exit_editor()
            self.notify("Edit cancelled")

        editor = PresetEditor(
            model_name,
            slot,
            preset,
            identity,
            is_new=is_new,
            models_dir=self.paths.models_dir,
            on_save=on_save,
            on_cancel=on_cancel,
        )
        self._enter_param_editor(editor)

    def cycle_selected_alias(self, direction: int) -> None:
        """Immediately point the selected alias at the adjacent model."""
        nav = self.query_one(AliasNav)
        data = nav.selected_data
        if not data or data[0] != "alias":
            return
        alias_name = data[1]
        model_names = list(self.registry.models)
        if not model_names:
            self.notify("No models are available", severity="warning")
            return
        current_target = self.registry.aliases.get(alias_name)
        current = current_target.model if current_target else None
        try:
            index = model_names.index(current)
        except ValueError:
            index = 0
        target = model_names[(index + direction) % len(model_names)]
        if target == current:
            return
        self.registry.aliases[alias_name] = AliasTarget(model=target)
        save_registry(self.paths.models_json, self.registry)
        self._reload_registry()

    def _exit_editor(self) -> None:
        """Exit editor mode and restore normal view."""
        if self._editor_widget:
            self._editor_widget.remove()
            self._editor_widget = None
        self._help_visible = False
        self._focused_param = None
        self.query_one("#status").display = True
        self.query_one("#config").display = True
        self.query_one("#logs").display = True
        self._editor_mode = False
        self._update_footer()
        self.query_one(ModelNav).focus()

    def action_save_edit(self) -> None:
        """Save current editor (called by Ctrl+S binding)."""
        if self._editor_widget:
            self._editor_widget.save()

    def action_cancel_edit(self) -> None:
        """Cancel current editor (called by Esc binding)."""
        if self._editor_widget:
            self._exit_editor()
            self.notify("Edit cancelled")

    def action_new(self) -> None:
        if self._editor_mode:
            self.notify("Close the editor first", severity="warning")
            return
        if self._models_section_focused():
            model_name = self._selected_model()
            if not model_name:
                self.notify("Select a model first", severity="warning")
                return
            self._new_preset_for_model(model_name)
            return
        data = self._selected_data()
        if not data or data[0] != "alias":
            self.notify("Select an alias to create a new one", severity="warning")
            return

        def handle_alias_result(result: tuple[str, str] | None) -> None:
            if result is not None:
                name, target = result
                self.registry.aliases[name] = AliasTarget(model=target)
                save_registry(self.paths.models_json, self.registry)
                self._reload_registry()
                self.notify(f"Created alias {name} → {target}")

        self.push_screen(CreateAliasDialog(self.registry), handle_alias_result)

    def _apply_slot_remaps(
        self,
        model_name: str,
        quant: str,
        mapping: dict[int, int],
        *,
        deleted_slot: int | None = None,
    ) -> None:
        """Keep alias pins and the running pidfile aligned after slots are compacted."""
        aliases_changed = remap_alias_preset_slots(
            self.registry.aliases,
            model_name,
            quant,
            mapping,
            deleted_slot=deleted_slot,
        )
        if aliases_changed:
            save_registry(self.paths.models_json, self.registry)
        if deleted_slot is not None or any(old != new for old, new in mapping.items()):
            remap_all_preset_slots(
                self.paths.pid_file,
                self.paths.log_dir,
                {(model_name, quant): mapping},
            )

    def _new_preset_for_model(self, model_name: str) -> None:
        """Open the preset editor on the next free slot for this model's active quant."""
        if model_name not in self.registry.models:
            self.notify(f"Model '{model_name}' not found", severity="error")
            return
        quant = self._model_active_quant(model_name)
        mapping = compact_preset_slots(self.preset_store, model_name, quant)
        if any(old != new for old, new in mapping.items()):
            self._apply_slot_remaps(model_name, quant, mapping)
            save_presets(self.paths.presets_json, self.preset_store)
            self._reload_registry()
        slot = next_free_slot(self.preset_store, model_name, quant)
        if slot is None:
            self.notify(
                f"{model_name}/{quant} already has {MAX_PRESETS_PER_MODEL} presets",
                severity="warning",
            )
            return
        self._edit_preset(model_name, quant, slot)

    def action_delete(self) -> None:
        data = self._selected_data()
        if data is None:
            self.notify("Select a model, preset, or alias first", severity="warning")
            return
        
        # Check if it's a preset
        if data[0] == "preset":
            _, model_name, quant, slot = data
            preset = get_preset(self.preset_store, model_name, quant, slot)
            if not preset:
                self.notify("Preset not found", severity="error")
                return

            running = list_instances(pid_file=self.paths.pid_file, log_dir=self.paths.log_dir)
            if any(item.model == model_name and item.alive for item in running):
                if get_active_slot(self.preset_store, model_name, quant) == slot:
                    self.notify("Cannot delete preset while server is running with it", severity="error")
                    return

            msg = f"Delete preset '{preset.name}' (slot {slot}) for {model_name}/{quant}?"

            def handle_preset_confirm(confirmed: bool) -> None:
                if confirmed:
                    mapping = delete_preset(self.preset_store, model_name, quant, slot)
                    self._apply_slot_remaps(
                        model_name, quant, mapping, deleted_slot=slot
                    )
                    save_presets(self.paths.presets_json, self.preset_store)
                    self._reload_registry()
                    self.notify(f"Deleted preset {model_name}/{quant} [{slot}]")

            self.push_screen(ConfirmDialog(msg), handle_preset_confirm)
            return
        
        # Check if it's an alias
        if data[0] == "alias":
            alias_name = data[1]
            msg = f"Delete alias '{alias_name}'?"
            
            def handle_alias_confirm(confirmed: bool) -> None:
                if confirmed:
                    del self.registry.aliases[alias_name]
                    save_registry(self.paths.models_json, self.registry)
                    self._reload_registry()
                    self.notify(f"Deleted alias {alias_name}")
            
            self.push_screen(ConfirmDialog(msg), handle_alias_confirm)
            return
        
        # Otherwise it's a model
        model = self._selected_model()
        if not model:
            self.notify("Select a model first", severity="warning")
            return
        running = list_instances(pid_file=self.paths.pid_file, log_dir=self.paths.log_dir)
        if any(item.model == model and item.alive for item in running):
            self.notify("Stop this model before deleting it", severity="error")
            return
        
        # Check for aliases pointing to this model
        aliases_using = [
            alias
            for alias, target in self.registry.aliases.items()
            if target.model == model
        ]
        files_to_delete = unshared_model_file_paths(self.registry, model, self.paths.models_dir)
        bytes_to_free = sum(path.stat().st_size for path in files_to_delete)
        display_name = self.registry.models[model].display
        msg = f"Delete model '{display_name}' and all of its presets?"
        if files_to_delete:
            msg += (
                f"\n\nThis also permanently deletes {len(files_to_delete)} GGUF "
                f"file{'s' if len(files_to_delete) != 1 else ''} "
                f"({fmt_size(bytes_to_free)}) from disk."
            )
        else:
            msg += "\n\nNo unshared GGUF files are stored on disk."
        if aliases_using:
            msg += f"\n\nAliases also removed: {', '.join(aliases_using)}"
        
        def handle_model_confirm(confirmed: bool) -> None:
            if confirmed:
                try:
                    for path in files_to_delete:
                        path.unlink()
                except OSError as exc:
                    self.notify(f"Could not delete model file: {exc}", severity="error")
                    return
                delete_model(self.paths.models_json, model)
                delete_all_presets_for_model(self.preset_store, model)
                save_presets(self.paths.presets_json, self.preset_store)
                self._reload_registry()
                freed = f" and freed {fmt_size(bytes_to_free)}" if files_to_delete else ""
                self.notify(f"Deleted {display_name}{freed}")
        
        self.push_screen(ConfirmDialog(msg), handle_model_confirm)

    def action_activate_preset(self, slot: int) -> None:
        """Activate a family default, or pin/unpin a preset on an alias."""
        selected = self._selected_data()
        model_name = self._selected_model()
        if not model_name:
            self.notify("Select a model card first", severity="warning")
            return
        if selected and selected[0] == "alias":
            alias_name = selected[1]
            target = self.registry.aliases[alias_name]
            if target.preset_slot == slot:
                target.quant = None
                target.preset_slot = None
                save_registry(self.paths.models_json, self.registry)
                self._reload_registry()
                return
        quant = self._model_active_quant(model_name)
        preset = get_preset(self.preset_store, model_name, quant, slot)
        if preset is None:
            self.notify(
                f"No preset [{slot}] for {self.registry.models[model_name].display}",
                severity="warning",
            )
            return
        if selected and selected[0] == "alias":
            alias_name = selected[1]
            target = self.registry.aliases[alias_name]
            target.quant = quant
            target.preset_slot = slot
            save_registry(self.paths.models_json, self.registry)
            self._reload_registry()
            return
        set_active_preset(self.preset_store, model_name, quant, slot)
        save_presets(self.paths.presets_json, self.preset_store)
        self._reload_registry()

    def action_pick_preset(self) -> None:
        """Open the preset picker overlay for the selected model's quant."""
        if self._editor_mode:
            return
        model_name = self._selected_model()
        if not model_name or model_name not in self.registry.models:
            self.notify("Select a model first", severity="warning")
            return
        quant = self._model_active_quant(model_name)
        presets = list_presets_for_quant(self.preset_store, model_name, quant)
        active = get_active_slot(self.preset_store, model_name, quant)
        if not presets:
            self.notify(
                f"No presets for {self.registry.models[model_name].display} / {quant}",
                severity="warning",
            )
            return

        def on_pick(slot: int | None) -> None:
            if slot is None:
                return
            set_active_preset(self.preset_store, model_name, quant, slot)
            save_presets(self.paths.presets_json, self.preset_store)
            self._reload_registry()

        self.push_screen(
            PresetPickerScreen(
                f"{self.registry.models[model_name].display} · {quant}",
                presets,
                active,
            ),
            on_pick,
        )

    def action_compare_presets(self) -> None:
        if self._editor_mode:
            self.notify("Close the editor first", severity="warning")
            return
        model_name = self._selected_model()
        if not model_name or model_name not in self.registry.models:
            self.notify("Select a model or preset first", severity="warning")
            return
        quant = self._model_active_quant(model_name)
        presets = list_presets_for_quant(self.preset_store, model_name, quant)
        slots = sorted(presets)
        if len(slots) < 2:
            self.notify(
                f"Need at least two presets on {model_name}/{quant} to compare",
                severity="warning",
            )
            return
        left_slot, right_slot = slots[0], slots[1]
        data = self._selected_data()
        if data and data[0] == "preset" and data[3] in presets:
            left_slot = data[3]
            right_slot = next(slot for slot in slots if slot != left_slot)
        identity = self.registry.models[model_name].params

        def on_saved() -> None:
            self._reload_registry()

        self.push_screen(
            PresetCompareScreen(
                model_name=model_name,
                quant=quant,
                identity=identity,
                store=self.preset_store,
                presets_path=self.paths.presets_json,
                models_dir=self.paths.models_dir,
                left_slot=left_slot,
                right_slot=right_slot,
                on_saved=on_saved,
            )
        )

    def action_compare_selected(self) -> None:
        if self._editor_mode:
            self.notify("Close the editor first", severity="warning")
            return
        data = self._selected_data()
        if data is None or data[0] not in ("model", "preset"):
            self.notify("Select a preset first", severity="warning")
            return
        if data[0] == "preset":
            _, model_name, quant, slot = data
        else:
            model_name = data[1]
            if model_name not in self.registry.models:
                self.notify("Select a preset first", severity="warning")
                return
            quant = self._model_active_quant(model_name)
            slot = get_active_slot(self.preset_store, model_name, quant)
            if slot is None:
                self.notify("Select a preset first", severity="warning")
                return
        if model_name not in self.registry.models:
            self.notify(f"Model '{model_name}' not found", severity="error")
            return
        selected_preset = get_preset(self.preset_store, model_name, quant, slot)
        if selected_preset is None:
            self.notify("Select a preset first", severity="warning")
            return

        left = PresetCompareSide(
            model=model_name,
            quant=quant,
            slot=slot,
            identity=identity_for_quant(self.registry.models[model_name], quant),
            preset=selected_preset,
            role="selected",
        )

        try:
            panel = self.query_one(StatusPanel)
            pid_info = panel.pid_info
            live = panel.live_throughput
            history = list(panel.gen_tps_history or [])
            gpu_name = panel.gpu.name if panel.gpu else ""
        except (QueryError, NoMatches):
            pid_info = None
            live = None
            history = None
            gpu_name = ""

        if pid_info is not None and pid_info.alive:
            running_key = self._model_key_for_instance(pid_info)
            if not running_key or running_key not in self.registry.models:
                self.notify("Running model not found", severity="warning")
                return
            running_quant = pid_info.quant or self._model_active_quant(running_key)
            running_slot = pid_info.preset_slot
            if running_slot is None:
                running_slot = get_active_slot(
                    self.preset_store, running_key, running_quant
                )
            if running_slot is None:
                self.notify("No default preset", severity="warning")
                return
            running_preset = get_preset(
                self.preset_store, running_key, running_quant, running_slot
            )
            if running_preset is None:
                self.notify("No default preset", severity="warning")
                return
            right = PresetCompareSide(
                model=running_key,
                quant=running_quant,
                slot=running_slot,
                identity=identity_for_quant(
                    self.registry.models[running_key], running_quant
                ),
                preset=running_preset,
                role="running",
            )
        else:
            default = resolve_default_preset(self.preset_store, model_name, quant)
            if default is None:
                self.notify("No default preset", severity="warning")
                return
            right = PresetCompareSide(
                model=model_name,
                quant=quant,
                slot=default.slot,
                identity=identity_for_quant(self.registry.models[model_name], quant),
                preset=default,
                role="default",
            )
            live = None
            history = None

        self.push_screen(
            PresetComparePage(
                left=left,
                right=right,
                models_dir=self.paths.models_dir,
                baselines_path=self.paths.baselines_json,
                store=self.preset_store,
                registry=self.registry,
                live=live,
                history=history,
                gpu_name=gpu_name,
            )
        )

    def action_open_benchmark(self) -> None:
        if self._editor_mode:
            self.notify("Close the editor first", severity="warning")
            return
        gpu = None
        try:
            gpu = self.query_one(StatusPanel).gpu
        except (QueryError, NoMatches):
            gpu = None
        if gpu is None or not gpu.available:
            gpu = query_gpu()
        self.push_screen(
            BenchmarkScreen(
                registry=self.registry,
                paths=self.paths,
                gpu=gpu,
                initial_model=self._selected_model(),
            )
        )

    def action_open_hub(self) -> None:
        if self._editor_mode:
            self.notify("Close the editor first", severity="warning")
            return

        def on_complete() -> None:
            self.registry = load_registry(self.paths.models_json, models_dir=self.paths.models_dir)
            self._reload_registry()

        self.push_screen(
            HubScreen(
                registry=self.registry,
                settings=self.settings,
                settings_path=self.paths.settings_json,
                models_json_path=self.paths.models_json,
                models_dir=self.paths.models_dir,
                baselines_path=self.paths.baselines_json,
                on_complete=on_complete,
            )
        )

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def notify(self, message: str, *, title: str = "", severity: str = "information",
               timeout: float | None = 4.0, **kwargs):
        if timeout is not None:
            try:
                return super().notify(message, title=title, severity=severity,
                                      timeout=timeout, **kwargs)
            except TypeError:
                pass
        return super().notify(message, title=title, severity=severity, **kwargs)


def main() -> None:
    app = LLMServeApp()
    app.run()


if __name__ == "__main__":
    main()
