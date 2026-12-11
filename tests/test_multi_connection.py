"""Scoped model selection in the terminal, with fake catalogs and endpoints."""
from __future__ import annotations

import io
import json
import threading
import time

import pytest
from rich.console import Console

from fake_providers import FakeAnthropic, text
from fakes import FakeResponses, say
from freehand import cli, connections, session, ui
from freehand.runtime import providers
from repl_driver import Driver, wait_until


@pytest.fixture(autouse=True)
def process_selection(monkeypatch):
    monkeypatch.setattr(session, "_process_connection", None)


def save_profiles(*profiles):
    items = {cid: {"name": name, "config": cfg, **({"models": models} if models else {})}
             for cid, name, cfg, models in profiles}
    active = profiles[0][0]
    session.write_settings({"active_connection": active, "connections": items, **items[active]["config"]})
    return session.settings_path().read_bytes()


def test_cli_enables_profiles_in_order_without_changing_default(tmp_path, monkeypatch, capsys):
    before = save_profiles(
        ("gh", "GitHub Copilot", {"provider": "copilot", "model": "copilot-model"}, None),
        ("cdx", "OpenAI Codex", {"provider": "openai-responses", "auth": "codex",
                                 "api_base": providers.CODEX_BASE, "model": "codex-model"}, None),
        ("ant", "Anthropic", {"provider": "anthropic", "model": "claude-model"}, None),
    )
    launches = []
    monkeypatch.setattr(cli, "run_interactive", lambda cwd, args, overrides:
                        launches.append(session.new_config(tmp_path, interactive=True, overrides=overrides)) or 0)
    assert cli.main(["--connection", "codex, anthropic,github-copilot,cdx", "--model", "override"]) == 0
    cfg, = launches
    assert cfg["enabled_connections"] == ["cdx", "ant", "gh"]
    assert (cfg["connection_id"], cfg["model"], cfg["auth"]) == ("cdx", "override", "codex")
    assert cli.main(["--connection", "codex,anthropic", "models"]) == 2
    assert "only supported in interactive sessions" in capsys.readouterr().err
    assert cli.main(["--connection", "codex,missing"]) == 2
    assert "No saved connection matches `missing`" in capsys.readouterr().err
    assert cli.main(["--connection", "codex,"]) == 2
    assert "name between commas" in capsys.readouterr().err
    assert len(launches) == 1 and session.settings_path().read_bytes() == before


def test_picker_keeps_same_api_profiles_separate_and_handles_an_unavailable_catalog(tmp_path, monkeypatch):
    base = {"provider": "openai-chat", "api_base": "http://localhost:1234/v1", "auth": "none", "model": "shared"}
    before = save_profiles(
        ("a", "First", {**base, "api_key_env": "FIRST_KEY", "request_extra": {"first_only": True}}, None),
        ("b", "Second", {**base, "api_key_env": "SECOND_KEY"}, None),
        ("gh", "GitHub Copilot", {"provider": "copilot"}, None),
        ("down", "Offline service", base, None),
        ("off", "Not enabled", base, ["disabled-model"]),
    )
    session.use_connection("a,b,github-copilot,down")
    d = session.create(tmp_path, interactive=True)
    out = io.StringIO()
    app = ui.Interactive(d, tmp_path, console=Console(file=out))

    def fetch(cfg):
        cid = cfg["connection_id"]
        if cid == "down":
            raise connections.DiscoveryGuidance("Could not load models")
        if cid == "gh":
            return ["copilot-model"]
        assert cid in {"a", "b"}
        return ["shared", f"only-{cid}"]

    monkeypatch.setattr(ui, "_fetch_models", fetch)
    monkeypatch.setattr(app, "wait", lambda label, work: (True, work()))
    app.handle("/model shared")
    assert app.agent.cfg["connection_id"] == "a"
    assert "a/shared or b/shared" in out.getvalue()
    assert "Offline service: Could not load models" in out.getvalue()
    app.handle("/model off/disabled-model")
    assert app.agent.cfg["connection_id"] == "a"
    assert "model not listed" in out.getvalue()
    app.agent.items = [{"role": "assistant", "content": "Keep me", "reasoning_content": "Drop me"}]
    app.agent.save_transcript()

    def select(title, rows, **kwargs):
        assert rows == [("shared", "First [a] · current"), ("only-a", "First [a]"),
                        ("shared", "Second [b]"), ("only-b", "Second [b]"),
                        ("copilot-model", "GitHub Copilot [gh]")]
        return 2

    monkeypatch.setattr(app, "select", select)
    app.handle("/model")
    assert app.agent.cfg["connection_id"] == "b"
    assert app.agent.cfg["api_key_env"] == "SECOND_KEY" and app.agent.cfg["request_extra"] is None
    assert app.agent.items == [{"role": "assistant", "content": "Keep me"}]
    app.handle("/model only-a")
    assert (app.agent.cfg["connection_id"], app.agent.cfg["model"]) == ("a", "only-a")
    app.handle("/model b/my/custom-model")
    assert (app.agent.cfg["connection_id"], app.agent.cfg["model"]) == ("b", "my/custom-model")
    monkeypatch.setattr(session, "credentials_problem", lambda cfg: "Not signed in to Copilot")
    stored = (d / "config.json").read_bytes()
    app.handle("/model copilot-model")
    assert "GitHub Copilot: Not signed in to Copilot" in out.getvalue()
    assert app.agent.cfg["connection_id"] == "b" and (d / "config.json").read_bytes() == stored
    assert session.settings_path().read_bytes() == before


def test_background_discovery_does_not_cache_under_the_new_connection(monkeypatch):
    cfg = {"connection_id": "a", "provider": "openai-responses"}
    key_a = ui.models_key(cfg)
    ui._models_seen[key_a] = (time.time() - ui.MODELS_FRESH_S - 1, ["stale-a"])
    started, finish = threading.Event(), threading.Event()
    monkeypatch.setattr(ui, "WARM", True)

    def fetch(config):
        started.set()
        assert finish.wait(5)
        return [f"new-{config['connection_id']}"]

    monkeypatch.setattr(ui, "_fetch_models", fetch)
    try:
        assert ui.models_now(cfg) == ["stale-a"]
        assert started.wait(5)
        cfg.update(connection_id="b", provider="anthropic")
    finally:
        finish.set()
    wait_until(lambda: key_a not in ui._models_warming, what="the background refresh")
    assert ui._models_seen[key_a][1] == ["new-a"]
    assert ui.models_key(cfg) not in ui._models_seen


def test_terminal_switches_api_and_sends_only_the_new_connections_key(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRST_TEST_KEY", "fake-first")
    monkeypatch.setenv("SECOND_TEST_KEY", "fake-second")
    gpt = FakeResponses([[say("First reply.")]])
    claude = FakeAnthropic([[text("Second reply.")]])
    try:
        before = save_profiles(
            ("gpt", "First", {"provider": "openai-responses", "auth": "api_key", "api_base": gpt.url + "/v1",
                              "api_key_env": "FIRST_TEST_KEY", "model": "gpt-6-astra", "service_tier": "priority"},
             ["gpt-6-astra"]),
            ("ant", "Second", {"provider": "anthropic", "auth": "api_key", "api_base": claude.url,
                               "api_key_env": "SECOND_TEST_KEY", "model": "claude-opus-5-5"}, ["claude-opus-5-5"]),
        )
        session.use_connection("gpt,ant")
        d = session.create(tmp_path, interactive=True)
        drv = Driver(d, tmp_path)
        try:
            drv.turn("Remember 42")
            drv.send("/model\r")
            wait_until(lambda: drv.app.asking == "Model", what="model picker")
            drv.send("claude-opus-5-5\r")
            wait_until(lambda: "Model: claude-opus-5-5 (Second)" in drv.out, what="connection switch")
            drv.turn("Recall the number")
        finally:
            drv.quit()
        assert gpt.headers[0]["Authorization"] == "Bearer fake-first"
        assert claude.headers[0]["x-api-key"] == "fake-second"
        assert "Remember 42" in json.dumps(claude.requests[0]["messages"])
        assert "First reply." in json.dumps(claude.requests[0]["messages"])
        session.use_connection(None)
        reopened = ui.Interactive(d, tmp_path, console=Console(file=io.StringIO()))
        cfg = reopened.agent.cfg
        assert (reopened.agent.provider.name, cfg["connection_id"], cfg["enabled_connections"]) == (
            "anthropic", "ant", ["gpt", "ant"])
        assert cfg["service_tier"] is None and session.settings_path().read_bytes() == before
    finally:
        gpt.close()
        claude.close()
