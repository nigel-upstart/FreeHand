"""Choosing a saved connection by name, for one session or as the default, never signs in again."""
from __future__ import annotations

import pytest

from freehand import cli, connections, session
from freehand.runtime import auth, providers
from freehand.workbench import WorkbenchError

CODEX = {"provider": "openai-responses", "model": "gpt-6.1-sol", "api_base": providers.CODEX_BASE, "auth": "codex"}
CONSOLE = {"provider": "anthropic", "model": "claude-haiku-5-5", "api_base": "https://api.anthropic.com",
           "auth": "anthropic-console"}


@pytest.fixture(autouse=True)
def saved(monkeypatch):
    monkeypatch.setattr(session, "_process_connection", None)
    # a test that reached a sign-in would mean the choice is not using the saved credentials
    monkeypatch.setattr(auth, "login_codex", lambda *a, **k: pytest.fail("signed in again"))
    session.write_settings({
        "connections": {"current": {"name": "OpenAI", "config": {}},
                        "c0dex": {"name": "OpenAI Codex", "config": CODEX},
                        "c1aude": {"name": "Claude Console (organization)", "config": CONSOLE}},
        "active_connection": "c1aude", **CONSOLE})


def test_find_by_id_service_name_part_and_provider():
    data = connections.materialize(session.read_settings())
    assert connections.find(data, "c0dex") == "c0dex"
    assert connections.find(data, "codex") == "c0dex"
    assert connections.find(data, "openai-codex") == "c0dex"
    assert connections.find(data, "OpenAI") == "current"            # a whole name before a part of one
    assert connections.find(data, "anthropic-enterprise") == "c1aude"
    assert connections.find(data, "anthropic") == "c1aude"
    with pytest.raises(WorkbenchError, match="No saved connection matches `nope`.*OpenAI Codex"):
        connections.find(data, "nope")
    data["connections"]["team"] = {"name": "Claude Console (team)", "config": CONSOLE}
    with pytest.raises(WorkbenchError, match="more than one"):
        connections.find(data, "claude")


def test_process_connection_is_used_without_writing_settings(tmp_path):
    before = session.settings_path().read_bytes()
    session.use_connection("codex")
    cfg = session.new_config(tmp_path, interactive=True)
    assert (cfg["provider"], cfg["auth"], cfg["api_base"], cfg["model"]) == (
        "openai-responses", "codex", providers.CODEX_BASE, "gpt-6.1-sol")
    assert cfg["connection_id"] == "c0dex"
    # a model picked in that session stays out of the default connection
    session.save_session_setting(cfg, "model", "gpt-6.1-astra")
    assert session.settings_path().read_bytes() == before
    session.use_connection(None)
    assert session.new_config(tmp_path, interactive=True)["provider"] == "anthropic"


def test_cli_connection_flag_checks_its_company(capsys):
    assert cli.main(["--connection", "nope", "-p", "hi"]) == 2
    assert "No saved connection matches" in capsys.readouterr().err
    assert cli.main(["--connection", "codex", "--provider", "anthropic", "-p", "hi"]) == 2
    assert cli.main(["--connection", "codex", "-c", "-p", "hi"]) == 2
    assert cli.main(["--connection", "codex", "use", "codex"]) == 2
    assert session.read_settings()["active_connection"] == "c1aude"


def test_cli_connection_flag_lists_that_connections_models(capsys):
    auth.Store().set_codex({"refresh_token": "test-refresh"})   # the saved device sign-in; never sent here
    assert cli.main(["--connection", "codex", "models"]) == 0
    out = capsys.readouterr().out
    assert session.CODEX_MODELS[0] in out and "claude" not in out
    assert session.read_settings()["active_connection"] == "c1aude"


def test_use_lists_and_switches_the_default_with_the_saved_sign_in(tmp_path, capsys):
    assert cli.main(["use"]) == 0
    out = capsys.readouterr().out
    assert "* Claude Console (organization)  [c1aude]" in out and "  OpenAI Codex  [c0dex]" in out
    assert cli.main(["use", "openai-codex"]) == 0
    assert "New sessions use OpenAI Codex." in capsys.readouterr().out
    data = session.read_settings()
    assert data["active_connection"] == "c0dex" and data["auth"] == "codex"
    assert data["connections"]["c1aude"]["config"]["auth"] == "anthropic-console"   # the old one is kept
    assert session.new_config(tmp_path, interactive=False)["api_base"] == providers.CODEX_BASE
    assert cli.main(["use", "nope"]) == 1
    assert session.read_settings()["active_connection"] == "c0dex"
