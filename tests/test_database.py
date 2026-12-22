"""Read-only MySQL connection settings and missing-connection failures."""

import pytest
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.config import Settings
from boatrace_predictor.database import DatabaseConnectionError, open_readonly_engine

runner = CliRunner()
_SECRET = "super-secret-password"


def _unreachable_settings() -> Settings:
    return Settings(
        db_host="127.0.0.1",
        db_port=1,
        db_name="boatrace",
        db_user="boatrace_predictor",
        db_password=_SECRET,
        db_connect_timeout=1,
    )


def test_settings_can_target_ssh_tunnel_localhost() -> None:
    settings = Settings(
        db_host="127.0.0.1",
        db_port=13306,
        db_name="boatrace",
        db_user="boatrace_predictor",
        db_password=_SECRET,
    )
    url = settings.build_database_url()
    assert url.host == "127.0.0.1"
    assert url.port == 13306
    assert url.database == "boatrace"
    assert url.username == "boatrace_predictor"


def test_missing_mysql_connection_fails_clearly() -> None:
    settings = _unreachable_settings()
    with pytest.raises(DatabaseConnectionError) as exc:
        open_readonly_engine(settings)
    message = str(exc.value)
    assert "Cannot connect read-only" in message
    assert "127.0.0.1:1/boatrace" in message
    assert "missing or unreachable" in message
    assert _SECRET not in message


def test_db_check_cli_fails_when_connection_is_missing(monkeypatch) -> None:
    monkeypatch.setattr("boatrace_predictor.cli.Settings", _unreachable_settings)
    result = runner.invoke(app, ["db-check"])
    combined = f"{result.stdout}\n{result.stderr}"
    assert result.exit_code == 1
    assert "Cannot connect read-only" in combined
    assert "127.0.0.1:1/boatrace" in combined
    assert _SECRET not in combined
