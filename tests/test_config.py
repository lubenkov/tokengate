from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers import default_config_dict
from tokengate.cli import main
from tokengate.config import ConfigError, load_config, summarize_config


def _write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_config_substitutes_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = default_config_dict()
    data["keys"][0]["key"] = "${TEST_CLIENT_KEY}"
    monkeypatch.setenv("TEST_CLIENT_KEY", "sk-resolved-secret")
    config = load_config(_write_config(tmp_path, data))
    assert config.keys[0].key.get_secret_value() == "sk-resolved-secret"


def test_missing_env_variable_fails_with_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = default_config_dict()
    data["providers"][0]["api_key"] = "${ABSENT_PROVIDER_KEY}"
    monkeypatch.delenv("ABSENT_PROVIDER_KEY", raising=False)
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write_config(tmp_path, data))
    message = str(excinfo.value)
    assert "ABSENT_PROVIDER_KEY" in message
    assert "providers[0].api_key" in message


def test_summary_masks_secrets(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path, default_config_dict()))
    summary = json.dumps(summarize_config(config))
    assert "sk-client-1" not in summary
    assert "sk-primary" not in summary
    assert "***" in summary


def test_unknown_provider_reference_rejected(tmp_path: Path) -> None:
    data = default_config_dict()
    data["models"]["test-model"]["providers"] = ["ghost"]
    with pytest.raises(ConfigError, match="unknown providers"):
        load_config(_write_config(tmp_path, data))


def test_redis_backend_requires_settings(tmp_path: Path) -> None:
    data = default_config_dict()
    data["storage"] = {"backend": "redis"}
    with pytest.raises(ConfigError, match=r"storage\.redis"):
        load_config(_write_config(tmp_path, data))


def test_unknown_top_level_field_rejected(tmp_path: Path) -> None:
    data = default_config_dict()
    data["unexpected"] = True
    with pytest.raises(ConfigError, match="unexpected"):
        load_config(_write_config(tmp_path, data))


def test_invalid_yaml_reports_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("keys: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_check_config_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_config(tmp_path, default_config_dict())
    assert main(["--check-config", str(path)]) == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["storage"] == "memory"
    assert "sk-client-1" not in captured.out


def test_check_config_command_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--check-config", str(tmp_path / "absent.yaml")]) == 2
    assert "config error" in capsys.readouterr().err

