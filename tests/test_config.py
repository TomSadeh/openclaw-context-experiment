"""Tests for config.py."""

import logging
import tomllib

import pytest

from clean_room_agent.config import (
    create_default_config,
    load_config,
    require_environment_config,
    require_models_config,
)


class TestLoadConfig:
    def test_returns_none_when_no_config(self, tmp_path):
        assert load_config(tmp_path) is None

    def test_malformed_toml_raises(self, tmp_path):
        config_dir = tmp_path / ".clean_room"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text("invalid [[ toml ===")
        with pytest.raises(tomllib.TOMLDecodeError):
            load_config(tmp_path)

    def test_loads_valid_toml(self, tmp_path):
        config_dir = tmp_path / ".clean_room"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text(
            '[models]\nprovider = "ollama"\ncoding = "qwen2.5-coder:3b"\n'
        )
        config = load_config(tmp_path)
        assert config is not None
        assert config["models"]["provider"] == "ollama"
        assert config["models"]["coding"] == "qwen2.5-coder:3b"

    def test_loads_config_with_all_sections(self, tmp_path):
        config_dir = tmp_path / ".clean_room"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text(
            '[models]\nprovider = "ollama"\ncoding = "x"\nreasoning = "y"\n'
            'base_url = "http://localhost:11434"\n'
            "\n[models.overrides]\nscope = \"custom-model\"\n"
        )
        config = load_config(tmp_path)
        assert config["models"]["overrides"]["scope"] == "custom-model"


class TestRequireModelsConfig:
    def test_raises_on_none_config(self):
        with pytest.raises(RuntimeError, match="No config file found"):
            require_models_config(None)

    def test_raises_on_missing_models_section(self):
        with pytest.raises(RuntimeError, match="Missing \\[models\\]"):
            require_models_config({"other": "stuff"})

    def test_returns_models_dict(self):
        config = {"models": {"provider": "ollama", "coding": "x"}}
        result = require_models_config(config)
        assert result["provider"] == "ollama"
        assert result["coding"] == "x"


class TestCreateDefaultConfig:
    def test_creates_file(self, tmp_path):
        path = create_default_config(tmp_path)
        assert path.exists()
        content = path.read_text()
        assert "[models]" in content
        assert "ollama" in content

    def test_creates_clean_room_directory(self, tmp_path):
        create_default_config(tmp_path)
        assert (tmp_path / ".clean_room").is_dir()

    def test_raises_if_exists(self, tmp_path):
        create_default_config(tmp_path)
        with pytest.raises(FileExistsError, match="already exists"):
            create_default_config(tmp_path)

    def test_roundtrip_with_load(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert config is not None
        models = require_models_config(config)
        assert models["provider"] == "ollama"
        assert models["coding"] == "qwen3:1.7b"
        assert models["reasoning"] == "qwen3:4b-instruct-2507"
        assert models["base_url"] == "http://localhost:11434"

    def test_default_config_has_budget_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "budget" in config
        # context_window now derives from [models].context_window (single source of truth)
        assert "context_window" not in config["budget"]
        assert config["budget"]["reserved_tokens"] == 4096

    def test_default_config_has_stages_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "stages" in config
        assert config["stages"]["default"] == "kb_retrieval,scope,precision"

    def test_default_config_has_testing_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "testing" in config
        assert config["testing"]["test_command"] == "pytest tests/"
        assert config["testing"]["timeout"] == 120

    def test_default_config_has_orchestrator_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "orchestrator" in config
        assert config["orchestrator"]["documentation_pass"] is True

    def test_default_config_has_report_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "report" in config
        assert config["report"]["max_sections"] == 8
        assert config["report"]["max_section_revision_rounds"] == 2

    def test_default_config_has_review_section(self, tmp_path):
        create_default_config(tmp_path)
        config = load_config(tmp_path)
        assert "review" in config
        assert config["review"]["max_citation_audit_items"] == 200


class TestRequireEnvironmentConfig:
    def test_none_config_returns_default(self):
        result = require_environment_config(None)
        assert result["coding_style"] == "development"

    def test_missing_environment_section_returns_default(self):
        result = require_environment_config({"models": {}})
        assert result["coding_style"] == "development"

    def test_none_config_logs_default_application(self, caplog):
        with caplog.at_level(logging.INFO, logger="clean_room_agent.config"):
            require_environment_config(None)
        assert any("Environment config missing" in r.message for r in caplog.records)

    def test_missing_environment_section_logs_default_application(self, caplog):
        with caplog.at_level(logging.INFO, logger="clean_room_agent.config"):
            require_environment_config({"models": {}})
        assert any("Environment section missing" in r.message for r in caplog.records)

    def test_valid_coding_style(self):
        config = {"environment": {"coding_style": "development"}}
        result = require_environment_config(config)
        assert result["coding_style"] == "development"

    def test_missing_coding_style_raises_key_error(self):
        config = {"environment": {"other_key": "value"}}
        with pytest.raises(KeyError, match="coding_style"):
            require_environment_config(config)
