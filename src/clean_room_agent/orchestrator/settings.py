"""Shared orchestrator settings and policy resolution helpers."""

from __future__ import annotations

import logging

from clean_room_agent.config import require_config_section, require_models_config
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.retrieval.dataclasses import BudgetConfig

logger = logging.getLogger(__name__)


def use_decomposed_planning(config: dict) -> bool:
    """Check if decomposed planning is enabled. Supplementary, default False."""
    orch = config.get("orchestrator", {})
    value = orch.get("decomposed_planning")
    if value is None:
        logger.debug("decomposed_planning not in config, defaulting to False")
        return False
    return bool(value)


def use_decomposed_part_grouping(config: dict) -> bool:
    """Check if decomposed part grouping is enabled. Supplementary, default False."""
    orch = config.get("orchestrator", {})
    value = orch.get("decomposed_part_grouping")
    if value is None:
        logger.debug("decomposed_part_grouping not in config, defaulting to False")
        return False
    return bool(value)


def use_decomposed_scaffold(config: dict) -> bool:
    """Check if decomposed scaffold is enabled. Supplementary, default False."""
    orch = config.get("orchestrator", {})
    value = orch.get("decomposed_scaffold")
    if value is None:
        logger.debug("decomposed_scaffold not in config, defaulting to False")
        return False
    return bool(value)


def use_decomposed_adjustment(config: dict) -> bool:
    """Check if decomposed adjustment is enabled. Supplementary, default False."""
    orch = config.get("orchestrator", {})
    value = orch.get("decomposed_adjustment")
    if value is None:
        logger.debug("decomposed_adjustment not in config, defaulting to False")
        return False
    return bool(value)


def use_decomposed_error_classification(config: dict) -> bool:
    """Check if decomposed error classification is enabled. Supplementary, default False."""
    orch = config.get("orchestrator", {})
    value = orch.get("decomposed_error_classification")
    if value is None:
        logger.debug("decomposed_error_classification not in config, defaulting to False")
        return False
    return bool(value)


def resolve_budget(config: dict, role: str) -> BudgetConfig:
    """Resolve budget for a given model role. Hard error if missing."""
    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model_config = router.resolve(role)
    budget_config = require_config_section(config, "budget")
    rt = budget_config.get("reserved_tokens")
    if rt is None:
        raise RuntimeError(
            "Missing reserved_tokens in [budget] section of config.toml."
        )
    return BudgetConfig(context_window=model_config.context_window, reserved_tokens=rt)


def resolve_stages(config: dict) -> list[str]:
    """Resolve stage names from config. Hard error if missing."""
    stages_config = require_config_section(config, "stages")
    default_stages = stages_config.get("default")
    if not default_stages:
        raise RuntimeError(
            "Missing default in [stages] section of config.toml."
        )
    return [s.strip() for s in default_stages.split(",")]
