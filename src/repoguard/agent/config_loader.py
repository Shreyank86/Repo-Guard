"""Shared configuration and live-LLM initialization helpers for RL CLI runners."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from repoguard.llm import LLMService

DEFAULT_RL_CONFIG: dict[str, Any] = {
    "rl": {
        "algorithm": "DQN",
        "state_dim": 18,
        "action_dim": 6,
        "max_steps_per_episode": 4,
        "gamma": 0.99,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "replay_buffer_capacity": 20000,
        "target_update_interval": 100,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.995,
    },
    "rewards": {
        "r_correct": 1.0,
        "r_partial_scale": 0.5,
        "r_unsupported_scale": 0.2,
        "r_unsupported_lambda_cap": 2.5,
        "r_refuted_scale": 1.0,
        "r_abstain": 0.0,
        "r_abstain_answerable": -0.25,
        "r_extraction_failure": -0.1,
        "r_malformed": -0.1,
        "c_token": 0.2,
        "token_budget_ref": 2000,
        "c_step": 0.01,
        "lambda_min": 0.25,
        "lambda_max": 5.0,
        "lambda_default": 1.0,
    },
}

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "model": {
        "name": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "revision": "main",
        "device": "cuda",
        "torch_dtype": "float16",
        "quantization_bits": 4,
        "strict_gpu_nf4": False,
        "max_input_tokens": 2048,
    },
    "generation": {
        "max_new_tokens": 128,
        "temperature": 0.1,
        "top_p": 0.95,
        "repetition_penalty": 1.05,
        "trust_remote_code": True,
        "system_prompt": "",
    },
}

_RL_ALLOWED_KEYS = frozenset(DEFAULT_RL_CONFIG["rl"].keys())
_REWARDS_ALLOWED_KEYS = frozenset(DEFAULT_RL_CONFIG["rewards"].keys())
_MODEL_ALLOWED_KEYS = frozenset(DEFAULT_MODEL_CONFIG["model"].keys())
_GENERATION_ALLOWED_KEYS = frozenset(DEFAULT_MODEL_CONFIG["generation"].keys())
_MISPLACED_GEN_KEYS = frozenset({"max_new_tokens", "temperature", "top_p", "repetition_penalty", "trust_remote_code", "system_prompt"})


def validate_rl_config(rl_cfg: dict[str, Any]) -> None:
    """Validate rl_config.yaml structure and reward/hyperparameter bounds."""
    unknown_top = set(rl_cfg.keys()) - {"rl", "rewards"}
    if unknown_top:
        raise ValueError(f"Unknown top-level sections in rl_config: {sorted(unknown_top)}")

    rl_section = rl_cfg.get("rl", {})
    if not isinstance(rl_section, dict):
        raise ValueError("'rl' section in rl_config must be a mapping.")
    unknown_rl = set(rl_section.keys()) - _RL_ALLOWED_KEYS
    if unknown_rl:
        raise ValueError(f"Unknown keys under 'rl:' in rl_config: {sorted(unknown_rl)}")

    reward_section = rl_cfg.get("rewards", {})
    if not isinstance(reward_section, dict):
        raise ValueError("'rewards' section in rl_config must be a mapping.")
    unknown_rewards = set(reward_section.keys()) - _REWARDS_ALLOWED_KEYS
    if unknown_rewards:
        raise ValueError(f"Unknown keys under 'rewards:' in rl_config: {sorted(unknown_rewards)}")

    if "r_correct" in reward_section and float(reward_section["r_correct"]) < 0.0:
        raise ValueError("rewards.r_correct must be >= 0.0.")
    if "r_partial_scale" in reward_section and float(reward_section["r_partial_scale"]) < 0.0:
        raise ValueError("rewards.r_partial_scale must be >= 0.0.")
    if "r_unsupported_scale" in reward_section and float(reward_section["r_unsupported_scale"]) < 0.0:
        raise ValueError("rewards.r_unsupported_scale must be >= 0.0.")
    if "r_unsupported_lambda_cap" in reward_section and float(reward_section["r_unsupported_lambda_cap"]) <= 0.0:
        raise ValueError("rewards.r_unsupported_lambda_cap must be > 0.0.")
    if "r_refuted_scale" in reward_section and float(reward_section["r_refuted_scale"]) < 0.0:
        raise ValueError("rewards.r_refuted_scale must be >= 0.0.")
    if "r_abstain" in reward_section and float(reward_section["r_abstain"]) > 0.0:
        raise ValueError("rewards.r_abstain must be <= 0.0.")
    if "r_abstain_answerable" in reward_section and float(reward_section["r_abstain_answerable"]) > 0.0:
        raise ValueError("rewards.r_abstain_answerable must be <= 0.0.")
    if "r_extraction_failure" in reward_section and float(reward_section["r_extraction_failure"]) > 0.0:
        raise ValueError("rewards.r_extraction_failure must be <= 0.0.")
    if "r_malformed" in reward_section and float(reward_section["r_malformed"]) > 0.0:
        raise ValueError("rewards.r_malformed must be <= 0.0.")
    if "c_token" in reward_section and float(reward_section["c_token"]) < 0.0:
        raise ValueError("rewards.c_token must be >= 0.0.")
    if "token_budget_ref" in reward_section and int(reward_section["token_budget_ref"]) <= 0:
        raise ValueError("rewards.token_budget_ref must be > 0.")
    if "c_step" in reward_section and float(reward_section["c_step"]) < 0.0:
        raise ValueError("rewards.c_step must be >= 0.0.")
    lam_min = float(reward_section.get("lambda_min", 0.25))
    lam_max = float(reward_section.get("lambda_max", 5.0))
    if lam_min <= 0.0 or lam_min > lam_max:
        raise ValueError("rewards.lambda_min must be > 0.0 and <= rewards.lambda_max.")


def validate_model_config(model_cfg: dict[str, Any]) -> None:
    """Validate model_config.yaml structure and reject misplaced/unknown keys."""
    unknown_top = set(model_cfg.keys()) - {"model", "generation"}
    if unknown_top:
        raise ValueError(f"Unknown top-level sections in model_config: {sorted(unknown_top)}")

    model_section = model_cfg.get("model", {})
    if not isinstance(model_section, dict):
        raise ValueError("'model' section in model_config must be a mapping.")
    misplaced = set(model_section.keys()) & _MISPLACED_GEN_KEYS
    if misplaced:
        raise ValueError(
            f"Generation keys {sorted(misplaced)} must be placed under 'generation:', not 'model:'."
        )
    unknown_model = set(model_section.keys()) - _MODEL_ALLOWED_KEYS
    if unknown_model:
        raise ValueError(f"Unknown keys under 'model:' in model_config: {sorted(unknown_model)}")

    gen_section = model_cfg.get("generation", {})
    if not isinstance(gen_section, dict):
        raise ValueError("'generation' section in model_config must be a mapping.")
    unknown_gen = set(gen_section.keys()) - _GENERATION_ALLOWED_KEYS
    if unknown_gen:
        raise ValueError(f"Unknown keys under 'generation:' in model_config: {sorted(unknown_gen)}")


def _merge_defaults(defaults: dict[str, Any], loaded: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {
        section: dict(values) if isinstance(values, dict) else values
        for section, values in defaults.items()
    }
    if not loaded:
        return merged
    for section, values in loaded.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    if not path.exists():
        return {}
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, dict) else {}


def load_runtime_configs(
    configs_dir: Path | None = None,
    rl_config_path: Path | None = None,
    model_config_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `rl_config.yaml` and `model_config.yaml` merged over safe defaults."""
    base_dir = configs_dir or (Path(__file__).resolve().parents[3] / "configs")
    rl_path = rl_config_path or (base_dir / "rl_config.yaml")
    model_path = model_config_path or (base_dir / "model_config.yaml")

    rl_loaded = load_yaml_config(rl_path)
    model_loaded = load_yaml_config(model_path)
    if rl_loaded:
        validate_rl_config(rl_loaded)
    if model_loaded:
        validate_model_config(model_loaded)

    rl_cfg = _merge_defaults(DEFAULT_RL_CONFIG, rl_loaded)
    model_cfg = _merge_defaults(DEFAULT_MODEL_CONFIG, model_loaded)
    validate_rl_config(rl_cfg)
    validate_model_config(model_cfg)
    return rl_cfg, model_cfg


def build_llm_service(
    model_cfg: dict[str, Any],
    mock_mode: bool,
    device_override: str | None = None,
    strict_gpu_nf4_override: bool | None = None,
    logger_obj: logging.Logger | None = None,
) -> LLMService:
    """Instantiate LLMService from config, log runtime metadata, and prevent silent MockLLM use."""
    log = logger_obj or logging.getLogger(__name__)
    model_section = model_cfg.get("model", {})
    strict_gpu_nf4 = (
        bool(strict_gpu_nf4_override)
        if strict_gpu_nf4_override is not None
        else bool(model_section.get("strict_gpu_nf4", False))
    )

    llm = LLMService(
        model_name=str(model_section.get("name", "Qwen/Qwen2.5-Coder-3B-Instruct")),
        device=device_override if device_override is not None else model_section.get("device"),
        quantization_bits=int(model_section.get("quantization_bits", 4)),
        torch_dtype=str(model_section.get("torch_dtype", "float16")),
        mock_mode=mock_mode,
        revision=model_section.get("revision", "main"),
        strict_gpu_nf4=strict_gpu_nf4,
        max_input_tokens=int(model_section.get("max_input_tokens", 2048)),
    )
    info = llm.runtime_info()
    log.info(
        "LLM initialized: impl=%s | model=%s | rev=%s | quant=%s | device=%s",
        info["llm_implementation"],
        info["model_name"],
        info["model_revision"],
        info["quantization"],
        info["device"],
    )
    if not mock_mode and (llm.mock_mode or info.get("llm_implementation") == "MockLLM"):
        raise RuntimeError(
            "Live LLM mode was requested (--no-mock / default), "
            "but MockLLM was instantiated unexpectedly."
        )
    return llm


def build_env_kwargs(
    rl_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build keyword arguments for RepoGuardEnv from RL and model YAML configs."""
    validate_rl_config(rl_cfg)
    rl_section = rl_cfg.get("rl", {})
    reward_section = rl_cfg.get("rewards", {})
    gen_section = model_cfg.get("generation", {})
    return {
        "r_correct": float(reward_section.get("r_correct", 1.0)),
        "r_partial_scale": float(reward_section.get("r_partial_scale", 0.5)),
        "r_unsupported_scale": float(reward_section.get("r_unsupported_scale", 0.2)),
        "r_unsupported_lambda_cap": float(reward_section.get("r_unsupported_lambda_cap", 2.5)),
        "r_refuted_scale": float(reward_section.get("r_refuted_scale", 1.0)),
        "r_abstain": float(reward_section.get("r_abstain", 0.0)),
        "r_abstain_answerable": float(reward_section.get("r_abstain_answerable", -0.25)),
        "r_extraction_failure": float(reward_section.get("r_extraction_failure", -0.1)),
        "r_malformed": float(reward_section.get("r_malformed", -0.1)),
        "c_token": float(reward_section.get("c_token", 0.2)),
        "token_budget_ref": int(reward_section.get("token_budget_ref", 2000)),
        "c_step": float(reward_section.get("c_step", 0.01)),
        "lambda_min": float(reward_section.get("lambda_min", 0.25)),
        "lambda_max": float(reward_section.get("lambda_max", 5.0)),
        "max_steps": int(rl_section.get("max_steps_per_episode", 4)),
        "max_new_tokens": int(gen_section.get("max_new_tokens", 128)),
        "temperature": float(gen_section.get("temperature", 0.1)),
        "top_p": float(gen_section.get("top_p", 0.95)),
        "repetition_penalty": float(gen_section.get("repetition_penalty", 1.05)),
    }

