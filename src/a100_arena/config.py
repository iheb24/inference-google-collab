"""Pydantic v2 configuration schemas and YAML loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class SpeculativeConfig(BaseModel):
    method: str = "mtp"
    num_speculative_tokens: int = Field(ge=1, le=8, default=3)


class BareMetalOverride(BaseModel):
    backend: Literal["stock_vllm", "patched_vllm_hf_stream"] = "stock_vllm"
    model_repo: str
    note: str = ""
    extra_vllm_args: list[str] = Field(default_factory=list)


class ModelConfig(BaseModel):
    id: str
    display_name: str
    architecture: str = ""
    tier: Literal["a100_80gb", "g4_blackwell_96gb", "fallback_40gb"] = "a100_80gb"
    backend: Literal["stock_vllm", "patched_vllm_hf_stream", "llamacpp_server"] = "stock_vllm"
    model_repo: str
    served_model_name: str
    plugin_repo: str | None = None
    plugin_dir: str | None = None
    quantization_note: str = ""
    estimated_vram_gb: float = Field(gt=0)
    estimated_host_ram_gb: float = Field(ge=0, default=16.0)
    startup_timeout_s: float = Field(gt=0, default=900.0)
    vllm_args: list[str] = Field(default_factory=list)
    server_binary: str = "llama-server"
    llamacpp_args: list[str] = Field(default_factory=list)
    mtp_speculative_config: SpeculativeConfig | None = None
    bare_metal_override: BareMetalOverride | None = None
    engine_warning: str | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def forbid_blackwell_nvfp4_kv_on_sm80(self) -> ModelConfig:
        if self.tier not in {"a100_80gb", "fallback_40gb"}:
            return self
        arg_lists = [self.vllm_args]
        if self.bare_metal_override is not None:
            arg_lists.append(self.bare_metal_override.extra_vllm_args)
        for args in arg_lists:
            for i, arg in enumerate(args):
                if arg == "--kv-cache-dtype" and i + 1 < len(args):
                    if "nvfp4" in args[i + 1].lower():
                        raise ValueError(
                            "Blackwell-only --kv-cache-dtype nvfp4 is forbidden on Ampere (sm_80) A100. "
                            "Use 'fp8' or 'bfloat16'."
                        )
                if "nvfp4" in arg.lower() and "kv-cache-dtype" in arg.lower():
                    raise ValueError(
                        "Blackwell-only --kv-cache-dtype nvfp4 is forbidden on Ampere (sm_80) A100."
                    )
        return self


class WarmupConfig(BaseModel):
    num_requests: int = Field(ge=0, default=8)
    input_tokens: int = Field(ge=1, default=512)
    output_tokens: int = Field(ge=1, default=64)


class SweepLevelConfig(BaseModel):
    concurrencies: list[int]
    input_tokens: int = Field(ge=1)
    output_tokens: int = Field(ge=1)
    prompts_per_level: int = Field(ge=1)
    bust_prefix_cache: bool = True


class MtpAblationConfig(BaseModel):
    enabled: bool = True
    concurrencies: list[int] = Field(default_factory=lambda: [1, 8])
    input_tokens: int = Field(ge=1, default=1024)
    output_tokens: int = Field(ge=1, default=512)
    prompts_per_level: int = Field(ge=1, default=16)
    modes: list[Literal["mtp_on", "mtp_off"]] = Field(
        default_factory=lambda: ["mtp_on", "mtp_off"]
    )


class SLOConfig(BaseModel):
    ttft_ms: float = Field(gt=0, default=1500.0)
    tpot_ms: float = Field(gt=0, default=40.0)
    itl_ms: float = Field(gt=0, default=45.0)


class SanityEvalConfig(BaseModel):
    dataset_path: str = "prompts/sanity_eval_20.jsonl"
    temperature: float = 0.0
    max_tokens: int = 768
    timeout_seconds: float = 120.0


class ArenaProfile(BaseModel):
    name: str
    description: str = ""
    warmup: WarmupConfig = Field(default_factory=WarmupConfig)
    concurrency_sweep: SweepLevelConfig
    long_context_probe: SweepLevelConfig
    mtp_ablation: MtpAblationConfig = Field(default_factory=MtpAblationConfig)
    slos: SLOConfig = Field(default_factory=SLOConfig)
    sanity_eval: SanityEvalConfig = Field(default_factory=SanityEvalConfig)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    return ModelConfig.model_validate(_read_yaml(path))


def load_arena_profile(path: str | Path) -> ArenaProfile:
    return ArenaProfile.model_validate(_read_yaml(path))
