"""Validated configuration and immutable projection contracts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


JsonObject = dict[str, JsonValue]
Protocol = Literal["openai", "anthropic"]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Settings(StrictModel):
    data_dir: Path = Path('.sumuwuze')
    upstream_url: str = 'https://api.openai.com/v1'
    upstream_api_key: str | None = None
    local_token: str | None = None
    tokenizer_file: Path | None = None
    min_output_chars: Annotated[int, Field(ge=256)] = 8000
    max_excerpt_chars: Annotated[int, Field(ge=256)] = 3000
    min_savings_ratio: Annotated[float, Field(gt=0, lt=1)] = 0.20
    head_lines: Annotated[int, Field(ge=1)] = 8
    tail_lines: Annotated[int, Field(ge=1)] = 12
    diagnostic_radius: Annotated[int, Field(ge=0, le=20)] = 2
    fragment_lines: Annotated[int, Field(ge=1, le=128)] = 12
    max_request_bytes: Annotated[int, Field(ge=1024)] = 32 * 1024 * 1024
    timeout_seconds: Annotated[float, Field(gt=0)] = 180.0
    # Explicit planning assumptions; absent prices mean dollars are UNKNOWN.
    input_usd_per_million: Annotated[float, Field(ge=0)] | None = None
    cached_input_usd_per_million: Annotated[float, Field(ge=0)] | None = None
    cpu_usd_per_second: Annotated[float, Field(ge=0)] = 0.0
    prefill_tokens_per_second: Annotated[float, Field(gt=0)] | None = None
    # Optional whole-history epochs; all three budgets use the configured counter.
    checkpoint_trigger_tokens: Annotated[int, Field(ge=512)] | None = None
    checkpoint_target_tokens: Annotated[int, Field(ge=256)] = 32768
    checkpoint_keep_recent_tokens: Annotated[int, Field(ge=0)] = 15000

    @model_validator(mode="after")
    def check_configuration(self) -> "Settings":
        if self.max_excerpt_chars >= self.min_output_chars:
            raise ValueError('max_excerpt_chars must be smaller than min_output_chars')
        if self.cached_input_usd_per_million is not None and (
            self.input_usd_per_million is None or self.cached_input_usd_per_million > self.input_usd_per_million
        ):
            raise ValueError('Cached price requires a regular price and cannot exceed it')
        if self.checkpoint_trigger_tokens is not None and not (
            self.checkpoint_keep_recent_tokens < self.checkpoint_target_tokens < self.checkpoint_trigger_tokens
        ):
            raise ValueError('Require keep_recent < checkpoint target < checkpoint trigger')
        return self


class ProjectionRecord(StrictModel):
    key: str
    action: Literal["KEEP", "COLLAPSE", "DROP"]
    reason: str
    original_sha256: str
    replacement: str | None
    replacement_sha256: str | None
    archive_path: str | None
    original_chars: int
    projected_chars: int
    estimated_tokens_saved: int
    policy_version: str


@dataclass(frozen=True)
class ToolOutput:
    call_id: str
    tool_name: str
    arguments: JsonValue
    text: str
    path: tuple[str | int, ...]
    message_index: int
    call_prefix_sha256: str
    fresh: bool
    is_error: bool


class ProjectionStats(StrictModel):
    tokenizer: str
    outputs_seen: int
    new_outputs: int
    replayed_outputs: int
    compressed_outputs: int
    estimated_tokens_saved: int
    original_output_chars: int
    projected_output_chars: int
    planning_ms: float
    archive_paths: list[str]
    fresh_input_savings_estimate_usd: float | None = None
    prefill_time_savings_estimate_ms: float | None = None
    checkpoint_created: bool = False
    checkpoint_reused: bool = False
    context_before_tokens_estimate: int | None = None
    context_after_tokens_estimate: int | None = None
    checkpoint_elapsed_ms: float | None = None


@dataclass(frozen=True)
class Projection:
    body: JsonObject
    stats: ProjectionStats
    records: tuple[ProjectionRecord, ...]
