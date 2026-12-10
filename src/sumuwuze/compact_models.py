"""Contracts for whole-history checkpoints, separate from suffix projection."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .models import JsonObject, Protocol, StrictModel


class CompactOptions(StrictModel):
    target_tokens: Annotated[int, Field(ge=256)]
    keep_recent_tokens: Annotated[int, Field(ge=0)] = 15000
    keep_recent_assistant_messages: Annotated[int, Field(ge=1)] = 2
    small_file_chars: Annotated[int, Field(ge=0)] = 4096
    max_fact_chars: Annotated[int, Field(ge=128, le=64000)] = 2048
    max_memory_chars: Annotated[int, Field(ge=512, le=60000)] = 60000
    # Counts are in the configured counter, not silently provider-native tokens.
    token_units: str | None = None

    @model_validator(mode='after')
    def check_target(self) -> 'CompactOptions':
        if self.keep_recent_tokens >= self.target_tokens:
            raise ValueError('Recent context must leave room for a checkpoint')
        return self


class CompactRequest(StrictModel):
    body: JsonObject
    protocol: Protocol = 'openai'
    options: CompactOptions


class CompactStats(StrictModel):
    status: Literal['compacted', 'already_fits', 'budget_unreachable', 'restore_tool_missing']
    tokenizer: str
    before_tokens_estimate: int
    after_tokens_estimate: int
    target_tokens: int
    target_met_in_counter_units: bool
    archived_messages: int
    kept_messages: int
    protected_floor_tokens_estimate: int
    elapsed_ms: float
    external_summary_calls: Literal[0] = 0
    history_archive_sha256: str | None = None
    index_archive_sha256: str | None = None
    memory_archive_sha256: str | None = None


class CompactResult(StrictModel):
    body: JsonObject
    stats: CompactStats
    # Raw-prefix identity allows an immutable checkpoint to be reused later.
    raw_prefix_messages: int
    raw_prefix_sha256: str
    replacement_prefix: list[JsonObject]


class EpochRecord(StrictModel):
    namespace: str
    original_prefix_count: int
    original_prefix_sha256: str
    replacement_prefix: list[JsonObject]
    memory_sha256: str
    counter: str
    target_tokens: int
