from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, JsonValue

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class Severity(StrEnum):
    """`info`: nothing to fix. `warning`: likely to hurt reconstruction; worth curating.
    `error`: the capture cannot be processed as it stands."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Finding(BaseModel):
    """One deterministic observation about a capture.

    `summary` is the single line an agent reads; per-image numbers belong in `evidence`.
    """

    model_config = _MODEL_CONFIG

    id: str = Field(pattern=r"^[a-z][a-z0-9-]*$")
    severity: Severity
    summary: str = Field(min_length=1)
    images: tuple[str, ...] = ()
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class AttentionItem(BaseModel):
    """An image worth the agent looking at, and why."""

    model_config = _MODEL_CONFIG

    image: str
    reasons: tuple[str, ...] = Field(min_length=1)
