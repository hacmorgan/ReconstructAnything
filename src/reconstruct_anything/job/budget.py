from datetime import timedelta
from typing import Annotated, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt

NonNegativeTimedelta = Annotated[timedelta, Field(ge=timedelta(0))]

# One encoding everywhere (job.json and ledger details): durations as float seconds.
_CONFIG = ConfigDict(
    frozen=True, extra="forbid", ser_json_timedelta="float", revalidate_instances="always"
)

_FLOAT_TOLERANCE_DIGITS = 9


class BudgetLimits(BaseModel):
    """Hard limits are enforced by the server; the token and image budgets are advisory.

    None means no limit.
    """

    model_config = _CONFIG

    max_iterations: NonNegativeInt | None = None
    max_wall_clock: NonNegativeTimedelta | None = None
    max_gpu_hours: NonNegativeFloat | None = None
    token_budget: NonNegativeInt | None = None
    image_budget: NonNegativeInt | None = None


class BudgetUsage(BaseModel):
    """Resources spent, or a proposed spend; never negative because usage only increases."""

    model_config = _CONFIG

    iterations: NonNegativeInt = 0
    wall_clock: NonNegativeTimedelta = timedelta(0)
    gpu_hours: NonNegativeFloat = 0.0
    tokens: NonNegativeInt = 0
    images: NonNegativeInt = 0


class BudgetLine(NamedTuple):
    name: str
    hard: bool
    used: float | int | timedelta
    limit: float | int | timedelta | None
    remaining: float | int | timedelta | None


def _remaining(
    limit: float | int | timedelta | None, used: float | int | timedelta
) -> float | int | timedelta | None:
    if limit is None:
        return None
    left = limit - used
    # Summed floats drift (0.1 + 0.1 + 0.1 > 0.3); don't report that as overspend.
    return round(left, _FLOAT_TOLERANCE_DIGITS) if isinstance(left, float) else left


class Budget(BaseModel):
    model_config = _CONFIG

    limits: BudgetLimits = BudgetLimits()
    usage: BudgetUsage = BudgetUsage()

    def summary(self) -> list[BudgetLine]:
        """Used and remaining per resource; advisory remaining may go negative."""
        lim, use = self.limits, self.usage
        rows = [
            ("iterations", True, use.iterations, lim.max_iterations),
            ("wall_clock", True, use.wall_clock, lim.max_wall_clock),
            ("gpu_hours", True, use.gpu_hours, lim.max_gpu_hours),
            ("tokens", False, use.tokens, lim.token_budget),
            ("images", False, use.images, lim.image_budget),
        ]
        return [
            BudgetLine(name, hard, used, limit, _remaining(limit, used))
            for name, hard, used, limit in rows
        ]

    def would_exceed(self, spend: BudgetUsage) -> list[str]:
        """Names of the hard limits that spending this much more would breach."""
        return [
            line.name
            for line in self.summary()
            if line.hard
            and line.remaining is not None
            and getattr(spend, line.name) > line.remaining
        ]

    def with_usage(self, delta: BudgetUsage) -> "Budget":
        use = self.usage
        total = BudgetUsage(
            iterations=use.iterations + delta.iterations,
            wall_clock=use.wall_clock + delta.wall_clock,
            gpu_hours=use.gpu_hours + delta.gpu_hours,
            tokens=use.tokens + delta.tokens,
            images=use.images + delta.images,
        )
        return self.model_copy(update={"usage": total})
