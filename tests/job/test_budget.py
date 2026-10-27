from datetime import timedelta

import pytest

from reconstruct_anything.job.budget import Budget, BudgetLimits, BudgetUsage


def make_budget(**usage: int | float) -> Budget:
    limits = BudgetLimits(
        max_iterations=10,
        max_wall_clock=timedelta(hours=2),
        max_gpu_hours=4.0,
        token_budget=100_000,
        image_budget=500,
    )
    return Budget(limits=limits, usage=BudgetUsage(**usage))


def test_summary_reports_used_and_remaining() -> None:
    budget = make_budget(iterations=3, gpu_hours=1.5, tokens=40_000, images=120)
    lines = {line.name: line for line in budget.summary()}

    assert (lines["iterations"].used, lines["iterations"].remaining) == (3, 7)
    assert lines["gpu_hours"].remaining == 2.5
    assert lines["wall_clock"].remaining == timedelta(hours=2)
    assert lines["tokens"].remaining == 60_000
    assert lines["images"].remaining == 380


def test_hard_and_advisory_split() -> None:
    hard = {line.name for line in make_budget().summary() if line.hard}
    assert hard == {"iterations", "wall_clock", "gpu_hours"}


def test_unlimited_budget_has_no_remaining() -> None:
    lines = Budget().summary()
    assert all(line.limit is None and line.remaining is None for line in lines)


def test_would_exceed_names_the_hard_limits_hit() -> None:
    budget = make_budget(iterations=9, gpu_hours=3.5)
    assert budget.would_exceed(BudgetUsage(iterations=1, gpu_hours=0.5)) == []
    spend = BudgetUsage(iterations=2, gpu_hours=1.0)
    assert budget.would_exceed(spend) == ["iterations", "gpu_hours"]
    assert budget.would_exceed(BudgetUsage(wall_clock=timedelta(hours=3))) == ["wall_clock"]


def test_advisory_budgets_never_block() -> None:
    budget = make_budget(tokens=1_000_000, images=10_000)
    assert budget.would_exceed(BudgetUsage()) == []
    token_line = next(line for line in budget.summary() if line.name == "tokens")
    assert token_line.remaining == -900_000


def test_negative_limits_rejected() -> None:
    with pytest.raises(ValueError):
        BudgetLimits(max_iterations=-1)
    with pytest.raises(ValueError):
        BudgetLimits(max_wall_clock=timedelta(seconds=-1))


def test_negative_usage_rejected() -> None:
    with pytest.raises(ValueError):
        BudgetUsage(gpu_hours=-1.0)
    with pytest.raises(ValueError):
        BudgetUsage(wall_clock=timedelta(seconds=-1))


def test_float_drift_is_not_overspend() -> None:
    budget = Budget(limits=BudgetLimits(max_gpu_hours=0.3))
    for _ in range(3):
        budget = budget.with_usage(BudgetUsage(gpu_hours=0.1))

    assert budget.would_exceed(BudgetUsage()) == []
    assert next(line for line in budget.summary() if line.name == "gpu_hours").remaining == 0
    assert budget.would_exceed(BudgetUsage(gpu_hours=0.1)) == ["gpu_hours"]


def test_durations_serialise_as_float_seconds() -> None:
    budget = make_budget().with_usage(BudgetUsage(wall_clock=timedelta(minutes=1)))
    dumped = budget.model_dump(mode="json")
    assert dumped["limits"]["max_wall_clock"] == 7200.0
    assert dumped["usage"]["wall_clock"] == 60.0
    assert Budget.model_validate(dumped) == budget
