# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AGENTIC_REPLAY open-loop session arrivals (``--session-arrival-rate``)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import CacheBustTarget, CreditPhase
from aiperf.credit.structs import TurnToSend
from aiperf.timing.session_arrivals import (
    SessionArrivalConfig,
    session_arrival_offsets,
)
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import Trajectory
from tests.harness.time_traveler import TimeTraveler
from tests.unit.timing.strategies.test_agentic_replay import (
    _build_real_trajectory_source,
    _make_credit,
)

pytestmark = pytest.mark.looptime

_SEED = 11


def _run_stub(seed: int = _SEED) -> MagicMock:
    run = MagicMock()
    run.random_seed = seed
    run.benchmark_id = "bench"
    run.cfg.get_profiling_phases.return_value = []
    run.cfg.get_cache_bust_target.return_value = CacheBustTarget.NONE
    return run


def _make_arrival_strategy(
    *,
    rate: float | None,
    duration_sec: float | None,
    trajectories: list[Trajectory],
    num_traces: int = 5,
    turns_per_trace: int = 3,
    seed: int = _SEED,
) -> tuple[AgenticReplayStrategy, list[tuple[float, TurnToSend]]]:
    src = _build_real_trajectory_source(num_traces, turns_per_trace, trajectories)
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = None
    cfg.agentic_cache_warmup_duration_sec = None
    cfg.warmup_requests_per_lane = None
    cfg.session_arrival = (
        SessionArrivalConfig(rate=rate, duration_sec=duration_sec)
        if rate is not None
        else None
    )
    issued: list[tuple[float, TurnToSend]] = []

    async def capture(turn: TurnToSend) -> bool:
        issued.append((asyncio.get_running_loop().time(), turn))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.replay_gate = MagicMock()
    scheduler = MagicMock()
    tasks: list[asyncio.Task] = []

    def execute_async(coro):  # noqa: ANN001, ANN202
        tasks.append(asyncio.ensure_future(coro))
        return tasks[-1]

    scheduler.execute_async.side_effect = execute_async
    scheduler.tasks = tasks
    stop_checker = MagicMock()
    stop_checker.can_start_new_session.return_value = True
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=stop_checker,
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        run=_run_stub(seed),
    )
    return strategy, issued


def _cancel_arrivals(strategy: AgenticReplayStrategy) -> None:
    """Stand in for the phase runner's ``scheduler.cancel_all()`` at teardown."""
    for task in strategy.scheduler.tasks:
        task.cancel()


async def _run_profiling(strategy: AgenticReplayStrategy, horizon: float) -> float:
    await strategy.setup_phase()
    start = asyncio.get_running_loop().time()
    await strategy.execute_phase()
    await asyncio.sleep(horizon)
    _cancel_arrivals(strategy)
    return start


@pytest.mark.asyncio
async def test_session_arrivals_start_fresh_roots_on_seeded_schedule(
    time_traveler_no_patch_sleep: TimeTraveler,
) -> None:
    strategy, issued = _make_arrival_strategy(
        rate=0.5,
        duration_sec=30.0,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
    )
    start = await _run_profiling(strategy, horizon=60.0)

    resumed, arrivals = issued[0], issued[1:]
    assert (resumed[1].conversation_id, resumed[1].turn_index) == ("trace_0", 1)
    expected = list(session_arrival_offsets(rate=0.5, seed=_SEED, duration_sec=30.0))
    assert len(expected) > 3
    assert [t - start for t, _ in arrivals] == pytest.approx(expected, abs=1e-3)
    assert all(turn.turn_index == 0 for _, turn in arrivals)
    assert len({turn.x_correlation_id for _, turn in arrivals}) == len(arrivals)


@pytest.mark.asyncio
async def test_session_arrivals_same_seed_identical_start_times(
    time_traveler_no_patch_sleep: TimeTraveler,
) -> None:
    runs = []
    for _ in range(2):
        strategy, issued = _make_arrival_strategy(
            rate=1.0,
            duration_sec=20.0,
            trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        )
        start = await _run_profiling(strategy, horizon=30.0)
        runs.append(
            [
                (round(t - start, 3), turn.conversation_id)
                for t, turn in issued
                if turn.turn_index == 0
            ]
        )
    assert runs[0]
    assert runs[0] == runs[1]


@pytest.mark.asyncio
async def test_session_arrivals_stop_when_no_new_sessions_allowed(
    time_traveler_no_patch_sleep: TimeTraveler,
) -> None:
    strategy, issued = _make_arrival_strategy(
        rate=1.0,
        duration_sec=None,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
    )
    await strategy.setup_phase()
    await strategy.execute_phase()
    await asyncio.sleep(10.0)
    strategy.stop_checker.can_start_new_session.return_value = False
    count = len(issued)
    await asyncio.sleep(100.0)
    _cancel_arrivals(strategy)
    assert count > 1
    assert len(issued) == count


@pytest.mark.asyncio
async def test_session_arrivals_final_root_turn_does_not_recycle_lane() -> None:
    strategy, issued = _make_arrival_strategy(
        rate=1.0,
        duration_sec=1e-6,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
    )
    await strategy.setup_phase()
    strategy._correlation_to_lane["xcorr"] = 0
    issued.clear()

    final_credit = _make_credit(conversation_id="trace_0", turn_index=2, num_turns=3)
    await strategy.handle_credit_return(final_credit)

    assert issued == []


@pytest.mark.asyncio
async def test_session_arrivals_drained_tree_does_not_recycle_lane() -> None:
    strategy, _ = _make_arrival_strategy(
        rate=1.0,
        duration_sec=1e-6,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
    )
    strategy._correlation_to_lane["root"] = 0
    strategy._on_tree_drained("root", CreditPhase.PROFILING)

    strategy.scheduler.schedule_later.assert_not_called()
    assert "root" not in strategy._correlation_to_lane


@pytest.mark.asyncio
async def test_without_session_arrival_rate_final_root_turn_recycles_lane() -> None:
    strategy, issued = _make_arrival_strategy(
        rate=None,
        duration_sec=None,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
    )
    await strategy.setup_phase()
    strategy._correlation_to_lane["xcorr"] = 0

    final_credit = _make_credit(conversation_id="trace_0", turn_index=2, num_turns=3)
    await strategy.handle_credit_return(final_credit)

    assert [(t.conversation_id, t.turn_index) for _, t in issued] == [("trace_0", 0)]
