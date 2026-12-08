# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--steady-phase-starts``: each lane starts PROFILING at its own recorded gap.

The first fixture mirrors the accelerated-warmup handoff: every live stream's
``next_dispatch_offset_ms`` is its next turn's timestamp minus the tree's
sampled origin t* (the trace's whole recorded span since t*), while the
recorded gap from the end of the lane's last sent request is much shorter.
In it the lane's last request is also the earliest stream's own previous
turn, so the multi-stream tests at the end drive the real handoff
(``finalize_phase``) on trees where it is not: a join after a subagent that
completed in warmup, and a sibling stream warmed more recently.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import ConversationBranchMode, CreditPhase
from aiperf.common.loop_scheduler import LoopScheduler
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.credit.structs import Credit
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.replay_dependencies import (
    ReplayBarrierCoordinator,
    ReplayResumeBoundary,
)
from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
from aiperf.timing.trajectory_source import (
    ConversationState,
    Trajectory,
    TrajectorySnapshot,
    TrajectorySource,
)

# Lane 0 (t* = 5s): root's last warmed turn 2 started at 100s and ran 1s; its
# next turn 3 is at 130s -> gap 29s, span since t* 125s. Its subagent's next
# turn is at 140s -> span 135s, 10s after the root's.
# Lane 1 (t* = 0s): last warmed turn 0 started at 0s and ran 0.5s; next turn 1
# is at 4s -> gap 3.5s, span 4s.
_ROOT0_SPAN_MS = 125_000.0
_CHILD0_SPAN_MS = 135_000.0
_ROOT1_SPAN_MS = 4_000.0
_ROOT0_GAP_S = 29.0
_ROOT1_GAP_S = 3.5


def _dataset(root0_next_ts_ms: float = 130_000.0) -> DatasetMetadata:
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=10_000.0, api_time_ms=2_000.0),
                    TurnMetadata(timestamp_ms=100_000.0, api_time_ms=1_000.0),
                    TurnMetadata(timestamp_ms=root0_next_ts_ms),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:000",
                turns=[
                    TurnMetadata(timestamp_ms=90_000.0, api_time_ms=5_000.0),
                    TurnMetadata(timestamp_ms=140_000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
            ConversationMetadata(
                conversation_id="trace_1",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, api_time_ms=500.0),
                    TurnMetadata(timestamp_ms=4_000.0),
                ],
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _source(
    dataset: DatasetMetadata, *, root0_span_ms: float = _ROOT0_SPAN_MS
) -> TrajectorySource:
    root0 = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="root0",
        next_turn_index=3,
        next_dispatch_offset_ms=root0_span_ms,
        root_correlation_id="root0",
    )
    child0 = ConversationState(
        conversation_id="trace_0::fa:000",
        x_correlation_id="child0",
        next_turn_index=1,
        next_dispatch_offset_ms=_CHILD0_SPAN_MS,
        agent_depth=1,
        parent_correlation_id="root0",
        root_correlation_id="root0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    root1 = ConversationState(
        conversation_id="trace_1",
        x_correlation_id="root1",
        next_turn_index=1,
        next_dispatch_offset_ms=_ROOT1_SPAN_MS,
        root_correlation_id="root1",
    )
    trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=3,
            snapshot=TrajectorySnapshot(t_star_ms=0.0, states=(root0, child0)),
        ),
        Trajectory(
            conversation_id="trace_1",
            start_turn_index=1,
            snapshot=TrajectorySnapshot(t_star_ms=0.0, states=(root1,)),
        ),
    ]
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = dataset
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in dataset.conversations}
    src.trajectories = trajectories
    return src


def _strategy(
    src: TrajectorySource,
    *,
    scheduler: object,
    issuer: AsyncMock,
    run: object | None = None,
) -> AgenticReplayStrategy:
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = len(src.trajectories)
    return AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        run=run,
    )


async def _first_dispatch_delays(
    *, burst: bool = False, steady: bool = False
) -> dict[str, float]:
    """Run PROFILING start and return each stream's first dispatch delay (s)."""
    delays: dict[str, float] = {}

    async def issue(turn):
        delays[turn.x_correlation_id] = 0.0
        return True

    def schedule_later(delay, coro, **_kwargs):
        coro.close()

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = issue
    issuer.replay_gate = MagicMock()
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = schedule_later
    strategy = _strategy(_source(_dataset()), scheduler=scheduler, issuer=issuer)
    strategy._burst_phase_starts = burst
    strategy._steady_phase_starts = steady

    await strategy.setup_phase()
    await strategy.execute_phase()

    for call in scheduler.schedule_later.call_args_list:
        delay = call.args[0]
        root = call.kwargs["group_id"]
        # A root and its subagent share the tree's group id. States dispatch
        # in snapshot order (root first), so the second entry for a group,
        # timer or immediate issue, is the subagent's.
        key = root if root not in delays else "child0"
        delays[key] = delay
    return delays


@pytest.mark.asyncio
async def test_steady_starts_each_lane_at_its_own_gap() -> None:
    """Each lane's first request waits its own recorded gap, not span - min."""
    delays = await _first_dispatch_delays(steady=True)

    assert delays["root0"] == pytest.approx(_ROOT0_GAP_S)
    assert delays["root1"] == pytest.approx(_ROOT1_GAP_S)


@pytest.mark.asyncio
async def test_steady_keeps_second_stream_spacing_within_tree() -> None:
    """The tree's subagent stays 10s after its root, as recorded."""
    delays = await _first_dispatch_delays(steady=True)

    spacing_s = (_CHILD0_SPAN_MS - _ROOT0_SPAN_MS) / 1_000.0
    assert delays["child0"] == pytest.approx(_ROOT0_GAP_S + spacing_s)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("burst", "expected"),
    [
        # One phase-wide minimum (4s): lane 0 waits its span difference.
        (False, {"root0": 121.0, "child0": 131.0, "root1": 0.0}),
        # Each lane's own minimum: every lane fires at once.
        (True, {"root0": 0.0, "child0": 10.0, "root1": 0.0}),
    ],
)
async def test_default_and_burst_starts_are_unchanged(
    burst: bool, expected: dict[str, float]
) -> None:
    delays = await _first_dispatch_delays(burst=burst)

    assert delays == {key: pytest.approx(value) for key, value in expected.items()}


def test_steady_spread_reports_first_request_gaps() -> None:
    """The logged ramp-in window is the spread of the lanes' own gaps."""
    issuer = AsyncMock()
    issuer.replay_gate = MagicMock()
    strategy = _strategy(_source(_dataset()), scheduler=MagicMock(), issuer=issuer)
    strategy._steady_phase_starts = True

    assert strategy._profiling_phase_t0_offset_ms() == 0.0
    assert strategy._profiling_spread_seconds() == pytest.approx(
        _ROOT0_GAP_S - _ROOT1_GAP_S
    )


def test_steady_phase_starts_read_from_profiling_phase() -> None:
    phase = SimpleNamespace(
        steady_phase_starts=True,
        burst_phase_starts=False,
        system_idle_gap_cap_seconds=None,
    )
    run = MagicMock()
    run.cfg.get_profiling_phases.return_value = [phase]
    issuer = AsyncMock()
    issuer.replay_gate = MagicMock()
    strategy = _strategy(
        _source(_dataset()), scheduler=MagicMock(), issuer=issuer, run=run
    )

    assert strategy._steady_phase_starts is True
    assert strategy._burst_phase_starts is False


@pytest.mark.asyncio
async def test_steady_huge_gap_is_still_bounded_by_per_trace_idle_cap() -> None:
    """A days-long recorded gap fires within the per-trace idle cap."""
    gap_ms = 10 * 24 * 3_600_000.0
    dataset = _dataset(root0_next_ts_ms=101_000.0 + gap_ms)
    src = _source(dataset, root0_span_ms=101_000.0 + gap_ms - 5_000.0)
    # Only lane 0's root matters here; drop its subagent and lane 1.
    root_only = src.trajectories[0].snapshot.states[:1]
    src.trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=3,
            snapshot=TrajectorySnapshot(t_star_ms=0.0, states=root_only),
        )
    ]
    scheduler = LoopScheduler()
    gate = ReplayBarrierCoordinator(
        dataset, scheduler=scheduler, root_idle_gap_cap_seconds=0.02
    )
    gate.activate()
    fired = asyncio.Event()

    async def issue(turn):
        fired.set()
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = issue
    issuer.replay_gate = gate
    strategy = _strategy(src, scheduler=scheduler, issuer=issuer)
    strategy._steady_phase_starts = True
    snapshot = src.trajectories[0].snapshot
    assert strategy._steady_lane_t0_offset_ms(
        snapshot, list(root_only)
    ) == pytest.approx(root_only[0].next_dispatch_offset_ms - gap_ms)

    started = asyncio.get_running_loop().time()
    try:
        await strategy.setup_phase()
        await strategy.execute_phase()
        await asyncio.wait_for(fired.wait(), timeout=1.0)
    finally:
        scheduler.cancel_all()

    assert asyncio.get_running_loop().time() - started < 0.5


# --- Multi-stream trees: the anchor is the lane's last sent request ---------
#
# Both trees are driven through the real handoff: a WARMUP strategy holds the
# returned warmup credits and the replay gate's completed prefixes, and
# ``finalize_phase`` rebuilds the trajectories PROFILING then dispatches. Only
# the replay gate is a stub (its ``completed_prefixes`` return what the
# coordinator would hold after the warmup turns below).

_T_STAR_MS = 5_000.0


def _join_after_subagent_dataset(*, sa_last_api_ms: float | None) -> DatasetMetadata:
    """Root turn 1 at 10s (2s) spawns ``sa`` (12s..110s); join turn 2 at 112s.

    The join's per-stream delay is 100s (since the root's own turn 1 ended at
    12s), as the weka loader records it when think-time-only is off.
    """
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_r",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, api_time_ms=1_000.0),
                    TurnMetadata(timestamp_ms=10_000.0, api_time_ms=2_000.0),
                    TurnMetadata(timestamp_ms=112_000.0, delay_ms=100_000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_r::sa",
                turns=[
                    TurnMetadata(timestamp_ms=12_000.0, api_time_ms=3_000.0),
                    TurnMetadata(timestamp_ms=50_000.0, api_time_ms=10_000.0),
                    TurnMetadata(timestamp_ms=100_000.0, api_time_ms=sa_last_api_ms),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_r",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _live_sibling_dataset() -> DatasetMetadata:
    """Root turn 2 at 110s (98s after its own turn 1 ended at 12s); flat chain
    ``::fa:000`` turn 7 at 112s, its turn 6 (100s, 7s) ending at 107s."""
    chain_turns = [
        TurnMetadata(timestamp_ms=14_000.0 + 10_000.0 * k, api_time_ms=1_000.0)
        for k in range(6)
    ]
    chain_turns += [
        TurnMetadata(timestamp_ms=100_000.0, api_time_ms=7_000.0),
        TurnMetadata(timestamp_ms=112_000.0, delay_ms=5_000.0),
    ]
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_s",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, api_time_ms=1_000.0),
                    TurnMetadata(timestamp_ms=10_000.0, api_time_ms=2_000.0),
                    TurnMetadata(timestamp_ms=110_000.0, delay_ms=98_000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_s::fa:000",
                turns=chain_turns,
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_s",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _warmup_credit(
    conversation_id: str,
    x_correlation_id: str,
    turn_index: int,
    num_turns: int,
    *,
    agent_depth: int = 0,
) -> Credit:
    child = agent_depth > 0
    return Credit(
        id=0,
        phase=CreditPhase.WARMUP,
        conversation_id=conversation_id,
        x_correlation_id=x_correlation_id,
        turn_index=turn_index,
        num_turns=num_turns,
        issued_at_ns=0,
        agent_depth=agent_depth,
        parent_correlation_id="root" if child else None,
        root_correlation_id="root" if child else None,
        branch_mode=ConversationBranchMode.SPAWN,
    )


def _replay_gate(completed: tuple[ReplayResumeBoundary, ...]) -> MagicMock:
    gate = MagicMock()
    gate.completed_prefixes.return_value = completed
    gate.pending_turns.return_value = ()
    gate.pending_turns_by_root.return_value = {}
    return gate


async def _handoff_then_steady_delays(
    dataset: DatasetMetadata,
    root_trace_id: str,
    credits: list[Credit],
    completed: tuple[ReplayResumeBoundary, ...],
) -> dict[str, float]:
    """Finalize an accelerated warmup, then start PROFILING in steady mode.

    Returns each dispatched stream's first delay (s) by correlation id.
    """
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = dataset
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in dataset.conversations}
    src.trajectories = [Trajectory(conversation_id=root_trace_id, start_turn_index=1)]

    warmup_issuer = AsyncMock()
    warmup_issuer.replay_gate = _replay_gate(completed)
    warmup = _strategy(src, scheduler=MagicMock(), issuer=warmup_issuer)
    warmup._accelerated_warmup_started = True
    warmup._replay_origin_ms_by_root["root"] = _T_STAR_MS
    warmup._root_to_lane["root"] = 0
    warmup._handoff_credits = {credit.x_correlation_id: credit for credit in credits}
    await warmup.finalize_phase()

    delays: dict[str, float] = {}

    async def issue(turn):
        delays[turn.x_correlation_id] = 0.0
        return True

    def schedule_later(delay, coro, **_kwargs):
        # Both the root's ``issue_credit(turn)`` and a child's parked dispatch
        # are unstarted coroutines with the turn among their arguments.
        delays[coro.cr_frame.f_locals["turn"].x_correlation_id] = delay
        coro.close()

    issuer = AsyncMock()
    issuer.issue_credit = issue
    issuer.replay_gate = _replay_gate(())
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = schedule_later
    profiling = _strategy(src, scheduler=scheduler, issuer=issuer)
    profiling._steady_phase_starts = True
    await profiling.setup_phase()
    await profiling.execute_phase()
    return delays


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sa_last_api_ms", "expected_s"),
    [
        # sa's last request ended at 100s + 10s = 110s: the join waits 2s, not
        # the root's own 100s since its turn 1.
        (10_000.0, 2.0),
        # Without a recorded api time the request's end is its start (100s).
        (None, 12.0),
    ],
)
async def test_steady_join_after_subagent_completed_in_warmup(
    sa_last_api_ms: float | None, expected_s: float
) -> None:
    dataset = _join_after_subagent_dataset(sa_last_api_ms=sa_last_api_ms)
    delays = await _handoff_then_steady_delays(
        dataset,
        "trace_r",
        # Warmup returned root turn 1; sa then ran to completion.
        [_warmup_credit("trace_r", "root", 1, 3)],
        (
            ReplayResumeBoundary("trace_r", 2),
            ReplayResumeBoundary("trace_r::sa", 3),
        ),
    )

    assert delays == {"root": pytest.approx(expected_s)}


@pytest.mark.asyncio
async def test_steady_anchors_on_sibling_warmed_more_recently() -> None:
    """The flat chain's turn 6 ended last (107s): root fires 3s, chain 5s."""
    delays = await _handoff_then_steady_delays(
        _live_sibling_dataset(),
        "trace_s",
        [
            _warmup_credit("trace_s", "root", 1, 3),
            _warmup_credit("trace_s::fa:000", "chain", 6, 8, agent_depth=1),
        ],
        (
            ReplayResumeBoundary("trace_s", 2),
            ReplayResumeBoundary("trace_s::fa:000", 7),
        ),
    )

    assert delays == {"root": pytest.approx(3.0), "chain": pytest.approx(5.0)}
