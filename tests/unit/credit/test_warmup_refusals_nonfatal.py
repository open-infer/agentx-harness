# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--warmup-refusals-nonfatal``: WARMUP 429/503 refusals are counted, not fatal.

An oversubscribed window against a server that sheds load by design gets some
warmup requests refused with HTTP 429 or 503. With the flag on, those are
counted and the run carries on; every other warmup failure still aborts the
run on the first occurrence, and with the flag off a refusal aborts as before.

The handler tests drive a real ``AgenticReplayStrategy`` (WARMUP phase) through
a real ``CreditCallbackHandler``, so the flag is read where production reads it
(the profiling phase config) and the count lives where production keeps it.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import ErrorDetails
from aiperf.common.scenario.base import TrajectoryWarmupFailedError
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.messages import CreditReturn
from aiperf.credit.structs import Credit
from aiperf.timing.phase.runner import PhaseRunner
from aiperf.timing.trajectory_source import Trajectory
from aiperf.workers.worker import _error_code
from tests.unit.timing.phase.test_runner import (
    MockStrategy,
    cfg,
    make_runner,
    mock_callback,
    mock_cancel_policy,
    mock_conc_mgr,
)
from tests.unit.timing.strategies.test_agentic_replay import _make_strategy

# =============================================================================
# Helpers
# =============================================================================


def _run_with_flag(enabled: bool | None) -> MagicMock:
    """A run whose profiling phase carries the flag (None: field absent)."""
    phase = SimpleNamespace(
        steady_phase_starts=False,
        burst_phase_starts=False,
        system_idle_gap_cap_seconds=None,
    )
    if enabled is not None:
        phase.warmup_refusals_nonfatal = enabled
    run = MagicMock()
    run.cfg.get_profiling_phases.return_value = [phase]
    return run


def _warmup_strategy(enabled: bool | None):
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=1) for i in range(4)
    ]
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        run=_run_with_flag(enabled),
    )
    # Spy on the strategy's own return handling, to show a refused turn is
    # handled like any other warmup return.
    strategy.handle_credit_return = AsyncMock(wraps=strategy.handle_credit_return)
    return strategy


def _handler(strategy) -> tuple[CreditCallbackHandler, AsyncMock]:
    abort = AsyncMock()
    concurrency = MagicMock()
    progress = MagicMock()
    progress.increment_returned = MagicMock(return_value=False)
    progress.all_credits_returned_event = asyncio.Event()
    progress.in_flight_sessions = 0
    lifecycle = MagicMock()
    lifecycle.is_complete = False
    stop_checker = MagicMock()
    stop_checker.can_send_any_turn = MagicMock(return_value=True)
    handler = CreditCallbackHandler(concurrency, on_warmup_abort=abort)
    handler.register_phase(
        phase=CreditPhase.WARMUP,
        progress=progress,
        lifecycle=lifecycle,
        stop_checker=stop_checker,
        strategy=strategy,
    )
    return handler, abort


def _warmup_return(
    idx: int,
    *,
    error_code: int | None,
    error: str | None = "refused",
    cancelled: bool = False,
) -> CreditReturn:
    credit = Credit(
        id=idx,
        phase=CreditPhase.WARMUP,
        conversation_id=f"trace_{idx}",
        x_correlation_id=f"corr-{idx}",
        turn_index=0,
        num_turns=3,
        issued_at_ns=time.time_ns(),
    )
    return CreditReturn(
        credit=credit,
        cancelled=cancelled,
        first_token_sent=False,
        error=error,
        error_code=error_code,
    )


# =============================================================================
# Flag off: behaviour unchanged
# =============================================================================


@pytest.mark.parametrize("enabled", [False, None])
async def test_flag_off_a_503_warmup_failure_still_aborts(
    enabled: bool | None,
) -> None:
    strategy = _warmup_strategy(enabled)
    handler, abort = _handler(strategy)

    await handler.on_credit_return("w", _warmup_return(0, error_code=503))

    abort.assert_awaited_once()
    assert strategy.warmup_refusals_skipped is None
    with pytest.raises(TrajectoryWarmupFailedError):
        strategy.report_warmup_failures()


# =============================================================================
# Flag on: 429/503 skipped and counted
# =============================================================================


async def test_flag_on_429_and_503_are_skipped_and_counted() -> None:
    strategy = _warmup_strategy(True)
    handler, abort = _handler(strategy)

    await handler.on_credit_return("w", _warmup_return(0, error_code=429))
    await handler.on_credit_return("w", _warmup_return(1, error_code=503))
    await handler.on_credit_return("w", _warmup_return(2, error_code=503))

    abort.assert_not_awaited()
    assert strategy.warmup_refusals_skipped == 3
    # No terminal failure was recorded, so the teardown backstop passes too.
    strategy.report_warmup_failures()
    # Each refused turn went through the strategy's ordinary return handling.
    assert strategy.handle_credit_return.await_count == 3


async def test_flag_on_success_does_not_count() -> None:
    strategy = _warmup_strategy(True)
    handler, abort = _handler(strategy)

    await handler.on_credit_return("w", _warmup_return(0, error_code=None, error=None))

    abort.assert_not_awaited()
    assert strategy.warmup_refusals_skipped == 0


async def test_flag_on_each_refusal_is_logged(monkeypatch) -> None:
    from aiperf.credit import callback_handler as module

    lines: list[str] = []
    monkeypatch.setattr(
        module._logger,
        "info",
        lambda msg: lines.append(msg() if callable(msg) else msg),
    )
    strategy = _warmup_strategy(True)
    handler, _ = _handler(strategy)

    await handler.on_credit_return("w", _warmup_return(0, error_code=503))

    assert len(lines) == 1
    assert "trace_0" in lines[0] and "HTTP 503" in lines[0]
    # The per-refusal line must not look like the end-of-warmup total.
    assert "warmup_refusals_skipped=" not in lines[0]


# =============================================================================
# Flag on: every other failure still aborts
# =============================================================================


@pytest.mark.parametrize(
    "error_code,cancelled",
    [
        pytest.param(500, False, id="http-500"),
        pytest.param(502, False, id="http-502"),
        pytest.param(400, False, id="http-400"),
        pytest.param(None, False, id="connection-error-no-status"),
        pytest.param(499, False, id="client-timeout-499"),
        pytest.param(None, True, id="cancelled"),
        pytest.param(503, True, id="cancelled-with-503"),
    ],
)
async def test_flag_on_other_failures_still_abort(
    error_code: int | None, cancelled: bool
) -> None:
    strategy = _warmup_strategy(True)
    handler, abort = _handler(strategy)

    await handler.on_credit_return(
        "w", _warmup_return(0, error_code=error_code, cancelled=cancelled)
    )

    abort.assert_awaited_once()
    assert strategy.warmup_refusals_skipped == 0
    with pytest.raises(TrajectoryWarmupFailedError):
        strategy.report_warmup_failures()


async def test_flag_on_refusals_then_a_500_aborts_on_the_500() -> None:
    strategy = _warmup_strategy(True)
    handler, abort = _handler(strategy)

    await handler.on_credit_return("w", _warmup_return(0, error_code=429))
    abort.assert_not_awaited()
    await handler.on_credit_return("w", _warmup_return(1, error_code=500))

    abort.assert_awaited_once()
    assert strategy.warmup_refusals_skipped == 1


async def test_profiling_refusals_are_untouched_by_the_flag() -> None:
    """The flag is WARMUP-only: a PROFILING 503 never reaches warmup accounting."""
    strategy = MagicMock()
    strategy.handle_credit_return = AsyncMock()
    strategy.warmup_refusals_nonfatal = True
    handler = CreditCallbackHandler(MagicMock(), on_warmup_abort=AsyncMock())
    progress = MagicMock()
    progress.increment_returned = MagicMock(return_value=False)
    progress.all_credits_returned_event = asyncio.Event()
    handler.register_phase(
        phase=CreditPhase.PROFILING,
        progress=progress,
        lifecycle=MagicMock(is_complete=False),
        stop_checker=MagicMock(),
        strategy=strategy,
    )
    ret = CreditReturn(
        credit=Credit(
            id=0,
            phase=CreditPhase.PROFILING,
            conversation_id="trace_0",
            x_correlation_id="corr-0",
            turn_index=0,
            num_turns=3,
            issued_at_ns=time.time_ns(),
        ),
        error="refused",
        error_code=503,
    )

    await handler.on_credit_return("w", ret)

    strategy.record_warmup_refusal.assert_not_called()
    strategy.record_warmup_failure.assert_not_called()


# =============================================================================
# Worker: the credit return carries the HTTP status
# =============================================================================


def test_worker_error_code_carries_http_status() -> None:
    refused = ErrorDetails(code=503, type="Service Unavailable", message="shed")
    assert _error_code(refused) == 503
    assert _error_code(ErrorDetails(code=429, message="slow down")) == 429


def test_worker_error_code_is_none_without_a_status() -> None:
    conn = ErrorDetails.from_exception(aiohttp.ClientConnectionError("refused"))
    assert _error_code(conn) is None
    assert _error_code("bare string error") is None
    assert _error_code(None) is None


# =============================================================================
# Runner: one end-of-warmup line and the count on the phase-complete message
# =============================================================================


def _run_phase(phase: CreditPhase, strategy: MockStrategy):
    pub = MagicMock()
    for name in (
        "publish_phase_start",
        "publish_phase_baseline_request",
        "publish_phase_sending_complete",
        "publish_phase_complete",
        "publish_progress",
        "publish_credits_complete",
    ):
        setattr(pub, name, AsyncMock())
    router = MagicMock()
    router.send_credit = router.cancel_all_credits = AsyncMock()
    router.wait_for_workers = AsyncMock()
    router.mark_credits_complete = MagicMock()
    runner = make_runner(
        cfg(phase=phase),
        MagicMock(),
        pub,
        router,
        mock_conc_mgr(),
        mock_cancel_policy(),
        mock_callback(),
    )
    info_lines: list[str] = []
    runner.info = lambda msg, *a, **k: info_lines.append(  # type: ignore[method-assign]
        msg() if callable(msg) else msg
    )
    return runner, pub, info_lines


async def _complete(runner: PhaseRunner, strategy: MockStrategy) -> None:
    with patch(
        "aiperf.timing.phase.runner.plugins.get_class",
        return_value=lambda **kw: strategy,
    ):
        runner._progress.all_credits_sent_event.set()
        runner._progress.all_credits_returned_event.set()
        await runner.run(is_final_phase=False)


@dataclass
class _CountingStrategy(MockStrategy):
    warmup_refusals_skipped: int | None = None


@pytest.mark.parametrize("count", [0, 7])
async def test_warmup_end_logs_one_line_and_publishes_count(count: int) -> None:
    strategy = _CountingStrategy()
    strategy.warmup_refusals_skipped = count
    runner, pub, info_lines = _run_phase(CreditPhase.WARMUP, strategy)

    await _complete(runner, strategy)

    matches = [line for line in info_lines if "warmup_refusals_skipped=" in line]
    assert len(matches) == 1
    assert matches[0].endswith(f"warmup_refusals_skipped={count}")
    pub.publish_phase_complete.assert_awaited_once()
    assert (
        pub.publish_phase_complete.await_args.kwargs["warmup_refusals_skipped"] == count
    )


@pytest.mark.parametrize(
    "phase,strategy",
    [
        pytest.param(CreditPhase.WARMUP, _CountingStrategy(), id="warmup-flag-off"),
        pytest.param(CreditPhase.WARMUP, MockStrategy(), id="warmup-other-strategy"),
        pytest.param(
            CreditPhase.PROFILING,
            _CountingStrategy(warmup_refusals_skipped=4),
            id="profiling",
        ),
    ],
)
async def test_no_line_and_no_count_otherwise(
    phase: CreditPhase, strategy: MockStrategy
) -> None:
    runner, pub, info_lines = _run_phase(phase, strategy)

    await _complete(runner, strategy)

    assert not [line for line in info_lines if "warmup_refusals_skipped=" in line]
    assert (
        pub.publish_phase_complete.await_args.kwargs["warmup_refusals_skipped"] is None
    )
