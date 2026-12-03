# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""--profiling-start-at: hold PROFILING until a shared wall-clock instant."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CreditPhase
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.config.resolution.resolvers import TimingResolver
from aiperf.plugin.enums import DatasetSamplingStrategy, TimingMode
from aiperf.timing.config import CreditPhaseConfig, TimingConfig
from aiperf.timing.phase_orchestrator import (
    PhaseOrchestrator,
    first_profiling_phase_index,
)
from aiperf.timing.profiling_start import (
    ProfilingStartConfig,
    ProfilingStartMissedError,
    check_profiling_start,
    wait_for_profiling_start,
)
from tests.unit.conftest import make_run_from_cli

_T0 = 1_800_000_000.0


class FakeWallClock:
    """Wall clock that advances only when the code under test sleeps."""

    def __init__(self, now_sec: float) -> None:
        self.now_ns = int(now_sec * NANOS_PER_SECOND)
        self.sleeps: list[float] = []

    def __call__(self) -> int:
        return self.now_ns

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now_ns += int(delay * NANOS_PER_SECOND)


@pytest.mark.asyncio
async def test_wait_for_profiling_start_holds_until_start_at() -> None:
    clock = FakeWallClock(_T0 - 42.5)
    lateness = await wait_for_profiling_start(
        ProfilingStartConfig(start_at=_T0), clock=clock, sleep=clock.sleep
    )
    assert lateness == pytest.approx(-42.5)
    assert clock.now_ns >= int(_T0 * NANOS_PER_SECOND)
    assert sum(clock.sleeps) == pytest.approx(42.5, abs=1e-6)
    # Long holds re-read the wall clock rather than trusting one long sleep.
    assert max(clock.sleeps) <= 1.0


@pytest.mark.asyncio
async def test_wait_for_profiling_start_late_past_grace_raises_naming_lateness() -> (
    None
):
    clock = FakeWallClock(_T0 + 3.25)
    with pytest.raises(ProfilingStartMissedError, match=r"3\.250 s late") as exc:
        await wait_for_profiling_start(
            ProfilingStartConfig(start_at=_T0, grace_period_sec=1.0),
            clock=clock,
            sleep=clock.sleep,
        )
    assert "--profiling-start-at" in str(exc.value)
    assert "--profiling-start-grace-period" in str(exc.value)
    assert exc.value.lateness_sec == pytest.approx(3.25)
    assert clock.sleeps == []


@pytest.mark.asyncio
async def test_wait_for_profiling_start_late_within_grace_starts_now() -> None:
    clock = FakeWallClock(_T0 + 0.5)
    lateness = await wait_for_profiling_start(
        ProfilingStartConfig(start_at=_T0, grace_period_sec=1.0),
        clock=clock,
        sleep=clock.sleep,
    )
    assert lateness == pytest.approx(0.5)
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "offset_sec, grace, raises",
    [
        param(-10.0, 0.0, False, id="future"),
        param(0.0, 0.0, False, id="exactly-now"),
        param(0.001, 0.0, True, id="late-no-grace"),
        param(2.0, 5.0, False, id="late-within-grace"),
        param(6.0, 5.0, True, id="late-past-grace"),
    ],
)  # fmt: skip
def test_check_profiling_start(offset_sec: float, grace: float, raises: bool) -> None:
    config = ProfilingStartConfig(start_at=_T0, grace_period_sec=grace)
    now_ns = int((_T0 + offset_sec) * NANOS_PER_SECOND)
    if raises:
        with pytest.raises(ProfilingStartMissedError):
            check_profiling_start(config, now_ns=now_ns)
    else:
        check_profiling_start(config, now_ns=now_ns)


def test_first_profiling_phase_index_skips_warmup() -> None:
    configs = [
        CreditPhaseConfig(
            phase=CreditPhase.WARMUP, timing_mode=TimingMode.REQUEST_RATE
        ),
        CreditPhaseConfig(
            phase=CreditPhase.PROFILING, timing_mode=TimingMode.REQUEST_RATE
        ),
        CreditPhaseConfig(
            phase=CreditPhase.PROFILING, timing_mode=TimingMode.REQUEST_RATE
        ),
    ]
    assert first_profiling_phase_index(configs) == 1
    assert first_profiling_phase_index(configs[:1]) is None


def test_timing_config_carries_profiling_start_from_cli() -> None:
    run = make_run_from_cli(
        CLIConfig(
            model_names=["m"],
            concurrency=1,
            request_count=4,
            profiling_start_at=_T0,
            profiling_start_grace_period=0.25,
        )
    )
    timing = TimingConfig.from_run(run)
    assert timing.profiling_start == ProfilingStartConfig(
        start_at=_T0, grace_period_sec=0.25
    )


def test_timing_config_without_flag_has_no_profiling_start() -> None:
    run = make_run_from_cli(CLIConfig(model_names=["m"], concurrency=1))
    assert TimingConfig.from_run(run).profiling_start is None


def _orchestrator(profiling_start: ProfilingStartConfig | None) -> PhaseOrchestrator:
    router = MagicMock()
    router.cancel_all_credits = AsyncMock()
    return PhaseOrchestrator(
        config=TimingConfig(
            phase_configs=[
                CreditPhaseConfig(
                    phase=CreditPhase.WARMUP,
                    timing_mode=TimingMode.REQUEST_RATE,
                    total_expected_requests=1,
                    request_rate=1.0,
                ),
                CreditPhaseConfig(
                    phase=CreditPhase.PROFILING,
                    timing_mode=TimingMode.REQUEST_RATE,
                    total_expected_requests=1,
                    request_rate=1.0,
                ),
            ],
            profiling_start=profiling_start,
        ),
        phase_publisher=MagicMock(),
        credit_router=router,
        dataset_metadata=DatasetMetadata(
            conversations=[
                ConversationMetadata(conversation_id="c", turns=[TurnMetadata()])
            ],
            sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
        ),
    )


@pytest.mark.asyncio
async def test_orchestrator_passes_profiling_start_to_profiling_runner_only() -> None:
    start = ProfilingStartConfig(start_at=_T0)
    orch = _orchestrator(start)
    built: list[tuple[CreditPhase, ProfilingStartConfig | None]] = []

    def fake_runner(**kwargs: object) -> MagicMock:
        built.append((kwargs["config"].phase, kwargs["profiling_start"]))
        runner = MagicMock()
        runner.run = AsyncMock()
        return runner

    with patch("aiperf.timing.phase_orchestrator.PhaseRunner", side_effect=fake_runner):
        await orch._execute_phases()

    assert built == [(CreditPhase.WARMUP, None), (CreditPhase.PROFILING, start)]


def _resolver_run(start_at: float) -> BenchmarkRun:
    return make_run_from_cli(
        CLIConfig(model_names=["m"], concurrency=1, profiling_start_at=start_at)
    )


def test_timing_resolver_fails_before_bootstrap_when_start_already_missed() -> None:
    run = _resolver_run(_T0)
    late_ns = int((_T0 + 30.0) * NANOS_PER_SECOND)
    with (
        patch("aiperf.config.resolution.resolvers.time.time_ns", return_value=late_ns),
        pytest.raises(ProfilingStartMissedError, match=r"30\.000 s late"),
    ):
        TimingResolver().resolve(run)


def test_timing_resolver_accepts_future_start() -> None:
    run = _resolver_run(_T0)
    early_ns = int((_T0 - 30.0) * NANOS_PER_SECOND)
    with patch(
        "aiperf.config.resolution.resolvers.time.time_ns", return_value=early_ns
    ):
        TimingResolver().resolve(run)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_profiling_start_at_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValidationError):
        CLIConfig(model_names=["m"], profiling_start_at=value)
