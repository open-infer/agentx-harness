# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hold the PROFILING phase until a shared wall-clock instant.

``--profiling-start-at`` lets a driver running several ``aiperf profile``
processes start every profiling phase at the same instant, whatever each
process spends loading its corpus and warming up. Lateness is judged against
the wall clock, never started late silently: a process that reaches the hold
after the instant (plus ``--profiling-start-grace-period``) fails instead.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from pydantic import Field

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.exceptions import AIPerfError
from aiperf.common.models.base_models import AIPerfBaseModel

# Re-read the wall clock at least this often while holding, so a long hold
# does not inherit the monotonic clock's drift against an NTP-slewed wall clock.
_MAX_HOLD_SLICE_SEC = 1.0


class ProfilingStartConfig(AIPerfBaseModel):
    """Wall-clock instant the first PROFILING phase starts at."""

    start_at: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Profiling start instant, Unix epoch seconds.",
    )
    grace_period_sec: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="Seconds past start_at the hold may still begin and start "
        "the phase at once; later than this fails the run.",
    )


class ProfilingStartMissedError(AIPerfError):
    """The run reached the profiling hold after its start instant plus grace."""

    def __init__(
        self, message: str, *, lateness_sec: float, grace_period_sec: float
    ) -> None:
        super().__init__(message)
        self.lateness_sec = lateness_sec
        self.grace_period_sec = grace_period_sec


def _lateness_sec(config: ProfilingStartConfig, now_ns: int) -> float:
    return now_ns / NANOS_PER_SECOND - config.start_at


def check_profiling_start(config: ProfilingStartConfig, *, now_ns: int) -> float:
    """Return seconds past ``start_at`` (negative = early); raise when too late."""
    lateness = _lateness_sec(config, now_ns)
    if lateness > config.grace_period_sec:
        start_iso = datetime.fromtimestamp(config.start_at, tz=UTC)
        raise ProfilingStartMissedError(
            f"Profiling start missed: {lateness:.3f} s late for "
            f"--profiling-start-at {config.start_at:.3f} "
            f"({start_iso.isoformat()}), beyond --profiling-start-grace-period "
            f"{config.grace_period_sec:g} s. Pick a later start time.",
            lateness_sec=lateness,
            grace_period_sec=config.grace_period_sec,
        )
    return lateness


async def wait_for_profiling_start(
    config: ProfilingStartConfig,
    *,
    clock: Callable[[], int] = time.time_ns,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> float:
    """Sleep until ``start_at`` on the wall clock.

    Returns the lateness when the hold began: negative when it had to wait,
    zero or positive (within grace) when it starts at once. Raises
    ``ProfilingStartMissedError`` when it began past the grace period.
    """
    lateness = check_profiling_start(config, now_ns=clock())
    remaining = -lateness
    while remaining > 0:
        await sleep(min(remaining, _MAX_HOLD_SLICE_SEC))
        remaining = -_lateness_sec(config, clock())
    return lateness
