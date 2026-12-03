# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded open-loop session-start schedule for AGENTIC_REPLAY.

``--session-arrival-rate`` starts new sessions as a Poisson process instead of
recycling a fixed set of lanes. The schedule depends only on the rate, the
plateau duration and the run's random seed, so it can be recomputed outside the
run (e.g. to check recorded session starts against it).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import numpy as np
from pydantic import Field

from aiperf.common.models.base_models import AIPerfBaseModel


class SessionArrivalConfig(AIPerfBaseModel):
    """Open-loop session-start schedule for an AGENTIC_REPLAY profiling phase."""

    rate: float = Field(gt=0, description="Session starts per second.")
    duration_sec: float | None = Field(
        default=None,
        gt=0,
        description="Seconds after phase start during which sessions start "
        "(the plateau). None starts them until the phase stops admitting new "
        "sessions.",
    )


def session_arrival_offsets(
    *, rate: float, seed: int, duration_sec: float | None = None
) -> Iterator[float]:
    """Yield session-start offsets in seconds from the profiling phase start.

    Inter-arrival gaps are exponential with mean ``1 / rate``. Offsets stop
    before ``duration_sec`` when it is set; otherwise the iterator is unbounded.
    """
    if rate <= 0:
        raise ValueError(f"session arrival rate must be > 0, got {rate}")
    digest = hashlib.sha256(f"{seed}:session_arrivals".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    offset = 0.0
    while True:
        offset += float(rng.exponential(1.0 / rate))
        if duration_sec is not None and offset >= duration_sec:
            return
        yield offset
