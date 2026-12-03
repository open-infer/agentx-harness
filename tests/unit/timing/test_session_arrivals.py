# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded open-loop session-start schedule for AGENTIC_REPLAY."""

from __future__ import annotations

from itertools import islice

import pytest

from aiperf.timing.session_arrivals import session_arrival_offsets


def test_session_arrival_offsets_same_seed_identical_schedule() -> None:
    first = list(session_arrival_offsets(rate=2.0, seed=7, duration_sec=300.0))
    second = list(session_arrival_offsets(rate=2.0, seed=7, duration_sec=300.0))
    assert first
    assert first == second


def test_session_arrival_offsets_different_seed_different_schedule() -> None:
    first = list(session_arrival_offsets(rate=2.0, seed=7, duration_sec=300.0))
    second = list(session_arrival_offsets(rate=2.0, seed=8, duration_sec=300.0))
    assert first != second


def test_session_arrival_offsets_increasing_and_inside_plateau() -> None:
    offsets = list(session_arrival_offsets(rate=5.0, seed=1, duration_sec=60.0))
    assert all(b - a > 0.0 for a, b in zip(offsets, offsets[1:], strict=False))
    assert all(0.0 <= offset < 60.0 for offset in offsets)


def test_session_arrival_offsets_mean_rate_matches_configured_rate() -> None:
    offsets = list(session_arrival_offsets(rate=4.0, seed=3, duration_sec=2_500.0))
    assert len(offsets) / 2_500.0 == pytest.approx(4.0, rel=0.05)


def test_session_arrival_offsets_unbounded_without_duration() -> None:
    offsets = list(islice(session_arrival_offsets(rate=1.0, seed=3), 1_000))
    assert len(offsets) == 1_000
    bounded = list(session_arrival_offsets(rate=1.0, seed=3, duration_sec=offsets[-1]))
    assert bounded == offsets[:-1]


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_session_arrival_offsets_non_positive_rate_raises_error(rate: float) -> None:
    with pytest.raises(ValueError, match="rate"):
        next(session_arrival_offsets(rate=rate, seed=1))
