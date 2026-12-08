# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The phase counts the export-only records workers send for requests cut off
at the hard stop, and its complete line reports them, so a reader of the export
can tell whether every one reached it."""

from aiperf.common.enums import CreditPhase
from aiperf.common.models.credit_models import CreditPhaseStats
from aiperf.plugin.enums import TimingMode
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.credit_counter import CreditCounter
from aiperf.timing.phase.runner import PhaseRunner


def _counter() -> CreditCounter:
    return CreditCounter(
        CreditPhaseConfig(phase=CreditPhase.PROFILING, timing_mode=TimingMode.REQUEST_RATE)
    )


def test_cut_records_are_counted_and_frozen() -> None:
    c = _counter()
    c.increment_returned(True, cancelled=True, cut_record_sent=True)
    c.increment_returned(True, cancelled=True)  # never on the wire: nothing exported
    c.increment_returned(True, cancelled=False)
    assert c.final_cut_records_sent is None
    c.freeze_completed_counts()
    c.increment_returned(True, cancelled=True, cut_record_sent=True)  # after the freeze
    assert c.final_cut_records_sent == 1
    assert c.final_requests_cancelled == 2


def _complete_line(cut: int | None) -> str:
    stats = CreditPhaseStats(
        phase=CreditPhase.PROFILING,
        final_requests_completed=3,
        final_requests_cancelled=2,
        final_request_errors=0,
        final_cut_records_sent=cut,
    )
    return PhaseRunner._format_phase_complete(None, stats)  # type: ignore[arg-type]


def test_the_complete_line_reports_cut_records_after_its_counts() -> None:
    line = _complete_line(2)
    assert "complete | completed=3, cancelled=2, errors=0 | cut_records_sent=2 |" in line
    assert "cut_records_sent" not in _complete_line(0)
    assert "cut_records_sent" not in _complete_line(None)
