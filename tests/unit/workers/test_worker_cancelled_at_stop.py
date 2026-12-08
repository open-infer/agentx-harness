# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A profiling request on the wire when its credit is cancelled at the phase's
hard stop is exported (export-only) instead of vanishing; the credit itself is
still returned as cancelled, exactly as before."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.models import (
    ErrorDetails,
    RequestRecord,
    SSEMessage,
    Text,
    Turn,
)
from aiperf.credit.messages import CancelCredits, CreditReturn
from aiperf.credit.structs import Credit
from aiperf.transports.base_transports import attach_in_flight_record
from aiperf.workers.worker import Worker
from tests.harness.fake_communication import FakeCommunication as FakeCommunication
from tests.harness.fake_service_manager import FakeServiceManager as FakeServiceManager
from tests.harness.fake_tokenizer import FakeTokenizer
from tests.harness.fake_transport import FakeTransport as FakeTransport


@pytest.fixture
async def worker(
    benchmark_run,
    fake_tokenizer: FakeTokenizer,
    skip_service_registration,
):
    worker = Worker(run=benchmark_run, service_id="worker-under-test")
    await worker.initialize()
    await worker.start()
    yield worker
    await worker.stop()


def _credit(phase: CreditPhase, credit_id: int = 7) -> Credit:
    return Credit(
        id=credit_id,
        phase=phase,
        phase_index=1 if phase == CreditPhase.PROFILING else 0,
        conversation_id="conv-1",
        x_correlation_id="lane-1",
        turn_index=2,
        num_turns=5,
        issued_at_ns=1,
    )


def _wire(
    worker: Worker,
    *,
    sent: bool,
    responses: list[SSEMessage],
    on_wire: asyncio.Event,
) -> tuple[AsyncMock, AsyncMock]:
    """Wire a worker whose request stalls on the wire until cancelled.

    The fake transport mirrors ``AioHttpClient._request``'s contract: on an
    external cancel it records the cancellation and, only if the request was
    actually sent, attaches its partial record to the re-raised error.
    """

    async def stalled_transport(request_info, first_token_callback=None):
        record = RequestRecord(responses=list(responses), status=200)
        try:
            on_wire.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            record.end_perf_ns = record.cancellation_perf_ns = 2**62
            record.error = ErrorDetails(
                type="RequestCancellationError", message="cancelled", code=499
            )
            if sent:
                attach_in_flight_record(exc, record)
            raise

    async def session_path(credit_context, x_request_id, x_correlation_id, cb):
        request_info = worker._create_request_info(
            x_request_id=x_request_id,
            credit_context=credit_context,
            turns=[
                Turn(
                    role="user",
                    texts=[Text(contents=["hi"])],
                    source_trace_id="trace-9",
                    source_outer_idx=3,
                    source_inner_idx=1,
                )
            ],
        )
        await worker._execute_request(credit_context, request_info, cb)

    worker.inference_client._send_request_to_transport = stalled_transport
    worker._process_credit_with_session = session_path
    pushed = AsyncMock()
    worker._push_inference_result = pushed
    returned = AsyncMock()
    worker.credit_return_push_client.send = returned
    return pushed, returned


async def _drop_then_cancel_at_stop(worker: Worker, credit: Credit, on_wire):
    worker._schedule_credit_drop_task(credit)
    task = worker.credit_tasks[credit.id]
    await asyncio.wait_for(on_wire.wait(), timeout=5)
    total_before = worker.task_stats.total
    await worker._on_cancel_credits_message(CancelCredits(credit_ids=[credit.id]))
    # The credit task absorbs the cancel and returns the credit as cancelled.
    await asyncio.wait_for(task, timeout=5)
    await asyncio.sleep(0)  # let the fire-and-forget push run
    return total_before


@pytest.mark.asyncio
class TestCancelledAtStopRecord:
    @pytest.mark.parametrize(
        ("responses", "has_token"),
        [([], False), ([SSEMessage(perf_ns=2**61)], True)],
        ids=["no-first-token", "first-token-arrived"],
    )
    async def test_in_flight_profiling_request_is_exported(
        self, worker: Worker, responses, has_token
    ) -> None:
        on_wire = asyncio.Event()
        pushed, returned = _wire(
            worker, sent=True, responses=responses, on_wire=on_wire
        )
        credit = _credit(CreditPhase.PROFILING)

        total_before = await _drop_then_cancel_at_stop(worker, credit, on_wire)

        pushed.assert_awaited_once()
        record = pushed.call_args.args[0].record
        assert record.cancelled_at_stop is True
        assert record.was_cancelled is True
        assert record.error is None  # our stop, not a server error
        assert bool(record.responses) is has_token
        ctx = record.request_info
        assert ctx.credit_phase == CreditPhase.PROFILING
        assert ctx.x_correlation_id == "lane-1"
        assert ctx.conversation_id == "conv-1"
        assert ctx.turn_index == 2
        assert ctx.x_request_id
        assert (ctx.source_trace_id, ctx.source_outer_idx, ctx.source_inner_idx) == (
            "trace-9",
            3,
            1,
        )

        # Credit-side accounting is untouched: still returned as cancelled,
        # and the worker's task stats do not count the export.
        returned.assert_awaited_once()
        credit_return = returned.call_args.args[0]
        assert isinstance(credit_return, CreditReturn)
        assert credit_return.cancelled is True
        assert credit_return.error is None
        assert credit_return.cut_record_sent is True  # the phase counts it
        assert worker.task_stats.total == total_before
        assert (worker.task_stats.completed, worker.task_stats.failed) == (0, 0)

    async def test_unsent_request_exports_nothing(self, worker: Worker) -> None:
        on_wire = asyncio.Event()
        pushed, returned = _wire(worker, sent=False, responses=[], on_wire=on_wire)

        await _drop_then_cancel_at_stop(worker, _credit(CreditPhase.PROFILING), on_wire)

        pushed.assert_not_awaited()
        assert returned.call_args.args[0].cancelled is True
        assert returned.call_args.args[0].cut_record_sent is False

    async def test_warmup_cancel_unchanged(self, worker: Worker) -> None:
        on_wire = asyncio.Event()
        pushed, returned = _wire(worker, sent=True, responses=[], on_wire=on_wire)

        await _drop_then_cancel_at_stop(worker, _credit(CreditPhase.WARMUP), on_wire)

        pushed.assert_not_awaited()
        assert returned.call_args.args[0].cancelled is True
        assert returned.call_args.args[0].cut_record_sent is False
