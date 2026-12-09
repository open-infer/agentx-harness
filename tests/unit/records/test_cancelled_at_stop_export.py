# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Records side of the cancelled-at-stop export.

A profiling request cut off in flight at the phase's hard stop travels
worker -> RecordProcessor -> RecordsManager -> profile_export.jsonl like any
record, but it is export-only: no metric beyond a real TTFT, no error, and it
never reaches the records tracker (completion barrier), the error tracker or an
accumulator.
"""

import asyncio
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest

from aiperf.common.enums import CreditPhase, ExportLevel
from aiperf.common.messages import InferenceResultsMessage, RecordsMessage
from aiperf.common.models import (
    ParsedResponse,
    ParsedResponseRecord,
    RecordContext,
    RequestRecord,
    SSEMessage,
    TextResponseData,
)
from aiperf.common.models.record_models import MetricRecordInfo
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.orchestrator.search_planner._pooled_percentile import (
    _samples_from_jsonl,
)
from aiperf.plugin.enums import EndpointType
from aiperf.post_processors.metric_record_processor import MetricRecordProcessor
from aiperf.post_processors.record_export_jsonl_writer import RecordExportJSONLWriter
from aiperf.records.error_tracker import ErrorTracker
from aiperf.records.record_processor_service import RecordProcessor
from aiperf.records.records_manager import RecordsManager
from aiperf.zmq.inference_results_wire import (
    decode_inference_results,
    encode_inference_results,
)
from tests.unit.conftest import make_run_from_cli
from tests.unit.post_processors.conftest import aiperf_lifecycle

START_NS = 1_700_000_000_000_000_000  # wall clock at request start
START_PERF_NS = 5_000_000_000
TTFT_NS = 250_000_000
CANCEL_PERF_NS = START_PERF_NS + 9_000_000_000


@pytest.fixture
def run(tmp_path: Path):
    return make_run_from_cli(
        CLIConfig(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=True,
            artifact_directory=tmp_path,
            export_level=ExportLevel.RECORDS,
        )
    )


def _cancelled_in_flight_record(
    *, first_token: bool, chunks_at_ms: tuple[int, ...] | None = None
) -> RequestRecord:
    """What the worker emits for a request cut off at the stop: one chunk at
    the TTFT, or one per ``chunks_at_ms`` (ms from the start)."""
    chunks = (
        [START_PERF_NS + ms * 1_000_000 for ms in chunks_at_ms]
        if chunks_at_ms is not None
        else [START_PERF_NS + TTFT_NS] if first_token else []
    )
    return RequestRecord(
        request_info=RecordContext(
            credit_num=7,
            credit_phase=CreditPhase.PROFILING,
            phase_index=1,
            conversation_id="conv-1",
            turn_index=2,
            x_request_id="req-1",
            x_correlation_id="lane-1",
            source_trace_id="trace-9",
            source_outer_idx=3,
            source_inner_idx=1,
        ),
        model_name="test-model",
        timestamp_ns=START_NS,
        start_perf_ns=START_PERF_NS,
        end_perf_ns=CANCEL_PERF_NS,
        cancellation_perf_ns=CANCEL_PERF_NS,
        status=200,
        responses=[SSEMessage(perf_ns=perf) for perf in chunks],
        error=None,
        cancelled_at_stop=True,
    )


async def _fake_parse(record: RequestRecord) -> ParsedResponseRecord:
    """Stand-in for InferenceResultParser: one content chunk per SSE message,
    and the parser's own invalid-record conversion when nothing arrived."""
    record.create_error_from_invalid()
    if record.has_error:
        return ParsedResponseRecord(request=record, responses=[])
    return ParsedResponseRecord(
        request=record,
        responses=[
            ParsedResponse(perf_ns=r.perf_ns, data=TextResponseData(text="tok"))
            for r in record.responses
        ],
    )


def _record_processor(run) -> MagicMock:
    rp = MagicMock(spec=RecordProcessor)
    rp.service_id = "rp-1"
    rp.run = run
    rp._dataset_configured_event = asyncio.Event()
    rp._dataset_configured_event.set()
    rp._dataset_config_catch_up = None
    rp._create_metric_record_metadata = partial(
        RecordProcessor._create_metric_record_metadata, rp
    )
    rp._forward_cancelled_at_stop_record = partial(
        RecordProcessor._forward_cancelled_at_stop_record, rp
    )
    rp._producers = [
        ("metric_records", MetricRecordProcessor(run=run, service_id="rp-1"))
    ]
    rp.inference_result_parser = MagicMock()
    rp.inference_result_parser.parse_request_record = AsyncMock(side_effect=_fake_parse)
    rp.records_push_client = AsyncMock()
    return rp


def _records_manager(writer: RecordExportJSONLWriter, otel: MagicMock):
    manager = RecordsManager.__new__(RecordsManager)
    manager.debug = MagicMock()
    manager.error = MagicMock()
    manager.trace = MagicMock()
    manager.is_enabled_for = MagicMock(return_value=False)
    manager._dataset_configured_event = asyncio.Event()
    manager._dataset_configured_event.set()
    manager._records_tracker = MagicMock()
    manager._error_tracker = ErrorTracker()
    manager._complete_credit_phases = {CreditPhase.PROFILING}
    manager._dispatch_record = AsyncMock(return_value=[])
    manager._handle_all_records_received_once = AsyncMock()
    manager._maybe_trigger_failed_request_abort = AsyncMock()
    manager._stream_exporters = {"record_export": writer, "otel": otel}
    return manager


async def _through_pipeline(run, record: RequestRecord) -> RecordsMessage:
    """worker push (msgpack wire) -> RecordProcessor -> RecordsManager wire."""
    wire = encode_inference_results(
        InferenceResultsMessage(service_id="worker-1", record=record)
    )
    rp = _record_processor(run)
    await RecordProcessor._on_inference_results(rp, decode_inference_results(wire))
    rp.records_push_client.push.assert_awaited_once()
    rp._process_and_forward_record.assert_not_called()
    rp._forward_failed_record.assert_not_called()
    sent = rp.records_push_client.push.call_args.args[0]
    return RecordsMessage.from_json(sent.to_json_bytes())


@pytest.mark.asyncio
class TestCancelledAtStopExport:
    @pytest.mark.parametrize("first_token", [False, True], ids=["no-ttft", "ttft"])
    async def test_exported_record_shape_and_no_aggregate_side_effects(
        self, run, first_token: bool
    ) -> None:
        message = await _through_pipeline(
            run, _cancelled_in_flight_record(first_token=first_token)
        )

        otel = MagicMock()
        otel.process_record = AsyncMock()
        writer = RecordExportJSONLWriter(service_id="rm", run=run)
        async with aiperf_lifecycle(writer):
            manager = _records_manager(writer, otel)
            await RecordsManager._on_records(manager, message)

        # Export-only: no completion-barrier count, no error, no accumulator,
        # no live telemetry stream, no completion check.
        manager._records_tracker.update_from_request.assert_not_called()
        manager._dispatch_record.assert_not_called()
        otel.process_record.assert_not_called()
        manager._handle_all_records_received_once.assert_not_called()
        manager._maybe_trigger_failed_request_abort.assert_not_called()
        assert (
            manager._error_tracker.get_error_summary_for_phase(CreditPhase.PROFILING)
            == []
        )

        lines = writer.output_file.read_bytes().splitlines()
        assert len(lines) == 1
        print(lines[0].decode())  # the on-disk shape, for the record
        row = orjson.loads(lines[0])
        md = row["metadata"]
        assert md["was_cancelled"] is True
        assert md["cancelled_at_stop"] is True
        assert md["request_start_ns"] == START_NS
        assert md["cancellation_time_ns"] == START_NS + (CANCEL_PERF_NS - START_PERF_NS)
        # The JSONL writer drops None ("null on disk = absent").
        assert md.get("request_end_ns") is None
        assert md["benchmark_phase"] == "profiling"
        assert md["x_request_id"] == "req-1"
        assert md["x_correlation_id"] == "lane-1"
        assert md["conversation_id"] == "conv-1"
        assert md["turn_index"] == 2
        assert (
            md["source_trace_id"],
            md["source_outer_idx"],
            md["source_inner_idx"],
        ) == ("trace-9", 3, 1)
        assert row.get("error") is None
        if first_token:
            assert row["metrics"] == {
                "time_to_first_token": {"value": TTFT_NS / 1e6, "unit": "ms"}
            }
            assert md["last_response_ns"] == START_NS + TTFT_NS
        else:
            assert row["metrics"] == {}
            assert md.get("last_response_ns") is None

        # Post-run readers: the plot loader's model still parses the row, and
        # the search planner's pooled percentiles do not sample it.
        assert MetricRecordInfo.model_validate_json(lines[0]).metadata.was_cancelled
        assert _samples_from_jsonl(lines[0], "time_to_first_token") == []

    async def test_a_stall_after_the_first_token_is_on_the_record(self, run) -> None:
        """Chunks at 250, 300 and 350 ms, then nothing until the cut at 9 s: the
        gaps that arrived and the last chunk's time are exported, so a consumer
        can prove the stall (cut - last chunk) the TTFT alone hides."""
        message = await _through_pipeline(
            run, _cancelled_in_flight_record(first_token=True, chunks_at_ms=(250, 300, 350))
        )
        writer = RecordExportJSONLWriter(service_id="rm", run=run)
        otel = MagicMock()
        otel.process_record = AsyncMock()
        async with aiperf_lifecycle(writer):
            await RecordsManager._on_records(_records_manager(writer, otel), message)
        (line,) = writer.output_file.read_bytes().splitlines()
        row = orjson.loads(line)
        assert row["metrics"]["inter_chunk_latency"] == {"value": [50.0, 50.0], "unit": "ms"}
        assert row["metrics"]["time_to_first_token"] == {"value": 250.0, "unit": "ms"}
        md = row["metadata"]
        assert md["last_response_ns"] == START_NS + 350_000_000
        assert md["cancellation_time_ns"] - md["last_response_ns"] == 8_650_000_000
        # still export-only: the pooled percentiles never sample a cut record's gaps
        assert _samples_from_jsonl(line, "inter_chunk_latency") == []

    async def test_forward_failure_is_dropped_not_counted(self, run) -> None:
        """A failure on the export-only path must never take the error-forward
        path, which would count a record the barrier is not waiting for."""
        rp = _record_processor(run)
        rp._forward_cancelled_at_stop_record = AsyncMock(
            side_effect=RuntimeError("boom")
        )
        await RecordProcessor._on_inference_results(
            rp,
            InferenceResultsMessage(
                service_id="worker-1",
                record=_cancelled_in_flight_record(first_token=False),
            ),
        )
        rp._forward_failed_record.assert_not_called()
        rp._process_and_forward_record.assert_not_called()
        rp.records_push_client.push.assert_not_called()

    async def test_ordinary_records_still_count(self, run) -> None:
        """Records not cut off at the stop take the normal counted path."""
        rp = _record_processor(run)
        record = _cancelled_in_flight_record(first_token=True)
        record.cancelled_at_stop = False
        await RecordProcessor._on_inference_results(
            rp, InferenceResultsMessage(service_id="worker-1", record=record)
        )
        rp._process_and_forward_record.assert_awaited_once()
