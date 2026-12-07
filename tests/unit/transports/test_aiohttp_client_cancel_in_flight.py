# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A request cancelled externally hands its partial record up with the
``CancelledError`` -- but only once it was actually sent."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from aiperf.common.models import SSEMessage
from aiperf.transports.aiohttp_client import AioHttpClient
from aiperf.transports.base_transports import in_flight_record
from tests.unit.transports.conftest import MockStreamReader, setup_mock_session


async def _cancel_once_blocked(task: asyncio.Task, blocked: asyncio.Event):
    await asyncio.wait_for(blocked.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError) as info:
        await task
    return info.value


def _stalling_sse_reader(messages: list[SSEMessage], blocked: asyncio.Event):
    """An SSE reader that yields ``messages`` then stalls, like a wedged server."""

    async def _aiter():
        for msg in messages:
            yield msg
        blocked.set()
        await asyncio.Event().wait()

    reader = Mock()
    reader.__aiter__ = Mock(return_value=_aiter())
    return reader


@pytest.mark.asyncio
class TestCancelInFlight:
    @pytest.mark.parametrize("n_messages", [0, 1])
    async def test_cancel_mid_stream_attaches_partial_record(
        self,
        aiohttp_client: AioHttpClient,
        mock_sse_response: Mock,
        n_messages: int,
    ) -> None:
        blocked = asyncio.Event()
        messages = [SSEMessage(perf_ns=10**18 + i) for i in range(n_messages)]
        with (
            patch("aiohttp.ClientSession") as session_cls,
            patch(
                "aiperf.transports.aiohttp_client.AsyncSSEStreamReader",
                return_value=_stalling_sse_reader(messages, blocked),
            ),
        ):
            mock_sse_response.content = MockStreamReader([])
            setup_mock_session(session_cls, mock_sse_response, ["request"])
            task = asyncio.create_task(
                aiohttp_client.post_request("http://x/v1", b"{}", {})
            )
            exc = await _cancel_once_blocked(task, blocked)

        record = in_flight_record(exc)
        assert record is not None
        assert record.responses == messages
        assert record.cancellation_perf_ns is not None
        assert record.cancellation_perf_ns >= record.start_perf_ns
        assert record.status == 200

    async def test_cancel_before_send_attaches_nothing(
        self, aiohttp_client: AioHttpClient
    ) -> None:
        """A credit cancelled before its request went out has nothing to report."""
        entered = asyncio.Event()

        async def _stall(*_args, **_kwargs):
            entered.set()
            await asyncio.Event().wait()

        session_cm = AsyncMock()
        session_cm.__aenter__ = AsyncMock(side_effect=_stall)
        with patch("aiohttp.ClientSession", return_value=session_cm):
            task = asyncio.create_task(
                aiohttp_client.post_request("http://x/v1", b"{}", {})
            )
            exc = await _cancel_once_blocked(task, entered)

        assert in_flight_record(exc) is None
