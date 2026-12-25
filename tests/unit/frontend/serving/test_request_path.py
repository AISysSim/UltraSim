# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The request path between a client and the engine: the API server shared by the requests sent
together, and the client's times shifted by ingress and egress."""

import pytest

from tests import builders, common, fakes
from ultrasim.frontend.serving.loop import BatchEntry, Prompt, RequestPath, ServingSession

pytestmark = pytest.mark.cpu_only


def test_request_path_shares_server():
    shared = RequestPath(ingress_ns=1_000, ingress_token_ns=2.5)
    burst = [Prompt(index, 400, 1) for index in range(4)]
    assert shared.shared_reach_ns(burst, 0) == ([8_000] * 4, 8_000)
    assert shared.shared_reach_ns([Prompt(0, 400, 1), Prompt(1, 8, 1)], 0)[0] == [3_020, 2_040]
    latent = RequestPath(
        ingress_ns=1_000, ingress_token_ns=2.5, latency_ns=3_000, latency_token_ns=1
    )
    assert latent.shared_reach_ns(burst[:1], 0)[0] == [5_400]
    assert latent.shared_reach_ns(burst, 0)[0] == [11_400] * 4


def test_serving_session_shifts_client_times(tmp_path):
    scheduler = fakes.FakeScheduler(
        batches=[(BatchEntry(0, "prefill", 8),), (BatchEntry(0, "decode", 1),)]
    )
    session = ServingSession(
        builders.serving_engine(tmp_path, [scheduler], gpu_count=1),
        RequestPath(ingress_ns=1_000, egress_ns=500),
    )
    session.restart()
    session.submit([Prompt(0, 8, 2)])
    session.advance(10**9)
    row = common.timeline_rows(session.close())[0]

    assert (row["queued_ns"], row["first_scheduled_ns"]) == (1_000, 1_000)
    assert (row["first_token_ns"], row["token_finish_ns"], row["finish_ns"]) == (
        11_500,
        [11_500, 21_500],
        21_500,
    )
