"""Resource and handoff checks with deterministic stage timings."""

import math
from types import SimpleNamespace

from k31_pd_search import PAGE, RANKS, handoff_bytes, simulate


class FixedTiming:
    def __init__(self, slots, pages, dcp=1):
        self.shape = SimpleNamespace(dcp=dcp, running=slots)
        self.state_bytes = 50
        self.token_bytes = 7
        self.state_slots = slots
        self.kv_pages = pages

    def pages(self, tokens):
        return math.ceil(tokens / (PAGE * self.shape.dcp))

    def prefill_seconds(self, _):
        return 0.01

    def decode_seconds(self, _, __):
        return 0.02


def test_handoff_stripes_token_cache_and_keeps_every_kda_shard():
    p = FixedTiming(8, 100)
    flat = handoff_bytes(PAGE + 1, p, FixedTiming(8, 100))
    striped = handoff_bytes(PAGE + 1, p, FixedTiming(8, 100, dcp=8))
    assert flat[0] == striped[0] == RANKS * 50
    assert flat[1] == 2 * PAGE * 7 * RANKS
    assert striped[1] == 2 * PAGE * 7


def test_two_node_decode_preserves_total_kda_and_needs_two_kv_stripes():
    prefill = FixedTiming(8, 100, dcp=8)
    decode = FixedTiming(8, 100, dcp=8)
    decode.ranks = RANKS * 2
    decode.state_bytes = prefill.state_bytes // 2
    state, kv = handoff_bytes(PAGE + 1, prefill, decode)
    assert state == RANKS * prefill.state_bytes
    assert kv == 2 * PAGE * prefill.token_bytes * 2


def run_admission(decode):
    trace = [dict(i=i, time=i / 1000, input=PAGE, output=2) for i in range(8)]
    return simulate(
        trace,
        {"ttft": 10, "tpot": 1},
        1,
        7,
        FixedTiming(8, 100),
        decode,
        1,
        10,
    )


def test_decode_reserves_state_before_prefill_and_releases_after_decode():
    result = run_admission(FixedTiming(1, 100))
    assert result["blocked_admission_attempts"]["decode_state"] > 0
    assert result["blocked_admission_attempts"]["decode_kv"] == 0
    assert result["d_peak_state_slots"] == 1
    assert result["dropped"] == 0
    assert result["p95_admission_wait_s"] >= 0.20


def test_decode_kv_pool_can_block_independently_of_state_slots():
    result = run_admission(FixedTiming(10, 3))
    assert result["blocked_admission_attempts"]["decode_state"] == 0
    assert result["blocked_admission_attempts"]["decode_kv"] > 0
    assert result["d_peak_kv_pages_per_rank"] == 2
    assert result["dropped"] == 0


def test_prefill_batch_shares_token_budget_and_releases_decode_slots():
    class BatchedTiming(FixedTiming):
        prefill_chunk_tokens = PAGE

        def __init__(self):
            super().__init__(8, 100)
            self.chunks = []

        def prefill_batch_seconds(self, chunks):
            self.chunks.append(chunks)
            return 0.01

    prefill = BatchedTiming()
    trace = [
        dict(i=i, time=i / 1000, input=PAGE * 2, output=2, prefix_hit=PAGE // 2)
        for i in range(5)
    ]
    result = simulate(
        trace,
        {"ttft": 10, "tpot": 1},
        1,
        1,
        prefill,
        FixedTiming(1, 100),
        1,
        10,
        d_count=1,
        prefill_batch_tokens=2 * PAGE,
        include_completions=True,
    )
    assert max(map(len, prefill.chunks)) > 1
    assert all(sum(n for _, n in batch) <= 2 * PAGE for batch in prefill.chunks)
    assert sum(n for batch in prefill.chunks for _, n in batch) == 5 * (
        PAGE * 2 - PAGE // 2
    )
    assert result["d_peak_state_slots"] == 1
    assert result["blocked_admission_attempts"]["decode_state"] > 0
    assert len(result["completions"]) == 5


def test_client_ttft_waits_for_decode_even_with_one_output_token():
    trace = [dict(i=i, time=i, input=PAGE, output=1) for i in range(5)]
    result = simulate(
        trace,
        {"ttft": 10, "tpot": 1},
        1,
        1,
        FixedTiming(2, 8),
        FixedTiming(2, 8),
        1,
        10,
        d_count=1,
        include_completions=True,
        first_token_on_decode=True,
    )
    for row in result["completions"]:
        assert math.isclose(row["first"] - row["transfer_end"], 0.02)
        assert math.isclose(row["ttft"], row["first"] - row["time"])
        assert row["tpot"] == 0


def test_replay_uses_simulated_completion_and_reports_ttft_from_later_dispatch():
    trace = [
        dict(i=i, time=(0, 0.002, 0.004, 0.006, 0.008)[i], input=PAGE, output=2)
        for i in range(5)
    ]
    dependencies = {
        1: [(0, "complete", 0.005)],
        2: [(0, "dispatch", 0.003)],
        3: [(1, "complete", 0), (2, "complete", 0)],
    }
    result = simulate(
        trace,
        {"ttft": 10, "tpot": 1},
        1,
        1,
        FixedTiming(8, 100),
        FixedTiming(8, 100),
        1,
        10,
        d_count=1,
        include_completions=True,
        replay_dependencies=dependencies,
    )
    completed = {row["i"]: row for row in result["completions"]}

    def finish(row):
        return row["first"] + row["tpot"] * (row["output"] - 1)

    assert math.isclose(completed[1]["time"], finish(completed[0]) + 0.005)
    assert math.isclose(completed[2]["time"], 0.003)
    assert math.isclose(
        completed[3]["time"], max(finish(completed[1]), finish(completed[2]))
    )
    assert math.isclose(
        completed[1]["ttft"], completed[1]["first"] - completed[1]["time"]
    )


def test_trace_dependency_plan_recycles_only_after_background_child_finishes():
    from k31_inferencex_closed_loop import dependency_plan

    def turn(session, branch, kind, outer, start, end):
        return {
            "ri": session,
            "cid": branch,
            "srcKind": kind,
            "srcOuter": outer,
            "start": start * 10**9,
            "end": end * 10**9,
        }

    rows = [
        turn(1, "root", "weka_main", 0, 0, 3),
        turn(1, "child", "weka_subagent", 1, 1, 4),
        turn(1, "background", "weka_subagent", 2, 2, 8),
        turn(1, "root", "weka_main", 3, 5, 6),
        turn(2, "next", "weka_main", 0, 9, 10),
    ]
    edges, counts = dependency_plan(rows, 1)
    assert edges[1] == [(0, "dispatch", 1)]
    assert edges[3] == [(0, "complete", 1), (1, "complete", 1)]
    assert edges[4] == [(1, "complete", 1), (2, "complete", 1), (3, "complete", 1)]
    assert counts["observed_lanes"] == counts["recycled_lanes"] == 1


def test_prefill_compute_slot_can_be_reused_while_kv_is_in_transfer():
    class BatchedTiming(FixedTiming):
        prefill_chunk_tokens = PAGE

        def prefill_batch_seconds(self, chunks):
            return 0.01

    trace = [dict(i=i, time=i * 0.002, input=PAGE, output=1) for i in range(5)]
    result = simulate(
        trace,
        {"ttft": 30, "tpot": 1},
        1,
        1,
        BatchedTiming(1, 100),
        FixedTiming(8, 100),
        1,
        0.00001,
        d_count=1,
        include_completions=True,
        prefill_batch_tokens=2 * PAGE,
        release_prefill_slot_on_compute=True,
    )
    rows = sorted(result["completions"], key=lambda r: r["i"])
    assert rows[1]["time"] + rows[1]["queue"] < rows[0]["first"]
    assert result["p_peak_state_slots"] == 1
    assert result["p_peak_kv_pages_per_rank"] > 2
    assert result["dropped"] == 0


def test_async_prefill_load_does_not_take_the_only_compute_slot():
    class BatchedTiming(FixedTiming):
        prefill_chunk_tokens = PAGE

        def prefill_batch_seconds(self, chunks):
            return 0.01

    trace = [dict(i=i, time=i * 0.001, input=PAGE, output=1) for i in range(5)]
    trace[0]["prefill_host_s"] = 2
    result = simulate(
        trace,
        {"ttft": 10, "tpot": 1},
        1,
        1,
        BatchedTiming(1, 100),
        FixedTiming(8, 100),
        1,
        10,
        d_count=1,
        include_completions=True,
        prefill_batch_tokens=2 * PAGE,
        release_prefill_slot_on_compute=True,
        vllm_prefill_priority=True,
        async_prefill_admission=True,
    )
    rows = {row["i"]: row for row in result["completions"]}
    assert rows[1]["first"] < 1 < rows[0]["first"]
    assert result["p_peak_state_slots"] == 1
    assert result["dropped"] == 0
