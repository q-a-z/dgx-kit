# Not proven here: no GPU launch, no real Flare/TensorFold server and no image build; the checks read metric text and build command lines only.
"""Regression tests for the Flare metrics update and the TensorFold engine integration."""
import pytest

from dgxkit.control import engine_command
from dgxkit.engines import adapter_for
from dgxkit.engines import prometheus as P
from dgxkit.engines.flare import FlareAdapter
from dgxkit.engines.tensorfold import TensorFoldAdapter
from dgxkit.images import DEFAULTS
from dgxkit.recipes import Recipe
from dgxkit.sizing import Plan

P_PLAN = Plan(context_tokens=32768, kv_pool_tokens=100000, kv_bytes=5 * 2**30, concurrency=4.0, fits=True)


FLARE = """
flare_prefill_tokens_total 6199
flare_generated_tokens_total GEN
flare_accepted_draft_tokens_total ACC
flare_draft_request_rounds_total DRAFTS
flare_verification_draft_tokens_total VERIFIED
flare_verification_request_rounds_total ROUNDS
flare_requests_completed_total 12
flare_cache_reused_tokens_total REUSED
flare_cache_lookups_total LOOKUPS
flare_cache_hits_total HITS
flare_active_requests 2
flare_pending_requests 1
flare_free_kv_pages 8098
flare_total_kv_pages 8595
flare_kv_page_tokens 512
flare_first_response_median_seconds 1.660077506
flare_first_response_samples 4
"""


def fill(text, gen=18583, acc=11266, drafts=5271, verified=18785, rounds=7305, reused=2279, hits=7, lookups=15):
    return (text.replace("GEN", str(gen)).replace("ACC", str(acc)).replace("DRAFTS", str(drafts))
            .replace("VERIFIED", str(verified)).replace("ROUNDS", str(rounds))
            .replace("REUSED", str(reused)).replace("HITS", str(hits)).replace("LOOKUPS", str(lookups)))


def test_flare_kv_used_comes_from_the_page_pools():
    """Upstream Flare exposes free/total pages, not the vLLM-style ratio; the dashboard must show a real percentage."""
    a = FlareAdapter("http://x")
    out = a.compute(P.parse(fill(FLARE)), now=0.0)
    assert out["kv_used_pct"] == round(100 * (8595 - 8098) / 8595, 1)


def test_flare_maps_speculative_counters():
    a = FlareAdapter("http://x")
    a.compute(P.parse(fill(FLARE)), now=0.0)
    out = a.compute(P.parse(fill(FLARE, gen=19583, acc=12266, drafts=5371, verified=19785, rounds=7405)), now=2.0)
    assert out["spec_accepted_total"] == 12266
    assert out["draft_acceptance"] == pytest.approx(1000 / 1000)  # accepted over drafted
    assert out["draft_accept_len"] == pytest.approx(1000 / 100)    # accepted over draft rounds


def test_flare_maps_prefill_prefix_cache_hits():
    """The dashboard's Prefix cache hits tile reads prefix_hit_rate; Flare exports hit/miss counters."""
    a = FlareAdapter("http://x")
    a.compute(P.parse(fill(FLARE)), now=0.0)
    out = a.compute(P.parse(fill(FLARE, reused=2479, hits=9, lookups=17)), now=2.0)
    assert out["prefix_hit_rate"] == pytest.approx(2 / 2)  # two new hits, two new lookups
    assert out["prefix_queries"] == 2


TENSORFOLD = """
# TYPE tensorfold:requests_running gauge
tensorfold:requests_running{pool="0"} 2
tensorfold:requests_waiting{pool="0"} 1
tensorfold:kv_cache_usage_ratio{pool="0"} 0.42
tensorfold:prompt_tokens_total PROMPT
tensorfold:generation_tokens_total GEN
tensorfold:mtp_drafted_total DRAFTED
tensorfold:mtp_accepted_total ACCEPTED
tensorfold:prefix_cache_queries_total QUERIES
tensorfold:prefix_cache_hits_total HITS
tensorfold:time_to_first_token_seconds_bucket{le="0.5"} FAST
tensorfold:time_to_first_token_seconds_bucket{le="1"} BETWEEN
tensorfold:time_to_first_token_seconds_bucket{le="+Inf"} TOTAL
tensorfold:time_to_first_token_seconds_sum 1.0
tensorfold:time_to_first_token_seconds_count 4
"""


def tf(**values):
    text = TENSORFOLD
    for key, value in values.items():
        text = text.replace(key.upper(), str(value))
    return text


def test_tensorfold_adapter_reads_native_names_and_vllm_aliases():
    a = TensorFoldAdapter("http://x")
    first = a.compute(P.parse(tf(gen=1000, drafted=300, accepted=150, prompt=5000, queries=5000, hits=1500, fast=2, between=3, total=4)), now=0.0)
    assert first["running"] == 2 and first["waiting"] == 1 and first["kv_used_pct"] == 42.0
    out = a.compute(P.parse(tf(gen=1300, drafted=360, accepted=210, prompt=7000, queries=7000, hits=2500, fast=3, between=5, total=6)), now=2.0)
    assert out["prefix_hit_rate"] == pytest.approx(1000 / 2000)
    assert out["decode_tps"] == 150.0
    assert out["draft_acceptance"] == pytest.approx(60 / 60)  # two new accepted per two new drafted
    assert out["ttft_goodput"] == pytest.approx(1 / 2)  # one of two new requests under 500 ms
    assert out["slo_combined"] == pytest.approx(1 / 2)


def test_tensorfold_is_an_engine_everywhere_it_needs_to_be():
    assert adapter_for("tensorfold", "http://h:1").engine == "tensorfold"
    assert "tensorfold" in DEFAULTS
    r = Recipe(name="t", repo="org/T", engine="tensorfold", max_context=8192, min_concurrency=4)
    cmd = engine_command(r, P_PLAN, 8100, "/models")
    assert cmd[:3] == ["tensorfold", "serve", "/models/org--T"]
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0" and cmd[cmd.index("--port") + 1] == "8100"
    assert cmd[cmd.index("--name") + 1] == "t"
    assert cmd[cmd.index("--context") + 1] == "32768"
    assert cmd[cmd.index("--parallel") + 1] == "4"


def test_flare_peer_receives_the_trust_flags_it_needs_to_verify_the_core():
    from dgxkit.cluster import worker_command
    head = ["flare", "run", "/models/core.safetensors", "--rank", "0", "--rendezvous", "10.0.0.1:29800",
            "--dangerously-approve-key", "abc123", "--dangerously-accept-publisher", "local-development",
            "--trust-store", "/tmp/trust.toml", "--publisher-keys", "/keys/dev.json",
            "--served-model-name", "head-only", "--mtp-draft-tokens", "5"]
    peer = worker_command(head, 1)
    assert peer[:6] == ["flare", "run", "--rank", "1", "--rendezvous", "10.0.0.1:29800"]
    for flag, value in (("--dangerously-approve-key", "abc123"),
                        ("--dangerously-accept-publisher", "local-development"),
                        ("--trust-store", "/tmp/trust.toml"), ("--publisher-keys", "/keys/dev.json")):
        assert peer[peer.index(flag) + 1] == value
    assert "--served-model-name" not in peer and "--mtp-draft-tokens" not in peer


def test_flare_peer_can_load_its_own_core_copy():
    from dgxkit.cluster import worker_command
    head = ["flare", "run", "/head/core.safetensors", "--rank", "0", "--rendezvous", "10.0.0.1:29800"]
    peer = worker_command(head, 1, core_path="/peer/core.safetensors")
    assert peer[2] == "/peer/core.safetensors"
    assert peer[peer.index("--rank") + 1] == "1"
