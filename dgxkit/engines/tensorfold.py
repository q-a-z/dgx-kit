"""TensorFold's native (and vLLM-compatible) Prometheus metrics."""
from __future__ import annotations

from .base import PromAdapter


class TensorFoldAdapter(PromAdapter):
    engine = "tensorfold"
    # The parser normalises `:` to `_`, so vLLM:foo and vllm_foo read alike.
    GAUGES = {
        "running": ("tensorfold_requests_running", "num_requests_running"),
        "waiting": ("tensorfold_requests_waiting", "num_requests_waiting"),
        "kv_used": ("tensorfold_kv_cache_usage_ratio", "kv_cache_usage_perc"),
    }
    COUNTERS = {
        "gen": ("tensorfold_generation_tokens_total",),
        "prompt": ("tensorfold_prompt_tokens_total",),
        "accepted": ("tensorfold_mtp_accepted_total", "spec_decode_num_accepted_tokens_total"),
        "drafted": ("tensorfold_mtp_drafted_total", "spec_decode_num_draft_tokens_total"),
        "hits": ("tensorfold_prefix_cache_hits_total", "prefix_cache_hits_total"),
        "queries": ("tensorfold_prefix_cache_queries_total", "prefix_cache_queries_total"),
    }
    HISTOGRAMS = {
        "ttft": ("tensorfold_time_to_first_token_seconds", "time_to_first_token_seconds"),
        "e2e": ("tensorfold_request_latency_seconds", "e2e_request_latency_seconds"),
    }

    async def read_static(self) -> dict:
        response = await self.client.get(self.base_url + "/v1/models")
        response.raise_for_status()
        data = response.json().get("data", [])
        self.static = {"model": data[0].get("id") if data else None}
        return self.static
