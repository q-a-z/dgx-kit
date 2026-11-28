"""Flare's native Prometheus metrics adapter."""
from __future__ import annotations

from .base import PromAdapter
from . import prometheus as P


class FlareAdapter(PromAdapter):
    engine = "flare"
    GAUGES = {
        "running": ("flare_active_requests",),
        "waiting": ("flare_pending_requests",),
    }
    COUNTERS = {
        "gen": ("flare_generated_tokens_total",),
        "prompt": ("flare_prefill_tokens_total",),
        "reused": ("flare_cache_reused_tokens_total",),
        "done": ("flare_requests_completed_total",),
        # Flare counts accepted drafts, draft rounds and verified draft tokens.
        # `drafts` is rounds, so the base adapter's accept-length is tokens/round.
        "accepted": ("flare_accepted_draft_tokens_total",),
        "drafted": ("flare_verification_draft_tokens_total",),
        "drafts": ("flare_draft_request_rounds_total",),
        # Prefix lookups and hits are admission counts; misses alone aren't the denominator.
        "hits": ("flare_cache_hits_total",),
        "queries": ("flare_cache_lookups_total",),
    }
    HISTOGRAMS = {
        "ttft": ("flare_time_to_first_token_seconds",),
        "e2e": ("flare_request_latency_seconds",),
    }

    def compute(self, m: dict, now: float) -> dict:
        out = super().compute(m, now)
        # Flare publishes KV as page counts, not a ratio. Used pages include
        # immutable checkpoints that still hold cached prefixes.
        free, total = P.total(m, "flare_free_kv_pages"), P.total(m, "flare_total_kv_pages")
        if free is not None and total:
            out["kv_used_pct"] = round(100 * (total - free) / total, 1)
        return out

    async def read_static(self) -> dict:
        response = await self.client.get(self.base_url + "/v1/models")
        response.raise_for_status()
        data = response.json().get("data", [])
        self.static = {"model": data[0].get("id") if data else None}
        return self.static
