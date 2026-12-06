"""veloGB10's native serving metrics."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from . import prometheus as P
from .base import PromAdapter

log = logging.getLogger(__name__)


class VeloGB10Adapter(PromAdapter):
    engine = "velogb10"
    REQUEST_RATE_HISTOGRAMS = {
        "decode_tps_req": ("velogb10_decode_tokens_per_second",),
        "prefill_tps_req": ("velogb10_prefill_tokens_per_second",),
    }
    GAUGES = {
        "running": ("velogb10_requests_running",),
        "waiting": ("velogb10_requests_waiting",),
    }
    COUNTERS = {
        "gen": ("velogb10_generation_tokens_total",),
        "prompt": ("velogb10_prompt_tokens_total",),
        "done": ("velogb10_requests_total",),
    }
    HISTOGRAMS = {
        "ttft": ("velogb10_time_to_first_token_seconds",),
        "e2e": ("velogb10_request_duration_seconds",),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phase_rate_totals: dict[str, tuple[float, float]] = {}
        self._phase_rate_baseline: dict[str, tuple[float, float]] = {}
        self.live_decode_reader = None
        self._live_decode = deque()

    def reset_stats(self) -> None:
        super().reset_stats()
        self._phase_rate_baseline = dict(self._phase_rate_totals)

    async def scrape(self) -> dict:
        response = await self.client.get(self.base_url + self.metrics_path)
        response.raise_for_status()
        metrics = P.parse(response.text)
        if P.total(metrics, "velogb10_engine_alive") == 0:
            raise RuntimeError("veloGB10 engine is dead")
        sample = None
        if self.live_decode_reader is not None:
            try:
                sample = await asyncio.to_thread(self.live_decode_reader)
            except Exception as exc:  # noqa: BLE001 — telemetry must not mark a healthy model down
                log.debug("Velo live counter unavailable (%s)", type(exc).__name__)
        now = time.monotonic()
        stats = self.compute(metrics, now)
        # Completed requests remain the source of lifetime totals and request
        # means. They are never a fallback for a live graph (completion spikes).
        stats.update(decode_tps=None, decode_tps_avg=None, decode_rate_source="unavailable")
        if sample is None:
            self._live_decode.clear()
        else:
            epoch, count = sample
            window = self._live_decode
            if window and (window[-1][1] != epoch or count < window[-1][2]):
                window.clear()
            if window:
                dt = now - window[-1][0]
                if dt > 0:
                    stats["decode_tps"] = round((count - window[-1][2]) / dt, 1)
            window.append((now, epoch, count))
            while len(window) > 2 and now - window[1][0] >= 60:
                window.popleft()
            span = now - window[0][0]
            if span > 0:
                stats["decode_tps_avg"] = round((count - window[0][2]) / span, 1)
            stats["decode_rate_source"] = "live_decode_steps"
        for field, names in self.REQUEST_RATE_HISTOGRAMS.items():
            total = P.sum_count(metrics, *names)
            if not total:
                continue
            current = (total[0], total[1])
            baseline = self._phase_rate_baseline.get(field, (0.0, 0.0))
            if current[0] < baseline[0] or current[1] < baseline[1]:
                baseline = (0.0, 0.0)  # the VeloGB10 process restarted and reset its counters
                self._phase_rate_baseline[field] = baseline
            completed = current[1] - baseline[1]
            if completed > 0:
                stats[field] = round((current[0] - baseline[0]) / completed, 1)
            self._phase_rate_totals[field] = current
        return stats

    async def read_static(self) -> dict:
        response = await self.client.get(self.base_url + "/v1/models")
        response.raise_for_status()
        data = response.json().get("data", [])
        self.static = {
            "model": data[0].get("id") if data else None,
            "context_tokens": data[0].get("max_model_len") if data else None,
        }
        return self.static
