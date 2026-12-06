import asyncio
from types import SimpleNamespace

import httpx
import pytest

from dgxkit.engines.velo_live import COUNTER_SCRIPT, IMAGE, VeloLiveCounter
from dgxkit.engines.velogb10 import VeloGB10Adapter


def test_decode_advances_during_unfinished_thinking_and_stops_at_idle(monkeypatch):
    async def check():
        # Completed-request metrics stay frozen throughout the thinking response.
        body = 'velogb10_generation_tokens_total 50\nvelogb10_requests_total 1\n'
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        values = iter([('process-a', 100), ('process-a', 360), ('process-a', 360)])
        clock = iter([10., 12., 14.])
        monkeypatch.setattr('dgxkit.engines.velogb10.time', SimpleNamespace(monotonic=lambda: next(clock)))
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = VeloGB10Adapter('http://velo', client=client)
            adapter.live_decode_reader = lambda: next(values)
            first = await adapter.scrape()
            generating = await adapter.scrape()
            idle = await adapter.scrape()
        assert first['decode_tps'] is None
        assert generating['decode_tps'] == 130
        assert generating['gen_tokens_total'] == 50
        assert generating['requests_total'] == 1
        assert generating['decode_rate_source'] == 'live_decode_steps'
        assert idle['decode_tps'] == 0
    asyncio.run(check())


@pytest.mark.parametrize('image,status,engine,port', [
    ('unknown', 'running', 'velogb10', '8100'),
    (IMAGE, 'paused', 'velogb10', '8100'),
    (IMAGE, 'running', 'vllm', '8100'),
    (IMAGE, 'running', 'velogb10', '8101'),
])
def test_bridge_never_executes_in_unqualified_container(image, status, engine, port):
    box = SimpleNamespace(attrs={'Image': image}, status=status,
                          labels={'dgxkit.model': 'test', 'dgxkit.engine': engine, 'dgxkit.port': port})
    runner = SimpleNamespace(docker=SimpleNamespace(containers=SimpleNamespace(get=lambda _: box)))
    assert VeloLiveCounter(runner, 'test', 8100)() is None


def test_bridge_validates_counter_and_executes_only_the_fixed_reader():
    calls = []
    def execute(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(exit_code=0, output=b'["123", 456]')
    box = SimpleNamespace(attrs={'Image': IMAGE}, status='running', id='container', exec_run=execute,
                          labels={'dgxkit.model': 'test', 'dgxkit.engine': 'velogb10', 'dgxkit.port': '8100'})
    runner = SimpleNamespace(docker=SimpleNamespace(containers=SimpleNamespace(get=lambda _: box)))
    assert VeloLiveCounter(runner, 'test', 8100)() == ('container:123', 456)
    assert calls == [(['python3', '-c', COUNTER_SCRIPT], {'user': '0', 'privileged': True})]


def test_reader_failure_does_not_mark_healthy_model_down():
    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _: httpx.Response(200, text='velogb10_engine_alive 1\n')
        )) as client:
            adapter = VeloGB10Adapter('http://velo', client=client)
            def unavailable():
                raise PermissionError('counter not readable')
            adapter.live_decode_reader = unavailable
            row = await adapter.scrape()
            assert row['decode_tps'] is None
            assert row['decode_rate_source'] == 'unavailable'
    asyncio.run(check())


def test_decode_missing_counter_or_new_process_never_reports_completion_spike(monkeypatch):
    async def check():
        bodies = iter([50, 5000, 5000, 5000, 5000])
        values = iter([('a', 100), None, ('a', 200), ('b', 5000), ('b', 5100)])
        clock = iter([1., 2., 3., 4., 5.])
        monkeypatch.setattr('dgxkit.engines.velogb10.time', SimpleNamespace(monotonic=lambda: next(clock)))
        def respond(_):
            return httpx.Response(200, text=f'velogb10_generation_tokens_total {next(bodies)}\n')
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            adapter = VeloGB10Adapter('http://velo', client=client)
            adapter.live_decode_reader = lambda: next(values)
            rows = [await adapter.scrape() for _ in range(5)]
        assert [row['decode_tps'] for row in rows] == [None, None, None, None, 100]
        assert rows[1]['decode_tps_avg'] is None
        assert rows[-1]['gen_tokens_total'] == 5000
    asyncio.run(check())
