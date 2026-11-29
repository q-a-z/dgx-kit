# Not proven here: no live LiteLLM, no Docker and no HTTP call; the fake gateway records the
# engine host that _sync_gateway passes, which is the value that broke cross-node publishing.
"""A remote gateway must be told which node serves the model, not its own address.

DGX-kit on gx10-2 publishes into the LiteLLM on gx10-1 through settings.gateway_url. The node
that serves the model is this one (10.1.0.143), not the gateway's host (10.1.0.144). Leaving the
host unset made sync_remote fall back to the gateway's hostname, so every request through
LiteLLM failed with "Connection error" while the model itself answered on its own port.
"""

import asyncio

import pytest

from dgxkit import api_models
from dgxkit.recipes import Recipe
from dgxkit.sizing import Plan


class FakeSettings:
    gateway_url = "http://10.1.0.144:4000"


class FakeGateway:
    problem = None
    remote_problem = None
    published: dict = {}


class FakeSampler:
    latest = {"models": {"m": {"up": True, "was_up": True, "port": 8100}}}


class FakeStore:
    def get(self, name):
        return Recipe(name=name, repo="org/M", publish=True)


class FakeRunner:
    def status(self, **kw):
        return {"m": {"state": "running", "port": 8100, "engine": "flare", "meta": {"port": 8100}}}


class FakeServices:
    gateway_lock = asyncio.Lock()
    settings = FakeSettings()
    gateway = FakeGateway()
    sampler = FakeSampler()
    store = FakeStore()
    runner = FakeRunner()
    gateway_applied = None

    def log(self, *a, **kw):
        pass


def test_publishing_to_a_remote_gateway_names_this_node_as_the_engine_host(monkeypatch):
    """sync_remote must receive lan_ip() of the node that serves the model."""
    seen = {}

    def fake_sync_remote(url, key, published, engine_host, client=None):
        seen["url"] = url
        seen["host"] = engine_host
        seen["published"] = published
        return None

    monkeypatch.setattr(api_models, "gateway_key", lambda s: "key")
    monkeypatch.setattr(api_models, "lan_ip", lambda: "10.1.0.143")
    monkeypatch.setattr("dgxkit.gateway.sync_remote", fake_sync_remote)

    asyncio.run(api_models._sync_gateway(FakeServices(), {"m": 8100}))

    assert seen["published"] == {"m": 8100}
    assert seen["host"] == "10.1.0.143", \
        f"engine host must be the serving node, got {seen['host']}"
    assert seen["host"] != "10.1.0.144", "that is the gateway's host, not the model's"
