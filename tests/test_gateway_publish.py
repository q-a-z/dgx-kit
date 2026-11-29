# Not proven here: no live LiteLLM and no HTTP; the fake client records the api_base that
# sync_remote would register, which is the value that went wrong on the two Sparks.
"""A model published to a gateway on another node must point at the node that serves it.

DGX-kit on gx10-2 publishes into the LiteLLM running on gx10-1 (10.1.0.144). When a
gateway_url is set, _sync_gateway left the engine host unset, so sync_remote fell back to the
gateway's own hostname and registered http://10.1.0.144:8100/v1 while the model ran on
10.1.0.143:8100. Requests then failed with "Connection error" from LiteLLM.
"""

from dgxkit.gateway import sync_remote


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self._payload = payload or {}
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class FakeClient:
    """Records what sync_remote registers, without touching a real gateway."""

    def __init__(self, existing=()):
        self.existing = list(existing)
        self.created = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers=None):
        return FakeResponse({"data": self.existing})

    def post(self, url, headers=None, json=None):
        if url.endswith("/model/new"):
            self.created.append(json)
        return FakeResponse()


def test_a_remote_gateway_gets_the_serving_node_not_its_own_host():
    """The api_base must be the node whose port serves the model."""
    client = FakeClient()
    problem = sync_remote("http://10.1.0.144:4000", "key", {"m": 8100}, "10.1.0.143", client=client)
    assert problem is None
    assert client.created, "nothing was registered"
    assert client.created[0]["litellm_params"]["api_base"] == "http://10.1.0.143:8100/v1"


def test_a_stale_api_base_is_replaced_when_the_engine_moved():
    """After the model moves to another node, the old entry is deleted and recreated."""
    stale = {"model_name": "m", "model_info": {"id": "dgxkit-m"},
             "litellm_params": {"api_base": "http://10.1.0.144:8100/v1"}}
    client = FakeClient(existing=[stale])
    posts = []
    client.post = lambda url, headers=None, json=None: (posts.append((url, json)), FakeResponse())[1]
    problem = sync_remote("http://10.1.0.144:4000", "key", {"m": 8100}, "10.1.0.143", client=client)
    assert problem is None
    deleted = [u for u, _ in posts if u.endswith("/model/delete")]
    created = [j for u, j in posts if u.endswith("/model/new")]
    assert deleted, "the entry naming the old node must be removed"
    assert created and created[0]["litellm_params"]["api_base"] == "http://10.1.0.143:8100/v1"
