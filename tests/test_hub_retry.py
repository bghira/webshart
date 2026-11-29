from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from unittest.mock import Mock

import pytest

from webshart import retry_hub_read
from webshart import hub
from webshart.parquet import _Repository


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(hub, "time", Mock(sleep=waits.append))
    monkeypatch.setattr(hub.random, "uniform", lambda a, b: 1.0)
    return waits


@pytest.mark.parametrize("client_name", ["httpx", "httpx2"])
def test_cold_cache_reset_retries_pinned_download(sleeps, client_name):
    client = pytest.importorskip(client_name)
    errors = pytest.importorskip("huggingface_hub.errors")
    cache_miss = errors.LocalEntryNotFoundError("cold cache")
    cache_miss.__cause__ = client.ReadError("connection reset by peer")
    read = Mock(side_effect=[cache_miss, "cached file"])
    kwargs = {"revision": "a" * 40, "repo_type": "dataset"}
    assert (
        retry_hub_read(read, "owner/index", "shard.parquet", **kwargs) == "cached file"
    )
    assert read.call_args_list[0] == read.call_args_list[1]
    read.assert_called_with("owner/index", "shard.parquet", **kwargs)
    assert sleeps == [1]


@pytest.mark.parametrize("code", [401, 403, 404])
def test_permanent_hub_errors_propagate_immediately(sleeps, code):
    errors = pytest.importorskip("huggingface_hub.errors")
    error = errors.HfHubHTTPError(
        "read failed", response=Mock(status_code=code, headers={})
    )
    for failure in [
        error,
        errors.LocalEntryNotFoundError("local only"),
        ValueError("invalid index"),
    ]:
        read = Mock(side_effect=failure)
        with pytest.raises(type(failure)) as raised:
            retry_hub_read(read)
        assert raised.value is failure
        read.assert_called_once()
    assert sleeps == []


def test_exhaustion_preserves_final_error(sleeps):
    errors = [TimeoutError() for _ in range(6)]
    with pytest.raises(TimeoutError) as raised:
        retry_hub_read(Mock(side_effect=errors))
    assert raised.value is errors[-1]
    assert sleeps == [1, 2, 4, 8, 16]


def test_rate_limit_respects_server_delay(sleeps):
    errors = pytest.importorskip("huggingface_hub.errors")
    response = Mock(status_code=429, headers={"Retry-After": "12"})
    failure = errors.HfHubHTTPError("limited", response=response)
    assert retry_hub_read(Mock(side_effect=[failure, 123])) == 123
    response.headers["Retry-After"] = "60"
    with pytest.raises(errors.HfHubHTTPError):
        retry_hub_read(Mock(side_effect=failure))
    assert sleeps == [12]


def test_parquet_discovery_retries_lookup_and_truncated_manifest(sleeps, monkeypatch):
    sdk = pytest.importorskip("huggingface_hub")
    content = b'{"version": 1}'
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content[:4] if len(requests) == 1 else content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            sha = "b" * 40
            filename = "webshart-parquet.json"
            info = Mock(sha=sha, siblings=[Mock(rfilename=filename, size=len(content))])
            lookup = Mock(side_effect=[ConnectionResetError(), info])
            monkeypatch.setattr(sdk.HfApi, "dataset_info", lookup)
            repo = _Repository(
                "owner/index",
                None,
                sha,
                endpoint=f"http://127.0.0.1:{server.server_port}",
            )
            assert repo.read_json(filename) == {"version": 1}
            assert lookup.call_args_list[0] == lookup.call_args_list[1]
            assert requests == [f"/datasets/owner/index/resolve/{sha}/{filename}"] * 2
            assert sleeps == [1, 1]
        finally:
            server.shutdown()
            thread.join()
