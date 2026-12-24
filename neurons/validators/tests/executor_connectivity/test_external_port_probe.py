import importlib.util
import json
from pathlib import Path


def _lambda_handler(monkeypatch):
    monkeypatch.setenv("PROBE_TOKEN", "secret")
    path = Path(__file__).parents[2] / "external_prober" / "handler.py"
    spec = importlib.util.spec_from_file_location("external_prober_handler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handler


def test_lambda_refuses_a_wrong_token_and_non_public_targets(monkeypatch):
    handler = _lambda_handler(monkeypatch)

    def call(auth, host):
        event = {"headers": {"Authorization": auth}, "body": json.dumps({"targets": [{"host": host, "port": 22}]})}
        return handler(event, None)["statusCode"]

    assert call("Bearer wrong", "8.8.8.8") == 401
    assert call("Bearer secret", "10.0.0.1") == 400
    assert call("Bearer secret", "169.254.169.254") == 400
    assert call("Bearer secret", "example.com") == 400
