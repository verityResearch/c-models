"""Runtime regressions for the local strict-C HTTP model server."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

# The production module intentionally switches to the repository root so its
# model imports and default paths match CLI behavior. Restore pytest's CWD after
# import so this test module does not leak that side effect into sibling tests.
_IMPORT_CWD = os.getcwd()
import serve_strict_c_model as server_module  # noqa: E402
os.chdir(_IMPORT_CWD)


@pytest.mark.parametrize(
    ("raw", "thought", "code"),
    (
        ("<think>proof</think>\nint f(void){return 1;}",
         "proof", "int f(void){return 1;}"),
        ("<thought>legacy</thought>\nint f(void){return 1;}",
         "legacy", "int f(void){return 1;}"),
        ("<think>unfinished", "unfinished", ""),
        ("<think>mismatch</thought>int f(void){return 1;}",
         "mismatch</thought>int f(void){return 1;}", ""),
    ),
)
def test_split_response_handles_both_schemas_and_fails_closed(
        raw, thought, code):
    assert server_module.split_response(raw) == {
        "thought": thought,
        "code": code,
    }


def test_split_response_preserves_tag_shaped_code_literal():
    raw = (
        "<think>proof</think>\n"
        'const char *tag = "</think>"; return tag[0];'
    )
    assert server_module.split_response(raw)["code"] == (
        'const char *tag = "</think>"; return tag[0];')


class _FakeModelServer:
    def __init__(self) -> None:
        self.tokenizer = type("FakeTokenizer", (), {"vocab_size": 64})()
        self.max_new_tokens_limit = 128
        self.max_instruction_bytes = server_module.MAX_INSTRUCTION_BYTES
        self.generate_calls = 0
        self.last_generate = None
        self.verify_calls = 0
        self.allowed_hosts = frozenset(
            {"127.0.0.1", "::1", "localhost"}
        )
        self.verify_token = "v" * server_module.MIN_VERIFY_TOKEN_BYTES

    def generate(self, instruction, **kwargs):
        self.generate_calls += 1
        self.last_generate = {"instruction": instruction, **kwargs}
        return {"instruction": instruction, "code": "int f(void){return 0;}"}

    def verify(self, code, testbench):
        self.verify_calls += 1
        return {"success": True}


@pytest.fixture
def http_server():
    fake = _FakeModelServer()

    class QuietHandler(server_module.Handler):
        srv = fake

        def log_message(self, fmt, *args):
            pass

    httpd = server_module.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    thread = threading.Thread(
        target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield httpd, fake
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _post_json(
        httpd,
        raw_body: str,
        path: str = "/generate",
        *,
        content_type: str = "application/json",
        extra_headers=None,
        include_verify_token: bool = True):
    connection = http.client.HTTPConnection(
        "127.0.0.1", httpd.server_address[1], timeout=5)
    try:
        headers = {"Content-Type": content_type}
        if path == "/verify" and include_verify_token:
            headers[server_module.VERIFY_TOKEN_HEADER] = (
                "v" * server_module.MIN_VERIFY_TOKEN_BYTES
            )
        headers.update(extra_headers or {})
        connection.request(
            "POST",
            path,
            body=raw_body.encode("utf-8"),
            headers=headers,
        )
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        return response.status, payload
    finally:
        connection.close()


def _post_with_declared_length(
        httpd, declared_length: str | None, raw_body: bytes = b""):
    """Send a POST without http.client normalizing Content-Length."""
    connection = http.client.HTTPConnection(
        "127.0.0.1", httpd.server_address[1], timeout=5)
    try:
        connection.putrequest(
            "POST", "/generate", skip_accept_encoding=True)
        connection.putheader("Content-Type", "application/json")
        if declared_length is not None:
            connection.putheader("Content-Length", declared_length)
        connection.endheaders()
        if raw_body:
            connection.send(raw_body)
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        return response.status, payload
    finally:
        connection.close()


@pytest.mark.parametrize("raw_body", ["[]", "null", "true", "1", '"text"'])
def test_generate_rejects_non_object_json_with_400(http_server, raw_body):
    httpd, fake = http_server

    status, payload = _post_json(httpd, raw_body)

    assert status == 400
    assert payload == {"error": "JSON request body must be an object"}
    assert fake.generate_calls == 0


def test_generate_rejects_deeply_nested_json_without_disconnect(http_server):
    httpd, fake = http_server
    depth = min(30_000, max(10_000, sys.getrecursionlimit() * 10))
    raw_body = "[" * depth + "0" + "]" * depth
    assert len(raw_body.encode("utf-8")) < server_module.MAX_REQUEST_BODY_BYTES

    status, payload = _post_json(httpd, raw_body)

    assert status == 400
    assert payload["error"].startswith("bad JSON:")
    assert fake.generate_calls == 0


def test_generate_rejects_huge_json_integer_without_disconnect(http_server):
    httpd, fake = http_server
    raw_body = '{"instruction":"valid","n":' + "9" * 5000 + "}"
    assert len(raw_body.encode("utf-8")) < server_module.MAX_REQUEST_BODY_BYTES

    status, payload = _post_json(httpd, raw_body)

    assert status == 400
    assert payload["error"].startswith("bad JSON:")
    assert fake.generate_calls == 0


def test_handler_has_bounded_socket_inactivity_timeout():
    assert server_module.Handler.timeout == 30.0


@pytest.mark.parametrize("path", ["/generate", "/verify"])
def test_stalled_request_body_times_out_without_execution(
        http_server, monkeypatch, path):
    httpd, fake = http_server
    monkeypatch.setattr(server_module.Handler, "timeout", 0.2)
    connection = http.client.HTTPConnection(
        "127.0.0.1", httpd.server_address[1], timeout=2)
    try:
        connection.putrequest("POST", path)
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", "100")
        if path == "/verify":
            connection.putheader(
                server_module.VERIFY_TOKEN_HEADER, fake.verify_token)
        connection.endheaders()
        connection.send(b'{"instruction":')
        response = connection.getresponse()
        assert response.status == 408
        assert json.loads(response.read()) == {"error": "request body timed out"}
    finally:
        connection.close()
    assert fake.generate_calls == fake.verify_calls == 0
    status, _ = _post_json(httpd, '{"instruction":"Implement int f(void)."}')
    assert status == 200


@pytest.mark.parametrize("prefix", [
    b"POST /generate",
    b"POST /generate HTTP/1.1\r\nHost: localhost\r\n",
])
def test_stalled_request_headers_close_the_connection(
        http_server, monkeypatch, prefix):
    httpd, fake = http_server
    monkeypatch.setattr(server_module.Handler, "timeout", 0.2)
    connection = http.client.HTTPConnection(
        "127.0.0.1", httpd.server_address[1], timeout=2)
    try:
        connection.connect()
        connection.send(prefix)
        assert connection.sock.recv(1) == b""
    finally:
        connection.close()
    assert fake.generate_calls == fake.verify_calls == 0


def test_request_timeout_does_not_limit_generation(http_server, monkeypatch):
    httpd, fake = http_server
    monkeypatch.setattr(server_module.Handler, "timeout", 0.2)
    generate = fake.generate

    def delayed_generate(*args, **kwargs):
        threading.Event().wait(0.4)
        return generate(*args, **kwargs)

    monkeypatch.setattr(fake, "generate", delayed_generate)
    status, payload = _post_json(httpd, '{"instruction":"Implement int f(void)."}')
    assert status == 200
    assert payload["code"] == "int f(void){return 0;}"
    assert fake.generate_calls == 1


def test_generate_still_accepts_json_object(http_server):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd, json.dumps({"instruction": "Implement int f_1(int seed)."}))

    assert status == 200
    assert payload["instruction"] == "Implement int f_1(int seed)."
    assert fake.generate_calls == 1


def test_post_rejects_missing_content_length_before_read(http_server):
    httpd, fake = http_server

    status, payload = _post_with_declared_length(httpd, None)

    assert status == 400
    assert payload == {"error": "missing Content-Length"}
    assert fake.generate_calls == 0


@pytest.mark.parametrize(
    ("declared_length", "error"),
    [
        ("not-a-number", "invalid Content-Length"),
        ("+1", "invalid Content-Length"),
        ("-1", "Content-Length must not be negative"),
        ("\xb2", "invalid Content-Length"),
    ],
)
def test_post_rejects_invalid_content_length_before_read(
        http_server, declared_length, error):
    httpd, fake = http_server

    status, payload = _post_with_declared_length(httpd, declared_length)

    assert status == 400
    assert payload == {"error": error}
    assert fake.generate_calls == 0


def test_post_rejects_oversize_content_length_before_read(http_server):
    httpd, fake = http_server

    status, payload = _post_with_declared_length(
        httpd, str(server_module.MAX_REQUEST_BODY_BYTES + 1))

    assert status == 413
    assert payload == {
        "error": "request body must not exceed server byte limit "
                 f"({server_module.MAX_REQUEST_BODY_BYTES})"
    }
    assert fake.generate_calls == 0


def test_post_rejects_thousands_of_content_length_digits_without_disconnect(
        http_server):
    httpd, fake = http_server

    status, payload = _post_with_declared_length(httpd, "9" * 5000)

    assert status == 413
    assert payload == {
        "error": "request body must not exceed server byte limit "
                 f"({server_module.MAX_REQUEST_BODY_BYTES})"
    }
    assert fake.generate_calls == 0


def test_post_rejects_actual_json_body_above_limit(http_server):
    httpd, fake = http_server
    raw_body = json.dumps({
        "instruction": "Implement int f_1(int seed).",
        "padding": "x" * server_module.MAX_REQUEST_BODY_BYTES,
    })

    status, payload = _post_json(httpd, raw_body)

    assert status == 413
    assert "request body must not exceed server byte limit" in payload["error"]
    assert fake.generate_calls == 0


def test_generate_rejects_instruction_above_utf8_byte_limit(http_server):
    httpd, fake = http_server
    instruction = "x" * (server_module.MAX_INSTRUCTION_BYTES + 1)

    status, payload = _post_json(
        httpd, json.dumps({"instruction": instruction}))

    assert status == 413
    assert payload == {
        "error": "'instruction' must not exceed server UTF-8 byte limit "
                 f"({server_module.MAX_INSTRUCTION_BYTES})"
    }
    assert fake.generate_calls == 0


def test_generate_counts_multibyte_instruction_as_utf8(http_server):
    httpd, fake = http_server
    instruction = "é" * (server_module.MAX_INSTRUCTION_BYTES // 2 + 1)

    status, payload = _post_json(
        httpd, json.dumps({"instruction": instruction}, ensure_ascii=False))

    assert status == 413
    assert "UTF-8 byte limit" in payload["error"]
    assert fake.generate_calls == 0


def test_generate_rejects_unpaired_unicode_surrogate_with_400(http_server):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd, r'{"instruction":"\ud800"}')

    assert status == 400
    assert payload == {
        "error": "'instruction' must contain valid Unicode text"}
    assert fake.generate_calls == 0


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("max_new_tokens", "bad", "'max_new_tokens' must be a positive integer"),
        ("max_new_tokens", True, "'max_new_tokens' must be a positive integer"),
        ("max_new_tokens", None, "'max_new_tokens' must be a positive integer"),
        ("max_new_tokens", 0, "'max_new_tokens' must be a positive integer"),
        ("max_new_tokens", -1, "'max_new_tokens' must be a positive integer"),
        ("max_new_tokens", 1.5, "'max_new_tokens' must be a positive integer"),
        (
            "temperature",
            "bad",
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            True,
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            None,
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            -0.1,
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            2.1,
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            float("nan"),
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            float("inf"),
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            float("-inf"),
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        (
            "temperature",
            10**1000,
            "'temperature' must be a finite number between 0.0 and 2.0",
        ),
        ("top_k", "bad", "'top_k' must be null or a positive integer"),
        ("top_k", True, "'top_k' must be null or a positive integer"),
        ("top_k", 0, "'top_k' must be null or a positive integer"),
        ("top_k", -1, "'top_k' must be null or a positive integer"),
        ("top_k", 1.5, "'top_k' must be null or a positive integer"),
    ],
)
def test_generate_rejects_invalid_options_with_400(
        http_server, field, value, error):
    httpd, fake = http_server
    request = {"instruction": "Implement int f_1(int seed).", field: value}

    status, payload = _post_json(httpd, json.dumps(request))

    assert status == 400
    assert payload == {"error": error}
    assert fake.generate_calls == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {"max_new_tokens": None, "temperature": 0.0, "top_k": None}),
        (
            {"max_new_tokens": 1},
            {"max_new_tokens": 1, "temperature": 0.0, "top_k": None},
        ),
        (
            {"temperature": 2},
            {"max_new_tokens": None, "temperature": 2.0, "top_k": None},
        ),
        (
            {"temperature": 0.7, "top_k": 8},
            {"max_new_tokens": None, "temperature": 0.7, "top_k": 8},
        ),
        (
            {"top_k": None},
            {"max_new_tokens": None, "temperature": 0.0, "top_k": None},
        ),
    ],
)
def test_generate_accepts_valid_options(http_server, options, expected):
    httpd, fake = http_server
    instruction = "Implement int f_1(int seed)."

    status, _payload = _post_json(
        httpd, json.dumps({"instruction": instruction, **options}))

    assert status == 200
    assert fake.last_generate == {"instruction": instruction, **expected}


def test_generate_rejects_top_k_above_model_vocabulary(http_server):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({
            "instruction": "Implement int f_1(int seed).",
            "temperature": 0.7,
            "top_k": fake.tokenizer.vocab_size + 1,
        }),
    )

    assert status == 400
    assert payload == {
        "error": "'top_k' must not exceed model vocabulary size (64)"}
    assert fake.generate_calls == 0


@pytest.mark.parametrize("max_new_tokens", [129, 10**1000])
def test_generate_rejects_budget_above_server_limit(
        http_server, max_new_tokens):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({
            "instruction": "Implement int f_1(int seed).",
            "max_new_tokens": max_new_tokens,
        }),
    )

    assert status == 400
    assert payload == {
        "error": "'max_new_tokens' must not exceed server limit (128)"}
    assert fake.generate_calls == 0


def test_generate_accepts_budget_at_server_limit(http_server):
    httpd, fake = http_server

    status, _payload = _post_json(
        httpd,
        json.dumps({
            "instruction": "Implement int f_1(int seed).",
            "max_new_tokens": fake.max_new_tokens_limit,
        }),
    )

    assert status == 200
    assert fake.last_generate["max_new_tokens"] == 128


@pytest.mark.parametrize("testbench", [None, [], 1, True, ""])
def test_verify_rejects_non_string_or_empty_testbench(http_server, testbench):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({"code": "int f(void){return 0;}", "testbench": testbench}),
        path="/verify",
    )

    assert status == 400
    assert payload == {"error": "missing 'testbench' (non-empty string)"}
    assert fake.verify_calls == 0


def test_verify_requires_nonce_before_parsing_or_execution(http_server):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({
            "code": "int f(void){return 0;}",
            "testbench": "int main(void){return 0;}",
        }),
        path="/verify",
        include_verify_token=False,
    )

    assert status == 403
    assert payload == {"error": "invalid verification token"}
    assert fake.verify_calls == 0


@pytest.mark.parametrize("token", ["wrong", "\xff" * 32])
def test_verify_rejects_wrong_nonce(http_server, token):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({
            "code": "int f(void){return 0;}",
            "testbench": "int main(void){return 0;}",
        }),
        path="/verify",
        extra_headers={server_module.VERIFY_TOKEN_HEADER: token},
    )

    assert status == 403
    assert payload == {"error": "invalid verification token"}
    assert fake.verify_calls == 0


def test_post_rejects_non_json_content_type_before_body(http_server):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        "{}",
        path="/verify",
        content_type="text/plain",
    )

    assert status == 415
    assert payload == {"error": "Content-Type must be application/json"}
    assert fake.verify_calls == 0


@pytest.mark.parametrize(
    ("headers", "message"),
    (
        ({"Host": "attacker.example"}, "request Host is not allowed"),
        (
            {"Origin": "http://attacker.example"},
            "request Origin is not allowed",
        ),
        (
            {"Origin": "http://127.0.0.1:1"},
            "request Origin is not allowed",
        ),
    ),
)
def test_post_rejects_dns_rebinding_and_cross_origin_requests(
        http_server, headers, message):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({"instruction": "Implement int f_1(int seed)."}),
        extra_headers=headers,
    )

    assert status == 403
    assert payload == {"error": message}
    assert fake.generate_calls == 0


def test_same_origin_json_request_is_accepted(http_server):
    httpd, fake = http_server
    port = httpd.server_address[1]

    status, _payload = _post_json(
        httpd,
        json.dumps({"instruction": "Implement int f_1(int seed)."}),
        extra_headers={"Origin": f"http://127.0.0.1:{port}"},
    )

    assert status == 200
    assert fake.generate_calls == 1


@pytest.mark.parametrize("origin", ["http://[", "http://[not-an-ip]"])
@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("POST", "/generate"), ("POST", "/verify"),
])
def test_malformed_origin_is_rejected_before_body_or_execution(
        http_server, origin, method, path):
    httpd, fake = http_server
    connection = http.client.HTTPConnection(
        "127.0.0.1", httpd.server_address[1], timeout=5)
    try:
        connection.request(method, path, body="not-json", headers={
            "Origin": origin,
            "Content-Type": "application/json",
            server_module.VERIFY_TOKEN_HEADER: fake.verify_token,
        })
        response = connection.getresponse()
        assert response.status == 403
        assert json.loads(response.read()) == {
            "error": "request Origin is not allowed"}
    finally:
        connection.close()
    assert fake.generate_calls == fake.verify_calls == 0
    status, _ = _post_json(
        httpd, json.dumps({"instruction": "Implement int f_1(int seed)."}))
    assert status == 200


@pytest.mark.parametrize("token", [
    "\xe9" * 32, "\u2603" * 32,
    "x" * 31 + "\n", "x" * 31 + "\t", "x" * 31 + "\x7f", "x" * 31 + " ",
])
def test_operator_verify_token_must_be_http_header_safe(token):
    with pytest.raises(SystemExit, match="printable ASCII"):
        server_module.resolve_verify_token(token)


@pytest.mark.parametrize("token", ["aB09_-!~" * 4, "x" * 512])
def test_operator_verify_token_accepts_header_safe_length_boundaries(token):
    assert server_module.resolve_verify_token(token) == token


@pytest.mark.parametrize("code", [None, [], 1, True])
def test_verify_rejects_non_string_code(http_server, code):
    httpd, fake = http_server

    status, payload = _post_json(
        httpd,
        json.dumps({"code": code, "testbench": "int main(void){return 0;}"}),
        path="/verify",
    )

    assert status == 400
    assert payload == {"error": "'code' must be a string"}
    assert fake.verify_calls == 0


@pytest.mark.parametrize("field", ["code", "testbench"])
def test_verify_rejects_unpaired_unicode_surrogate_with_400(
        http_server, field):
    httpd, fake = http_server
    request = {
        "code": "int f(void){return 0;}",
        "testbench": "int main(void){return 0;}",
    }
    request[field] = "\ud800"

    status, payload = _post_json(
        httpd, json.dumps(request), path="/verify")

    assert status == 400
    assert payload == {
        "error": f"'{field}' must contain valid Unicode text"}
    assert fake.verify_calls == 0


def test_model_server_rejects_head_mismatch_before_loading_weights(
        tmp_path, monkeypatch):
    monkeypatch.chdir(server_module.REPO_ROOT)
    checkpoint = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint)
    tokenizer = tmp_path / "tokenizer.json"
    from tokenizer import ReasoningTokenizer
    ReasoningTokenizer.train(
        iter(["int f(void){return 0;}"] * 40), vocab_size=512,
    ).save(str(tokenizer))
    import checkpoint_metadata
    checkpoint_metadata.save_metadata_sidecar(checkpoint, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 32,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "tokenizer_sha256": checkpoint_metadata.sha256_file(tokenizer),
    })
    args = argparse.Namespace(
        checkpoint=str(checkpoint),
        tokenizer=str(tokenizer),
        d_model=32,
        num_heads=8,
        n_layers=2,
        seq_len=32,
        use_moe=False,
        max_new_tokens=8,
        cpu=True,
    )

    with pytest.raises(SystemExit, match="disagrees"):
        server_module.ModelServer(args)


def test_model_server_rejects_default_budget_above_context_before_loading(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    args = argparse.Namespace(
        checkpoint=str(checkpoint),
        tokenizer=str(tmp_path / "tokenizer.json"),
        d_model=32,
        num_heads=4,
        n_layers=2,
        seq_len=32,
        use_moe=False,
        max_new_tokens=33,
        cpu=True,
    )

    with pytest.raises(SystemExit, match="exceeds the server generation limit"):
        server_module.ModelServer(args)


@pytest.mark.parametrize("force_cpu", [True, False])
@pytest.mark.parametrize("verifier_state", ["available", "missing", "broken", "real"])
def test_model_server_uses_one_immutable_bundle_across_live_swap(
        tmp_path, monkeypatch, force_cpu, verifier_state):
    import builtins
    from types import SimpleNamespace

    monkeypatch.chdir(server_module.REPO_ROOT)
    import checkpoint_metadata
    import main as trainer_module
    from main import TinyLanguageModel
    from tokenizer import ReasoningTokenizer
    monkeypatch.setenv("STRICT_C_SANDBOX", "off")

    device_selections = []

    def select_default_device():
        device_selections.append("automatic")
        if force_cpu:
            pytest.fail("--cpu must bypass automatic device selection at construction")
        return torch.device("cpu")

    monkeypatch.setattr(
        trainer_module, "_default_training_device", select_default_device)

    tokenizer = ReasoningTokenizer.train(
        iter(["int main(void){return 0;}"] * 40), vocab_size=512)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    checkpoint = tmp_path / "model.pt"
    replacement = tmp_path / "replacement.pt"

    torch.manual_seed(11)
    old_model = TinyLanguageModel(
        tokenizer.vocab_size,
        d_model=32,
        num_heads=4,
        n_layers=2,
        seq_len=64,
    )
    torch.manual_seed(29)
    new_model = TinyLanguageModel(
        tokenizer.vocab_size,
        d_model=32,
        num_heads=8,
        n_layers=2,
        seq_len=64,
    )
    assert {
        key: tuple(value.shape)
        for key, value in old_model.state_dict().items()
    } == {
        key: tuple(value.shape)
        for key, value in new_model.state_dict().items()
    }
    torch.save(old_model.state_dict(), checkpoint)
    torch.save(new_model.state_dict(), replacement)
    old_checkpoint_sha256 = checkpoint_metadata.sha256_file(checkpoint)
    common = {
        "d_model": 32,
        "n_layers": 2,
        "seq_len": 64,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "tokenizer_sha256": checkpoint_metadata.sha256_file(tokenizer_path),
    }
    checkpoint_metadata.save_metadata_sidecar(
        checkpoint, {**common, "num_heads": 4, "n_kv_heads": 4})
    checkpoint_metadata.save_metadata_sidecar(
        replacement, {**common, "num_heads": 8, "n_kv_heads": 8})

    real_resolve = checkpoint_metadata.resolve_checkpoint_architecture
    swapped = False

    def resolve_then_swap_live(path, requested, **kwargs):
        nonlocal swapped
        architecture = real_resolve(path, requested, **kwargs)
        if not swapped:
            os.replace(replacement, checkpoint)
            os.replace(
                checkpoint_metadata.training_state_path(replacement),
                checkpoint_metadata.training_state_path(checkpoint),
            )
            swapped = True
        return architecture

    monkeypatch.setattr(
        checkpoint_metadata,
        "resolve_checkpoint_architecture",
        resolve_then_swap_live,
    )
    args = argparse.Namespace(
        checkpoint=str(checkpoint),
        tokenizer=str(tokenizer_path),
        d_model=None,
        num_heads=None,
        n_layers=None,
        seq_len=None,
        use_moe=None,
        num_experts=None,
        moe_top_k=None,
        max_new_tokens=8,
        cpu=force_cpu,
    )

    real_import = builtins.__import__
    evaluation_imports = []
    verifier_imports = []
    container_modes = []
    fake_verifier = object()

    def build_verifier(*, container_mode):
        container_modes.append(container_mode)
        if verifier_state == "broken":
            raise RuntimeError("controlled verifier initialization failure")
        return fake_verifier

    def without_evaluation(name, *positional, **keywords):
        if name == "evaluate_model":
            evaluation_imports.append(name)
            raise ModuleNotFoundError("evaluation dependencies unavailable")
        if name == "src.verification.engine":
            verifier_imports.append(name)
            if verifier_state == "missing":
                raise ModuleNotFoundError("verification dependencies unavailable")
            if verifier_state == "real":
                return real_import(name, *positional, **keywords)
            return SimpleNamespace(VerificationEngine=build_verifier)
        return real_import(name, *positional, **keywords)

    monkeypatch.setattr(builtins, "__import__", without_evaluation)
    model_server = server_module.ModelServer(args)
    assert evaluation_imports == []
    assert verifier_imports == ["src.verification.engine"]
    assert container_modes == ([] if verifier_state in {"missing", "real"} else [True])
    assert sys.path[0] == os.path.join(server_module.REPO_ROOT, "gem_pipeline")
    if verifier_state == "real":
        assert model_server.verifier.container_mode is True
        engine = sys.modules[type(model_server.verifier).__module__]
        assert Path(engine.__file__).resolve() == (
            Path(server_module.REPO_ROOT) / "strict_c_pipeline/src/verification/engine.py")
        assert model_server.health()["verify_enabled"] is True
    elif verifier_state == "available":
        assert model_server.verifier is fake_verifier
        assert model_server.health()["verify_enabled"] is True
    else:
        assert model_server.verifier is None
        assert model_server.health()["verify_enabled"] is False
        assert model_server.verify("unused", "unused")["success"] is False
    generated = model_server.generate("int f(void)", max_new_tokens=1)
    assert isinstance(generated["code"], str)

    assert device_selections == ([] if force_cpu else ["automatic"])
    assert model_server.device == torch.device("cpu")
    assert swapped
    assert model_server.num_heads == 4
    assert model_server.health()["checkpoint_sha256"] == old_checkpoint_sha256
    assert checkpoint_metadata.sha256_file(checkpoint) != old_checkpoint_sha256
    assert torch.equal(
        model_server.model.state_dict()["embed.weight"],
        old_model.state_dict()["embed.weight"],
    )
    assert not torch.equal(
        model_server.model.state_dict()["embed.weight"],
        new_model.state_dict()["embed.weight"],
    )


def test_direct_model_server_generate_rejects_huge_budget():
    model_server = object.__new__(server_module.ModelServer)
    model_server.tokenizer = type("FakeTokenizer", (), {"vocab_size": 64})()
    model_server.default_max_new_tokens = 32
    model_server.max_new_tokens_limit = 128

    with pytest.raises(
            server_module.RequestValidationError, match="server limit"):
        model_server.generate(
            "Implement int f_1(int seed).", max_new_tokens=10**1000)


def test_checkpoint_loader_cold_import_avoids_evaluation_and_cwd(tmp_path):
    code = r'''
import builtins
import json
import pathlib
import sys
import types

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "gem_pipeline"))
foreign_main = types.ModuleType("main")
foreign_main.__file__ = str(root / "strict_c_pipeline" / "main.py")
sys.modules["main"] = foreign_main
real_import = builtins.__import__
blocked = {"evaluate_model", "external_strict_c_benchmark",
           "external_strict_c_outcome_release", "src", "aiohttp", "dotenv"}

def runtime_only(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise AssertionError(f"unexpected runtime dependency: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = runtime_only
import checkpoint_model_loader as loader
assert sys.modules["main"] is not foreign_main
assert pathlib.Path(sys.modules["main"].__file__).resolve() == root / "gem_pipeline/main.py"
assert sys.path[0] == str(root / "gem_pipeline")
assert callable(loader.load_eval_model_from_state)
assert not blocked.intersection(sys.modules)
paths = sorted({str(pathlib.Path(module.__file__).resolve().relative_to(root))
                for module in list(sys.modules.values())
                if getattr(module, "__file__", None)
                and pathlib.Path(module.__file__).resolve().is_relative_to(root)})
print(json.dumps(paths))
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, server_module.REPO_ROOT],
        cwd=tmp_path, text=True, capture_output=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "C_MODELS_DEVICE": "cpu"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    paths = json.loads(result.stdout)
    assert "gem_pipeline/checkpoint_model_loader.py" in paths
    assert not any(path.startswith("strict_c_pipeline/") for path in paths)


def test_direct_model_server_rejects_prompt_above_context_before_tensorizing():
    class OversizePromptTokenizer:
        vocab_size = 64

        @staticmethod
        def encode(_prompt):
            return [1] * 9

    model_server = object.__new__(server_module.ModelServer)
    model_server.tokenizer = OversizePromptTokenizer()
    model_server.default_max_new_tokens = 4
    model_server.max_new_tokens_limit = 8
    model_server.max_instruction_bytes = server_module.MAX_INSTRUCTION_BYTES
    model_server.seq_len = 8

    with pytest.raises(
            server_module.RequestTooLargeError,
            match=r"model context \(8 tokens\)"):
        model_server.generate("Implement int f_1(int seed).")


def test_direct_model_server_uses_native_reasoning_prompt_and_parser():
    prompts = []

    class NativeTokenizer:
        vocab_size = 64
        eos_id = 2
        has_native_think_tokens = True

        @staticmethod
        def encode(prompt):
            prompts.append(prompt)
            return [1, 3]

        @staticmethod
        def decode(_ids):
            return "proof</think>int f(void){return 1;}"

    class FakeModel:
        @staticmethod
        def generate(input_ids, **_kwargs):
            return torch.tensor(
                [input_ids[0].tolist() + [7, 2]], dtype=torch.long)

    model_server = object.__new__(server_module.ModelServer)
    model_server.tokenizer = NativeTokenizer()
    model_server.model = FakeModel()
    model_server.device = torch.device("cpu")
    model_server._lock = threading.Lock()
    model_server.default_max_new_tokens = 4
    model_server.max_new_tokens_limit = 8
    model_server.max_instruction_bytes = server_module.MAX_INSTRUCTION_BYTES
    model_server.seq_len = 16
    model_server.reasoning_format = "think-v1"

    result = model_server.generate("Implement int f_1(int seed).")

    assert prompts == ["Implement int f_1(int seed).\n<think>\n"]
    assert result["raw"].startswith("<think>\nproof</think>")
    assert result["code"] == "int f(void){return 1;}"


def test_generation_validation_accepts_instruction_at_utf8_byte_limit():
    instruction = "x" * server_module.MAX_INSTRUCTION_BYTES

    request = server_module.validate_generation_request(
        {"instruction": instruction})

    assert request["instruction"] == instruction


def test_server_architecture_defaults_to_checkpoint_metadata():
    args = server_module.build_parser().parse_args([])

    assert args.num_heads is None
    assert args.d_model is None
    assert args.n_layers is None
    assert args.seq_len is None
    assert args.use_moe is None


def test_wildcard_bind_requires_explicit_host_allowlist():
    with pytest.raises(SystemExit, match="requires at least one"):
        server_module.resolve_allowed_hosts("0.0.0.0")
    assert server_module.resolve_allowed_hosts(
        "0.0.0.0", ["modelbox.example"]
    ) == frozenset({"modelbox.example"})


def test_loopback_bind_accepts_only_canonical_loopback_aliases_by_default():
    assert server_module.resolve_allowed_hosts("127.0.0.1") == frozenset(
        {"127.0.0.1", "::1", "localhost"}
    )


@pytest.mark.parametrize("token", ["", "short", "x" * 513])
def test_operator_verify_token_must_be_strong_and_bounded(token):
    with pytest.raises(SystemExit, match="between 32 and 512"):
        server_module.resolve_verify_token(token)


@pytest.mark.parametrize("default_budget", [True, 0, -1])
def test_server_config_rejects_nonpositive_or_boolean_default(default_budget):
    with pytest.raises(SystemExit, match="positive integer"):
        server_module.validate_server_generation_config(3072, default_budget)


def test_server_config_enforces_absolute_budget_cap():
    assert server_module.validate_server_generation_config(8192, 4096) == 4096
    with pytest.raises(SystemExit, match=r"generation limit \(4096\)"):
        server_module.validate_server_generation_config(8192, 4097)


def test_parser_exposes_no_host_exec_verify_flag():
    """/verify is sandbox-only: the CLI must offer no host compile-and-run
    opt-in. Pins the M8/M9 remediation (D-20260712-01). The startup regression
    above also pins explicit container_mode=True on the retained engine."""
    parser = server_module.build_parser()
    args = parser.parse_args([])
    assert not hasattr(args, "allow_verify")
    with pytest.raises(SystemExit):
        parser.parse_args(["--allow-verify"])


@pytest.mark.parametrize("ending", ["return", "interrupt", "error", "print_error"])
def test_main_closes_listener_on_every_exit(monkeypatch, capsys, ending):
    import builtins
    from types import SimpleNamespace

    listeners = []
    real_server = server_module.ThreadingHTTPServer
    real_print = builtins.print

    class ControlledServer(real_server):
        def __init__(self, *args, **kwargs):
            assert server_module.Handler.srv is fake
            super().__init__(*args, **kwargs)
            listeners.append(self)

        def serve_forever(self):
            if ending == "interrupt":
                raise KeyboardInterrupt
            if ending == "error":
                raise RuntimeError("controlled serving failure")

        def shutdown(self):
            # No live serving loop exists in this controlled lifecycle fixture.
            pass

    def print_with_failure(*args, **kwargs):
        if ending == "print_error" and str(args[0]).startswith("Serving strict-C"):
            raise OSError("controlled startup output failure")
        return real_print(*args, **kwargs)

    fake = SimpleNamespace(
        verify_token="v" * 32,
        health=lambda: {"params": 1, "device": "cpu", "verify_enabled": False},
    )
    monkeypatch.setattr(server_module, "ModelServer", lambda _args: fake)
    monkeypatch.setattr(server_module, "ThreadingHTTPServer", ControlledServer)
    monkeypatch.setattr(server_module.Handler, "srv", None, raising=False)
    monkeypatch.setattr(sys, "argv", ["serve_strict_c_model.py", "--port", "0"])
    monkeypatch.setattr(builtins, "print", print_with_failure)
    try:
        if ending == "error":
            with pytest.raises(RuntimeError, match="controlled serving failure"):
                server_module.main()
        elif ending == "print_error":
            with pytest.raises(OSError, match="controlled startup output failure"):
                server_module.main()
        else:
            assert server_module.main() == 0
        assert len(listeners) == 1
        assert listeners[0].socket.fileno() == -1
        if ending != "print_error":
            assert f"http://127.0.0.1:{listeners[0].server_port}" in capsys.readouterr().out
    finally:
        for listener in listeners:
            listener.server_close()
