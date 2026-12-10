import functools
import http.server
import importlib.util
import inspect
import json
import threading
import time

import pytest


@pytest.fixture(autouse=True)
def the_cpu_keeps_the_reference_linear_attention(monkeypatch):
    # Transformers sends every call to fla once it is installed, and fla's kernels run only on a GPU.
    if importlib.util.find_spec("fla") is None:
        return
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen

    used = qwen.torch_chunk_gated_delta_rule
    reference = inspect.unwrap(used)

    @functools.wraps(used)
    def by_device(query, *args, cu_seqlens=None, **kwargs):
        if query.is_cuda:
            return used(query, *args, cu_seqlens=cu_seqlens, **kwargs)
        assert cu_seqlens is None, "the reference code takes no packed sequences"
        return reference(query, *args, **kwargs)

    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", by_device)


@pytest.fixture
def judge_server():
    # The judge's vLLM server stood in for: it keeps each request and answers in OpenAI's shape.
    servers = []

    def serve(replies):
        asked = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                asked.append((self.path, self.headers["Content-Type"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                reply = replies.pop(0) if len(replies) > 1 else replies[0]
                if isinstance(reply, tuple):
                    time.sleep(reply[0])
                    reply = reply[1]
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
                self.send_response(500 if reply == "down" else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                asked.append(("GET", self.path))
                body = json.dumps({"at": self.path}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        servers.append(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{servers[-1].server_address[1]}", asked

    yield serve
    for server in servers:
        server.shutdown()
