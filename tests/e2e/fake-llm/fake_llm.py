"""The language model address of the song writer tests: a relay to LiteLLM, and a model that answers without sections.

Below /relay, every request goes on unchanged to RELAY_URL, the LiteLLM of the
stack with qwen3:0.6b on Ollama, and its answer comes back unchanged. The song
writer tests measure the real model there: the thinking levels, the chosen
model, a song stopped at a small Max tokens, a read timeout shorter than the
song, the provider's refusal and its model list. Below /slow-models the relay
is the same, except that the model list answers after SLOW_MODELS_SECONDS, as
a slow provider does.

A small model does not leave out [STYLE] and [LYRICS] on demand. For that case
this server answers itself, below /v1, as an OpenAI-compatible model whose
answer has neither section. Below /empty/v1 the same model answers with empty
content and finish_reason "stop", as a reasoning model can, which the prompt
enhancement tests need. Both answer a streamed request (`"stream": true`) as
server-sent events, as the prompt enhancement asks for. Below /v1 a model
other than MODELS gets HTTP 400 «unknown model …»: LiteLLM's model refused
comes here, for the provider refusal of the prompt enhancement tests.

/v1/models and /empty/v1/models list MODELS for the key in FAKE_LLM_KEY only. Every completion
request, relayed or answered, is kept and served at /fake/requests, the figures
of every relayed answer at /fake/responses, and the number of model list
requests of /slow-models at /fake/listings; DELETE /fake/requests forgets all
three.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = os.environ["FAKE_LLM_KEY"]
RELAY_URL = os.environ["RELAY_URL"].rstrip("/")
RELAY = "/relay"
SLOW_MODELS = "/slow-models"
EMPTY = "/empty"
SLOW_MODELS_SECONDS = 5
# the real model on the CPU: a song with high thinking takes minutes
RELAY_TIMEOUT_SECONDS = 900
PORT = 8000
MODELS = ("chat", "chat-large")
WITHOUT_SECTIONS = "Here is a fast and loud death metal song about the death of God."

requests_seen = []
responses_seen = []
listings = []
lock = threading.Lock()


def streamed(body):
    """One completion of the chunks of a streamed answer: its message, finish_reason and usage."""
    content, thinking, finish_reason, usage = "", "", None, {}
    for line in body.decode("utf-8").splitlines():
        if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
            continue
        chunk = json.loads(line[6:])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            thinking += delta.get("reasoning_content") or delta.get("reasoning") or ""
            finish_reason = choice.get("finish_reason") or finish_reason
    return {"choices": [{"message": {"content": content, "reasoning_content": thinking}, "finish_reason": finish_reason}],
            "usage": usage}


def measured(answer):
    """What LiteLLM reported for one relayed completion: tokens, thinking and answer characters, finish_reason.

    LiteLLM reports no reasoning_tokens for Ollama, so the thinking shows as the
    characters of reasoning_content, of Ollama's OpenAI-compatible reasoning,
    or of an inline <think> block.
    """
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    thinking = message.get("reasoning_content") or message.get("reasoning") or ""
    if not thinking and "</think>" in content:
        thinking, content = content.split("</think>", 1)
        thinking = thinking.replace("<think>", "")
    usage = answer.get("usage") or {}
    return {
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "thinking_characters": len(thinking.strip()),
        "song_characters": len(content.strip()),
        "finish_reason": choice.get("finish_reason"),
    }


def completion(body, content):
    return {
        "id": "fake-completion",
        "object": "chat.completion",
        "model": body.get("model"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "completion_tokens_details": {"reasoning_tokens": 0}},
    }


def completion_events(body, content):
    """The same answer as server-sent events: the content, the finish_reason, [DONE]."""
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    events = [f"data: {json.dumps({'id': 'fake-completion', 'object': 'chat.completion.chunk', 'model': body.get('model'), **chunk})}"
              for chunk in chunks]
    return ("\n\n".join([*events, "data: [DONE]"]) + "\n\n").encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self.reply(401, {"error": {"message": "invalid key", "type": "authentication_error"}})
        return False

    def relay(self, prefix):
        """Pass the request on to LiteLLM and its answer back, keeping a completion request."""
        path = self.path[len(prefix):]
        if prefix == SLOW_MODELS and path.rstrip("/").endswith("/models"):
            with lock:
                listings.append(time.time())
            time.sleep(SLOW_MODELS_SECONDS)
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if self.command == "POST" else None
        if data and path.endswith("/chat/completions"):
            with lock:
                requests_seen.append(json.loads(data))
        headers = {name: self.headers[name] for name in ("Authorization", "Content-Type") if self.headers.get(name)}
        forwarded = urllib.request.Request(RELAY_URL + path, data=data, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(forwarded, timeout=RELAY_TIMEOUT_SECONDS) as answer:
                status, content_type, body = answer.status, answer.headers.get("Content-Type"), answer.read()
        except urllib.error.HTTPError as refusal:
            status, content_type, body = refusal.code, refusal.headers.get("Content-Type"), refusal.read()
        if data and path.endswith("/chat/completions") and status == 200:
            answer = streamed(body) if (content_type or "").startswith("text/event-stream") else json.loads(body)
            with lock:
                responses_seen.append(measured(answer))
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def relayed(self):
        """The relay prefix of the request, or None."""
        return next((prefix for prefix in (RELAY, SLOW_MODELS) if self.path.startswith(prefix + "/")), None)

    def do_GET(self):
        prefix = self.relayed()
        if prefix:
            self.relay(prefix)
        elif self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.path == "/fake/requests":
            with lock:
                self.reply(200, list(requests_seen))
        elif self.path == "/fake/responses":
            with lock:
                self.reply(200, list(responses_seen))
        elif self.path == "/fake/listings":
            with lock:
                self.reply(200, len(listings))
        elif self.path in ("/v1/models", EMPTY + "/v1/models"):
            if self.authorized():
                self.reply(200, {"object": "list", "data": [{"id": model, "object": "model"} for model in MODELS]})
        else:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})

    def do_DELETE(self):
        if self.path == "/fake/requests":
            with lock:
                requests_seen.clear()
                responses_seen.clear()
                listings.clear()
            self.reply(200, [])
        else:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        prefix = self.relayed()
        if prefix:
            self.relay(prefix)
            return
        answers = {"/v1/chat/completions": WITHOUT_SECTIONS, EMPTY + "/v1/chat/completions": ""}
        if self.path not in answers:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})
            return
        if not self.authorized():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with lock:
            requests_seen.append(body)
        if body.get("model") not in MODELS:
            self.reply(400, {"error": {"message": f"unknown model {body.get('model')}"}})
            return
        if not body.get("stream"):
            self.reply(200, completion(body, answers[self.path]))
            return
        events = completion_events(body, answers[self.path])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(events)))
        self.end_headers()
        self.wfile.write(events)

    def log_message(self, format, *args):
        print(f"[fake-llm] {self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
