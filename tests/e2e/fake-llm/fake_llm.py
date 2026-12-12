"""The language model address of the song writer tests: a relay to LiteLLM, and a model for what LiteLLM cannot produce.

Below /relay, every request goes on unchanged to RELAY_URL, the LiteLLM of the
stack with qwen3:0.6b on Ollama, and its answer comes back unchanged. The song
writer tests measure the real model there: the thinking levels, the chosen
model, the provider's refusal and its model list.

A real model cannot be made to stop at a given token count, to leave out
[STYLE] and [LYRICS], or to take longer than a read timeout on demand. For these
cases this server answers itself, below /v1, as an OpenAI-compatible model that
reasons before it answers: the reasoning takes the tokens of REASONING_TOKENS
for the reasoning_effort of the request (none when the field is missing, the
model's own default), the song takes ANSWER_TOKENS on top. A request whose
max_tokens ends before the song is complete ends with finish_reason "length"
and the part of the answer that fit. A description with NO-SECTIONS gets an
answer without [STYLE] and [LYRICS], one with SLOW waits SLOW_SECONDS before it
answers.

/v1/models lists MODELS for the key in FAKE_LLM_KEY only. Every completion
request, relayed or answered, is kept and served at /fake/requests, and the
figures of every relayed answer at /fake/responses; DELETE /fake/requests
forgets both.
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
# the real model on the CPU: a song with high thinking takes minutes
RELAY_TIMEOUT_SECONDS = 900
PORT = 8000
MODELS = ("chat", "chat-large")
# the reasoning of the measured model at its default effort: about 2100
# characters, which ended the 1024 tokens of upstream's request
REASONING_TOKENS = {None: 1500, "none": 0, "minimal": 200, "low": 400, "medium": 1500, "high": 4000}
ANSWER_TOKENS = 800
SLOW_SECONDS = 6
SONG = (
    "[STYLE]\nDeath metal, blast beats, down-tuned guitars, guttural growls, fast and loud.\n"
    "[LYRICS]\n[Verse]\nThe old gods fall in silent halls\n[Chorus]\nGod is dead and we remain\n"
)
PARTIAL = "[STYLE]\nDeath metal, blast beats, down-tu"
WITHOUT_SECTIONS = "Here is a fast and loud death metal song about the death of God."

requests_seen = []
responses_seen = []
lock = threading.Lock()


def measured(answer):
    """What LiteLLM reported for one relayed completion: tokens, thinking and song characters, finish_reason.

    LiteLLM reports no reasoning_tokens for Ollama, so the thinking shows as the
    characters of reasoning_content (or of an inline <think> block).
    """
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    thinking = message.get("reasoning_content") or ""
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


def completion(body):
    messages = body.get("messages") or []
    prompt = messages[-1].get("content", "") if messages else ""
    if isinstance(prompt, list):
        prompt = " ".join(part.get("text", "") for part in prompt if isinstance(part, dict))
    if "SLOW" in prompt:
        time.sleep(SLOW_SECONDS)
    limit = int(body.get("max_tokens") or 4096)
    reasoning = REASONING_TOKENS.get(body.get("reasoning_effort"), REASONING_TOKENS[None])
    if "NO-SECTIONS" in prompt:
        content, used_reasoning, finish = WITHOUT_SECTIONS, min(reasoning, limit), "stop"
        completion_tokens = used_reasoning + 40
    elif limit <= reasoning:
        content, used_reasoning, finish, completion_tokens = "", limit, "length", limit
    elif limit < reasoning + ANSWER_TOKENS:
        content, used_reasoning, finish, completion_tokens = PARTIAL, reasoning, "length", limit
    else:
        content, used_reasoning, finish = SONG, reasoning, "stop"
        completion_tokens = reasoning + ANSWER_TOKENS
    message = {"role": "assistant", "content": content}
    if used_reasoning:
        message["reasoning_content"] = "Thinking about the song. " * max(1, used_reasoning // 6)
    return {
        "id": "fake-completion",
        "object": "chat.completion",
        "model": body.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": completion_tokens,
            "total_tokens": 100 + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": used_reasoning},
        },
    }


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

    def relay(self):
        """Pass the request on to LiteLLM and its answer back, keeping a completion request."""
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if self.command == "POST" else None
        if data and self.path.endswith("/chat/completions"):
            with lock:
                requests_seen.append(json.loads(data))
        headers = {name: self.headers[name] for name in ("Authorization", "Content-Type") if self.headers.get(name)}
        forwarded = urllib.request.Request(RELAY_URL + self.path[len(RELAY):], data=data, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(forwarded, timeout=RELAY_TIMEOUT_SECONDS) as answer:
                status, content_type, body = answer.status, answer.headers.get("Content-Type"), answer.read()
        except urllib.error.HTTPError as refusal:
            status, content_type, body = refusal.code, refusal.headers.get("Content-Type"), refusal.read()
        if data and self.path.endswith("/chat/completions") and status == 200:
            with lock:
                responses_seen.append(measured(json.loads(body)))
        self.send_response(status)
        self.send_header("Content-Type", content_type or "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith(RELAY + "/"):
            self.relay()
        elif self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.path == "/fake/requests":
            with lock:
                self.reply(200, list(requests_seen))
        elif self.path == "/fake/responses":
            with lock:
                self.reply(200, list(responses_seen))
        elif self.path == "/v1/models":
            if self.authorized():
                self.reply(200, {"object": "list", "data": [{"id": model, "object": "model"} for model in MODELS]})
        else:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})

    def do_DELETE(self):
        if self.path == "/fake/requests":
            with lock:
                requests_seen.clear()
                responses_seen.clear()
            self.reply(200, [])
        else:
            self.reply(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        if self.path.startswith(RELAY + "/"):
            self.relay()
            return
        if self.path != "/v1/chat/completions":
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
        self.reply(200, completion(body))

    def log_message(self, format, *args):
        print(f"[fake-llm] {self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
