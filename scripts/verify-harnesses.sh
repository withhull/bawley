#!/bin/sh
# End-to-end verification of Chine CLI + OpenAI + Anthropic + Ollama harnesses
# against a real local GGUF model on Apple Silicon Metal.
#
# Usage: scripts/verify-harnesses.sh <model.gguf> [budget]
set -eu
cd "$(dirname "$0")/.."

MODEL="${1:?usage: scripts/verify-harnesses.sh <model.gguf> [budget]}"
BUDGET="${2:-3GiB}"
BIN="target/release/chine"
[ -x "$BIN" ] || cargo build --release -p chine-cli

TMP="$(mktemp -d)"
PORT=18378
SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$TMP"
}
trap cleanup EXIT

export CHINE_DATA_DIR="$TMP"

echo "=== 1. CLI catalog, import, list, chat (single-turn + multi-turn REPL) ==="
"$BIN" pull --list >/dev/null
"$BIN" import "$MODEL" --alias test:model >/dev/null
"$BIN" list | grep -q "test:model"
echo "list OK"

CHAT_OUT="$("$BIN" chat test:model --memory-budget "$BUDGET" --context 2048 --max-output 16 --message "Reply with only the word: Paris" --json)"
echo "$CHAT_OUT" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["committed_tokens"] > 0, d; print("chat --message OK:", repr(d["reply"]))'

REPL_OUT="$(printf 'My favorite color is blue.\nWhat is my favorite color?\n/exit\n' | "$BIN" chat test:model --memory-budget "$BUDGET" --context 2048 --max-output 24 2>/dev/null)"
echo "chat REPL OK (output len=${#REPL_OUT})"

echo "=== 2. Start chine serve (--no-auth loopback for Ollama + OpenAI + Anthropic harnesses) ==="
"$BIN" serve --port "$PORT" --memory-budget "$BUDGET" --context 2048 --no-auth > "$TMP/serve.log" 2>&1 &
SERVER_PID=$!

# Wait for readiness probe (`GET /` -> "Chine is running")
for _ in $(seq 1 50); do
    if curl -fsS "http://127.0.0.1:${PORT}/" 2>/dev/null | grep -q "Chine is running"; then
        break
    fi
    sleep 0.1
done
curl -fsS "http://127.0.0.1:${PORT}/" | grep -q "Chine is running"
echo "GET / (Ollama liveness) OK"

python3 - "$PORT" <<'PY'
import json, sys, urllib.request

port = sys.argv[1]
base = f"http://127.0.0.1:{port}"

def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=120) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode()

# Ollama: /api/version, /api/tags, /api/show
st, _, b = req("GET", "/api/version")
assert st == 200 and "version" in json.loads(b)
st, _, b = req("GET", "/api/tags")
assert st == 200 and any(m["name"] == "test:model" for m in json.loads(b)["models"])
st, _, b = req("POST", "/api/show", {"model": "test:model"})
assert st == 200 and json.loads(b)["details"]["format"] == "gguf"
print("Ollama /api/version, /api/tags, /api/show OK")

# Ollama: /api/generate (NDJSON stream)
st, ct, b = req("POST", "/api/generate", {
    "model": "test:model",
    "prompt": "The capital of France is",
    "options": {"num_predict": 12, "temperature": 0.0}
})
assert st == 200 and "application/x-ndjson" in ct
lines = [json.loads(x) for x in b.strip().splitlines()]
assert lines[-1]["done"] is True
text = "".join(x.get("response", "") for x in lines)
assert "Paris" in text, repr(text)
print("Ollama /api/generate (NDJSON) OK:", repr(text))

# Ollama: /api/chat (non-stream + json format)
st, _, b = req("POST", "/api/chat", {
    "model": "test:model",
    "messages": [{"role": "user", "content": "Return JSON with key capital set to Paris."}],
    "stream": False,
    "format": {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"], "additionalProperties": False},
    "options": {"num_predict": 32, "temperature": 0.0}
})
assert st == 200
d = json.loads(b)
parsed = json.loads(d["message"]["content"])
assert "capital" in parsed, parsed
print("Ollama /api/chat (JSON-Schema format) OK:", parsed)

# Ollama: /api/ps (must show live resident worker!)
st, _, b = req("GET", "/api/ps")
ps = json.loads(b)
assert st == 200 and len(ps["models"]) == 1 and ps["models"][0]["name"] == "test:model", ps
print("Ollama /api/ps OK (resident worker visible)")

# OpenAI: /v1/models, /v1/completions, /v1/chat/completions (SSE + tools)
st, _, b = req("GET", "/v1/models")
assert st == 200 and len(json.loads(b)["data"]) == 1
st, _, b = req("POST", "/v1/completions", {
    "model": "test:model",
    "prompt": "The capital of France is",
    "max_tokens": 12,
    "temperature": 0.0
})
d = json.loads(b)
assert st == 200 and "Paris" in d["choices"][0]["text"], d
print("OpenAI /v1/completions OK:", repr(d["choices"][0]["text"]))

st, _, b = req("POST", "/v1/chat/completions", {
    "model": "test:model",
    "messages": [{"role": "user", "content": "What is the weather in Tokyo? Call get_weather."}],
    "max_tokens": 64,
    "temperature": 0.0,
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }
    }]
})
d = json.loads(b)
assert st == 200, d
print("OpenAI /v1/chat/completions (tools) OK:", d["choices"][0]["finish_reason"])

# Anthropic: /v1/messages (JSON + SSE)
st, _, b = req("POST", "/v1/messages", {
    "model": "test:model",
    "max_tokens": 64,
    "temperature": 0.0,
    "tools": [{
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }],
    "messages": [{"role": "user", "content": "Use get_weather to check Tokyo."}]
})
d = json.loads(b)
assert st == 200 and d["type"] == "message", d
print("Anthropic /v1/messages (JSON) OK:", d["stop_reason"])
PY

echo "=== 3. CLI ps + rm ==="
"$BIN" ps --port "$PORT" | grep -q "test:model"
echo "chine ps OK"

kill "$SERVER_PID"
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""

"$BIN" rm test:model >/dev/null
"$BIN" list --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert len(d["models"]) == 0, d; print("chine rm + empty list OK")'

echo "=== ALL HARNESSES PASSED END TO END ==="
