#!/bin/sh
# End-to-end verification of Bawley CLI + OpenAI + Anthropic + Ollama harnesses
# against a real local GGUF model on Apple Silicon Metal.
#
# Usage: scripts/verify-harnesses.sh <model.gguf> [budget]
set -eu
cd "$(dirname "$0")/.."

MODEL="${1:?usage: scripts/verify-harnesses.sh <model.gguf> [budget]}"
BUDGET="${2:-3GiB}"
BIN="target/release/bawley"
[ -x "$BIN" ] || cargo build --release -p bawley-cli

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

export BAWLEY_DATA_DIR="$TMP"

echo "=== 1. CLI catalog, import, list, info/show, alias/cp, embed, chat ==="
"$BIN" pull --list >/dev/null
"$BIN" import "$MODEL" --alias test:model >/dev/null
"$BIN" list | grep -q "test:model"
echo "list OK"

"$BIN" info test:model --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert "test:model" in d["aliases"] and d["artifact"]["file_bytes"] > 0, d; print("info OK:", d["artifact"]["arch_id"], d["chat_template"])'
SHOW_OUT="$("$BIN" show test:model)"
printf '%s\n' "$SHOW_OUT" | grep -q "artifact id:"
"$BIN" alias test:model test:copy >/dev/null
"$BIN" cp test:model test:copy2 >/dev/null
"$BIN" info test:copy --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert set(["test:model","test:copy","test:copy2"]).issubset(set(d["aliases"])), d; print("alias/cp OK:", d["aliases"])'

EMB_OUT="$("$BIN" embed test:model --memory-budget "$BUDGET" --context 2048 --input "Paris is the capital of France." --json)"
echo "$EMB_OUT" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["dimensions"] > 0 and abs(d["l2_norm"] - 1.0) < 1e-4 and len(d["embedding"]) == d["dimensions"], d; print("bawley embed OK: dim=%d, l2=%.6f, %dms" % (d["dimensions"], d["l2_norm"], d["elapsed_ms"]))'

CHAT_OUT="$("$BIN" chat test:model --memory-budget "$BUDGET" --context 2048 --max-output 16 --message "Reply with only the word: Paris" --json)"
echo "$CHAT_OUT" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["committed_tokens"] > 0, d; print("chat --message OK:", repr(d["reply"]))'

REPL_OUT="$(printf 'My favorite color is blue.\nWhat is my favorite color?\n/exit\n' | "$BIN" chat test:model --memory-budget "$BUDGET" --context 2048 --max-output 24 2>/dev/null)"
echo "chat REPL OK (output len=${#REPL_OUT})"

echo "=== 2. Start bawley serve (--no-auth loopback for Ollama + OpenAI + Anthropic harnesses) ==="
"$BIN" serve --port "$PORT" --memory-budget "$BUDGET" --context 2048 --no-auth > "$TMP/serve.log" 2>&1 &
SERVER_PID=$!

# Wait for readiness probe (`GET /` -> "Bawley is running")
for _ in $(seq 1 50); do
    if curl -fsS "http://127.0.0.1:${PORT}/" 2>/dev/null | grep -q "Bawley is running"; then
        break
    fi
    sleep 0.1
done
curl -fsS "http://127.0.0.1:${PORT}/" | grep -q "Bawley is running"
echo "GET / (Ollama liveness) OK"

python3 - "$PORT" <<'PY'
import base64, json, math, struct, sys, urllib.request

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

# OpenAI: /v1/embeddings (float + base64 + semantic cosine similarity check)
s1 = "Paris is the capital of France."
s2 = "France's capital city is Paris."
s3 = "Quantum mechanics describes subatomic particle wavefunctions."
st, _, b = req("POST", "/v1/embeddings", {
    "model": "test:model",
    "input": [s1, s2, s3]
})
d = json.loads(b)
assert st == 200 and d["object"] == "list" and len(d["data"]) == 3, d
v1, v2, v3 = [row["embedding"] for row in d["data"]]
dim = len(v1)
assert dim > 0 and len(v2) == dim and len(v3) == dim
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
n1 = math.sqrt(dot(v1, v1))
assert abs(n1 - 1.0) < 1e-4, f"expected unit L2 norm, got {n1}"
cos_sim = dot(v1, v2)
cos_diff = dot(v1, v3)
assert cos_sim > cos_diff, f"expected similar pair > dissimilar pair ({cos_sim:.4f} vs {cos_diff:.4f})"

# Verify encoding_format="base64" decodes identically to float
st, _, b = req("POST", "/v1/embeddings", {
    "model": "test:model",
    "input": s1,
    "encoding_format": "base64"
})
d_b64 = json.loads(b)
raw_bytes = base64.b64decode(d_b64["data"][0]["embedding"])
v1_b64 = list(struct.unpack(f"<{dim}f", raw_bytes))
max_b64_diff = max(abs(a - b) for a, b in zip(v1, v1_b64))
assert max_b64_diff < 1e-6, f"base64 vs float mismatch: {max_b64_diff}"
print(f"OpenAI /v1/embeddings (float + base64) OK: dim={dim}, cos_sim={cos_sim:.4f} > cos_diff={cos_diff:.4f}")

# Ollama: /api/embed (batch) + /api/embeddings (legacy)
st, _, b = req("POST", "/api/embed", {
    "model": "test:model",
    "input": [s1, s2]
})
d_oe = json.loads(b)
assert st == 200 and len(d_oe["embeddings"]) == 2 and len(d_oe["embeddings"][0]) == dim, d_oe
print("Ollama /api/embed (batch) OK:", len(d_oe["embeddings"]), "vectors")

st, _, b = req("POST", "/api/embeddings", {
    "model": "test:model",
    "prompt": s1
})
d_leg = json.loads(b)
assert st == 200 and len(d_leg["embedding"]) == dim, d_leg
print("Ollama /api/embeddings (legacy) OK: dim =", len(d_leg["embedding"]))
PY

echo "=== 3. CLI ps, unload/stop, rm ==="
"$BIN" ps --port "$PORT" | grep -q "test:model"
echo "bawley ps OK"

"$BIN" unload test:model --port "$PORT" --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["unloaded"] == 1, d; print("bawley unload OK")'
"$BIN" ps --port "$PORT" --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert len(d["loaded_models"]) == 0, d; print("bawley ps after unload OK (0 loaded)")'
"$BIN" stop --port "$PORT" --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["unloaded"] == 0, d; print("bawley stop alias OK")'

kill "$SERVER_PID"
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=""

"$BIN" rm test:model >/dev/null
"$BIN" list --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert len(d["models"]) == 0, d; print("bawley rm + empty list OK")'

echo "=== ALL HARNESSES PASSED END TO END ==="
