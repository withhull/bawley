//! End-to-end CLI tests: the full path from doctor through serve.
//!
//! These tests run the real `bawley` binary (including the isolated worker
//! process path) against a synthetic fixture and a temporary data directory.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use bawley_manifest::adapter::AdapterRegistry;
use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_bawley")
}

struct TestEnv {
    _dir: tempfile::TempDir,
    data_dir: PathBuf,
    fixture: PathBuf,
}

impl TestEnv {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("store");
        let fixture = dir.path().join("tiny-qwen3.gguf");
        write_synthetic(&fixture, &SyntheticConfig::tiny_qwen3()).unwrap();
        Self {
            _dir: dir,
            data_dir,
            fixture,
        }
    }

    fn run(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(bin())
            .args(args)
            .env("BAWLEY_DATA_DIR", &self.data_dir)
            .output()
            .expect("spawn bawley");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        )
    }

    fn run_ok(&self, args: &[&str]) -> String {
        let (code, stdout, stderr) = self.run(args);
        assert_eq!(
            code, 0,
            "command {args:?} failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        stdout
    }
}

#[test]
fn doctor_reports_the_real_machine_and_never_guesses() {
    let env = TestEnv::new();
    let out = env.run_ok(&["doctor", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("doctor json");
    assert!(v["chip"].as_str().unwrap().contains("Apple"), "chip: {v}");
    assert!(v["memory_bytes"].as_u64().unwrap() > 0);
    assert_eq!(v["kernels"].as_array().unwrap().len(), 9);
    let statuses: Vec<&str> = v["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k["status"].as_str().unwrap())
        .collect();
    assert!(
        statuses
            .iter()
            .all(|s| *s == "specified" || *s == "implemented"),
        "kernel statuses are specified/implemented only"
    );
    let k01 = v["kernels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["id"] == "K01")
        .expect("K01 present in the registry");
    assert_eq!(
        k01["status"], "implemented",
        "K01's first increment has landed"
    );
    // Human output too.
    let out = env.run_ok(&["doctor"]);
    assert!(out.contains("no certified execution engine"), "{out}");
}

#[test]
fn inspect_import_plan_run_bench_flow() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();

    // inspect --json carries identity hashes and tensor stats.
    let out = env.run_ok(&["inspect", &fixture, "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("inspect json");
    assert_eq!(v["format"], "gguf");
    assert_eq!(v["architecture"], "qwen3");
    assert_eq!(v["tensor_stats"]["total_tensors"], 25);
    assert!(v["identity_hash"].as_str().unwrap().len() == 64);

    // import with alias.
    let out = env.run_ok(&["import", &fixture, "--alias", "local-model", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("import json");
    let artifact_id = v["artifact"]["artifact_id"].as_str().unwrap().to_string();
    assert_eq!(artifact_id.len(), 64);

    // Re-import is idempotent.
    let out = env.run_ok(&["import", &fixture, "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("import json");
    assert_eq!(v["already_present"], true);

    // cache list shows it.
    let out = env.run_ok(&["cache", "list"]);
    assert!(out.contains("local-model"), "{out}");
    assert!(out.contains(&artifact_id[..12]), "{out}");

    // plan --json: resident, estimated, honest engine availability.
    let out = env.run_ok(&["plan", "local-model", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("plan json");
    assert_eq!(v["mode"], "resident");
    assert_eq!(v["confidence"], "estimated");
    assert_eq!(v["engine"]["availability"], "reference_test_only");
    assert!(v["assumptions"].as_array().unwrap().len() >= 5);

    // Synthetic reference-test engine without the gate must refuse with a typed error.
    let (code, _, stderr) = env.run(&[
        "run",
        "local-model",
        "--engine",
        "reference-test",
        "--prompt",
        "hi",
        "--max-output",
        "4",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("UNAVAILABLE"), "{stderr}");
    assert!(stderr.contains("--allow-test-engine"), "{stderr}");

    // run with the gate: isolated worker path, synthetic tokens stream out.
    let out = env.run_ok(&[
        "run",
        "local-model",
        "--prompt",
        "hi",
        "--max-output",
        "5",
        "--allow-test-engine",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("run json");
    assert_eq!(v["reason"], "length");
    assert_eq!(v["committed_tokens"], 5);
    assert_eq!(v["synthetic_output"], true);

    // pack is idempotent and verified.
    let out = env.run_ok(&["pack", "local-model", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("pack json");
    assert!(v["packed"]["segments"].as_u64().unwrap() >= 1);
    let out = env.run_ok(&["pack", "local-model", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("pack json");
    assert_eq!(v["already_packed"], true);

    // bench writes a machine-readable record with honest caveats.
    let out = env.run_ok(&[
        "bench",
        "local-model",
        "--input",
        "32",
        "--output",
        "8",
        "--repetitions",
        "1",
        "--allow-test-engine",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("bench json");
    assert_eq!(v["engine"]["certified"], false);
    assert_eq!(v["performance_class"], "interactive");
    let caveats = v["caveats"].as_array().unwrap();
    assert!(caveats
        .iter()
        .any(|c| c.as_str().unwrap().contains("synthetic")));
    assert!(v["samples"].as_array().unwrap().len() == 1);
}

#[test]
fn rejected_plan_surfaces_as_typed_error() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);
    // Budget far below minimum live state: typed rejection with next action.
    let (code, stdout, stderr) = env.run(&[
        "run",
        "m",
        "--prompt",
        "x",
        "--memory-budget",
        "300MiB",
        "--allow-test-engine",
    ]);
    assert_eq!(code, 1, "stdout: {stdout}\nstderr: {stderr}");
    assert!(
        stderr.contains("CONTEXT_EXCEEDS_BUDGET") || stderr.contains("INVALID_PLAN"),
        "{stderr}"
    );
    // The plan command still shows the rejected plan document rather than failing.
    let out = env.run_ok(&["plan", "m", "--memory-budget", "300MiB", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["mode"], "rejected");
    assert!(v["rejection"]["code"].as_str().is_some());
}

#[test]
fn context_beyond_advertised_is_rejected() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);
    let (code, _, stderr) = env.run(&[
        "run",
        "m",
        "--prompt",
        "x",
        "--context",
        "8192",
        "--allow-test-engine",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("CONTEXT_EXCEEDS_BUDGET"), "{stderr}");
}

#[test]
fn cache_prune_dry_run_reports_without_deleting() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);
    let out = env.run_ok(&["cache", "prune", "--dry-run", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["dry_run"], true);
    // Artifact payload must still exist afterwards.
    let out = env.run_ok(&["cache", "list"]);
    assert!(out.contains("m "));
}

#[test]
fn serve_end_to_end_with_auth_and_streaming() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "local-model"]);

    let mut child = Command::new(bin())
        .args(["serve", "--port", "0", "--allow-test-engine"])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve");

    // Read the startup line to learn the bound port.
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut addr_line = String::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut addr = None;
    while std::time::Instant::now() < deadline {
        addr_line.clear();
        if reader.read_line(&mut addr_line).unwrap_or(0) == 0 {
            break;
        }
        if let Some(rest) = addr_line
            .trim()
            .strip_prefix("bawley serve: listening on http://")
        {
            addr = Some(rest.to_string());
            break;
        }
    }
    let addr = addr.expect("serve should print its bound address");
    // Drain remaining stdout lines in a thread so the pipe never blocks.
    std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = reader.read_to_string(&mut sink);
    });

    let token = std::fs::read_to_string(env.data_dir.join("control/api-token")).unwrap();
    let token = token.trim();

    // healthz needs no auth.
    let resp = http_request(
        &addr,
        "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        None,
    );
    assert!(resp.contains("200"), "{resp}");

    // Unauthorized.
    let resp = http_request(
        &addr,
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        None,
    );
    assert!(resp.contains("401"), "{resp}");

    // Models list.
    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    let resp = http_request(&addr, &req, None);
    assert!(resp.contains("local-model"), "{resp}");

    // Non-streaming completion.
    let body = serde_json::json!({
        "model": "local-model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let resp = http_request(&addr, &req, None);
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("[ref:"), "{resp}");

    // Streaming completion.
    let body = serde_json::json!({
        "model": "local-model",
        "messages": [{"role": "user", "content": "stream"}],
        "max_tokens": 3,
        "stream": true
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let resp = http_request(&addr, &req, None);
    assert!(resp.contains("text/event-stream"), "{resp}");
    assert!(resp.contains("data: [DONE]"), "{resp}");

    // Control status.
    let req = format!(
        "GET /control/status HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    let resp = http_request(&addr, &req, None);
    assert!(resp.contains("\"governor\""), "{resp}");
    assert!(resp.contains("\"queue_capacity\""), "{resp}");

    // Stop the server.
    let _ = child.kill();
    let _ = child.wait();
}

fn http_request(addr: &str, request: &str, _unused: Option<()>) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut out = String::new();
    let _ = stream.read_to_string(&mut out);
    out
}

/// Gate B end-to-end through the real API and the isolated BawleyCore worker:
/// identical requests reuse one loaded model, sampling settings reach the
/// worker, stop sequences never leak, and usage accounts for the actual
/// prompt tokens.
#[test]
fn gate_b_chat_semantics_through_the_real_worker() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "local-model"]);

    let mut child = Command::new(bin())
        .args(["serve", "--port", "0", "--engine", "bawleycore"])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve");

    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut addr_line = String::new();
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let mut addr = None;
    while std::time::Instant::now() < deadline {
        addr_line.clear();
        if reader.read_line(&mut addr_line).unwrap_or(0) == 0 {
            break;
        }
        if let Some(rest) = addr_line
            .trim()
            .strip_prefix("bawley serve: listening on http://")
        {
            addr = Some(rest.to_string());
            break;
        }
    }
    let addr = addr.expect("serve should print its bound address");
    std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = reader.read_to_string(&mut sink);
    });

    let token = std::fs::read_to_string(env.data_dir.join("control/api-token")).unwrap();
    let token = token.trim().to_string();

    let chat = |body: &serde_json::Value| -> serde_json::Value {
        let body = body.to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = http_request(&addr, &req, None);
        let payload = resp
            .split("\r\n\r\n")
            .nth(1)
            .unwrap_or_else(|| panic!("no body: {resp}"));
        serde_json::from_str(payload).unwrap_or_else(|e| panic!("not JSON ({e}): {resp}"))
    };
    let status = || -> serde_json::Value {
        let req = format!(
            "GET /control/status HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
        );
        let resp = http_request(&addr, &req, None);
        let payload = resp.split("\r\n\r\n").nth(1).expect("status body");
        serde_json::from_str(payload).expect("status JSON")
    };

    let messages = serde_json::json!([
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "say something"}
    ]);

    // Greedy requests are deterministic; ten equivalent sequential
    // requests must reuse one loaded model (worker_generation stays 1) and
    // must not inherit session state (identical visible output).
    let greedy_body = serde_json::json!({
        "model": "local-model",
        "messages": messages,
        "max_tokens": 6,
    });
    let first = chat(&greedy_body);
    assert!(
        !first["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "{first}"
    );
    assert_eq!(first["choices"][0]["finish_reason"], "length");
    let prompt_tokens = first["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        prompt_tokens > 0,
        "usage must count the real prompt: {first}"
    );
    assert_eq!(first["usage"]["completion_tokens"], 6);
    assert_eq!(
        first["usage"]["total_tokens"].as_u64().unwrap(),
        prompt_tokens + 6
    );
    let first_text = first["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    for i in 0..9 {
        let again = chat(&greedy_body);
        assert_eq!(
            again["choices"][0]["message"]["content"].as_str().unwrap(),
            first_text,
            "request {i} must not inherit session state"
        );
    }
    let s = status();
    assert_eq!(
        s["worker_generation"], 1,
        "equivalent requests must reuse the loaded model: {s}"
    );
    let pid = s["worker_pid"].as_u64().expect("worker pid");
    assert!(pid > 0, "{s}");

    // Sampling: the requested transforms and seed reach the worker.
    let sampled = |seed: u64, top_p: Option<f64>| -> serde_json::Value {
        let mut body = serde_json::json!({
            "model": "local-model",
            "messages": messages,
            "max_tokens": 12,
            "temperature": 1.0,
            "seed": seed,
        });
        if let Some(p) = top_p {
            body["top_p"] = serde_json::json!(p);
        }
        chat(&body)
    };
    let a = sampled(11, Some(0.9));
    let b = sampled(11, Some(0.9));
    assert_eq!(
        a["choices"][0]["message"]["content"],
        b["choices"][0]["message"]["content"]
    );
    assert_eq!(a["bawley"]["sampling"]["greedy"], false);
    let c = sampled(12, None);
    assert_ne!(
        a["choices"][0]["message"]["content"], c["choices"][0]["message"]["content"],
        "different seeds must sample different continuations"
    );

    // Stop handling: a stop sequence that completes mid-stream is trimmed
    // from visible output and reported as finish_reason "stop".
    let long = chat(&serde_json::json!({
        "model": "local-model",
        "messages": messages,
        "max_tokens": 8,
    }));
    let base = long["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        base.chars().count() >= 3,
        "fixture text too short: {base:?}"
    );
    let stop: String = base
        .chars()
        .rev()
        .take(3)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let stopped = chat(&serde_json::json!({
        "model": "local-model",
        "messages": messages,
        "max_tokens": 8,
        "stop": [stop.clone()],
    }));
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    let visible = stopped["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert!(base.starts_with(visible), "{visible:?} vs {base:?}");
    assert!(!visible.contains(&stop), "stop marker leaked: {visible:?}");
    let completion_tokens = stopped["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(completion_tokens <= 8, "{stopped}");
    assert!(
        stopped["bawley"]["generated_tokens"].as_u64().unwrap() >= completion_tokens,
        "{stopped}"
    );

    // The worker persisted across every request above.
    let s = status();
    assert_eq!(s["worker_generation"], 1, "{s}");
    assert_eq!(s["worker_pid"].as_u64().unwrap(), pid);

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn import_of_missing_file_is_a_clean_typed_error() {
    let env = TestEnv::new();
    let missing = env._dir.path().join("nope.gguf");
    let (code, _, stderr) = env.run(&["import", missing.to_str().unwrap()]);
    assert_eq!(code, 1);
    assert!(stderr.contains("INVALID_REQUEST"), "{stderr}");
    assert!(stderr.contains("next:"), "{stderr}");
}

#[test]
fn corrupt_artifact_is_rejected_before_publish() {
    let env = TestEnv::new();
    let path = env._dir.path().join("corrupt.gguf");
    let mut bytes = std::fs::read(&env.fixture).unwrap();
    bytes[100] ^= 0xff; // metadata corruption
    std::fs::write(&path, &bytes).unwrap();
    let (code, _, stderr) = env.run(&["import", path.to_str().unwrap()]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("INVALID_ARTIFACT") || stderr.contains("INTEGRITY_FAILURE"),
        "{stderr}"
    );
    // Nothing published.
    let out = env.run_ok(&["cache", "list", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["artifacts"].as_array().unwrap().len(), 0);
}

#[test]
fn corrupted_store_payload_is_refused_before_execution() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    let out = env.run_ok(&["import", &fixture, "--alias", "m", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let id = v["artifact"]["artifact_id"].as_str().unwrap().to_string();
    let payload = env
        .data_dir
        .join("artifacts")
        .join(&id[..16])
        .join("model.bin");
    // Flip one byte deep inside the weight payload (past header + index).
    let mut bytes = std::fs::read(&payload).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    std::fs::write(&payload, &bytes).unwrap();

    let (code, _, stderr) = env.run(&[
        "run",
        "m",
        "--prompt",
        "x",
        "--engine",
        "bawleycore",
        "--max-output",
        "2",
    ]);
    assert_eq!(code, 1, "drifted payload must not execute");
    assert!(
        stderr.contains("INTEGRITY_FAILURE") && stderr.contains("content digest"),
        "expected content-digest refusal: {stderr}"
    );
}

#[test]
fn truncated_payload_is_refused_by_the_isolated_worker() {
    // Truncation must be caught by the size check on the very file object
    // the worker opens for execution — never mapped or executed.
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    let out = env.run_ok(&["import", &fixture, "--alias", "m", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let id = v["artifact"]["artifact_id"].as_str().unwrap().to_string();
    let payload = env
        .data_dir
        .join("artifacts")
        .join(&id[..16])
        .join("model.bin");
    let len = std::fs::metadata(&payload).unwrap().len();
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&payload)
        .unwrap();
    f.set_len(len - 1).unwrap();

    let (code, _, stderr) = env.run(&[
        "run",
        "m",
        "--prompt",
        "x",
        "--engine",
        "bawleycore",
        "--max-output",
        "2",
    ]);
    assert_eq!(code, 1, "truncated payload must not execute");
    // Refused by the typed gates (artifact inspection or the identity/digest
    // check), with a next action — never executed and never a panic.
    assert!(
        stderr.contains("INTEGRITY_FAILURE") || stderr.contains("INVALID_ARTIFACT"),
        "expected a typed integrity refusal for the truncated file: {stderr}"
    );
    assert!(
        stderr.contains("next:"),
        "typed errors carry an action: {stderr}"
    );
}

#[test]
fn replaced_payload_is_refused_by_the_isolated_worker() {
    // Replacing the payload path with different bytes (rename) must be
    // refused: the recorded identity no longer matches what opens.
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    let out = env.run_ok(&["import", &fixture, "--alias", "m", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let id = v["artifact"]["artifact_id"].as_str().unwrap().to_string();
    let payload = env
        .data_dir
        .join("artifacts")
        .join(&id[..16])
        .join("model.bin");
    let len = std::fs::metadata(&payload).unwrap().len();
    let impostor = env._dir.path().join("impostor.bin");
    std::fs::write(&impostor, vec![0u8; len as usize]).unwrap();
    std::fs::rename(&impostor, &payload).unwrap();

    let (code, _, stderr) = env.run(&[
        "run",
        "m",
        "--prompt",
        "x",
        "--engine",
        "bawleycore",
        "--max-output",
        "2",
    ]);
    assert_eq!(code, 1, "replaced payload must not execute");
    assert!(
        stderr.contains("INTEGRITY_FAILURE") || stderr.contains("INVALID_ARTIFACT"),
        "expected a typed integrity refusal for the replaced file: {stderr}"
    );
    assert!(
        stderr.contains("next:"),
        "typed errors carry an action: {stderr}"
    );
}

#[test]
fn adversarial_metadata_is_bounded() {
    // A GGUF with an absurd tensor count must be rejected without allocation.
    let env = TestEnv::new();
    let path = env._dir.path().join("absurd.gguf");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // tensor count
    bytes.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let (code, _, stderr) = env.run(&["inspect", path.to_str().unwrap()]);
    assert_eq!(code, 1);
    assert!(stderr.contains("INVALID_ARTIFACT"), "{stderr}");
}

#[test]
fn worker_crash_surfaces_as_worker_failed_and_supervisor_survives() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    let child = Command::new(bin())
        .args([
            "run",
            "m",
            "--prompt",
            "crash me",
            "--context",
            "4096",
            "--max-output",
            "3000",
            "--allow-test-engine",
        ])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn run");

    // Wait for the isolated worker to appear as a child of the run process.
    let run_pid = child.id();
    let mut worker_pid: Option<i32> = None;
    for _ in 0..200 {
        if let Ok(out) = Command::new("pgrep")
            .args(["-P", &run_pid.to_string(), "-f", "__worker-reference"])
            .output()
        {
            if let Some(pid) = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .and_then(|l| l.trim().parse::<i32>().ok())
            {
                worker_pid = Some(pid);
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let worker_pid = worker_pid.expect("worker process should be running");
    std::thread::sleep(Duration::from_millis(200)); // let some tokens commit

    // Kill -9: no cleanup, no farewell.
    // SAFETY: test-only signal to a child process we spawned.
    assert_eq!(
        unsafe { libc::kill(worker_pid, libc::SIGKILL) },
        0,
        "kill worker"
    );

    let output = child.wait_with_output().expect("wait run");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("WORKER_FAILED"),
        "crash must surface as WORKER_FAILED: {stderr}"
    );
    // The supervisor itself must still be usable afterwards.
    let out = env.run_ok(&["cache", "list"]);
    assert!(out.contains("m "), "{out}");
}

#[test]
fn sigint_cancels_a_run_at_a_committed_token_boundary() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    let child = Command::new(bin())
        .args([
            "run",
            "m",
            "--prompt",
            "interrupt me",
            "--context",
            "4096",
            "--max-output",
            "3000",
            "--allow-test-engine",
            "--json",
            "--quiet",
        ])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn run");

    // Let a few tokens commit, then interrupt.
    std::thread::sleep(Duration::from_millis(500));
    // SAFETY: test-only signal to the child process we spawned.
    assert_eq!(
        unsafe { libc::kill(child.id() as i32, libc::SIGINT) },
        0,
        "send SIGINT"
    );
    let output = child.wait_with_output().expect("wait run");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(130),
        "interrupted runs exit 130\nstdout: {stdout}\nstderr: {stderr}"
    );
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("json record");
    assert_eq!(v["reason"], "cancelled");
    let committed = v["committed_tokens"].as_u64().unwrap();
    assert!(
        committed > 0,
        "some tokens should have committed before SIGINT"
    );
    assert!(committed < 3000, "cancellation must stop the run");
}

#[test]
fn bawleycore_executes_real_weights_with_honest_labels() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "local-model"]);

    let out = env.run_ok(&[
        "run",
        "local-model",
        "--prompt",
        "hello core",
        "--max-output",
        "5",
        "--engine",
        "bawleycore",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("run json");
    assert_eq!(v["backend"], "bawleycore");
    assert_eq!(v["certified"], false);
    assert_eq!(v["synthetic_output"], false, "real weights were executed");
    assert_eq!(v["committed_tokens"], 5);
    assert_eq!(v["reason"], "length");
    let text = v["text"].as_str().unwrap();
    assert!(!text.is_empty());
    assert!(!text.contains("[ref:"), "not synthetic output: {text}");
}

#[test]
fn verify_proves_streaming_equivalence_bit_exact() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    let out = env.run_ok(&["verify", "m", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("verify json");
    assert_eq!(v["passed"], true, "verify must pass: {v}");
    assert_eq!(v["logits"]["exact_equal"], true);
    assert_eq!(v["logits"]["max_abs_diff"], 0.0);
    assert_eq!(v["generated_texts_equal"], true);
    assert_eq!(v["streaming_exercised"], true);
    let evictions = v["streamed"]["stats"]["evictions"].as_u64().unwrap();
    assert!(evictions > 0, "forced streaming must evict: {evictions}");
    let reads = v["streamed"]["stats"]["logical_read_bytes"]
        .as_u64()
        .unwrap();
    assert!(reads > 0, "streaming must read weights from storage");
    assert_eq!(v["resident"]["stats"]["in_flight_leases"], 0);
    assert_eq!(v["schema_version"], 3);
    assert_eq!(v["config"]["qualification"], "calibration");
    assert_eq!(v["config"]["policy_version"], "calibration-2026-10-16.1");
    assert!(v["config_id"].as_str().unwrap().len() == 64);
    assert_ne!(
        v["config_id"], v["run_id"],
        "config and run identities are distinct"
    );

    // The record is persisted under records/verify/.
    let verify_dir = env.data_dir.join("records/verify");
    let entries: Vec<_> = std::fs::read_dir(&verify_dir).unwrap().flatten().collect();
    assert_eq!(entries.len(), 1);

    // Immutable evidence: a rerun keeps the same configuration identity but
    // a distinct execution identity, and never overwrites the first record.
    let out2 = env.run_ok(&["verify", "m", "--json"]);
    let v2: serde_json::Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(v2["config_id"], v["config_id"], "same experiment config");
    assert_ne!(v2["run_id"], v["run_id"], "distinct execution id");
    let entries: Vec<_> = std::fs::read_dir(&verify_dir).unwrap().flatten().collect();
    assert_eq!(entries.len(), 2, "every execution is preserved");
}

#[test]
fn llama_reference_comparison_when_available() {
    let Some(lib) = std::env::var("BAWLEY_LLAMA_LIB")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
    else {
        eprintln!("skipping: BAWLEY_LLAMA_LIB not set (run scripts/fetch-llama.sh)");
        return;
    };
    let _ = lib;
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    // Run through the pinned llama.cpp reference backend (real weights).
    let out = env.run_ok(&[
        "run",
        "m",
        "--prompt",
        "hello world",
        "--max-output",
        "3",
        "--engine",
        "llama",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("run json");
    assert_eq!(v["backend"], "llama.cpp");
    assert_eq!(v["synthetic_output"], false);
    assert_eq!(v["committed_tokens"], 3);

    // Cross-backend numerical comparison: identical ids, registered tolerance.
    let out = env.run_ok(&[
        "verify",
        "m",
        "--reference",
        "--tolerance",
        "0.01",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("verify json");
    assert_eq!(v["mode"], "reference-comparison");
    assert_eq!(v["passed"], true, "comparison must pass: {v}");
    assert_eq!(v["resident"]["label"], "bawleycore");
    assert_eq!(v["streamed"]["label"], "llama.cpp");
    let max_abs = v["logits"]["max_abs_diff"].as_f64().unwrap();
    assert!(max_abs <= 0.01, "within registered tolerance: {max_abs}");
    assert!(v["logits"]["vocab"].as_u64().unwrap() == 512);
}

/// Q35-0 real-artifact gate (machine-local): with BAWLEY_QWEN35_GGUF
/// pointing at the pinned ggml-org Qwen3.5-0.8B Q8_0 file, inspect,
/// import and plan must work on the real hybrid contract and execution
/// must stay refused for the precise reason. This gate pins ONE
/// artifact's byte identity (833,592,096 bytes, store hash c93ca9f8…);
/// other family pins run the general contract and execution gates and
/// are skipped here with a loud message. Machine-local by design: the
/// artifact is ~834 MB and pinned by SHA-256 (ADR-008).
#[test]
fn qwen35_pinned_artifact_contract_when_available() {
    let Some(gguf) = std::env::var("BAWLEY_QWEN35_GGUF")
        .ok()
        .filter(|p| std::path::Path::new(p).exists())
    else {
        eprintln!("skipping: BAWLEY_QWEN35_GGUF not set (pinned Qwen3.5-0.8B Q8_0)");
        return;
    };
    let file_bytes = std::fs::metadata(&gguf).unwrap().len();
    if file_bytes != 833_592_096 {
        eprintln!(
            "skipping: this gate pins the 0.8B Q8_0 identity (833,592,096 bytes); \
             BAWLEY_QWEN35_GGUF names a {file_bytes}-byte artifact, whose identity \
             is pinned by its own qualification record"
        );
        return;
    }
    let env = TestEnv::new();

    let out = env.run_ok(&["inspect", &gguf, "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("inspect json");
    assert_eq!(v["architecture"], "qwen35");
    assert_eq!(v["tensor_stats"]["total_tensors"], 335);
    assert_eq!(v["context_length"], 262144);

    let out = env.run_ok(&["import", &gguf, "--alias", "q35", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("import json");
    // The raw file was verified against the published SHA-256 at fetch time
    // (37ae482d336108d23516fa35e8e0c4126688d81018b87178a18d752a1357814f);
    // the store identity below pins the exact bytes across runs.
    assert_eq!(
        v["artifact"]["file_bytes"].as_u64(),
        Some(833_592_096),
        "pinned artifact size"
    );
    assert_eq!(
        v["artifact"]["content_hash"].as_str().unwrap(),
        "c93ca9f8e1e31129d09df29eada023a126ce56a0ed13dc12996e235ca72d2984",
        "store identity of the pinned bytes (ADR-008)"
    );
    assert_eq!(
        v["warnings"].as_array().map(|a| a.len()),
        Some(0),
        "the adapter accepts the pinned contract: {v}"
    );

    // Plan works on the hybrid geometry: the pinned 0.8B fits resident
    // with attention KV on 6 layers plus the constant recurrent state.
    let out = env.run_ok(&["plan", "q35", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("plan json");
    assert_eq!(v["mode"], "resident", "0.8B Q8_0 with 2 GiB: {v}");
    assert!(
        v["reason"].as_str().unwrap().contains("state"),
        "admission states the hybrid state reservation: {v}"
    );

    // Q35-1E.2: text needs the pinned reference tokenizer (the 'qwen35'
    // pre-tokenizer is never approximated by the built-in BPE).
    if std::env::var("BAWLEY_LLAMA_LIB").is_err() {
        let (code, _, stderr) = env.run(&[
            "run",
            "q35",
            "--prompt",
            "hi",
            "--max-output",
            "1",
            "--engine",
            "bawleycore",
            "--kernels",
            "metal",
        ]);
        assert_eq!(code, 1, "stderr: {stderr}");
        assert!(stderr.contains("pre-tokenizer \"qwen35\""), "{stderr}");
        return;
    }

    // The CPU kernels are the oracle, not a served path: the worker
    // refuses anything but the resident Metal path, precisely.
    let (code, _, stderr) = env.run(&[
        "run",
        "q35",
        "--prompt",
        "hi",
        "--max-output",
        "1",
        "--engine",
        "bawleycore",
        "--kernels",
        "scalar",
    ]);
    assert_eq!(code, 1, "stderr: {stderr}");
    assert!(stderr.contains("resident Metal path only"), "{stderr}");

    // Raw completion through the isolated worker on the GPU; the declared
    // multimodal chat template stays unrecognized, so only chat is refused.
    let prompt = "The capital of France is";
    let max_output = 8usize;
    let out = env.run_ok(&[
        "run",
        "q35",
        "--prompt",
        prompt,
        "--max-output",
        &max_output.to_string(),
        "--engine",
        "bawleycore",
        "--kernels",
        "metal",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("run json");
    assert_eq!(v["backend"], "bawleycore");
    assert_eq!(v["synthetic_output"], false);
    let served = v["text"].as_str().expect("text").to_string();

    // ADR-012 step 3: speculative greedy decoding through the worker gives
    // the same text as plain greedy decoding (a longer continuation, so
    // drafts are both accepted and rejected).
    let continuation = |extra: &[&str]| -> String {
        let mut args = vec![
            "run",
            "q35",
            "--prompt",
            "Write a short paragraph about rivers and why they matter.",
            "--max-output",
            "96",
            "--engine",
            "bawleycore",
            "--kernels",
            "metal",
            "--json",
        ];
        args.extend_from_slice(extra);
        let v: serde_json::Value = serde_json::from_str(&env.run_ok(&args)).expect("run json");
        v["text"].as_str().expect("text").to_string()
    };
    let plain_text = continuation(&[]);
    let spec_text = continuation(&["--speculative"]);
    assert_eq!(spec_text, plain_text, "speculative == plain greedy text");

    // Greedy reference: the CPU oracle over the same reference-tokenized
    // prompt. The GPU path is qualified within 4.9e-4 of this oracle on
    // logits; greedy continuations must be identical token for token.
    let mut reference = bawley_llamaref::LlamaRef::new();
    reference
        .open_reference_model(std::path::Path::new(&gguf), true)
        .unwrap();
    let prompt_tokens = reference.tokenize(prompt, false).unwrap();
    let mut oracle = bawley_core::qwen35_forward::Qwen35Model::open(
        std::path::Path::new(&gguf),
        prompt_tokens.len() + max_output,
        bawley_core::qwen35_kv::KvPrecision::F16,
    )
    .unwrap();
    let mut logits = Vec::new();
    oracle.forward_tokens(&prompt_tokens, &mut logits).unwrap();
    let mut expected = Vec::new();
    for i in 0..max_output {
        let next = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (j, v)| {
                if *v > best.1 {
                    (j, *v)
                } else {
                    best
                }
            })
            .0 as u32;
        if next == 248046 {
            break; // EOS is never visible
        }
        expected.extend(reference.piece_bytes(next).unwrap());
        if i + 1 < max_output {
            oracle.forward_token(next, &mut logits).unwrap();
        }
    }
    let expected = String::from_utf8_lossy(&expected).to_string();
    eprintln!("qwen35 served greedy {served:?} vs CPU oracle {expected:?}");
    assert_eq!(served, expected, "greedy output equals the CPU oracle");
}

/// Q35-1D reference gate (machine-local): the complete BawleyCore Qwen3.5
/// CPU forward pass must agree with the pinned llama.cpp reference under
/// identical token IDs and the declared f16 KV precision. Requires
/// BAWLEY_QWEN35_GGUF and BAWLEY_LLAMA_LIB; run with --release (the
/// scalar rows are slow in debug).
#[test]
fn qwen35_teacher_forced_logits_match_reference_when_available() {
    let Some(gguf) = std::env::var("BAWLEY_QWEN35_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists())
    else {
        eprintln!("skipping: BAWLEY_QWEN35_GGUF not set (pinned Qwen3.5-0.8B Q8_0)");
        return;
    };
    if std::env::var("BAWLEY_LLAMA_LIB").is_err() {
        eprintln!(
            "skipping: BAWLEY_LLAMA_LIB not set (reference comparison needs the pinned shim)"
        );
        return;
    }
    let tokens = [9707u32, 11, 1879, 1000, 358, 1079, 13, 1000];

    let mut model = bawley_core::qwen35_forward::Qwen35Model::open(
        &gguf,
        16,
        bawley_core::qwen35_kv::KvPrecision::F16,
    )
    .unwrap();
    let mut ours = Vec::new();
    model.forward_tokens(&tokens, &mut ours).unwrap();

    let mut reference = bawley_llamaref::LlamaRef::new();
    reference.open_reference_model(&gguf, true).unwrap();
    let theirs = reference.teacher_forced_logits(&tokens).unwrap();

    assert_eq!(ours.len(), theirs.len(), "identical vocabulary");
    let mut max_abs = 0f64;
    let mut sum_abs = 0f64;
    let (mut ours_top, mut theirs_top) = (0usize, 0usize);
    for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
        let d = (*a as f64 - *b as f64).abs();
        max_abs = max_abs.max(d);
        sum_abs += d;
        if ours[i] > ours[ours_top] {
            ours_top = i;
        }
        if theirs[i] > theirs[theirs_top] {
            theirs_top = i;
        }
    }
    let mean_abs = sum_abs / ours.len() as f64;
    let reference_scale = theirs.iter().fold(f64::MIN, |m, v| m.max(*v as f64));
    eprintln!(
        "qwen35 teacher-forced: {tokens:?} -> max|diff| {max_abs:.6}, mean|diff| {mean_abs:.6}, reference max logit {reference_scale:.3}, top1 ours {ours_top} theirs {theirs_top}"
    );
    assert_eq!(
        ours_top, theirs_top,
        "top-1 token matches the pinned reference"
    );
    // Registered tolerances for the cross-profile comparison (oracle-f32
    // activations vs llama.cpp's Q8_0 activation quantization), per
    // dominant weight dtype — the same registry `verify --reference`
    // applies (`calibration-2026-10-16.1`): the Q8_0-dominant pins
    // observed max|diff| 0.325 / mean 0.048 at logit scale 20.6
    // (Q35-1D); the K-quant-dominant pins carry the registered 1.5
    // (0.8B Q4_K_M observed 1.045, 2B Q4_K_M observed 0.576 at scale
    // 16.3, top-1 equal).
    let insp =
        bawley_manifest::gguf::inspect(&gguf, &bawley_manifest::gguf::Limits::default()).unwrap();
    let dominant = insp
        .tensor_stats()
        .by_type
        .iter()
        .max_by_key(|(_, bytes)| **bytes)
        .map(|(name, _)| name.clone())
        .expect("non-empty artifact");
    let max_tolerance = bawley_supervisor::verify::registered_tolerance_for(&dominant)
        .unwrap_or_else(|| panic!("no registered logits tolerance for dominant dtype {dominant}"));
    eprintln!("dominant weight dtype {dominant}: registered max tolerance {max_tolerance}");
    assert!(
        max_abs <= max_tolerance,
        "registered max logits tolerance (observed {max_abs:.6})"
    );
    assert!(
        mean_abs <= 0.1,
        "registered mean agreement (observed {mean_abs:.6})"
    );

    // Q35-2C: the complete GPU model executes the same tokens and is
    // compared against the pinned reference as well. Skips (loudly) only
    // when no Metal device is available.
    match bawley_core::qwen35_gpu::Qwen35Gpu::open() {
        Ok(gpu) => {
            let source = bawley_core::qwen35_forward::ArtifactTensorSource::open(&gguf).unwrap();
            use bawley_core::qwen35_forward::TensorSource;
            let graph = bawley_core::engine::adapters::qwen35(source.config(), source.layout());
            let plan = bawley_core::engine::metal::alloc_plan(&graph, &source, 16).unwrap();
            let model = bawley_core::engine::metal::EngineModel::load(
                gpu,
                graph,
                &source,
                16,
                plan.total(),
            )
            .unwrap();
            let mut gpu_logits = Vec::new();
            model.forward_token(tokens[0], &mut gpu_logits).unwrap();
            for token in &tokens[1..] {
                model.forward_token(*token, &mut gpu_logits).unwrap();
            }
            assert_eq!(gpu_logits.len(), theirs.len(), "identical vocabulary");
            let mut gpu_max = 0f64;
            let mut gpu_top = 0usize;
            for (i, (a, b)) in gpu_logits.iter().zip(theirs.iter()).enumerate() {
                gpu_max = gpu_max.max((*a as f64 - *b as f64).abs());
                if gpu_logits[i] > gpu_logits[gpu_top] {
                    gpu_top = i;
                }
            }
            eprintln!(
                "qwen35 GPU model vs pinned llama.cpp: max|diff| {gpu_max:.6} over vocab {}; top1 gpu {gpu_top} reference {theirs_top}",
                gpu_logits.len()
            );
            assert_eq!(
                gpu_top, theirs_top,
                "GPU top-1 matches the pinned reference"
            );
            // Same registered per-dominant-dtype policy as the CPU leg
            // above (Q8_0 pins: 0.5; K-quant-dominant pins: 1.5).
            assert!(
                gpu_max <= max_tolerance,
                "registered GPU-vs-reference tolerance (observed {gpu_max:.6})"
            );
        }
        Err(e) => {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but the GPU model could not open: {e}"
            );
            eprintln!("skipping GPU model comparison: no Metal device ({e})");
        }
    }
}

#[test]
fn worker_and_adapter_consistency() {
    // The fixture must resolve the builtin qwen3 adapter metadata fully; this
    // guards against fixture/adapter drift that would shadow real bugs.
    let env = TestEnv::new();
    let registry = AdapterRegistry::builtin().unwrap();
    let adapter = registry.find("qwen3").unwrap();
    let insp = bawley_manifest::gguf::inspect(
        Path::new(&env.fixture),
        &bawley_manifest::gguf::Limits::default(),
    )
    .unwrap();
    adapter.validate_metadata(&insp).unwrap();
    adapter.kv_geometry(&insp).unwrap();
}

#[test]
fn verify_records_requested_and_resolved_selection() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    // Forced scalar + owned must actually execute scalar/owned on both sides
    // of the equivalence run, and the report must say so.
    let out = env.run_ok(&[
        "verify",
        "m",
        "--kernels",
        "scalar",
        "--storage",
        "owned",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("verify json");
    assert_eq!(v["passed"], true, "verify must pass: {v}");
    assert_eq!(v["config"]["bawleycore_kernels_requested"], "scalar");
    assert_eq!(v["config"]["bawleycore_storage_requested"], "owned");
    let resolved = &v["config"]["resolved_bawleycore"];
    assert_eq!(resolved["kernel_impl"], "scalar");
    assert_eq!(resolved["storage_mode"], "owned");
    assert_eq!(v["resident"]["stats"]["kernel_impl"], "scalar");
    assert_eq!(v["resident"]["stats"]["storage"]["mode"], "owned");
    assert_eq!(v["streamed"]["stats"]["kernel_impl"], "scalar");
    assert_eq!(v["streamed"]["stats"]["storage"]["mode"], "owned");

    // Configuration-equivalent rerun: same configuration identity, distinct
    // execution identity.
    let out2 = env.run_ok(&[
        "verify",
        "m",
        "--kernels",
        "scalar",
        "--storage",
        "owned",
        "--json",
    ]);
    let v2: serde_json::Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(
        v2["config_id"], v["config_id"],
        "same requested+resolved config"
    );
    assert_ne!(v2["run_id"], v["run_id"], "distinct execution id");

    // A different forced selection is a different configuration and must
    // resolve to the different implementation.
    let out3 = env.run_ok(&[
        "verify",
        "m",
        "--kernels",
        "neon",
        "--storage",
        "mapped",
        "--json",
    ]);
    let v3: serde_json::Value = serde_json::from_str(&out3).unwrap();
    assert_eq!(v3["passed"], true, "verify must pass: {v3}");
    assert_ne!(v3["config_id"], v["config_id"]);
    assert_eq!(v3["config"]["resolved_bawleycore"]["kernel_impl"], "neon");
    assert_eq!(
        v3["config"]["resolved_bawleycore"]["storage_mode"],
        "mapped"
    );
    assert_eq!(v3["resident"]["stats"]["storage"]["mode"], "mapped");
}

#[test]
fn bench_warm_repetitions_and_long_output_drain() {
    let env = TestEnv::new();
    let fixture = env.fixture.display().to_string();
    env.run_ok(&["import", &fixture, "--alias", "m"]);

    // 600 tokens is far beyond the 256-event channel capacity of an isolated
    // worker run: it must complete (continuous draining), warm reps included.
    let out = env.run_ok(&[
        "bench",
        "m",
        "--input",
        "8",
        "--output",
        "600",
        "--repetitions",
        "3",
        "--allow-test-engine",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("bench json");
    let samples = v["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 3);
    for s in samples {
        // Authoritative model-token counts from the worker's Done frame.
        assert_eq!(s["committed_tokens"], 600);
        assert_eq!(s["generated_tokens"], 600);
        // Visible-chunk cadence is a separate UX metric.
        assert_eq!(s["visible_chunks"], 600);
        let total = s["total_ms"].as_f64().unwrap();
        assert!(total > 0.0);
        if let Some(worker_total) = s["worker_total_ms"].as_f64() {
            assert!(
                worker_total <= total + 1.0,
                "worker-side total {worker_total} must not exceed supervisor total {total}"
            );
        }
    }
    assert_eq!(v["schema_version"], 5);
}

/// ADR-013 reference probe body (machine-local): Gemma 3 on the unified
/// engine (Metal, f16 KV) against the pinned llama.cpp reference on
/// teacher-forced logits over real text with BOS, at lengths below and
/// past the 512-token sliding window. The gate is llama.cpp's *Metal*
/// path — the same activation numerics as ours (ADR-010); its CPU
/// reference quantizes activations to Q8_0, which Gemma's large
/// activations amplify (llama.cpp CPU vs its own Metal path differs as
/// much), so the CPU side is recorded, never gated. Identical artifact
/// bytes on both sides.
fn gemma3_engine_vs_metal_reference(gguf: &std::path::Path) {
    let mut reference = bawley_llamaref::LlamaRef::new();
    reference.open_reference_model(gguf, true).unwrap();
    let mut metal_reference = bawley_llamaref::LlamaRef::new();
    metal_reference
        .open_reference_model_with(gguf, true, 99)
        .unwrap();
    let paragraph = "Rivers carry water, sediment and nutrients from mountains to the sea. \
        Along the way they shape valleys, feed wetlands and support farms and cities. \
        People have settled near rivers for thousands of years because they offer water, \
        food, transport and fertile soil. ";
    let text: String = paragraph.repeat(14);
    let all = reference.tokenize(&text, true).unwrap();
    assert!(
        all.len() > 600,
        "long enough to pass the window: {}",
        all.len()
    );

    let file = std::fs::File::open(gguf).unwrap();
    let insp =
        bawley_manifest::gguf::inspect(gguf, &bawley_manifest::gguf::Limits::default()).unwrap();
    let source = bawley_core::engine::GgufWeights::with_inspection(&file, &insp).unwrap();
    let graph = bawley_core::engine::adapters::gemma3(&insp).unwrap();
    let capacity = all.len() + 8;
    let plan = bawley_core::engine::metal::alloc_plan(&graph, &source, capacity).unwrap();
    let model = bawley_core::engine::metal::EngineModel::load(
        bawley_core::qwen35_gpu::Qwen35Gpu::open().unwrap(),
        graph,
        &source,
        capacity,
        plan.total(),
    )
    .unwrap();
    assert_eq!(model.allocated_bytes(), plan.total(), "ledger == plan");

    let pb = bawley_core::engine::metal::PREFILL_BATCH;
    for len in [2usize, 9, 40, 200, 511, 513, all.len()] {
        let tokens = &all[..len];
        model.reset().unwrap();
        let mut ours = Vec::new();
        let chunks: Vec<&[u32]> = tokens.chunks(pb).collect();
        for (c, chunk) in chunks.iter().enumerate() {
            model
                .prefill_chunk(chunk, c + 1 == chunks.len(), &mut ours)
                .unwrap();
        }
        let theirs = reference.teacher_forced_logits(tokens).unwrap();
        let metal = metal_reference.teacher_forced_logits(tokens).unwrap();
        let stats = |x: &[f32], y: &[f32]| {
            let (mut m, mut s) = (0f64, 0f64);
            for (a, b) in x.iter().zip(y) {
                let d = (*a as f64 - *b as f64).abs();
                m = m.max(d);
                s += d;
            }
            (m, s / x.len() as f64)
        };
        let (om, oa) = stats(&ours, &metal);
        let (cm, ca) = stats(&theirs, &metal);
        eprintln!(
            "gemma3 len {len}: ours vs llama.cpp Metal max {om:.4} mean {oa:.4}; llama.cpp CPU vs Metal max {cm:.4} mean {ca:.4}"
        );
        assert_eq!(ours.len(), theirs.len(), "identical vocabulary");
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, x)| {
                    if *x > b.1 {
                        (i, *x)
                    } else {
                        b
                    }
                })
                .0
        };
        let (mut max_abs, mut sum_abs) = (0f64, 0f64);
        for (a, b) in ours.iter().zip(&theirs) {
            let d = (*a as f64 - *b as f64).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
        }
        let scale = theirs.iter().fold(f64::MIN, |m, v| m.max(*v as f64));
        let mean_abs = sum_abs / ours.len() as f64;
        eprintln!(
            "gemma3 len {len}: max|diff| {max_abs:.4} mean|diff| {mean_abs:.4} ref max logit {scale:.2} top1 ours {} theirs {}",
            argmax(&ours),
            argmax(&theirs)
        );
        // Gate: the Metal reference (the same activation numerics). The
        // CPU reference quantizes activations to Q8_0, which Gemma's large
        // activations amplify (llama.cpp CPU vs its own Metal path differs
        // as much); it is recorded, not gated.
        assert_eq!(
            argmax(&ours),
            argmax(&metal),
            "len {len}: top-1 matches llama.cpp Metal"
        );
        assert!(
            om <= 0.05,
            "len {len}: max |diff| vs llama.cpp Metal {om:.4}"
        );
        assert!(
            oa <= 0.01,
            "len {len}: mean |diff| vs llama.cpp Metal {oa:.4}"
        );
    }

    // Decode steps crossing the window: prefill 500 tokens, then decode the
    // rest one at a time (windowed decode attention), against the reference.
    model.reset().unwrap();
    let mut ours = Vec::new();
    for chunk in all[..500].chunks(pb) {
        model.prefill_chunk(chunk, false, &mut ours).unwrap();
    }
    for t in &all[500..] {
        model.forward_token(*t, &mut ours).unwrap();
    }
    let metal = metal_reference.teacher_forced_logits(&all).unwrap();
    let (mut m, mut sum) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(&metal) {
        let d = (*a as f64 - *b as f64).abs();
        m = m.max(d);
        sum += d;
    }
    let mean = sum / ours.len() as f64;
    eprintln!(
        "gemma3 decode across the window ({} tokens): max {m:.4} mean {mean:.4}",
        all.len()
    );
    assert!(
        m <= 0.05 && mean <= 0.01,
        "decode path within the Metal-reference bound"
    );
}

/// ADR-013 reference gate (machine-local): the pinned Gemma 3 1B Q8_0
/// against llama.cpp Metal. Requires BAWLEY_GEMMA3_GGUF and BAWLEY_LLAMA_LIB.
#[test]
fn gemma3_engine_logits_match_reference_when_available() {
    let Some(gguf) = std::env::var("BAWLEY_GEMMA3_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists())
    else {
        eprintln!("skipping: BAWLEY_GEMMA3_GGUF not set (pinned Gemma 3 1B Q8_0)");
        return;
    };
    if std::env::var("BAWLEY_LLAMA_LIB").is_err() {
        eprintln!(
            "skipping: BAWLEY_LLAMA_LIB not set (reference comparison needs the pinned shim)"
        );
        return;
    }
    gemma3_engine_vs_metal_reference(&gguf);
}

/// Q4_0 reference gate (machine-local): the pinned Gemma 3 1B Q4_0 (with
/// Q4_1 tensors, the unsloth convention) against llama.cpp Metal — the
/// same artifact bytes through our new Q4 kernels. Requires
/// BAWLEY_GEMMA3_Q40_GGUF and BAWLEY_LLAMA_LIB.
#[test]
fn gemma3_engine_q40_logits_match_metal_reference_when_available() {
    let Some(gguf) = std::env::var("BAWLEY_GEMMA3_Q40_GGUF")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists())
    else {
        eprintln!("skipping: BAWLEY_GEMMA3_Q40_GGUF not set (pinned Gemma 3 1B Q4_0)");
        return;
    };
    if std::env::var("BAWLEY_LLAMA_LIB").is_err() {
        eprintln!(
            "skipping: BAWLEY_LLAMA_LIB not set (reference comparison needs the pinned shim)"
        );
        return;
    }
    gemma3_engine_vs_metal_reference(&gguf);
}

/// ADR-014 item 1 serving-surface gate: exercises the full concurrent decode
/// batching pipeline through the real isolated `bawleycore` Metal worker and
/// `/v1/chat/completions` HTTP server:
/// 1. 4 concurrent HTTP requests (mixed lengths, greedy + sampled) coalesce
///    into one GPU batch with greedy outputs matching single-request runs.
/// 2. Per-member cancellation cancels ONLY the targeted member while siblings
///    complete cleanly with full output.
/// 3. Mid-batch worker crash (`SIGKILL`) surfaces `WORKER_FAILED` cleanly to
///    every unfinished member, and the supervisor recovers on a fresh worker.
#[test]
fn serve_concurrent_batch_with_cancel_and_crash_injection() {
    use bawley_backend::{EngineKind, SamplingPolicy};
    use bawley_core::kernels::KernelSelection;
    use bawley_supervisor::api::{token_file_path, ApiServer};
    use bawley_supervisor::options::ExecutionOptions;
    use bawley_supervisor::runtime::{EngineMode, RunEvent, RunRequest, Runtime, RuntimeOptions};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    // Require Metal when BAWLEY_REQUIRE_METAL is set; skip cleanly on CPU-only VMs.
    if bawley_core::qwen35_gpu::Qwen35Gpu::open().is_err() {
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        return;
    }

    let env = TestEnv::new();
    env.run_ok(&[
        "import",
        env.fixture.to_str().unwrap(),
        "--alias",
        "batch-m",
    ]);

    let runtime = Runtime::open(RuntimeOptions {
        data_dir: Some(env.data_dir.clone()),
        engine_mode: EngineMode::Isolated,
        engine_kind: EngineKind::BawleyCore,
        worker_exe: Some(PathBuf::from(bin())),
        queue_capacity: 8,
        allow_test_engine: false,
        execution: ExecutionOptions {
            kernels: Some(KernelSelection::Metal),
            decode_slots: Some(4),
            ..Default::default()
        },
        monitor: false,
        ..Default::default()
    })
    .expect("open batched runtime");

    let server = ApiServer::bind(runtime.clone(), 0, None).expect("bind api server");
    let addr = server.local_addr().to_string();
    let token = std::fs::read_to_string(token_file_path(&runtime))
        .expect("read api token")
        .trim()
        .to_string();
    let shutdown = Arc::new(AtomicBool::new(false));
    let s2 = shutdown.clone();
    let server_thread = std::thread::spawn(move || {
        let _ = server.serve(s2);
    });

    let post_completion =
        |prompt: &str, max_tokens: u64, temp: f32, seed: u64| -> (String, String) {
            let body = serde_json::json!({
                "model": "batch-m",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temp,
                "seed": seed,
                "stream": false,
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Authorization: Bearer {token}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
                body.len()
            );
            let raw = http_request(&addr, &req, None);
            let (head, payload) = raw.split_once("\r\n\r\n").expect("http response");
            assert!(head.contains("200 OK"), "expected 200 OK, got:\n{raw}");
            let v: serde_json::Value = serde_json::from_str(payload).expect("json body");
            let text = v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            let reason = v["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or("")
                .to_string();
            (text, reason)
        };

    // Baseline single-request greedy outputs (warms the 4-slot worker once).
    let prompts = ["hello", "world alpha", "test one two", "gamma delta"];
    let max_lens = [6u64, 10, 14, 8];
    let mut ref_greedy = Vec::new();
    for i in 0..3 {
        let (txt, _) = post_completion(prompts[i], max_lens[i], 0.0, 1);
        ref_greedy.push(txt);
    }
    assert_eq!(runtime.worker_generation(), 1, "one warm worker load");

    // Part A: 4 concurrent HTTP requests (3 greedy of mixed lengths + 1 sampled).
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for i in 0..4 {
        let addr = addr.clone();
        let token = token.clone();
        let prompt = prompts[i].to_string();
        let max_t = max_lens[i];
        let temp = if i == 3 { 0.7 } else { 0.0 };
        let seed = 10 + i as u64;
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let body = serde_json::json!({
                "model": "batch-m",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_t,
                "temperature": temp,
                "seed": seed,
                "stream": false,
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Authorization: Bearer {token}\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            );
            barrier.wait();
            let raw = http_request(&addr, &req, None);
            let (head, payload) = raw.split_once("\r\n\r\n").expect("http response");
            assert!(head.contains("200 OK"), "member {i} failed:\n{raw}");
            let v: serde_json::Value = serde_json::from_str(payload).expect("json body");
            (
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string(),
                v["choices"][0]["finish_reason"]
                    .as_str()
                    .unwrap_or("")
                    .to_string(),
            )
        }));
    }
    let results: Vec<(String, String)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for i in 0..3 {
        assert_eq!(
            results[i].0, ref_greedy[i],
            "batched greedy member {i} must match single-request output"
        );
    }
    assert!(!results[3].1.is_empty(), "sampled member finished cleanly");
    assert!(
        runtime.batches_dispatched() >= 1,
        "concurrent requests must coalesce into at least one GPU batch"
    );
    assert_eq!(
        runtime.worker_generation(),
        1,
        "batched requests reuse the single loaded worker"
    );

    // Part B: per-member cancellation leaves siblings unaffected.
    let (artifact, adapter) = runtime.resolve_artifact("batch-m").unwrap();
    let plan = runtime
        .plan_for(&artifact, &adapter, runtime.default_budget, 512, 64)
        .unwrap();
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let make_run = |prompt: Vec<u32>, max_out: u64| {
        let ticket = runtime.submit().unwrap();
        runtime
            .start_run(
                &ticket,
                plan.clone(),
                artifact_ref.clone(),
                RunRequest {
                    prompt_tokens: prompt,
                    max_output_tokens: max_out,
                    stop: vec![],
                    seed: 1,
                    sampling: SamplingPolicy::greedy(),
                    ignore_eos: true,
                    keep_alive: None,
                    response_format: None,
                    images: Vec::new(),
                },
            )
            .unwrap()
    };
    let r0 = make_run(vec![1, 2, 3], 60);
    let r1 = make_run(vec![4, 5, 6], 16);
    let r2 = make_run(vec![7, 8, 9], 16);
    // Cancel ONLY member 0 immediately; siblings 1 & 2 must complete all 16 tokens.
    r0.cancel.store(true, Ordering::Relaxed);
    let drain = |r: bawley_supervisor::runtime::ActiveRun| -> (String, u64) {
        let mut last_reason = String::new();
        let mut generated = 0u64;
        for ev in r.events {
            if let RunEvent::Done {
                reason,
                generated: g,
                ..
            } = ev
            {
                last_reason = reason;
                generated = g;
                break;
            }
        }
        (last_reason, generated)
    };
    let (reason0, _) = drain(r0);
    let (reason1, gen1) = drain(r1);
    let (reason2, gen2) = drain(r2);
    assert_eq!(reason0, "cancelled", "member 0 cancelled cleanly");
    assert_eq!(reason1, "length", "sibling 1 finished unaffected");
    assert_eq!(gen1, 16);
    assert_eq!(reason2, "length", "sibling 2 finished unaffected");
    assert_eq!(gen2, 16);

    // Part C: mid-batch worker crash (SIGKILL) surfaces WORKER_FAILED cleanly
    // and the supervisor recovers on a fresh worker.
    let plan_long = runtime
        .plan_for(&artifact, &adapter, runtime.default_budget, 512, 256)
        .unwrap();
    let make_long_run = |prompt: Vec<u32>| {
        let ticket = runtime.submit().unwrap();
        runtime
            .start_run(
                &ticket,
                plan_long.clone(),
                artifact_ref.clone(),
                RunRequest {
                    prompt_tokens: prompt,
                    max_output_tokens: 256,
                    stop: vec![],
                    seed: 1,
                    sampling: SamplingPolicy::greedy(),
                    ignore_eos: true,
                    keep_alive: None,
                    response_format: None,
                    images: Vec::new(),
                },
            )
            .unwrap()
    };
    // Hold the dispatcher busy with a temporary blocker run while all 3
    // crash targets are enqueued, so they always coalesce into a single
    // 3-member GPU batch regardless of disk/scheduling jitter on CI runners.
    let blocker = make_long_run(vec![1, 2]);
    let mut blocker_active = false;
    for ev in &blocker.events {
        if matches!(ev, RunEvent::Token { .. }) {
            blocker_active = true;
            break;
        }
        if matches!(ev, RunEvent::Done { .. } | RunEvent::Error { .. }) {
            break;
        }
    }
    assert!(blocker_active, "blocker run entered active execution");

    let c0 = make_long_run(vec![1, 2, 3, 4]);
    let c1 = make_long_run(vec![5, 6, 7, 8]);
    let c2 = make_long_run(vec![9, 10, 11, 12]);
    blocker.cancel.store(true, Ordering::Relaxed);
    for ev in blocker.events {
        if matches!(ev, RunEvent::Done { .. } | RunEvent::Error { .. }) {
            break;
        }
    }

    // Wait until all 3 members of the batch are actively emitting tokens,
    // then SIGKILL the worker mid-batch.
    for (idx, r) in [&c0, &c1, &c2].iter().enumerate() {
        let mut saw_tok = false;
        for ev in &r.events {
            if matches!(ev, RunEvent::Token { .. }) {
                saw_tok = true;
                break;
            }
            if matches!(ev, RunEvent::Done { .. } | RunEvent::Error { .. }) {
                break;
            }
        }
        assert!(
            saw_tok,
            "batch member {idx} must emit at least one token before SIGKILL"
        );
    }
    let pid = runtime.worker_pid().expect("live worker pid");
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }

    let mut saw_worker_failed = 0usize;
    for r in [c0, c1, c2] {
        for ev in r.events {
            if let RunEvent::Error { code, .. } = ev {
                assert_eq!(code, "WORKER_FAILED");
                saw_worker_failed += 1;
                break;
            }
            if let RunEvent::Done { .. } = ev {
                break;
            }
        }
    }
    assert_eq!(
        saw_worker_failed, 3,
        "mid-batch worker crash must surface WORKER_FAILED to all 3 unfinished members"
    );

    // Supervisor survives and serves a subsequent request on a fresh worker.
    let (recovered_txt, _) = post_completion(prompts[0], max_lens[0], 0.0, 1);
    assert_eq!(recovered_txt, ref_greedy[0], "recovered output matches");
    assert!(
        runtime.worker_generation() >= 2,
        "fresh worker spawned after crash"
    );

    shutdown.store(true, Ordering::Relaxed);
    let _ = server_thread.join();
    runtime.shutdown();
}

#[test]
fn pull_with_sha256_verification_and_direct_gguf_default_metal_run() {
    use std::io::Write;
    use std::net::TcpListener;

    let env = TestEnv::new();
    let fixture_bytes = std::fs::read(&env.fixture).unwrap();
    let digest = {
        let out = Command::new("shasum")
            .args(["-a", "256"])
            .arg(&env.fixture)
            .output()
            .expect("shasum");
        assert!(out.status.success());
        String::from_utf8(out.stdout)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_string()
    };

    // 1. Zero-flag direct `.gguf` run: defaults to bawleycore (+ Metal on Apple
    // Silicon) and auto-imports the file without a separate `bawley import`.
    let out = env.run_ok(&[
        "run",
        &env.fixture.display().to_string(),
        "--prompt",
        "hello",
        "--max-output",
        "4",
        "--json",
    ]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("direct run json");
    assert_eq!(v["backend"], "bawleycore");
    assert_eq!(v["synthetic_output"], false);
    assert_eq!(v["committed_tokens"], 4);

    // 2. Local loopback mock Hugging Face endpoint: verify tree discovery,
    // download, SHA-256 verification, and corrupt-digest refusal.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hf");
    let addr = listener.local_addr().unwrap();
    let payload = std::sync::Arc::new(fixture_bytes);
    let good_sha = digest.clone();
    let bad_sha = "0".repeat(64);
    let srv_payload = payload.clone();
    let handle = std::thread::spawn(move || {
        for _ in 0..4 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|p| p.split('?').next())
                .unwrap_or("");
            if path == "/api/models/testorg/good-repo/tree/main" {
                let body = serde_json::json!([{
                    "type": "file",
                    "path": "Tiny-Q8_0.gguf",
                    "size": srv_payload.len(),
                    "lfs": { "oid": good_sha, "size": srv_payload.len() }
                }])
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if path == "/api/models/testorg/bad-repo/tree/main" {
                let body = serde_json::json!([{
                    "type": "file",
                    "path": "Corrupt-Q8_0.gguf",
                    "size": srv_payload.len(),
                    "lfs": { "oid": bad_sha, "size": srv_payload.len() }
                }])
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if path.ends_with(".gguf") {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    srv_payload.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&srv_payload);
            } else {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            }
        }
    });

    let endpoint = format!("http://{addr}");
    let good = Command::new(bin())
        .args([
            "pull",
            "hf://testorg/good-repo",
            "--alias",
            "pulled-tiny",
            "--quiet",
            "--json",
        ])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .env("BAWLEY_HF_ENDPOINT", &endpoint)
        .output()
        .expect("bawley pull good");
    assert!(
        good.status.success(),
        "good pull failed: {}",
        String::from_utf8_lossy(&good.stderr)
    );
    let pv: serde_json::Value = serde_json::from_slice(&good.stdout).unwrap();
    assert_eq!(pv["alias"], "pulled-tiny");
    assert_eq!(pv["sha256_verified"], true);

    let bad = Command::new(bin())
        .args(["pull", "hf://testorg/bad-repo", "--quiet"])
        .env("BAWLEY_DATA_DIR", &env.data_dir)
        .env("BAWLEY_HF_ENDPOINT", &endpoint)
        .output()
        .expect("bawley pull bad");
    assert!(!bad.status.success(), "corrupt pull must fail");
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_err.contains("INTEGRITY_FAILURE") && bad_err.contains("SHA-256 mismatch"),
        "expected integrity refusal, got: {bad_err}"
    );

    let _ = handle.join();
}
