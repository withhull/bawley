//! Command implementations.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::CacheCmd;
use crate::Cmd;
use crate::INTERRUPTED;

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::gguf::{self, GgufValue};
use bawley_manifest::records::CapabilityStatusKind;
use bawley_manifest::units::Bytes;
use bawley_planner::device;
use bawley_store::aliases;
use bawley_store::cache;
use bawley_store::import::{import_local, ImportOptions};
use bawley_store::layout::StoreLayout;
use bawley_store::pack::{pack_artifact, PackOptions};
use bawley_supervisor::bench::{format_summary, run_and_record, BenchOptions};
use bawley_supervisor::runtime::{EngineMode, RunEvent, Runtime, RuntimeOptions};

pub const DEFAULT_PRUNE_AGE_SECS: u64 = 3600;

pub fn dispatch(cmd: &Cmd, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    match cmd {
        Cmd::Doctor { probe_storage } => doctor(*probe_storage, json, data_dir),
        Cmd::Inspect { path } => inspect(path, json),
        Cmd::Import {
            path,
            alias,
            license,
            revision,
        } => import(
            path,
            alias.clone(),
            license.clone(),
            revision.clone(),
            json,
            data_dir,
        ),
        Cmd::Pull {
            reference,
            list,
            alias,
            file,
            quant,
            revision,
            sha256,
            token,
            quiet,
        } => pull_cmd(
            reference.as_deref(),
            *list,
            alias.clone(),
            file.as_deref(),
            quant.as_deref(),
            revision,
            sha256.as_deref(),
            token.as_deref(),
            *quiet,
            json,
            data_dir,
        ),
        Cmd::List => list_models_cmd(json, data_dir),
        Cmd::Rm { model } => rm_model_cmd(model, json, data_dir),
        Cmd::Ps { port } => ps_cmd(*port, json, data_dir),
        Cmd::Unload { model, port } => unload_cmd(model.as_deref(), *port, json, data_dir),
        Cmd::Info { model } => info_cmd(model, json, data_dir),
        Cmd::Alias { source, target } => alias_cmd(source, target, json, data_dir),
        Cmd::Embed {
            model,
            input,
            raw,
            memory_budget,
            context,
            engine,
            kernels,
            kv_precision,
        } => embed_cmd(
            model,
            input.as_deref(),
            *raw,
            memory_budget.as_deref(),
            *context,
            engine.as_deref(),
            kernels.as_deref(),
            kv_precision.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Chat {
            model,
            system,
            message,
            temperature,
            top_p,
            memory_budget,
            context,
            max_output,
            allow_test_engine,
            engine,
            kernels,
            speculative,
            speculative_lookup,
            kv_precision,
            draft_model,
            mmproj,
        } => chat_cmd(
            model,
            system.as_deref(),
            message.as_deref(),
            *temperature,
            *top_p,
            memory_budget.as_deref(),
            *context,
            *max_output,
            *allow_test_engine,
            engine.as_deref(),
            kernels.as_deref(),
            *speculative,
            *speculative_lookup,
            kv_precision.as_deref(),
            draft_model.as_deref(),
            mmproj.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Pack { model } => pack(model, json, data_dir),
        Cmd::Plan {
            model,
            memory_budget,
            context,
            max_output,
        } => plan(
            model,
            memory_budget.as_deref(),
            *context,
            *max_output,
            json,
            data_dir,
        ),
        Cmd::Run {
            model,
            prompt,
            memory_budget,
            context,
            max_output,
            allow_test_engine,
            engine,
            quiet,
            gpu_layers,
            kernels,
            storage,
            speculative,
            speculative_lookup,
            kv_precision,
            draft_model,
            mmproj,
            image,
        } => run(
            model,
            prompt.clone(),
            memory_budget.as_deref(),
            *context,
            *max_output,
            *allow_test_engine,
            engine.as_deref(),
            *quiet,
            *gpu_layers,
            kernels.as_deref(),
            storage.as_deref(),
            *speculative,
            *speculative_lookup,
            kv_precision.as_deref(),
            draft_model.as_deref(),
            mmproj.as_deref(),
            image,
            json,
            data_dir,
        ),
        Cmd::Serve {
            port,
            allow_test_engine,
            engine,
            probe_only,
            keep_alive,
            max_loaded_models,
            no_pressure_unload,
            gpu_layers,
            kernels,
            storage,
            speculative,
            speculative_lookup,
            decode_slots,
            memory_budget,
            context,
            kv_precision,
            no_auth,
            draft_model,
            mmproj,
        } => serve(
            *port,
            *allow_test_engine,
            engine.as_deref(),
            *probe_only,
            keep_alive,
            *max_loaded_models,
            *no_pressure_unload,
            *gpu_layers,
            kernels.as_deref(),
            storage.as_deref(),
            *speculative,
            *speculative_lookup,
            *decode_slots,
            memory_budget.as_deref(),
            *context,
            kv_precision.as_deref(),
            *no_auth,
            draft_model.as_deref(),
            mmproj.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Launch {
            tool,
            model,
            config,
            port,
            context,
            kv_precision,
            memory_budget,
            args,
        } => crate::launch::run_launch(crate::launch::LaunchOptions {
            tool: tool.as_deref(),
            model: model.as_deref(),
            config_only: *config,
            port: *port,
            context: *context,
            kv_precision,
            memory_budget: memory_budget.as_deref(),
            passthrough: args,
            json,
            data_dir,
        }),
        Cmd::Verify {
            model,
            memory_budget,
            context,
            positions,
            generate,
            reference,
            tolerance,
            bawleycore_profile,
            kv_precision,
            held_out,
            kernels,
            storage,
        } => verify(
            model,
            memory_budget.as_deref(),
            *context,
            *positions,
            *generate,
            *reference,
            *tolerance,
            bawleycore_profile,
            kv_precision,
            *held_out,
            kernels.as_deref(),
            storage.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Bench {
            model,
            suite,
            input,
            output,
            repetitions,
            memory_budget,
            context,
            allow_test_engine,
            engine,
            gpu_layers,
            kernels,
            storage,
            kv_precision,
            ignore_eos,
            speculative,
            speculative_lookup,
            draft_model,
        } => bench(
            model,
            suite,
            *input,
            *output,
            *repetitions,
            memory_budget.as_deref(),
            *context,
            *allow_test_engine,
            engine,
            *gpu_layers,
            kernels.as_deref(),
            storage.as_deref(),
            kv_precision.as_deref(),
            *ignore_eos,
            *speculative,
            *speculative_lookup,
            draft_model.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Stats {
            model,
            engine,
            tokens,
            kernels,
            storage,
        } => stats(
            model,
            engine,
            *tokens,
            kernels.as_deref(),
            storage.as_deref(),
            json,
            data_dir,
        ),
        Cmd::Cache { cmd } => match cmd {
            CacheCmd::List => cache_list(json, data_dir),
            CacheCmd::Prune { dry_run } => cache_prune(*dry_run, json, data_dir),
        },
        Cmd::WorkerReference { socket, engine } => {
            let kind = match bawley_backend::BackendId::parse(engine) {
                Some(bawley_backend::BackendId::ReferenceTest) => {
                    bawley_backend::EngineKind::ReferenceTest
                }
                Some(bawley_backend::BackendId::BawleyCore) => {
                    bawley_backend::EngineKind::BawleyCore
                }
                Some(bawley_backend::BackendId::LlamaCpp) => bawley_backend::EngineKind::LlamaCpp,
                None => {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!("unknown worker engine {engine:?}"),
                    ))
                }
            };
            bawley_supervisor::worker_host::run_worker(socket, kind)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

/// Resolve the requested budget: explicit argument, else the
/// hardware-adaptive default (ADR-006).
fn resolve_budget(runtime: &Runtime, requested: Option<&str>) -> Result<Bytes> {
    match requested {
        Some(text) => Bytes::parse(text),
        None => Ok(runtime.default_budget),
    }
}

fn open_layout(data_dir: Option<&Path>) -> Result<StoreLayout> {
    let layout = match data_dir {
        Some(dir) => StoreLayout::open(dir),
        None => StoreLayout::resolve()?,
    };
    layout.ensure()?;
    Ok(layout)
}

/// Parse the `--engine` selection into (backend kind, placement).
/// - "isolated" / "reference-test": reference test engine in a worker process
/// - "in-process": reference test engine in the CLI process (debugging)
/// - "bawleycore": experimental custom executor (isolated worker)
/// - "llama" / "llama.cpp": pinned llama.cpp reference (isolated worker)
fn parse_engine(engine: &str) -> Result<(bawley_backend::EngineKind, EngineMode)> {
    use bawley_backend::EngineKind;
    match engine {
        "isolated" | "reference-test" => Ok((EngineKind::ReferenceTest, EngineMode::Isolated)),
        "in-process" => Ok((EngineKind::ReferenceTest, EngineMode::InProcess)),
        "bawleycore" => Ok((EngineKind::BawleyCore, EngineMode::Isolated)),
        "llama" | "llama.cpp" => Ok((EngineKind::LlamaCpp, EngineMode::Isolated)),
        other => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "unknown engine {other:?}; use 'reference-test' (alias 'isolated'), 'in-process', 'bawleycore', or 'llama'"
            ),
        )),
    }
}

fn open_runtime(
    data_dir: Option<&Path>,
    engine: &str,
    allow_test_engine: bool,
) -> Result<Arc<Runtime>> {
    open_runtime_with_options(
        data_dir,
        engine,
        allow_test_engine,
        bawley_supervisor::options::ExecutionOptions::default(),
    )
}

fn open_runtime_with_options(
    data_dir: Option<&Path>,
    engine: &str,
    allow_test_engine: bool,
    execution: bawley_supervisor::options::ExecutionOptions,
) -> Result<Arc<Runtime>> {
    let (engine_kind, engine_mode) = parse_engine(engine)?;
    Runtime::open(RuntimeOptions {
        data_dir: data_dir.map(|d| d.to_path_buf()),
        engine_mode,
        engine_kind,
        worker_exe: std::env::current_exe().ok(),
        queue_capacity: 4,
        allow_test_engine,
        execution,
        ..Default::default()
    })
}

/// `--keep-alive`: the shared keep-alive grammar (`forever`, negative,
/// `0`, seconds, or `s`/`m`/`h` suffixes). `None` keeps an idle model
/// until it must make room.
fn parse_keep_alive(value: &str) -> Result<Option<std::time::Duration>> {
    bawley_supervisor::runtime::parse_keep_alive(value)
}

/// Build the typed execution options for run/bench/stats/verify from CLI
/// flags. One resolver, validated against the selected engine, shared by
/// every command; workers are loaded from exactly these options.
fn execution_options(
    engine: &str,
    gpu_layers: Option<i32>,
    kernels: Option<&str>,
    storage: Option<&str>,
    speculative: bool,
    speculative_lookup: bool,
) -> Result<bawley_supervisor::options::ExecutionOptions> {
    use bawley_supervisor::options::ExecutionOptions;
    let (kind, _) = parse_engine(engine)?;
    let kernels = match kernels {
        Some(k) => Some(bawley_core::KernelSelection::parse(k).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kernels {k:?}; use auto, scalar, neon, or metal"),
            )
        })?),
        None => None,
    };
    let storage = match storage {
        Some(st) => Some(bawley_core::StorageSelection::parse(st).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --storage {st:?}; use auto, mapped, or owned"),
            )
        })?),
        None => None,
    };
    let options = ExecutionOptions {
        kernels,
        storage,
        gpu_layers,
        speculative: speculative.then_some(true),
        speculative_lookup: speculative_lookup.then_some(true),
        ..Default::default()
    };
    options.validate(kind)?;
    Ok(options)
}

fn resolve_draft_model_path(data_dir: Option<&Path>, draft_ref: &str) -> Result<String> {
    let p = Path::new(draft_ref);
    if p.exists() {
        return Ok(p.display().to_string());
    }
    let layout = open_layout(data_dir)?;
    let id = aliases::resolve_reference(&layout, draft_ref)?;
    Ok(layout.artifact_payload_path(&id).display().to_string())
}

// ---------------- doctor ----------------

fn doctor(probe_storage: bool, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let profile = device::detect(layout.root())?;
    let kernels = bawley_planner::kernel_registry::KernelRegistry::builtin()?;
    let adapters = bawley_manifest::adapter::AdapterRegistry::builtin()?;
    let curl = bawley_store::download::CurlFetcher::discover()
        .map(|f| f.path().display().to_string())
        .unwrap_or_else(|_| "unavailable".to_string());

    let mut storage_probe = None;
    if probe_storage {
        storage_probe = Some(run_storage_probe(&layout)?);
    }

    if json {
        let mut value = serde_json::to_value(&profile)
            .map_err(|e| bawley_manifest::error::json_error(e, ErrorCode::Internal, "device"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "kernels".into(),
                serde_json::json!(kernels
                    .kernels
                    .iter()
                    .map(|k| serde_json::json!({"id": k.id, "status": k.status}))
                    .collect::<Vec<_>>()),
            );
            obj.insert(
                "adapters".into(),
                serde_json::json!(adapters
                    .all()
                    .iter()
                    .map(|a| serde_json::json!({
                        "id": a.id,
                        "architecture": a.architecture,
                        "status": a.status,
                        "certification": a.certification.state,
                    }))
                    .collect::<Vec<_>>()),
            );
            obj.insert("curl".into(), serde_json::json!(curl));
            obj.insert(
                "data_dir".into(),
                serde_json::json!(layout.root().display().to_string()),
            );
            obj.insert(
                "storage_probe".into(),
                serde_json::to_value(&storage_probe).unwrap_or(serde_json::Value::Null),
            );
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&value).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }

    println!(
        "Bawley doctor — {} ({} cores, {} RAM), {} {} ({})",
        profile.chip,
        profile.cpu_cores_total,
        Bytes(profile.memory_bytes),
        profile.os_name,
        profile.os_version,
        profile.os_build
    );
    println!("data directory: {}", layout.root().display());
    println!(
        "storage: {} — {} free of {} ({})",
        profile.storage.path_class,
        Bytes(profile.storage.free_bytes),
        Bytes(profile.storage.total_bytes),
        profile.capabilities["storage"].detail
    );
    println!("pressure: {}", profile.pressure);
    println!("thermal: {}", profile.thermal_start);
    println!(
        "gpu family (estimate): {} — {}",
        profile.gpu.family_estimate, profile.gpu.family_source
    );
    println!("curl: {curl}");
    println!("adapters:");
    for a in adapters.all() {
        println!(
            "  {} ({}): {} — certification {}",
            a.id, a.architecture, a.status, a.certification.state
        );
    }
    let unavailable: Vec<String> = profile
        .capabilities
        .iter()
        .filter(|(_, c)| c.status == CapabilityStatusKind::Unavailable)
        .map(|(k, c)| format!("{k} ({})", c.detail))
        .collect();
    if !unavailable.is_empty() {
        println!("unavailable signals (recorded honestly, never guessed):");
        for u in unavailable {
            println!("  {u}");
        }
    }
    if let Some(p) = &storage_probe {
        println!(
            "storage probe (bounded, opt-in): write {:.0} MB/s, read {:.0} MB/s (logical file I/O, not physical SSD counters)",
            p.write_mb_s, p.read_mb_s
        );
    }
    println!(
        "kernel work packages: {} specified, {} implemented",
        kernels.kernels.len(),
        kernels.kernels.iter().filter(|k| k.is_available()).count()
    );
    println!(
        "status: no certified execution engine in this build; the reference test engine (synthetic output) is available with --allow-test-engine."
    );
    Ok(ExitCode::SUCCESS)
}

#[derive(serde::Serialize)]
struct StorageProbe {
    bytes: u64,
    write_mb_s: f64,
    read_mb_s: f64,
}

fn run_storage_probe(layout: &StoreLayout) -> Result<StorageProbe> {
    const PROBE_BYTES: u64 = 64 * 1024 * 1024;
    layout.ensure_space_for(Bytes(PROBE_BYTES), &layout.tmp_dir())?;
    let path = layout.tmp_dir().join("storage-probe.bin");
    // Bounded and explicit: a temporary file inside the store's own tmp area.
    let payload = vec![0xA5u8; 1024 * 1024];
    let t0 = Instant::now();
    {
        let mut f = std::fs::File::create(&path).map_err(BawleyError::from)?;
        let mut written = 0u64;
        while written < PROBE_BYTES {
            f.write_all(&payload).map_err(BawleyError::from)?;
            written += payload.len() as u64;
        }
        f.sync_all().map_err(BawleyError::from)?;
    }
    let write_s = t0.elapsed().as_secs_f64().max(1e-9);
    let t1 = Instant::now();
    {
        let mut f = std::fs::File::open(&path).map_err(BawleyError::from)?;
        let mut buf = vec![0u8; payload.len()];
        let mut read = 0u64;
        while read < PROBE_BYTES {
            f.read_exact(&mut buf).map_err(BawleyError::from)?;
            read += buf.len() as u64;
        }
    }
    let read_s = t1.elapsed().as_secs_f64().max(1e-9);
    let _ = std::fs::remove_file(&path);
    Ok(StorageProbe {
        bytes: PROBE_BYTES,
        write_mb_s: PROBE_BYTES as f64 / 1e6 / write_s,
        read_mb_s: PROBE_BYTES as f64 / 1e6 / read_s,
    })
}

// ---------------- inspect ----------------

fn kv_summary(v: &GgufValue) -> serde_json::Value {
    match v {
        GgufValue::Array(items) => serde_json::json!({"array_len": items.len()}),
        GgufValue::String(s) => {
            let mut t = s.clone();
            t.truncate(120);
            serde_json::json!(t)
        }
        other => serde_json::to_value(other).unwrap_or(serde_json::Value::Null),
    }
}

fn inspect(path: &Path, json: bool) -> Result<ExitCode> {
    let mut file = std::fs::File::open(path).map_err(|e| {
        BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("cannot open {}: {e}", path.display()),
        )
        .with_source(e)
    })?;
    let mut magic = [0u8; 4];
    let read = file.read(&mut magic).map_err(BawleyError::from)?;
    if read != 4 {
        return Err(BawleyError::new(
            ErrorCode::InvalidArtifact,
            "file is smaller than any known model header",
        ));
    }

    if &magic == gguf::GGUF_MAGIC {
        let insp = gguf::inspect(path, &gguf::Limits::default())?;
        let stats = insp.tensor_stats();
        if json {
            let meta: Vec<serde_json::Value> = insp
                .metadata
                .iter()
                .map(|kv| {
                    serde_json::json!({
                        "key": kv.key,
                        "type": kv.value.type_name(),
                        "value": kv_summary(&kv.value),
                    })
                })
                .collect();
            let tensors: Vec<serde_json::Value> = insp
                .tensors
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "name": t.name,
                        "dims": t.dims,
                        "type": t.type_name,
                        "offset": t.offset,
                        "bytes": t.byte_size,
                    })
                })
                .collect();
            let out = serde_json::json!({
                "format": "gguf",
                "version": insp.version,
                "architecture": insp.arch_id(),
                "name": insp.model_name(),
                "context_length": insp.advertised_context_length(),
                "alignment": insp.alignment,
                "header_bytes": insp.header_bytes,
                "data_start": insp.data_start,
                "file_len": insp.file_len,
                "identity_hash": insp.identity_hash()?.as_str(),
                "tensor_index_hash": insp.tensor_index_hash()?.as_str(),
                "metadata_hash": insp.metadata_hash()?.as_str(),
                "tokenizer_hash": insp.tokenizer_hash()?.map(|i| i.as_str().to_string()),
                "tensor_stats": stats,
                "layout_warnings": insp.layout_warnings,
                "tensors": tensors,
                "metadata": meta,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&out).map_err(|e| {
                    bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
                })?
            );
        } else {
            println!("format: GGUF v{}", insp.version);
            println!(
                "architecture: {}",
                insp.arch_id().unwrap_or_else(|| "unknown".into())
            );
            if let Some(name) = insp.model_name() {
                println!("name: {name}");
            }
            if let Some(ctx) = insp.advertised_context_length() {
                println!("advertised context: {ctx}");
            }
            println!(
                "tensors: {} ({} payload)",
                stats.total_tensors,
                Bytes(stats.total_bytes)
            );
            println!("tensor types:");
            for (t, bytes) in &stats.by_type {
                println!("  {t}: {}", Bytes(*bytes));
            }
            println!("tensor roles:");
            for (c, bytes) in &stats.by_class {
                println!("  {c}: {}", Bytes(*bytes));
            }
            println!("identity: {}", insp.identity_hash()?);
            for w in &insp.layout_warnings {
                println!("warning: {w}");
            }
        }
        Ok(ExitCode::SUCCESS)
    } else {
        let insp = bawley_manifest::safetensors::inspect(path)?;
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&insp).map_err(|e| {
                    bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
                })?
            );
        } else {
            println!("format: safetensors");
            println!("tensors: {}", insp.tensors.len());
            println!("payload: {}", Bytes(insp.tensor_stats().total_bytes));
            if let Some(arch) = insp.arch_id() {
                println!("architecture (from metadata): {arch}");
            } else {
                println!(
                    "architecture: unknown (safetensors carries no standard architecture field; an adapter is required for planning)"
                );
            }
        }
        Ok(ExitCode::SUCCESS)
    }
}

// ---------------- import / pack ----------------

fn resolve_cli_engine_and_kernels<'a>(
    engine: Option<&'a str>,
    kernels: Option<&'a str>,
    storage: Option<&'a str>,
    allow_test_engine: bool,
) -> (&'a str, Option<&'a str>) {
    let eng = match engine {
        Some(e) => e,
        None if allow_test_engine => "isolated",
        None => "bawleycore",
    };
    let kern = match kernels {
        Some(k) => Some(k),
        None if eng == "bawleycore"
            && storage.is_none()
            && cfg!(all(target_os = "macos", target_arch = "aarch64")) =>
        {
            Some("metal")
        }
        None => None,
    };
    (eng, kern)
}

fn resolve_or_import_artifact(
    runtime: &Runtime,
    model: &str,
) -> Result<(
    bawley_manifest::records::ModelArtifact,
    bawley_manifest::adapter::AdapterSpec,
)> {
    match runtime.resolve_artifact(model) {
        Ok(found) => Ok(found),
        Err(err) => {
            let path = Path::new(model);
            if path.is_file() {
                let registry = bawley_manifest::adapter::AdapterRegistry::builtin()?;
                let outcome =
                    import_local(&runtime.layout, &registry, path, &ImportOptions::default())?;
                runtime.resolve_artifact(outcome.artifact.artifact_id.as_str())
            } else {
                Err(err)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pull_cmd(
    reference: Option<&str>,
    list: bool,
    alias: Option<String>,
    file: Option<&str>,
    quant: Option<&str>,
    revision: &str,
    sha256: Option<&str>,
    token: Option<&str>,
    quiet: bool,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    if list {
        if json {
            let entries: Vec<serde_json::Value> = crate::pull::CATALOG
                .iter()
                .map(|e| {
                    serde_json::json!({
                        "tag": e.tag,
                        "repo": e.repo,
                        "quant": e.quant,
                        "notes": e.notes,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({"catalog": entries})).map_err(
                    |e| bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
                )?
            );
        } else {
            println!(
                "{:<16} {:<38} {:<8} NOTES",
                "TAG", "HUGGING FACE REPO", "QUANT"
            );
            for e in crate::pull::CATALOG {
                println!("{:<16} {:<38} {:<8} {}", e.tag, e.repo, e.quant, e.notes);
            }
            println!("\nPull any tag with: bawley pull <tag>  (or any hf://org/repo:FILE.gguf)");
        }
        return Ok(ExitCode::SUCCESS);
    }
    let Some(reference) = reference else {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "missing pull reference",
        )
        .with_action("Pass a catalog tag (`bawley pull --list`), `org/repo:FILE.gguf`, or an https:// URL."));
    };
    let layout = open_layout(data_dir)?;
    let out = crate::pull::run_pull(
        &layout,
        &crate::pull::PullArgs {
            reference,
            alias,
            file,
            quant,
            revision,
            expected_sha256: sha256,
            token,
            quiet,
            json,
        },
    )?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        let already = out["already_present"].as_bool().unwrap_or(false);
        let id = out["artifact"]["artifact_id"].as_str().unwrap_or("");
        let alias = out["alias"].as_str().unwrap_or("");
        let verified = out["sha256_verified"].as_bool().unwrap_or(false);
        println!(
            "{} {alias} ({id})",
            if already {
                "already present:"
            } else {
                "pulled:"
            }
        );
        println!("  source: {}", out["source_uri"].as_str().unwrap_or(""));
        println!(
            "  sha256: {}",
            if verified {
                "verified"
            } else {
                "not provided by source (local content digest recorded)"
            }
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn import(
    path: &Path,
    alias: Option<String>,
    license: Option<String>,
    revision: Option<String>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let registry = bawley_manifest::adapter::AdapterRegistry::builtin()?;
    let outcome = import_local(
        &layout,
        &registry,
        path,
        &ImportOptions {
            alias,
            license,
            revision,
            ..Default::default()
        },
    )?;
    if json {
        let out = serde_json::json!({
            "artifact": outcome.artifact,
            "installed_path": outcome.installed_path.display().to_string(),
            "already_present": outcome.already_present,
            "resumed": outcome.resumed,
            "warnings": outcome.warnings,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        println!(
            "{} {}",
            if outcome.already_present {
                "already imported:"
            } else {
                "imported:"
            },
            outcome.artifact.artifact_id
        );
        println!("  file: {}", outcome.installed_path.display());
        println!(
            "  architecture: {}",
            outcome
                .artifact
                .arch_id
                .clone()
                .unwrap_or_else(|| "unknown".into())
        );
        if let Some(g) = &outcome.artifact.geometry {
            println!(
                "  geometry: {} layers, {} kv heads, head dim {}, experts {:?}",
                g.layers, g.kv_head_count, g.key_length, g.expert_count
            );
        }
        if outcome.resumed {
            println!("  resumed from an interrupted import");
        }
        for w in &outcome.warnings {
            println!("  warning: {w}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn pack(model: &str, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let id = aliases::resolve_reference(&layout, model)?;
    let artifact = aliases::load_manifest(&layout, &id)?;
    let (updated, outcome) = pack_artifact(&layout, &artifact, &PackOptions::default())?;
    let info = updated.packed.clone().expect("pack recorded");
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "artifact_id": id.as_str(),
                "packed": info,
                "already_packed": outcome.already_packed,
                "resumed": outcome.resumed,
            }))
            .map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        println!(
            "{} {} ({} segments, {} total)",
            if outcome.already_packed {
                "already packed:"
            } else {
                "packed:"
            },
            id,
            info.segments,
            Bytes(info.file_bytes)
        );
        if outcome.resumed {
            println!("  resumed from an interrupted pack");
        }
    }
    Ok(ExitCode::SUCCESS)
}

// ---------------- plan ----------------

fn plan(
    model: &str,
    memory_budget: Option<&str>,
    context: u64,
    max_output: u64,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let runtime = open_runtime(data_dir, "in-process", true)?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, max_output)?;

    // Persist the plan record (inspectable, immutable).
    let dir = runtime.layout.plans_dir();
    std::fs::create_dir_all(&dir).map_err(BawleyError::from)?;
    let path = dir.join(format!("{}.json", plan.plan_id.as_str()));
    let bytes = serde_json::to_vec_pretty(&plan).map_err(|e| {
        bawley_manifest::error::json_error(e, ErrorCode::Internal, "plan serialization")
    })?;
    std::fs::write(&path, bytes).map_err(BawleyError::from)?;

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&plan).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        runtime.shutdown();
        return Ok(ExitCode::SUCCESS);
    }

    println!("plan {} ({})", plan.plan_id, plan.confidence.as_str());
    println!(
        "  model: {} ({}, {})",
        artifact
            .model_name
            .clone()
            .unwrap_or_else(|| artifact.file_name.clone()),
        plan.adapter_id,
        artifact
            .quant_label
            .clone()
            .unwrap_or_else(|| "unknown".into())
    );
    println!(
        "  mode: {} | class: {} | engine: {}",
        plan.mode.as_str(),
        plan.performance_class.as_str(),
        plan.engine.engine
    );
    println!(
        "  context: {} total (input {} + output {})",
        plan.context.total_context, plan.context.max_input_tokens, plan.context.max_output_tokens
    );
    println!(
        "  budget: {} = reservation {} + overhead {} + safety reserve {} (headroom {})",
        plan.budget.requested_budget,
        plan.budget.reservation,
        plan.budget.overhead_estimate,
        plan.budget.safety_reserve,
        plan.budget.headroom()
    );
    for (k, v) in plan.budget.reservation_breakdown.as_map() {
        if v > 0 {
            println!("    {k}: {}", Bytes(v));
        }
    }
    println!(
        "  cache policy: {} (prefetch {}, in-flight protected {})",
        plan.cache_policy.policy, plan.cache_policy.prefetch, plan.cache_policy.protect_in_flight
    );
    if !plan.engine.required_kernels.is_empty() {
        println!(
            "  required kernels: {} — implemented in this build: none",
            plan.engine.required_kernels.join(", ")
        );
    }
    if !plan.engine.required_transforms.is_empty() {
        println!(
            "  required transforms (part of the execution contract): {}",
            plan.engine.required_transforms.join(", ")
        );
    }
    println!("  reason: {}", plan.reason);
    if let Some(r) = &plan.rejection {
        println!("  rejection[{}]: {}", r.code, r.message);
    }
    println!("  assumptions:");
    for a in &plan.assumptions {
        println!("    - {a}");
    }
    println!("  invalidated by:");
    for c in &plan.invalidation_conditions {
        println!("    - {c}");
    }
    println!("  saved: {}", path.display());
    runtime.shutdown();
    Ok(ExitCode::SUCCESS)
}

// ---------------- run ----------------

#[allow(clippy::too_many_arguments)]
fn run(
    model: &str,
    prompt: Option<String>,
    memory_budget: Option<&str>,
    context: u64,
    max_output: u64,
    allow_test_engine: bool,
    engine: Option<&str>,
    quiet: bool,
    gpu_layers: Option<i32>,
    kernels: Option<&str>,
    storage: Option<&str>,
    speculative: bool,
    speculative_lookup: bool,
    kv_precision: Option<&str>,
    draft_model: Option<&str>,
    mmproj: Option<&str>,
    images: &[PathBuf],
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let (engine, kernels) =
        resolve_cli_engine_and_kernels(engine, kernels, storage, allow_test_engine);
    let mut execution = execution_options(
        engine,
        gpu_layers,
        kernels,
        storage,
        speculative,
        speculative_lookup,
    )?;
    if let Some(dm) = draft_model {
        execution.draft_model = Some(resolve_draft_model_path(data_dir, dm)?);
        let (kind, _) = parse_engine(engine)?;
        execution.validate(kind)?;
    }
    if let Some(mp) = mmproj {
        execution.mmproj = Some(mp.to_string());
    }
    let mut image_payloads = Vec::with_capacity(images.len());
    for img_path in images {
        let bytes = std::fs::read(img_path).map_err(BawleyError::from)?;
        image_payloads.push(bytes);
    }
    if let Some(kv) = kv_precision {
        if !matches!(kv, "f32" | "f16" | "q8_0") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kv-precision {kv:?}; use f32, f16, or q8_0"),
            ));
        }
        execution.kv_precision = Some(kv.to_string());
    }
    let runtime = open_runtime_with_options(data_dir, engine, allow_test_engine, execution)?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, max_output)?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;

    let prompt = match prompt {
        Some(p) => p,
        None => {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(BawleyError::from)?;
            if buf.trim().is_empty() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "no prompt: pass --prompt or pipe text on stdin",
                ));
            }
            buf
        }
    };
    let identity = runtime.engine_identity();
    let synthetic = bawley_backend::is_synthetic_engine(&identity.engine);
    // Raw completion stays distinct from chat completion: the prompt is
    // tokenized as-is and no chat template is applied. Real backends go
    // through the model bundle (reference-first tokenizer; special-token
    // spellings map to their vocabulary ids); the synthetic engine keeps
    // deterministic synthetic tokens (no vocabulary executes).
    let prompt_tokens = if synthetic {
        let tokens = bawley_supervisor::engine::synthetic_prompt_tokens(&prompt, 4096);
        bawley_supervisor::bundle::check_allowance(tokens.len() as u64, max_output, context)?;
        tokens
    } else {
        let bundle = bawley_supervisor::bundle::ModelBundle::open(&runtime.layout, &artifact)?;
        if !quiet {
            eprintln!("note: {}", bundle.note);
        }
        let spec = bawley_supervisor::bundle::RequestSpec::raw(
            &bundle,
            prompt.clone(),
            max_output,
            Vec::new(),
            0,
            bawley_backend::SamplingPolicy::default(),
            false,
            context,
        )?;
        spec.prompt_tokens
    };

    if !quiet {
        if synthetic {
            eprintln!(
                "reference test engine — synthetic output; no model weights are executed (plan {}, mode {})",
                plan.plan_id.short(),
                plan.mode.as_str()
            );
        } else {
            eprintln!(
                "backend {} [{}] — real weights executed; uncertified kernels and quality (plan {}, mode {})",
                identity.engine,
                identity.kernels.join(","),
                plan.plan_id.short(),
                plan.mode.as_str()
            );
        }
    }

    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let ticket = runtime.submit()?;
    let run = runtime.start_run(
        &ticket,
        plan.clone(),
        artifact_ref,
        bawley_supervisor::runtime::RunRequest {
            prompt_tokens,
            max_output_tokens: max_output,
            stop: Vec::new(),
            seed: 0,
            sampling: bawley_backend::SamplingPolicy::default(),
            ignore_eos: false,
            keep_alive: None,
            response_format: None,
            images: image_payloads,
        },
    )?;

    let mut last_state = String::new();
    let mut stderr = std::io::stderr();
    let mut stdout = std::io::stdout();
    let mut committed: u64 = 0;
    let mut collected_text = String::new();
    let started = Instant::now();
    let outcome_reason;

    loop {
        if INTERRUPTED.load(Ordering::SeqCst) {
            run.request_cancel();
        }
        match run.events.recv_timeout(Duration::from_millis(100)) {
            Ok(RunEvent::State(s)) => {
                if s != last_state && !quiet {
                    let _ = writeln!(stderr, "· {s}");
                }
                last_state = s;
            }
            Ok(RunEvent::Token { text, .. }) => {
                committed += 1;
                if json {
                    // Machine mode: the full JSON record is the only stdout
                    // output; tokens are collected into it.
                    collected_text.push_str(&text);
                } else {
                    let _ = stdout.write_all(text.as_bytes());
                    let _ = stdout.flush();
                }
            }
            Ok(RunEvent::Done {
                reason,
                committed: c,
                generated: _,
                timing: _,
            }) => {
                committed = c;
                outcome_reason = reason;
                break;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                if !json {
                    let _ = writeln!(stdout);
                }
                runtime.shutdown();
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "request_id": run.request_id,
                            "committed": run.committed.load(Ordering::Relaxed),
                            "error": {"code": code, "message": message, "action": action},
                        }))
                        .map_err(|e| {
                            bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
                        })?
                    );
                }
                return Err(BawleyError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                outcome_reason = "error".to_string();
                break;
            }
        }
    }
    if !json {
        let _ = writeln!(stdout);
    }
    let elapsed = started.elapsed();

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "request_id": run.request_id,
                "session_id": run.session_id.as_str(),
                "plan_id": plan.plan_id.as_str(),
                "reason": outcome_reason,
                "committed_tokens": committed,
                "text": collected_text,
                "elapsed_ms": elapsed.as_millis() as u64,
                "backend": identity.engine,
                "certified": identity.certified,
                "synthetic_output": synthetic,
            }))
            .map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else if !quiet {
        let tps = committed as f64 / elapsed.as_secs_f64().max(1e-9);
        eprintln!(
            "done: {outcome_reason}, {committed} tokens committed in {:.2}s ({tps:.1} tok/s, {} back end{})",
            elapsed.as_secs_f64(),
            identity.engine,
            if synthetic { ", synthetic output" } else { ", uncertified" }
        );
    }
    runtime.shutdown();

    if INTERRUPTED.load(Ordering::SeqCst) {
        return Ok(ExitCode::from(130));
    }
    Ok(ExitCode::SUCCESS)
}

// ---------------- serve ----------------

static SERVE_SHUTDOWN: OnceLock<Arc<AtomicBool>> = OnceLock::new();

#[allow(clippy::too_many_arguments)]
fn serve(
    port: u16,
    allow_test_engine: bool,
    engine: Option<&str>,
    probe_only: bool,
    keep_alive: &str,
    max_loaded_models: usize,
    no_pressure_unload: bool,
    gpu_layers: Option<i32>,
    kernels: Option<&str>,
    storage: Option<&str>,
    speculative: bool,
    speculative_lookup: bool,
    decode_slots: u32,
    memory_budget: Option<&str>,
    context: u64,
    kv_precision: Option<&str>,
    no_auth: bool,
    draft_model: Option<&str>,
    mmproj: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let (engine, kernels) =
        resolve_cli_engine_and_kernels(engine, kernels, storage, allow_test_engine);
    let (engine_kind, engine_mode) = parse_engine(engine)?;
    let mut execution = execution_options(
        engine,
        gpu_layers,
        kernels,
        storage,
        speculative,
        speculative_lookup,
    )?;
    if let Some(dm) = draft_model {
        execution.draft_model = Some(resolve_draft_model_path(data_dir, dm)?);
        execution.validate(engine_kind)?;
    }
    if let Some(mp) = mmproj {
        execution.mmproj = Some(mp.to_string());
    }
    if decode_slots > 1 {
        execution.decode_slots = Some(decode_slots);
    }
    if let Some(kv) = kv_precision {
        if !matches!(kv, "f32" | "f16" | "q8_0") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kv-precision {kv:?}; use f32, f16, or q8_0"),
            ));
        }
        execution.kv_precision = Some(kv.to_string());
    }
    let default_budget = match memory_budget {
        Some(raw) => Some(Bytes::parse(raw)?),
        None => None,
    };
    let queue_capacity = 4usize.max((decode_slots as usize).saturating_mul(2));
    let runtime = Runtime::open(RuntimeOptions {
        data_dir: data_dir.map(|d| d.to_path_buf()),
        engine_mode,
        engine_kind,
        worker_exe: std::env::current_exe().ok(),
        queue_capacity,
        allow_test_engine,
        execution,
        default_budget,
        default_context: context,
        keep_alive: parse_keep_alive(keep_alive)?,
        max_loaded_models,
        pressure_unload: !no_pressure_unload,
        ..Default::default()
    })?;
    let server =
        bawley_supervisor::api::ApiServer::bind_with_auth(runtime.clone(), port, None, !no_auth)?;
    let addr = server.local_addr();
    let token_file = bawley_supervisor::api::token_file_path(&runtime);

    let identity = runtime.engine_identity();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "listening": addr.to_string(),
                "token_file": token_file.display().to_string(),
                "auth_required": !no_auth,
                "allow_test_engine": allow_test_engine,
                "engine_mode": runtime.engine_mode_label_str(),
                "backend": identity.engine,
                "certified": identity.certified,
                "default_budget_bytes": runtime.default_budget.bytes(),
            }))
            .map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        println!("bawley serve: listening on http://{addr}");
        if no_auth {
            println!("auth: DISABLED (--no-auth, loopback 127.0.0.1 only)");
        } else {
            println!(
                "token file: {} (Authorization: Bearer <token> or x-api-key: <token>)",
                token_file.display()
            );
        }
        println!("routes:");
        println!(
            "  OpenAI:    GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings"
        );
        println!("  Anthropic: POST /v1/messages");
        println!(
            "  Ollama:    GET /, GET /api/version, GET /api/tags, GET /api/ps, POST /api/show, POST /api/generate, POST /api/chat, POST /api/embed, POST /api/embeddings"
        );
        println!("  Control:   GET /healthz, GET /control/status, POST /control/load, POST /control/unload, POST /control/cancel");
        println!(
            "engine: {} ({}) | test-engine accepted: {}",
            identity.engine,
            runtime.engine_mode_label_str(),
            if allow_test_engine {
                "yes (synthetic output)"
            } else {
                "no"
            }
        );
        println!(
            "default request budget: {} (hardware-adaptive; override via --memory-budget)",
            runtime.default_budget
        );
        if no_auth {
            println!("connect: OLLAMA_HOST=http://{addr}  OPENAI_BASE_URL=http://{addr}/v1  ANTHROPIC_BASE_URL=http://{addr}");
        } else {
            println!(
                "connect: export BAWLEY_TOKEN=$(cat \"{}\")",
                token_file.display()
            );
            println!("         OPENAI_BASE_URL=http://{addr}/v1 OPENAI_API_KEY=$BAWLEY_TOKEN");
            println!(
                "         ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_AUTH_TOKEN=$BAWLEY_TOKEN"
            );
        }
        println!("press ctrl-c to stop");
    }

    if probe_only {
        runtime.shutdown();
        return Ok(ExitCode::SUCCESS);
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let _ = SERVE_SHUTDOWN.set(shutdown.clone());
    let result = server.serve(shutdown);
    runtime.shutdown();
    result?;
    Ok(ExitCode::SUCCESS)
}

/// Called from the SIGINT handler path via the global flag.
pub fn serve_shutdown_flag() -> Option<&'static Arc<AtomicBool>> {
    SERVE_SHUTDOWN.get()
}

// ---------------- bench ----------------

#[allow(clippy::too_many_arguments)]
fn bench(
    model: &str,
    suite: &str,
    input: u32,
    output: u32,
    repetitions: u32,
    memory_budget: Option<&str>,
    context: u64,
    allow_test_engine: bool,
    engine: &str,
    gpu_layers: Option<i32>,
    kernels: Option<&str>,
    storage: Option<&str>,
    kv_precision: Option<&str>,
    ignore_eos: bool,
    speculative: bool,
    speculative_lookup: bool,
    draft_model: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    if suite != "standard-v1" {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("unknown suite {suite:?}; this build provides standard-v1"),
        ));
    }
    let mut execution = execution_options(
        engine,
        gpu_layers,
        kernels,
        storage,
        speculative,
        speculative_lookup,
    )?;
    if let Some(dm) = draft_model {
        execution.draft_model = Some(resolve_draft_model_path(data_dir, dm)?);
        let (kind, _) = parse_engine(engine)?;
        execution.validate(kind)?;
    }
    if let Some(kv) = kv_precision {
        if !matches!(kv, "f32" | "f16" | "q8_0") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kv-precision {kv:?}; use f32, f16, or q8_0"),
            ));
        }
        execution.kv_precision = Some(kv.to_string());
    }
    // Benchmarks repeat the same prompt: BawleyCore's prefix cache would turn
    // warm repetitions into hidden cache hits, so it is off for bench.
    if parse_engine(engine)?.0 == bawley_backend::EngineKind::BawleyCore {
        execution.prefix_cache = Some(false);
    }
    let runtime = open_runtime_with_options(data_dir, engine, allow_test_engine, execution)?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, output as u64)?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;

    let options = BenchOptions {
        input_tokens: input,
        output_tokens: output,
        repetitions,
        suite: suite.to_string(),
        ignore_eos,
        ..Default::default()
    };
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let record = run_and_record(&runtime, &plan, &artifact_ref, &options)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&record).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
    } else {
        println!("{}", format_summary(&record));
        println!(
            "record: {}",
            runtime
                .layout
                .bench_dir()
                .join(format!("{}.json", record.run_id.as_str()))
                .display()
        );
    }
    runtime.shutdown();
    Ok(ExitCode::SUCCESS)
}

// ---------------- verify ----------------

#[allow(clippy::too_many_arguments)]
fn verify(
    model: &str,
    memory_budget: Option<&str>,
    context: u64,
    positions: u64,
    generate: u64,
    reference: bool,
    tolerance: f64,
    bawleycore_profile: &str,
    kv_precision: &str,
    held_out: bool,
    kernels: Option<&str>,
    storage: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let selection = execution_options("bawleycore", None, kernels, storage, false, false)?;
    let runtime = open_runtime_with_options(data_dir, "bawleycore", false, selection.clone())?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, generate.max(1))?;
    runtime.plan_admitted(&plan)?;
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let report = if reference {
        let profile = bawley_core::forward::NumericalProfile::parse(bawleycore_profile)
            .ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "unknown bawleycore profile {bawleycore_profile:?}; use \"llama-cpu\", \"oracle-f32\" or \"metal-f16-act\" (the unified engine's Metal GEMM profile; with --kernels metal the default resolves to it)"
                    ),
                )
            })?;
        let options = bawley_supervisor::verify::ReferenceCompareOptions {
            max_score_positions: positions,
            generate_tokens: generate,
            max_abs_tolerance: if tolerance > 0.0 {
                Some(tolerance)
            } else {
                None
            },
            bawleycore_profile: profile,
            kv_precision: kv_precision.to_string(),
            held_out,
            bawleycore_kernels: selection.kernels,
            bawleycore_storage: selection.storage,
            ..Default::default()
        };
        runtime.run_reference_comparison(&plan, &artifact_ref, &options)?
    } else {
        let options = bawley_supervisor::verify::VerifyOptions {
            max_score_positions: positions,
            generate_tokens: generate,
            kernels: selection.kernels,
            storage: selection.storage,
            ..Default::default()
        };
        runtime.run_equivalence(&plan, &artifact_ref, &options)?
    };
    let passed = report.passed.unwrap_or(false);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
    } else {
        println!("{}", bawley_supervisor::verify::format_report(&report));
        println!(
            "record: {}",
            runtime
                .layout
                .records_dir()
                .join("verify")
                .join(format!("{}.json", report.run_id.as_str()))
                .display()
        );
    }
    runtime.shutdown();
    if !passed {
        return Ok(ExitCode::from(1));
    }
    Ok(ExitCode::SUCCESS)
}

// ---------------- stats ----------------

fn stats(
    model: &str,
    engine: &str,
    tokens: u64,
    kernels: Option<&str>,
    storage: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let mut execution = execution_options(engine, None, kernels, storage, false, false)?;
    if !engine.starts_with("llama") {
        execution.profile = Some(true);
    }
    let runtime = if engine.starts_with("llama") {
        open_runtime_with_options(data_dir, engine, false, execution)?
    } else {
        open_runtime_with_options(data_dir, engine, true, execution)?
    };
    let budget = runtime.default_budget;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, 512, tokens.max(1))?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;

    // Probe with exact in-vocabulary ids (tokenizer-independent).
    let payload = runtime.layout.artifact_payload_path(&artifact.artifact_id);
    let insp = gguf::inspect(&payload, &gguf::Limits::default())?;
    let vocab = insp.vocabulary_len().unwrap_or(16).max(16);
    let prompt: Vec<u32> = (0..tokens.max(1))
        .map(|i| ((i * 37 + 5) % vocab) as u32)
        .collect();

    let artifact_ref = bawley_backend::ArtifactRef::from_record(&artifact, &payload);
    let ticket = runtime.submit()?;
    let run = runtime.start_run(
        &ticket,
        plan.clone(),
        artifact_ref,
        bawley_supervisor::runtime::RunRequest {
            prompt_tokens: prompt,
            max_output_tokens: tokens.max(1),
            stop: Vec::new(),
            seed: 0,
            sampling: bawley_backend::SamplingPolicy::default(),
            ignore_eos: false,
            keep_alive: None,
            response_format: None,
            images: Vec::new(),
        },
    )?;
    let committed;
    let reason = loop {
        match run.events.recv_timeout(std::time::Duration::from_secs(900)) {
            Ok(bawley_supervisor::runtime::RunEvent::Token { .. }) => {}
            Ok(bawley_supervisor::runtime::RunEvent::State(_)) => {}
            Ok(bawley_supervisor::runtime::RunEvent::Done {
                reason,
                committed: c,
                generated: _,
                timing: _,
            }) => {
                committed = c;
                break reason;
            }
            Ok(bawley_supervisor::runtime::RunEvent::Error {
                code,
                message,
                action,
            }) => {
                runtime.shutdown();
                return Err(BawleyError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action));
            }
            Err(e) => {
                runtime.shutdown();
                return Err(BawleyError::new(
                    ErrorCode::WorkerFailed,
                    format!("probe run ended without Done: {e}"),
                ));
            }
        }
    };
    let backend_stats = runtime.backend_stats();
    let identity = runtime.engine_identity();

    let mut value = serde_json::json!({
        "engine": identity.engine,
        "build_id": identity.build_id,
        "reason": reason.as_str(),
        "committed_tokens": committed,
        "stats": backend_stats,
    });
    let profile = value
        .get("stats")
        .and_then(|s| s.get("profile"))
        .filter(|p| !p.is_null())
        .cloned();
    if let Some(profile) = profile {
        if let Some(obj) = value.as_object_mut() {
            obj.insert("profile".into(), profile);
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&value).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
    } else {
        println!(
            "backend {} ({}) — {} committed tokens in the probe",
            identity.engine, identity.build_id, committed
        );
        if let Some(stats) = value.get("stats").and_then(|s| s.as_object()) {
            for key in [
                "logical_read_bytes",
                "blocks_loaded",
                "cache_hits",
                "cache_misses",
                "evictions",
                "in_flight_leases",
                "buffer_releases",
                "released_bytes",
                "kv_precision",
                "threads",
                "kernel_impl",
                "numerical_profile",
            ] {
                if let Some(v) = stats.get(key) {
                    println!("  {key}: {v}");
                }
            }
        }
        if let Some(storage) = value
            .get("stats")
            .and_then(|s| s.get("storage"))
            .and_then(|s| s.as_object())
        {
            println!("  storage:");
            for (k, v) in storage {
                println!("    {k}: {v}");
            }
        }
        if let Some(profile) = value.get("profile").and_then(|p| p.as_object()) {
            println!("  profile:");
            for (k, v) in profile {
                println!("    {k}: {v}");
            }
        }
    }
    runtime.shutdown();
    Ok(ExitCode::SUCCESS)
}

// ---------------- cache ----------------

fn cache_list(json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let inv = cache::inventory(&layout)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&inv).map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
        return Ok(ExitCode::SUCCESS);
    }
    if inv.artifacts.is_empty() {
        println!("no installed artifacts");
    } else {
        println!("installed artifacts:");
        for a in &inv.artifacts {
            println!(
                "  {}  {}  {}  {}{}",
                &a.artifact_id[..12],
                a.alias.clone().unwrap_or_else(|| "-".into()),
                a.quant_label.clone().unwrap_or_else(|| "?".into()),
                Bytes(a.bytes),
                if a.has_pack {
                    format!(" (+pack {})", Bytes(a.pack_bytes))
                } else {
                    String::new()
                }
            );
        }
    }
    println!(
        "totals: artifacts {} | packs {} | tmp {} | downloads {} | reclaimable ~{}",
        Bytes(inv.artifact_bytes),
        Bytes(inv.pack_bytes),
        Bytes(inv.tmp_bytes),
        Bytes(inv.download_bytes),
        Bytes(inv.reclaimable_bytes)
    );
    Ok(ExitCode::SUCCESS)
}

fn cache_prune(dry_run: bool, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let report = cache::prune(
        &layout,
        dry_run,
        Duration::from_secs(DEFAULT_PRUNE_AGE_SECS),
    )?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{}: {} entries, {} {}",
        if dry_run { "dry-run" } else { "pruned" },
        report.removed.len(),
        Bytes(report.bytes_reclaimed),
        if dry_run {
            "would be reclaimed"
        } else {
            "reclaimed"
        }
    );
    for e in &report.removed {
        println!("  {} ({})", e.path, Bytes(e.bytes));
    }
    if report.skipped_active > 0 {
        println!(
            "{} active or protected entries were skipped (artifacts and source files are never removed)",
            report.skipped_active
        );
    }
    Ok(ExitCode::SUCCESS)
}

// ---------------- list / rm / ps / chat ----------------

fn list_models_cmd(json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let reg = aliases::AliasRegistry::load(&layout)?;
    let mut rev: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for (alias, id) in &reg.aliases {
        rev.entry(id.as_str().to_string())
            .or_default()
            .push(alias.clone());
    }
    let manifests = aliases::list_manifests(&layout)?;
    if json {
        let rows: Vec<serde_json::Value> = manifests
            .iter()
            .map(|m| {
                let id = m.artifact_id.as_str();
                serde_json::json!({
                    "aliases": rev.get(id).cloned().unwrap_or_default(),
                    "artifact_id": id,
                    "arch_id": m.arch_id,
                    "quant_label": m.quant_label,
                    "file_bytes": m.file_bytes,
                    "context_length": m.advertised_context_length,
                    "file_name": m.file_name,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({"models": rows})).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }
    if manifests.is_empty() {
        println!("no models installed yet. Pull one with: bawley pull --list");
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{:<24} {:<14} {:<10} {:<8} {:<10} CONTEXT",
        "NAME", "ID", "ARCH", "QUANT", "SIZE"
    );
    for m in &manifests {
        let id = m.artifact_id.as_str();
        let name = rev
            .get(id)
            .and_then(|v| v.first())
            .cloned()
            .unwrap_or_else(|| m.file_name.clone());
        let short_id = &id[..id.len().min(12)];
        let arch = m.arch_id.as_deref().unwrap_or("unknown");
        let quant = m.quant_label.as_deref().unwrap_or("unknown");
        let ctx = m
            .advertised_context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| "-".into());
        println!(
            "{:<24} {:<14} {:<10} {:<8} {:<10} {}",
            name,
            short_id,
            arch,
            quant,
            Bytes(m.file_bytes),
            ctx
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn rm_model_cmd(model: &str, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let report = aliases::remove_model(&layout, model)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
    } else {
        println!(
            "removed {} (reclaimed {}, aliases removed: {})",
            report.artifact_id,
            Bytes(report.reclaimed_bytes),
            if report.removed_aliases.is_empty() {
                "none".to_string()
            } else {
                report.removed_aliases.join(", ")
            }
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn ps_cmd(port: u16, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let token_path = layout.control_dir().join("api-token");
    let token = std::fs::read_to_string(&token_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| {
        BawleyError::new(
            ErrorCode::Unavailable,
            format!("no local bawley server listening on 127.0.0.1:{port}: {e}"),
        )
        .with_action("Start one with `bawley serve` (or pass `--port` if running on another port).")
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let auth_hdr = token
        .as_deref()
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "GET /control/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Connection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(BawleyError::from)?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(BawleyError::from)?;
    let body = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&raw);
    let val: serde_json::Value = serde_json::from_str(body).map_err(|e| {
        bawley_manifest::error::json_error(e, ErrorCode::Internal, "control/status response")
    })?;
    if !raw.starts_with("HTTP/1.1 200") {
        let msg = val["error"]["message"]
            .as_str()
            .unwrap_or("server rejected /control/status");
        return Err(BawleyError::new(ErrorCode::Unavailable, msg.to_string()));
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&val).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }
    let reg = aliases::AliasRegistry::load(&layout).unwrap_or_default();
    let rev: std::collections::BTreeMap<&str, &str> = reg
        .aliases
        .iter()
        .map(|(a, id)| (id.as_str(), a.as_str()))
        .collect();
    let loaded = val["loaded_models"].as_array().cloned().unwrap_or_default();
    if loaded.is_empty() {
        println!(
            "bawley serve on 127.0.0.1:{port}: no models currently loaded (governor: {})",
            val["governor_state"].as_str().unwrap_or("unknown")
        );
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{:<24} {:<14} {:<12} {:<10} EXPIRES",
        "NAME", "ID", "MEMORY", "IDLE"
    );
    for m in &loaded {
        let id = m["artifact_id"].as_str().unwrap_or("");
        let name = rev.get(id).copied().unwrap_or(&id[..id.len().min(12)]);
        let bytes = m["charged_bytes"].as_u64().unwrap_or(0);
        let idle_s = m["idle_ms"].as_u64().unwrap_or(0) / 1000;
        let exp = match m["expires_in_ms"].as_u64() {
            Some(ms) => format!("{}s", ms / 1000),
            None => "forever".into(),
        };
        println!(
            "{:<24} {:<14} {:<12} {:<10} {}",
            name,
            &id[..id.len().min(12)],
            Bytes(bytes),
            format!("{idle_s}s"),
            exp
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn unload_cmd(
    model: Option<&str>,
    port: u16,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let token_path = layout.control_dir().join("api-token");
    let token = std::fs::read_to_string(&token_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| {
        BawleyError::new(
            ErrorCode::Unavailable,
            format!("no local bawley server listening on 127.0.0.1:{port}: {e}"),
        )
        .with_action("Start one with `bawley serve` (or pass `--port` if running on another port).")
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let auth_hdr = token
        .as_deref()
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let payload = match model {
        Some(m) => serde_json::json!({"model": m}).to_string(),
        None => "{}".to_string(),
    };
    let req = format!(
        "POST /control/unload HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(req.as_bytes())
        .map_err(BawleyError::from)?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(BawleyError::from)?;
    let body = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&raw);
    let val: serde_json::Value = serde_json::from_str(body).map_err(|e| {
        bawley_manifest::error::json_error(e, ErrorCode::Internal, "control/unload response")
    })?;
    if !raw.starts_with("HTTP/1.1 200") {
        let msg = val["error"]["message"]
            .as_str()
            .unwrap_or("server rejected /control/unload");
        let code_str = val["error"]["code"].as_str().unwrap_or("");
        let code =
            serde_json::from_value::<ErrorCode>(serde_json::Value::String(code_str.to_string()))
                .unwrap_or(ErrorCode::Unavailable);
        let mut err = BawleyError::new(code, msg.to_string());
        if let Some(action) = val["error"]["action"].as_str() {
            err = err.with_action(action.to_string());
        }
        return Err(err);
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&val).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }
    let unloaded = val["unloaded"].as_u64().unwrap_or(0);
    match (model, unloaded) {
        (Some(m), 0) => println!("model {m} was not loaded on 127.0.0.1:{port}"),
        (Some(m), n) => println!("unloaded {m} ({n} worker stopped) on 127.0.0.1:{port}"),
        (None, 0) => println!("no idle loaded models to unload on 127.0.0.1:{port}"),
        (None, n) => println!("unloaded {n} idle model(s) on 127.0.0.1:{port}"),
    }
    Ok(ExitCode::SUCCESS)
}

fn info_cmd(model: &str, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let id = match aliases::resolve_reference(&layout, model) {
        Ok(id) => id,
        Err(err) => {
            let path = Path::new(model);
            if path.is_file() {
                return inspect(path, json);
            }
            return Err(err);
        }
    };
    let artifact = aliases::load_manifest(&layout, &id)?;
    let reg = aliases::AliasRegistry::load(&layout).unwrap_or_default();
    let model_aliases: Vec<String> = reg
        .aliases
        .iter()
        .filter(|(_, aid)| aid.as_str() == id.as_str())
        .map(|(a, _)| a.clone())
        .collect();
    let registry = bawley_manifest::adapter::AdapterRegistry::builtin()?;
    let adapter_cert = artifact
        .arch_id
        .as_deref()
        .and_then(|a| registry.find(a))
        .map(|a| a.certification_state());
    let payload_path = layout.artifact_payload_path(&id);

    // Best-effort header inspection for tensor breakdown and chat template
    // recognition (never loads weights).
    let mut tensor_stats_val: Option<serde_json::Value> = None;
    let mut template_id: Option<&'static str> = None;
    let mut template_declared = false;
    let mut supports_tools = false;
    if matches!(artifact.format, bawley_manifest::records::ModelFormat::Gguf)
        && payload_path.is_file()
    {
        if let Ok(insp) = gguf::inspect(&payload_path, &Default::default()) {
            if let Ok(stats) = serde_json::to_value(insp.tensor_stats()) {
                tensor_stats_val = Some(stats);
            }
            if let Some(GgufValue::String(raw_tmpl)) = insp
                .metadata
                .iter()
                .find(|kv| kv.key == "tokenizer.chat_template")
                .map(|kv| &kv.value)
            {
                template_declared = !raw_tmpl.is_empty();
                if let Some(recognized) =
                    bawley_supervisor::bundle::ChatTemplate::recognize(raw_tmpl)
                {
                    template_id = Some(recognized.id());
                    supports_tools = recognized.supports_tools();
                }
            }
        }
    }

    if json {
        let out = serde_json::json!({
            "artifact": artifact,
            "aliases": model_aliases,
            "payload_path": payload_path.display().to_string(),
            "adapter_certification": adapter_cert,
            "chat_template": {
                "declared": template_declared,
                "recognized": template_id,
                "supports_tools": supports_tools,
            },
            "tensor_stats": tensor_stats_val,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| {
                bawley_manifest::error::json_error(e, ErrorCode::Internal, "json")
            })?
        );
        return Ok(ExitCode::SUCCESS);
    }

    println!(
        "model: {}",
        artifact
            .model_name
            .as_deref()
            .unwrap_or(&artifact.file_name)
    );
    println!("artifact id: {}", artifact.artifact_id);
    println!(
        "aliases: {}",
        if model_aliases.is_empty() {
            "(none)".to_string()
        } else {
            model_aliases.join(", ")
        }
    );
    println!(
        "format: {:?} | architecture: {} | quantization: {}",
        artifact.format,
        artifact.arch_id.as_deref().unwrap_or("unknown"),
        artifact.quant_label.as_deref().unwrap_or("unknown"),
    );
    println!(
        "size: {} | advertised context: {}",
        Bytes(artifact.file_bytes),
        artifact
            .advertised_context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| "unknown".into())
    );
    if let Some(g) = &artifact.geometry {
        println!(
            "geometry: {} layers, {} attention heads, {} kv heads, head dim {}/{}",
            g.layers, g.head_count, g.kv_head_count, g.key_length, g.value_length,
        );
        if let Some(attn) = g.attention_layers {
            println!(
                "hybrid stack: {} attention layers + {} recurrent layers (state {})",
                attn,
                g.layers.saturating_sub(attn),
                Bytes(g.state_bytes.unwrap_or(0))
            );
        }
        if let Some(exp) = g.expert_count {
            println!(
                "moe: {} experts ({} active per token)",
                exp,
                g.expert_used_per_token
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".into())
            );
        }
    }
    if let Some(cert) = adapter_cert {
        println!("adapter state: {:?}", cert);
    }
    println!(
        "chat template: {} (tools: {})",
        match (template_declared, template_id) {
            (_, Some(id)) => format!("recognized ({id})"),
            (true, None) => "declared (unrecognized by built-in templates)".into(),
            (false, None) => "none declared".into(),
        },
        if supports_tools { "yes" } else { "no" }
    );
    if let Some(packed) = &artifact.packed {
        println!(
            "packed: {} segments ({})",
            packed.segments,
            Bytes(packed.file_bytes)
        );
    }
    if !artifact.source.uri.is_empty() {
        println!("source: {}", artifact.source.uri);
    }
    println!("payload: {}", payload_path.display());
    Ok(ExitCode::SUCCESS)
}

fn alias_cmd(source: &str, target: &str, json: bool, data_dir: Option<&Path>) -> Result<ExitCode> {
    let layout = open_layout(data_dir)?;
    let id = aliases::resolve_reference(&layout, source)?;
    let mut reg = aliases::AliasRegistry::load(&layout)?;
    reg.set(target, id.clone())?;
    reg.save(&layout)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "source": source,
                "alias": target,
                "artifact_id": id.as_str(),
            }))
            .map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        println!("aliased {target} -> {} (zero disk copy)", id.short());
    }
    Ok(ExitCode::SUCCESS)
}

#[allow(clippy::too_many_arguments)]
fn embed_cmd(
    model: &str,
    input: Option<&str>,
    raw: bool,
    memory_budget: Option<&str>,
    context: u64,
    engine: Option<&str>,
    kernels: Option<&str>,
    kv_precision: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    let text = match input {
        Some(t) => t.to_string(),
        None => {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(BawleyError::from)?;
            if buf.is_empty() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "no input text: pass --input or pipe text on stdin",
                ));
            }
            buf
        }
    };
    let (engine, kernels) = resolve_cli_engine_and_kernels(engine, kernels, None, false);
    let (engine_kind, engine_mode) = parse_engine(engine)?;
    let mut execution = execution_options(engine, None, kernels, None, false, false)?;
    if let Some(kv) = kv_precision {
        if !matches!(kv, "f32" | "f16" | "q8_0") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kv-precision {kv:?}; use f32, f16, or q8_0"),
            ));
        }
        execution.kv_precision = Some(kv.to_string());
    }
    let runtime = Runtime::open(RuntimeOptions {
        data_dir: data_dir.map(|d| d.to_path_buf()),
        engine_mode,
        engine_kind,
        worker_exe: std::env::current_exe().ok(),
        allow_test_engine: false,
        execution,
        default_context: context,
        ..Default::default()
    })?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, 1)?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;
    let bundle = runtime.open_bundle(&artifact)?;
    let tokens = {
        let guard = bundle.lock().expect("bundle lock");
        guard.encode(&text, false)?
    };
    if tokens.is_empty() {
        runtime.shutdown();
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "embedding input tokenized to zero tokens",
        ));
    }
    if tokens.len() as u64 > context {
        runtime.shutdown();
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "input tokenized to {} tokens, exceeding --context {context}",
                tokens.len()
            ),
        )
        .with_action("Shorten the input or raise --context."));
    }
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let started = Instant::now();
    let (embedding, identity) = runtime.embed(
        &plan,
        &artifact_ref,
        &tokens,
        !raw,
        Some(Some(Duration::ZERO)),
    )?;
    let elapsed = started.elapsed();
    let l2_norm = embedding
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "model": model,
                "artifact_id": artifact.artifact_id.as_str(),
                "dimensions": embedding.len(),
                "normalized": !raw,
                "l2_norm": l2_norm,
                "prompt_tokens": tokens.len(),
                "elapsed_ms": elapsed.as_millis() as u64,
                "backend": identity.engine,
                "kernels": identity.kernels,
                "pooling": "last_token_final_norm",
                "embedding": embedding,
            }))
            .map_err(|e| bawley_manifest::error::json_error(
                e,
                ErrorCode::Internal,
                "json"
            ))?
        );
    } else {
        let preview: Vec<String> = embedding
            .iter()
            .take(8)
            .map(|v| format!("{v:+.6}"))
            .collect();
        println!(
            "embedding: {} dimensions (l2_norm {:.6}, {}, {} prompt tokens, {:.1} ms)",
            embedding.len(),
            l2_norm,
            if raw { "raw" } else { "l2-normalized" },
            tokens.len(),
            elapsed.as_secs_f64() * 1000.0
        );
        println!("preview[0..{}]: [{}]", preview.len(), preview.join(", "));
        println!("(pass --json for the full vector)");
    }
    runtime.shutdown();
    Ok(ExitCode::SUCCESS)
}

#[allow(clippy::too_many_arguments)]
fn chat_cmd(
    model: &str,
    system: Option<&str>,
    single_message: Option<&str>,
    temperature: f32,
    top_p: Option<f32>,
    memory_budget: Option<&str>,
    context: u64,
    max_output: u64,
    allow_test_engine: bool,
    engine: Option<&str>,
    kernels: Option<&str>,
    speculative: bool,
    speculative_lookup: bool,
    kv_precision: Option<&str>,
    draft_model: Option<&str>,
    mmproj: Option<&str>,
    json: bool,
    data_dir: Option<&Path>,
) -> Result<ExitCode> {
    use bawley_supervisor::bundle::{ChatMessageSpec, ChatRole, RequestSpec};
    use std::io::BufRead;

    let (engine, kernels) =
        resolve_cli_engine_and_kernels(engine, kernels, None, allow_test_engine);
    let (engine_kind, engine_mode) = parse_engine(engine)?;
    let mut execution =
        execution_options(engine, None, kernels, None, speculative, speculative_lookup)?;
    if let Some(dm) = draft_model {
        execution.draft_model = Some(resolve_draft_model_path(data_dir, dm)?);
        execution.validate(engine_kind)?;
    }
    if let Some(mp) = mmproj {
        execution.mmproj = Some(mp.to_string());
    }
    if let Some(kv) = kv_precision {
        if !matches!(kv, "f32" | "f16" | "q8_0") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown --kv-precision {kv:?}; use f32, f16, or q8_0"),
            ));
        }
        execution.kv_precision = Some(kv.to_string());
    }
    let runtime = Runtime::open(RuntimeOptions {
        data_dir: data_dir.map(|d| d.to_path_buf()),
        engine_mode,
        engine_kind,
        worker_exe: std::env::current_exe().ok(),
        allow_test_engine,
        execution,
        default_context: context,
        default_max_output: max_output,
        ..Default::default()
    })?;
    let budget = resolve_budget(&runtime, memory_budget)?;
    let (artifact, adapter) = resolve_or_import_artifact(&runtime, model)?;
    let plan = runtime.plan_for(&artifact, &adapter, budget, context, max_output)?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;
    let bundle = runtime.open_bundle(&artifact)?;
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let sampling = bawley_backend::SamplingPolicy { temperature, top_p };
    sampling.validate()?;

    let mut history: Vec<ChatMessageSpec> = Vec::new();
    if let Some(sys) = system {
        if !sys.trim().is_empty() {
            history.push(ChatMessageSpec::text(ChatRole::System, sys));
        }
    }

    let run_turn = |user_text: &str,
                    history: &mut Vec<ChatMessageSpec>|
     -> Result<(String, u64, u64, Duration)> {
        history.push(ChatMessageSpec::text(ChatRole::User, user_text));
        let seed = bawley_manifest::ids::now_unix_ms();
        let spec = {
            let guard = bundle.lock().expect("bundle lock");
            RequestSpec::chat_with_options(
                &guard,
                history.clone(),
                &[],
                None,
                max_output,
                Vec::new(),
                seed,
                sampling,
                !json,
                context,
            )?
        };
        let prompt_tokens = spec.prompt_tokens.len() as u64;
        let ticket = runtime.submit()?;
        let started = Instant::now();
        let active = runtime.start_run(
            &ticket,
            plan.clone(),
            artifact_ref.clone(),
            bawley_supervisor::runtime::RunRequest {
                prompt_tokens: spec.prompt_tokens,
                max_output_tokens: spec.max_output_tokens,
                stop: spec.stop,
                seed: spec.seed,
                sampling: spec.sampling,
                ignore_eos: false,
                keep_alive: None,
                response_format: None,
                images: Vec::new(),
            },
        )?;
        let mut reply = String::new();
        let mut committed = 0u64;
        let stdout = std::io::stdout();
        let mut out_handle = stdout.lock();
        loop {
            if INTERRUPTED.load(Ordering::SeqCst) {
                active.request_cancel();
                break;
            }
            match active.events.recv_timeout(Duration::from_millis(50)) {
                Ok(RunEvent::Token { text, .. }) => {
                    reply.push_str(&text);
                    if !json {
                        let _ = out_handle.write_all(text.as_bytes());
                        let _ = out_handle.flush();
                    }
                }
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done { committed: c, .. }) => {
                    committed = c;
                    break;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    history.pop();
                    return Err(BawleyError::new(
                        serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                            .unwrap_or(ErrorCode::WorkerFailed),
                        message,
                    )
                    .with_action(action));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        if !json {
            let _ = writeln!(out_handle);
        }
        history.push(ChatMessageSpec::text(ChatRole::Assistant, reply.clone()));
        Ok((reply, prompt_tokens, committed, started.elapsed()))
    };

    if let Some(msg) = single_message {
        let (reply, prompt_tokens, committed, elapsed) = run_turn(msg, &mut history)?;
        if json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "model": model,
                    "reply": reply,
                    "prompt_tokens": prompt_tokens,
                    "committed_tokens": committed,
                    "elapsed_ms": elapsed.as_millis() as u64,
                }))
                .map_err(|e| bawley_manifest::error::json_error(
                    e,
                    ErrorCode::Internal,
                    "json"
                ))?
            );
        } else {
            let tps = committed as f64 / elapsed.as_secs_f64().max(1e-9);
            eprintln!(
                "[{prompt_tokens} prompt + {committed} output tok in {:.2}s ({tps:.1} tok/s)]",
                elapsed.as_secs_f64()
            );
        }
        runtime.shutdown();
        return Ok(ExitCode::SUCCESS);
    }

    eprintln!(
        "bawley chat: {model} (mode {}, budget {}, ctx {context}). Commands: /clear, /help, /exit",
        plan.mode.as_str(),
        budget
    );
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        if INTERRUPTED.load(Ordering::SeqCst) {
            break;
        }
        eprint!(">>> ");
        let _ = std::io::stderr().flush();
        line.clear();
        let n = reader.read_line(&mut line).map_err(BawleyError::from)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/exit" | "/quit" => break,
            "/clear" => {
                history.retain(|m| m.role == ChatRole::System);
                eprintln!("(conversation cleared)");
                continue;
            }
            "/help" => {
                eprintln!("Commands: /clear (reset history), /exit or /quit (exit), Ctrl-D (EOF)");
                continue;
            }
            _ => {}
        }
        match run_turn(trimmed, &mut history) {
            Ok((_reply, prompt_tokens, committed, elapsed)) => {
                let tps = committed as f64 / elapsed.as_secs_f64().max(1e-9);
                eprintln!(
                    "[{prompt_tokens} prompt + {committed} output tok in {:.2}s ({tps:.1} tok/s)]",
                    elapsed.as_secs_f64()
                );
            }
            Err(e) => {
                eprintln!("error[{}]: {}", e.code(), e.message());
            }
        }
    }
    runtime.shutdown();
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::parse_keep_alive;
    use std::time::Duration;

    #[test]
    fn keep_alive_parses_durations_zero_and_forever() {
        assert_eq!(
            parse_keep_alive("30s").unwrap(),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse_keep_alive("5m").unwrap(),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_keep_alive("2h").unwrap(),
            Some(Duration::from_secs(7200))
        );
        assert_eq!(parse_keep_alive("0").unwrap(), Some(Duration::ZERO));
        assert_eq!(parse_keep_alive("forever").unwrap(), None);
        assert_eq!(
            parse_keep_alive("45").unwrap(),
            Some(Duration::from_secs(45))
        );
        assert_eq!(
            parse_keep_alive("-1").unwrap(),
            None,
            "negative keeps (Ollama)"
        );
        assert_eq!(parse_keep_alive("-5m").unwrap(), None);
        for bad in [
            "",
            "m",
            "-",
            "1.5h",
            "5d",
            "99999999999999999h",
            "31d",
            "1000h",
        ] {
            assert!(parse_keep_alive(bad).is_err(), "{bad:?}");
        }
    }
}
