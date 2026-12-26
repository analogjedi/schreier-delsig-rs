// SPDX-License-Identifier: MPL-2.0
//! `sd-toolbox` — Agent-first EDA CLI for the Rust port of Richard Schreier's
//! MATLAB Sigma-Delta Toolbox (`delsig`).

use sigma_delta_toolbox::agent::{
    catalog_json, dispatch_op_with_opts, op_schema_json, run_benchmarks, run_pipeline_with_opts,
};
use sigma_delta_toolbox::demos::{list_demos, run_demo};
use sigma_delta_toolbox::json::{parse_json, Json, MAX_JSON_BYTES};
use std::collections::BTreeMap;
use std::io::Read;

fn print_usage() {
    eprintln!(
        r#"sd-toolbox — High-Performance Rust Sigma-Delta Toolbox (Agent-first EDA CLI)
Port of Richard Schreier's MATLAB Delta Sigma Toolbox (delsig)

USAGE:
  sd-toolbox catalog [--compact]
      Emit machine-readable JSON catalog of all operations, parameters, and demos.

  sd-toolbox schema [<op>] [--compact]
      Emit machine-readable JSON Schema (types, bounds, enums, oneOf) for an operation or all ops.

  sd-toolbox run <op> [--input '<json>' | --file <path>] [--no-fs-writes] [--compact]
      Execute any toolbox operation (e.g. synthesizeNTF, realizeNTF, scaleABCD,
      simulateDSM, simulateSNR, predictSNR, realizeNTF_ct, designHBF, find2dPIS,
      simulateMS, simulateESL, edaFlow). Reads JSON from stdin if neither --input nor --file is given.

  sd-toolbox pipeline [--input '<json>' | --file <path>] [--no-fs-writes] [--compact]
      Execute a multi-step ordered JSON pipeline with `$step_id.field` variable references.

  sd-toolbox eda-flow [--input '<json>' | --file <path>] [--no-fs-writes] [--compact]
      Shortcut for `run edaFlow` (end-to-end synthesis -> realization -> scaling ->
      SNR verification -> Verilog-A parameter export + optional SVG plots).

  sd-toolbox demo <name | all | list> [--svg-dir <dir>] [--compact]
      Run any demo (`dsdemo1..8`, `dsexample1..4`, `demoLPandBP`, `demo22mash`).

  sd-toolbox bench [--compact]
      Run performance & accuracy benchmark suite (reports Msamples/sec and latencies).
"#
    );
}

fn make_parse_err(op_opt: Option<&str>, msg: String) -> Json {
    let mut err = BTreeMap::new();
    err.insert("code".into(), Json::Str("PARSE_ERROR".into()));
    err.insert("message".into(), Json::Str(msg));
    let mut m = BTreeMap::new();
    m.insert("ok".into(), Json::Bool(false));
    if let Some(op) = op_opt {
        m.insert("op".into(), Json::Str(op.to_string()));
    }
    m.insert("error".into(), Json::Obj(err));
    Json::Obj(m)
}

fn read_json_arg(args: &[String]) -> Result<Json, String> {
    let cap = (MAX_JSON_BYTES + 1) as u64;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--input" || args[i] == "-i" {
            let raw = args
                .get(i + 1)
                .ok_or("Missing JSON string after --input")?;
            if raw.len() > MAX_JSON_BYTES {
                return Err(format!(
                    "JSON --input size {} exceeds limit of {} bytes",
                    raw.len(),
                    MAX_JSON_BYTES
                ));
            }
            return parse_json(raw);
        }
        if args[i] == "--file" || args[i] == "-f" {
            let path = args
                .get(i + 1)
                .ok_or("Missing file path after --file")?;
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("Failed to stat '{}': {}", path, e))?;
            if meta.len() > MAX_JSON_BYTES as u64 {
                return Err(format!(
                    "JSON file '{}' size {} exceeds limit of {} bytes",
                    path,
                    meta.len(),
                    MAX_JSON_BYTES
                ));
            }
            let file = std::fs::File::open(path)
                .map_err(|e| format!("Failed to open '{}': {}", path, e))?;
            let mut raw = String::new();
            file.take(cap)
                .read_to_string(&mut raw)
                .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
            if raw.len() > MAX_JSON_BYTES {
                return Err(format!(
                    "JSON file '{}' exceeds limit of {} bytes",
                    path, MAX_JSON_BYTES
                ));
            }
            return parse_json(&raw);
        }
        i += 1;
    }
    if !atty_stdin() {
        let mut raw_bytes = Vec::new();
        std::io::stdin()
            .lock()
            .take(cap)
            .read_to_end(&mut raw_bytes)
            .map_err(|e| format!("Failed to read stdin: {}", e))?;
        if raw_bytes.len() > MAX_JSON_BYTES {
            return Err(format!(
                "JSON stdin exceeds limit of {} bytes",
                MAX_JSON_BYTES
            ));
        }
        let buf = String::from_utf8(raw_bytes)
            .map_err(|e| format!("Invalid UTF-8 on stdin: {}", e))?;
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            return parse_json(trimmed);
        }
    }
    Ok(Json::Obj(BTreeMap::new()))
}

fn atty_stdin() -> bool {
    use std::io::IsTerminal;
    std::io::stdin().is_terminal()
}

fn emit(val: &Json, compact: bool) {
    use std::io::{BufWriter, Write};
    let stdout = std::io::stdout();
    let mut writer = BufWriter::with_capacity(65_536, stdout.lock());
    let _ = if compact {
        val.write_compact_io(&mut writer)
    } else {
        val.write_pretty_io(&mut writer)
    };
    let _ = writer.write_all(b"\n");
    let _ = writer.flush();
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "--help" || argv[0] == "-h" || argv[0] == "help" {
        print_usage();
        return;
    }

    let compact = argv.iter().any(|a| a == "--compact");
    let allow_fs_writes = !argv.iter().any(|a| a == "--no-fs-writes");
    let cmd = argv[0].as_str();

    match cmd {
        "catalog" => {
            emit(&catalog_json(), compact);
        }

        "schema" => {
            let op_arg = argv
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.as_str());
            let out = op_schema_json(op_arg);
            let ok = out.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
            emit(&out, compact);
            if !ok {
                std::process::exit(1);
            }
        }

        "run" => {
            let Some(op) = argv.get(1) else {
                emit(&make_parse_err(None, "`sd-toolbox run <op>` requires an operation name".into()), compact);
                std::process::exit(2);
            };
            let json_in = match read_json_arg(&argv[2..]) {
                Ok(j) => j,
                Err(e) => {
                    emit(&make_parse_err(Some(op), e), compact);
                    std::process::exit(1);
                }
            };
            let out = dispatch_op_with_opts(op, &json_in, allow_fs_writes);
            let ok = out.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            emit(&out, compact);
            if !ok {
                std::process::exit(1);
            }
        }

        "eda-flow" | "edaflow" => {
            let json_in = match read_json_arg(&argv[1..]) {
                Ok(j) => j,
                Err(e) => {
                    emit(&make_parse_err(Some("edaFlow"), e), compact);
                    std::process::exit(1);
                }
            };
            let out = dispatch_op_with_opts("edaFlow", &json_in, allow_fs_writes);
            let ok = out.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            emit(&out, compact);
            if !ok {
                std::process::exit(1);
            }
        }

        "pipeline" => {
            let json_in = match read_json_arg(&argv[1..]) {
                Ok(j) => j,
                Err(e) => {
                    emit(&make_parse_err(Some("pipeline"), e), compact);
                    std::process::exit(1);
                }
            };
            let out = run_pipeline_with_opts(&json_in, allow_fs_writes);
            let ok = out.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            emit(&out, compact);
            if !ok {
                std::process::exit(1);
            }
        }

        "demo" => {
            let target = argv.get(1).map(|s| s.as_str()).unwrap_or("list");
            let svg_dir = argv
                .windows(2)
                .find(|w| w[0] == "--svg-dir")
                .map(|w| w[1].clone());

            if target == "list" {
                let items: Vec<Json> = list_demos()
                    .into_iter()
                    .map(|(n, d)| {
                        let mut m = BTreeMap::new();
                        m.insert("name".into(), Json::Str(n.into()));
                        m.insert("description".into(), Json::Str(d.into()));
                        Json::Obj(m)
                    })
                    .collect();
                let mut m = BTreeMap::new();
                m.insert("ok".into(), Json::Bool(true));
                m.insert("demos".into(), Json::Arr(items));
                emit(&Json::Obj(m), compact);
                return;
            }

            let names: Vec<String> = if target.eq_ignore_ascii_case("all") {
                list_demos().into_iter().map(|(n, _)| n.to_string()).collect()
            } else {
                vec![target.to_string()]
            };

            let mut results = Vec::new();
            let mut all_ok = true;
            for n in &names {
                match run_demo(n, svg_dir.is_some()) {
                    Ok(demo) => {
                        let mut saved = Vec::new();
                        if let Some(ref dir) = svg_dir {
                            if allow_fs_writes {
                                let _ = std::fs::create_dir_all(dir);
                                for (fname, svg_content) in &demo.svgs {
                                    let p = format!("{}/{}", dir, fname);
                                    if std::fs::write(&p, svg_content).is_ok() {
                                        saved.push(Json::Str(p));
                                    }
                                }
                            }
                        }
                        let mut dm = BTreeMap::new();
                        dm.insert("name".into(), Json::Str(demo.name));
                        dm.insert("description".into(), Json::Str(demo.description));
                        dm.insert("elapsed_ms".into(), Json::from_f64(demo.elapsed_ms));
                        dm.insert("data".into(), demo.data);
                        if !saved.is_empty() {
                            dm.insert("svg_files".into(), Json::Arr(saved));
                        }
                        results.push(Json::Obj(dm));
                    }
                    Err(e) => {
                        all_ok = false;
                        let mut dm = BTreeMap::new();
                        dm.insert("name".into(), Json::Str(n.clone()));
                        dm.insert("ok".into(), Json::Bool(false));
                        dm.insert("error".into(), Json::Str(e));
                        results.push(Json::Obj(dm));
                    }
                }
            }

            let mut env = BTreeMap::new();
            env.insert("ok".into(), Json::Bool(all_ok));
            if results.len() == 1 {
                env.insert("demo".into(), results.into_iter().next().unwrap());
            } else {
                env.insert("demos".into(), Json::Arr(results));
            }
            emit(&Json::Obj(env), compact);
            if !all_ok {
                std::process::exit(1);
            }
        }

        "bench" => {
            emit(&run_benchmarks(), compact);
        }

        other => {
            eprintln!("Unknown command '{}'. Run `sd-toolbox --help` for usage.", other);
            std::process::exit(2);
        }
    }
}
