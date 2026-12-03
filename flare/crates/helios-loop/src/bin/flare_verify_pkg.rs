//! CLI binary to verify a signed Flare looped runtime package offline.
//!
//! Usage:
//!   flare-verify-pkg --manifest <model.safetensors> --publisher-keys <flare-publisher-local.json> [--trust-store <trust.toml>]

use std::env;
use std::path::PathBuf;
use std::process;

use helios_loop::signing::verify_flare_runtime_package;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut manifest: Option<PathBuf> = None;
    let mut publisher_keys: Option<PathBuf> = None;
    let mut trust_store: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest = args.get(i).map(PathBuf::from);
            }
            "--publisher-keys" => {
                i += 1;
                publisher_keys = args.get(i).map(PathBuf::from);
            }
            "--trust-store" => {
                i += 1;
                trust_store = args.get(i).map(PathBuf::from);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let manifest = match manifest {
        Some(p) => p,
        None => {
            eprintln!("Missing --manifest <path>");
            process::exit(2);
        }
    };
    let publisher_keys = match publisher_keys {
        Some(p) => p,
        None => {
            eprintln!("Missing --publisher-keys <path>");
            process::exit(2);
        }
    };

    match verify_flare_runtime_package(&manifest, &publisher_keys, trust_store.as_deref()) {
        Ok(report) => {
            println!(
                "VERIFIED namespace={} adapter_id={} coda_mode={} payloads={}",
                report.publisher_namespace,
                report.adapter_id,
                report.coda_mode,
                report.verified_payload_files
            );
        }
        Err(err) => {
            eprintln!("VERIFICATION_FAILED: {err}");
            process::exit(1);
        }
    }
}
