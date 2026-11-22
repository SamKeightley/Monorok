#![forbid(unsafe_code)]
//! `monorok-cli` binary entry point (`new`, `cook`, `verify-schemas`, `bench`).

use std::env;
use std::path::Path;
use std::process::ExitCode;

use monorok_assets::CookManifest;
use monorok_cli::{
    cook_directory, generate_schema_bindings, run_budget_benchmarks, scaffold_project,
};

fn print_usage() {
    println!("Monorok Engine CLI (TOOL-001 / TOOL-002)");
    println!("Usage:");
    println!("  monorok-cli new <project-name> [target-dir]");
    println!("  monorok-cli cook <source-dir> <output-dir>");
    println!("  monorok-cli verify-schemas [repo-root]");
    println!("  monorok-cli bench");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    match cmd {
        "new" => {
            let Some(name) = args.get(1) else {
                eprintln!("error: missing <project-name>");
                return ExitCode::FAILURE;
            };
            let root = args.get(2).map_or_else(|| Path::new("games"), Path::new);
            match scaffold_project(root, name) {
                Ok(path) => {
                    println!("Scaffolded Monorok project at {}", path.display());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "cook" => {
            let (Some(src), Some(dst)) = (args.get(1), args.get(2)) else {
                eprintln!("error: usage: monorok-cli cook <source-dir> <output-dir>");
                return ExitCode::FAILURE;
            };
            let mut manifest = CookManifest::new();
            match cook_directory(Path::new(src), Path::new(dst), &mut manifest) {
                Ok(rep) => {
                    println!(
                        "Cook complete: {} .mrk files built, {} up-to-date skipped",
                        rep.cooked_files, rep.skipped_up_to_date
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "verify-schemas" => {
            let root = args.get(1).map_or_else(|| Path::new("."), Path::new);
            match generate_schema_bindings(root) {
                Ok((luau, docs)) => {
                    println!("Generated {} and {}", luau.display(), docs.display());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "bench" => {
            let rep = run_budget_benchmarks();
            println!("Monorok Engine — Performance Budget Baselines (SPEC.md §2.2)");
            println!(
                "  BUD-005 Empty-scene frame CPU    : {:8.2} us  (target <= 500.00 us)",
                rep.empty_frame_us
            );
            println!(
                "  BUD-008 100-pass FrameGraph CPU  : {:8.2} us  (target <= 100.00 us release)",
                rep.frame_graph_100_passes_us
            );
            println!(
                "  SCR-010 Luau VM tick dispatch    : {:8.2} us",
                rep.luau_tick_call_us
            );
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: unknown command '{other}'");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
