#![forbid(unsafe_code)]
//! `monorok-cli` binary entry point (`new`, `cook`, `verify-schemas`, `bench`).

use std::env;
use std::path::Path;
use std::process::ExitCode;

use monorok_cli::{
    check_schema_bindings, compile_encounter_to_file, cook_directory, generate_schema_bindings,
    inspect_flight_capsule, load_cook_manifest, minimize_flight_capsule, package_cooked_directory,
    prove_scene_file, run_budget_benchmarks, run_gpu_benchmarks, run_studio_ctl, run_studio_window,
    save_cook_manifest, scaffold_project, scan_bevy_project_directory, verify_deterministic_replay,
};

fn print_usage() {
    println!("Monorok Engine CLI (TOOL-001..TOOL-005)");
    println!("Usage:");
    println!("  monorok-cli new <project-name> [target-dir]");
    println!("  monorok-cli migrate-bevy <bevy-src-dir> [out-scaffold-dir]");
    println!("  monorok-cli showcase [--frames N]");
    println!("  monorok-cli editor [--headless]");
    println!("  monorok-cli studio [scene.mrks] [--frames N]");
    println!("  monorok-cli run [ticks]");
    println!("  monorok-cli cook <source-dir> <output-dir>");
    println!("  monorok-cli package <cooked-dir> <output.mrkpak>");
    println!("  monorok-cli verify-replay [ticks]");
    println!("  monorok-cli verify-schemas [repo-root] [--check]");
    println!("  monorok-cli inspect-flight <capsule.mrkflight>");
    println!("  monorok-cli minimize-flight <capsule.mrkflight> [witness.mrkflight] [--bounds M]");
    println!(
        "  monorok-cli prove-scene [scene.mrks] [--waves N] [--bounds M] [--out witness.mrkflight]"
    );
    println!("  monorok-cli compile-encounter [out.mrks] [--seed N]");
    println!(
        "  monorok-cli studio-ctl <capabilities|command-bus|prefab-ofpe|whitebox-pcg|time-travel-proof|net-desync-proof> [--out DIR]"
    );
    println!("  monorok-cli bench [--gpu]");
}

fn cmd_new(args: &[String]) -> ExitCode {
    let Some(name) = args.get(1) else {
        eprintln!("error: missing <project-name>");
        return ExitCode::FAILURE;
    };
    let root = args.get(2).map_or(Path::new("games"), Path::new);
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

fn cmd_cook(args: &[String]) -> ExitCode {
    let (Some(src), Some(dst)) = (args.get(1), args.get(2)) else {
        eprintln!("error: usage: monorok-cli cook <source-dir> <output-dir>");
        return ExitCode::FAILURE;
    };
    let out_dir = Path::new(dst);
    let mut manifest = load_cook_manifest(out_dir);
    match cook_directory(Path::new(src), out_dir, &mut manifest) {
        Ok(rep) => {
            if let Err(err) = save_cook_manifest(out_dir, &manifest) {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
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

fn cmd_package(args: &[String]) -> ExitCode {
    let (Some(cooked_dir), Some(out_pak)) = (args.get(1), args.get(2)) else {
        eprintln!("error: usage: monorok-cli package <cooked-dir> <output.mrkpak>");
        return ExitCode::FAILURE;
    };
    match package_cooked_directory(Path::new(cooked_dir), Path::new(out_pak)) {
        Ok(count) => {
            println!("Packaged {count} .mrk assets into {out_pak}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_verify_replay(args: &[String]) -> ExitCode {
    let ticks = args
        .get(1)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(60);
    let (ok, digest) = verify_deterministic_replay(ticks);
    if ok {
        println!("Verified {ticks} deterministic ticks (FNV-64 state hash 0x{digest:016X})");
        ExitCode::SUCCESS
    } else {
        eprintln!("error: deterministic replay diverged!");
        ExitCode::FAILURE
    }
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let want_gpu = args.iter().skip(1).any(|a| a == "--gpu");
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
    println!(
        "  PHY-002 100-body 6-DOF step CPU  : {:8.2} us  (fat-AABB BVH + flat-slice islands)",
        rep.physics_100_bodies_step_us
    );
    println!(
        "  PHY-006 1,000 BVH raycasts CPU   : {:8.2} us",
        rep.bvh_1000_raycasts_us
    );
    println!(
        "  AI-001  64-agent ORCA + A* Nav   : {:8.2} us  (0-alloc spatial hash + gen A*)",
        rep.ai_nav_and_orca_64_us
    );
    if want_gpu {
        let gpu = run_gpu_benchmarks();
        println!("Monorok Engine — Hardware GPU Pass Timings (32 Clustered Lights @ 960x540)");
        println!("  GPU Adapter                      : {}", gpu.adapter_name);
        println!(
            "  Queues (AsyncCompute / Transfer) : {} / {}",
            gpu.dedicated_async_compute_queue, gpu.dedicated_transfer_queue
        );
        if gpu.hardware_available {
            if gpu.hardware_ray_tracing {
                println!(
                    "  HighEnd Primary RT + Clustered + GI : {:8.3} ms",
                    gpu.primary_rt_gi_ms
                );
                println!(
                    "  HighEnd SVGF Wavelet + Post         : {:8.3} ms",
                    gpu.svgf_post_ms
                );
                println!(
                    "  HighEnd Tiled UI Composite          : {:8.3} ms",
                    gpu.ui_composite_ms
                );
                println!(
                    "  HighEnd Total GPU / CPU Submit      : {:8.3} ms / {:7.2} us",
                    gpu.total_gpu_ms, gpu.cpu_submit_us
                );
            }
            println!(
                "  Modern Vis64 + Hi-Z Total GPU    : {:8.3} ms / {:7.2} us CPU submit",
                gpu.modern_raster_gpu_ms, gpu.modern_cpu_submit_us
            );
        } else {
            println!("  Hardware Vulkan GPU unavailable (headless software fallback)");
        }
    }
    ExitCode::SUCCESS
}

fn cmd_studio(args: &[String]) -> ExitCode {
    let mut scene_arg: Option<&Path> = None;
    let mut max_frames: Option<u64> = None;
    let mut idx = 1usize;
    while idx < args.len() {
        if args[idx] == "--frames" {
            max_frames = args.get(idx + 1).and_then(|s| s.parse::<u64>().ok());
            idx += 2;
        } else {
            scene_arg = Some(Path::new(&args[idx]));
            idx += 1;
        }
    }
    match run_studio_window(scene_arg, true, max_frames) {
        Ok(frames) => {
            println!("Monorok Studio closed cleanly after {frames} rendered frames");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_editor(args: &[String]) -> ExitCode {
    if args.iter().skip(1).any(|a| a == "--headless") {
        let s = monorok::Engine::default().run_headless::<monorok::CreatorEditor>(10);
        println!(
            "Monorok Creator Editor headless check passed ({} ticks, {} instances)",
            s.fixed_ticks_run, s.extracted_instances
        );
        return ExitCode::SUCCESS;
    }
    let mut engine = monorok::Engine::default().with_title(
        "Monorok Creator Studio — Monorok Immediate UI (F5 Play · Shift+A Add · F3 Search)",
    );
    engine.window.width = 1680;
    engine.window.height = 1000;
    if let Err(err) = engine.run_windowed::<monorok::CreatorEditor>(true, None) {
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn cmd_showcase(args: &[String]) -> ExitCode {
    let sibling_exe = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|dir| dir.join("game-bastion.exe")));
    let status = if let Some(ref exe) = sibling_exe.filter(|p| p.is_file()) {
        std::process::Command::new(exe)
            .arg("--showcase")
            .args(&args[1..])
            .status()
    } else {
        std::process::Command::new("cargo")
            .args(["run", "--release", "-p", "game-bastion", "--", "--showcase"])
            .args(&args[1..])
            .status()
    };
    match status {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("error: failed to launch game-bastion showcase: {err}");
            ExitCode::FAILURE
        }
    }
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    match cmd {
        "new" => cmd_new(&args),
        "migrate-bevy" => {
            let Some(src) = args.get(1) else {
                eprintln!("error: usage: monorok-cli migrate-bevy <bevy-src-dir> [out-dir]");
                return ExitCode::FAILURE;
            };
            let out = args.get(2).map(Path::new);
            match scan_bevy_project_directory(Path::new(src), out) {
                Ok(rep) => {
                    println!("{}", rep.format_markdown_report());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "showcase" => cmd_showcase(&args),
        "editor" | "creator" => cmd_editor(&args),
        "studio" => cmd_studio(&args),
        "cook" => cmd_cook(&args),
        "package" => cmd_package(&args),
        "run" | "verify-replay" => cmd_verify_replay(&args),
        "verify-schemas" => {
            let check_only = args.iter().skip(1).any(|a| a == "--check");
            let root = args
                .iter()
                .skip(1)
                .find(|a| !a.starts_with("--"))
                .map_or(Path::new("."), Path::new);
            if check_only {
                match check_schema_bindings(root) {
                    Ok(drifted) if drifted.is_empty() => {
                        println!("Schema bindings and docs are up to date.");
                        ExitCode::SUCCESS
                    }
                    Ok(drifted) => {
                        eprintln!("error: generated schema bindings are out of date:");
                        for p in drifted {
                            eprintln!("  - {}", p.display());
                        }
                        eprintln!(
                            "hint: run `monorok-cli verify-schemas {}` to regenerate",
                            root.display()
                        );
                        ExitCode::FAILURE
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match generate_schema_bindings(root) {
                    Ok((luau, docs)) => {
                        println!(
                            "Generated {}, api/monorok_bindings.cs, api/monorok.wit, and {}",
                            luau.display(),
                            docs.display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        "bench" => cmd_bench(&args),
        "inspect-flight" => {
            let Some(p) = args.get(1) else {
                eprintln!("error: usage: monorok-cli inspect-flight <capsule.mrkflight>");
                return ExitCode::FAILURE;
            };
            match inspect_flight_capsule(Path::new(p)) {
                Ok(report) => {
                    print!("{report}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "minimize-flight" => {
            let Some(p) = args.get(1) else {
                eprintln!(
                    "error: usage: monorok-cli minimize-flight <capsule.mrkflight> [witness.mrkflight]"
                );
                return ExitCode::FAILURE;
            };
            let out_p = args.get(2).filter(|s| !s.starts_with("--")).map(Path::new);
            let mut half_ext = 100.0f32;
            for w in args.windows(2) {
                if w[0] == "--bounds" {
                    if let Ok(v) = w[1].parse::<f32>() {
                        half_ext = v.max(0.1);
                    }
                }
            }
            let inv = monorok::replay::KinematicFlightInvariant::OutOfBounds {
                half_extents: monorok::core::Vec3::splat(half_ext),
            };
            match minimize_flight_capsule(Path::new(p), out_p, inv) {
                Ok(report) => {
                    print!("{report}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "prove-scene" => {
            let scene_p = args.get(1).filter(|s| !s.starts_with("--")).map(Path::new);
            let mut waves = 12u32;
            let mut bounds = 60.0f32;
            let mut out_p: Option<&Path> = None;
            for w in args.windows(2) {
                match w[0].as_str() {
                    "--waves" => {
                        if let Ok(v) = w[1].parse::<u32>() {
                            waves = v.max(1);
                        }
                    }
                    "--bounds" => {
                        if let Ok(v) = w[1].parse::<f32>() {
                            bounds = v.max(1.0);
                        }
                    }
                    "--out" => out_p = Some(Path::new(&w[1])),
                    _ => {}
                }
            }
            match prove_scene_file(scene_p, waves, bounds, out_p) {
                Ok((passed, report)) => {
                    print!("{report}");
                    if passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "compile-encounter" => {
            let out_p = args.get(1).filter(|s| !s.starts_with("--")).map(Path::new);
            let mut seed = 0xADC0_2026u32;
            for w in args.windows(2) {
                if w[0] == "--seed" {
                    if let Ok(v) = w[1].parse::<u32>() {
                        seed = v;
                    }
                }
            }
            match compile_encounter_to_file(out_p, seed) {
                Ok(report) => {
                    print!("{report}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "studio-ctl" => {
            let sub = args.get(1).map_or("capabilities", String::as_str);
            let mut out_dir: Option<&Path> = None;
            for w in args.windows(2) {
                if w[0] == "--out" {
                    out_dir = Some(Path::new(&w[1]));
                }
            }
            match run_studio_ctl(sub, out_dir) {
                Ok(json) => {
                    print!("{json}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("error: unknown command '{other}'");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
