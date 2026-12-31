from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from benchmark.runtime import output_lock
from benchmark.experiments import VALIDATION_PROFILE_FILE as PROFILE_FILE
from benchmark.experiments import conditions
from benchmark.experiments import design
from benchmark.experiments import freeze
from benchmark.experiments import identify
from benchmark.experiments import measure
from benchmark.experiments import CONFIRMATION_PROFILE_FILE as confirm_PROFILE_FILE
from benchmark.experiments import configure
from benchmark.experiments import choose_depths
from benchmark.experiments import make_cases
from benchmark.experiments import run_phase
from benchmark.experiments import setup


def draw(out, fonts=None):
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") in (
            "detection-mitigation/4",
            "detection-mitigation/5",
            "detection-mitigation/6",
            "detection-mitigation/7",
        ):
            for tid in manifest["expected"]:
                if Path(tid).name != tid:
                    raise ValueError("checkpoint identifiers must be plain filenames")
                path = out / "raw" / (tid + ".npz")
                if not path.exists():
                    raise FileNotFoundError(f"missing expected result: {path.name}")
        if manifest.get("scope", "").startswith("manuscript_"):
            from benchmark.figures import draw_manuscript

            return draw_manuscript(out, manifest, fonts)
    import benchmark.figures as figures

    return figures.main(
        [
            "--out",
            str(out),
            "--figures",
            "paper",
            "--figures-dir",
            str(out / "figures"),
            "--paper-dir",
            str(out / "figures"),
            "--connectivity-csv",
            str(out / "connectivity.csv"),
        ]
        + (["--paper-fonts", str(fonts)] if fonts else [])
    )


def main_main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "confirm":
        from benchmark.cli import confirm_main as confirm

        return confirm(argv[1:])
    if argv and argv[0] == "validate":
        from benchmark.cli import validate_main as validate

        return validate(argv[1:])
    parser = argparse.ArgumentParser(
        description="Run the benchmark or redraw the manuscript figures from saved results.",
        epilog="Use main.py validate --help for the matched-budget tests.",
    )
    parser.add_argument(
        "mode",
        choices=("all", "plot", "plan"),
        help="all: simulate, compile and draw; plot: redraw saved results; plan: show the manuscript grid",
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--profile", choices=("full", "smoke"), help="manuscript experiment profile")
    parser.add_argument("--paper-fonts", type=Path, help="additional Times-compatible font files")
    parser.add_argument(
        "--simulate-only", action="store_true", help="save results without drawing figures"
    )
    parser.add_argument(
        "--skip-routing", action="store_true", help="smoke only: omit the Qiskit routing audit"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config.json",
        help="complete JSON configuration for all mode",
    )
    parser.add_argument(
        "--workers", type=int, default=0, help="worker processes for all mode, 0 = automatic"
    )
    parser.add_argument(
        "--keep-repeats",
        action="store_true",
        help="retain individual repeat draws for newly simulated jobs",
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="also run configured n=9/10 circuits; requires substantial RAM",
    )
    args = parser.parse_args(argv)
    if args.skip_routing and args.profile != "smoke":
        parser.error("routing can only be skipped for a smoke run")
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    out = args.results.resolve()
    try:
        from benchmark.runtime import atomic_json
        from benchmark.runtime import environment
        from benchmark.runtime import load_config
        from benchmark.runtime import output_lock

        tasks = finals = None
        if args.mode in ("all", "plan"):
            profile = args.profile or ("full" if args.mode == "plan" else None)
            if profile:
                from benchmark.runtime import describe
                from benchmark.runtime import design

                cfg, tasks = design(profile, args.config)
                finals = []
                if args.mode == "plan":
                    print(json.dumps(describe(cfg, tasks), indent=2))
                    return 0
            else:
                cfg = load_config(args.config)
            cfg["save_repeats"] = args.keep_repeats or cfg["save_repeats"]
            cfg["enable_large"] = args.large or cfg["enable_large"]
            out.mkdir(parents=True, exist_ok=True)
        with output_lock(out):
            if args.mode == "plot":
                return draw(out, args.paper_fonts)
            from benchmark.runtime import compact_results
            from benchmark.runtime import build_tasks
            from benchmark.runtime import fingerprint
            from benchmark.runtime import run_all
            from benchmark.runtime import source_hashes

            scope = f"manuscript_{args.profile}" if args.profile else "expanded_paper_studies"
            manifest = out / "run_manifest.json"
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if (
                    previous.get("sources") != source_hashes()
                    or previous.get("environment") != environment()
                    or previous.get("scope", scope) != scope
                ):
                    raise ValueError(
                        "this folder belongs to a different configuration/source/environment; choose another --results folder"
                    )
                checked_tasks, checked_finals = build_tasks(cfg) if tasks is None else (tasks, finals)
                if any(
                    (
                        previous.get("expected", {}).get(task["id"], fingerprint(task, cfg))
                        != fingerprint(task, cfg)
                        for task in checked_tasks + checked_finals
                    )
                ):
                    raise ValueError(
                        "a shared circuit has changed numerical settings; choose another --results folder"
                    )
            if not cfg["save_repeats"]:
                compact_results(out, locked=True)
            info = run_all(
                cfg, out, args.workers, tasks=tasks, scope=scope, routing=not args.skip_routing
            )
            if args.simulate_only:
                return 0
            result = draw(out, args.paper_fonts)
            if not args.profile:
                info["status"] = "complete" if result == 0 else "figures_failed"
                atomic_json(out / "run_manifest.json", info)
            return result
    except (ValueError, RuntimeError, FileNotFoundError, MemoryError, ImportError) as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1


def entry_main():
    raise SystemExit(main_main())


def parser():
    p = argparse.ArgumentParser(
        description="Run the prospective, matched-budget continuation of the Trotter benchmark."
    )
    p.add_argument("command", choices=("plan", "predict", "run", "plot", "all", "paper-finite"))
    p.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    p.add_argument("--config", type=Path, default=PROFILE_FILE)
    p.add_argument("--out", type=Path, default=Path("validation_results"))
    p.add_argument("--workers", type=int, default=0, help="0 selects available workers automatically")
    p.add_argument("--chunk", type=int, default=6, help="maximum rate batch per circuit")
    p.add_argument("--paper-results", type=Path, help="read the earlier completed manuscript results")
    p.add_argument("--font-dir", type=Path, help="optional directory of paper fonts")
    return p


def validate_main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.workers < 0 or args.chunk < 1:
        p.error("require nonnegative --workers and positive --chunk")
    if args.command == "paper-finite" and args.paper_results is None:
        p.error("paper-finite requires --paper-results")
    if args.paper_results is not None and args.out.resolve().is_relative_to(
        args.paper_results.resolve()
    ):
        p.error("choose --out outside --paper-results to keep the source run read-only")
    cfg, cases = design(args.profile, args.config)
    grid = conditions(cfg)
    if args.command == "plan":
        print(
            f"{args.profile}: {len(cases)} channel–circuit cases, {sum((c.split == 'heldout' for c in cases))} held out"
        )
        print(
            f"{len(cfg['rates'])} nominal infidelities and {len(grid) - len(cfg['rates'])} stress conditions per case; {len(cases) * len(grid):,} channel–circuit–rate configurations"
        )
        print(
            f"{len(cfg['budgets'])} CNOT budgets, {cfg['repeats']} finite-shot repeats per setting and arm"
        )
        return
    args.out.mkdir(parents=True, exist_ok=True)
    fp, sources = identify(cfg, cases)
    frozen_path = args.out / "predictions.json"
    if frozen_path.is_file():
        import numpy as np

        saved = json.loads(frozen_path.read_text(encoding="utf8"))
        archived = saved["design"]
        same = {k: v for k, v in cfg.items() if k != "rates"} == {
            k: v for k, v in archived.items() if k != "rates"
        }
        if (
            same
            and len(cfg["rates"]) == len(archived["rates"])
            and np.allclose(cfg["rates"], archived["rates"], rtol=2e-14, atol=0)
            and (sources == saved["sources"])
        ):
            cfg = archived
            fp, sources = identify(cfg, cases)
    with output_lock(args.out):
        if args.command in ("predict", "all"):
            freeze(args.out, cfg, cases, fp, sources, args.workers, args.chunk)
        if args.command in ("run", "all"):
            if not (args.out / "predictions.json").is_file():
                p.error(
                    "freeze predictions first with the predict command for this profile and output directory"
                )
            measure(args.out, cfg, cases, fp, args.workers, args.chunk)
        if args.command in ("plot", "all"):
            from benchmark.figures import validation_report_render as render

            render(args.out, cfg, cases, fp, args.profile, args.font_dir)
        if args.command in ("paper-finite", "plot", "all") and args.paper_results is not None:
            from benchmark.figures import export

            export(args.paper_results, args.out / "figures")


def entry_validate():
    validate_main()


def confirm_main(argv=None):
    p = argparse.ArgumentParser(
        description="Convergence-controlled finite-shot confirmation of the detection/PEC crossover."
    )
    p.add_argument("command", choices=("plan", "forecast", "run", "plot", "all"))
    p.add_argument("--profile", choices=("smoke", "small", "full"), default="small")
    p.add_argument("--config", type=Path, default=confirm_PROFILE_FILE)
    p.add_argument("--out", type=Path, default=Path("confirmation_results"))
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--chunk", type=int, default=3)
    p.add_argument("--font-dir", type=Path)
    args = p.parse_args(argv)
    if args.workers < 0 or args.chunk < 1:
        p.error("workers must be nonnegative and chunk must be positive")
    if args.command == "plan":
        cfg = configure(args.config, args.profile)
        selected, _ = choose_depths(cfg)
        cases = make_cases(cfg, selected)
        print(f"{len(selected)} circuit families; {len(cases)} circuit–channel–cadence cases")
        print(
            f"{len(cfg['exposures'])} directly simulated exposures, {len(cfg['forecast_offsets'])} forecast offsets, {len(cfg['test_offsets'])} test offsets, {len(cfg['budgets'])} CNOT budgets"
        )
        for x in selected:
            print(
                f"{x['model']} n={x['n']} t={x['time']:g}: {x['steps']} steps, largest exact-reference bias {x['error']:.3g}"
            )
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out):
        frozen, cases = setup(args.out, args.config, args.profile)
        if args.command in ("all", "forecast"):
            run_phase(args.out, frozen, cases, "forecast", args.workers, args.chunk)
        if args.command in ("all", "run"):
            if not (args.out / "forecast_manifest.json").exists():
                p.error("run forecast before run, or use all")
            run_phase(args.out, frozen, cases, "measured", args.workers, args.chunk)
        if args.command in ("all", "plot"):
            from benchmark.figures import confirmation_report_render as render

            render(args.out, frozen, cases, args.profile, args.font_dir)


def entry_confirm():
    confirm_main()



COMMANDS = {
    "figures": ("benchmark.figures", "entry_figures"),
    "draw_hardware": ("benchmark.figures", "entry_draw_hardware"),
    "draw_method_selection": ("benchmark.figures", "entry_draw_method_selection"),
    "draw_thermal_revision": ("benchmark.figures", "entry_draw_thermal_revision"),
    "render_paper": ("benchmark.figures", "entry_render_paper"),
    "refine_cadence_calibration": ("benchmark.studies", "entry_refine_cadence_calibration"),
    "refine_calibration": ("benchmark.studies", "entry_refine_calibration"),
    "study_hardware": ("benchmark.studies", "entry_study_hardware"),
    "study_reset": ("benchmark.studies", "entry_study_reset"),
    "study_scaling": ("benchmark.studies", "entry_study_scaling"),
    "study_method_selection": ("benchmark.studies", "entry_study_method_selection"),
    "check_costs": ("benchmark.studies", "entry_check_costs"),
    "report_results": ("benchmark.studies", "entry_report_results"),
    "reproduce_routing": ("benchmark.studies", "entry_reproduce_routing"),
    "audit_accuracy": ("benchmark.checks", "entry_audit_accuracy"),
    "audit_crossovers": ("benchmark.checks", "entry_audit_crossovers"),
    "check_cadence_calibration": ("benchmark.checks", "entry_check_cadence_calibration"),
    "check_installation": ("benchmark.checks", "entry_check_installation"),
    "verify_hardware": ("benchmark.checks", "entry_verify_hardware"),
    "verify_math": ("benchmark.checks", "entry_verify_math"),
    "verify_thermal": ("benchmark.checks", "entry_verify_thermal"),
    "primary": ("benchmark.cli", "entry_main"),
    "validate": ("benchmark.cli", "entry_validate"),
    "confirm": ("benchmark.cli", "entry_confirm"),
    "compact": ("benchmark.runtime", "entry_compact_raw"),
}


def dispatch(argv):
    import importlib
    import sys

    if not argv or argv[0] in ("--help", "-h"):
        print("Available commands: " + ", ".join(sorted(COMMANDS)))
        return 0
    command, *args = argv
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command: {command}")
    module_name, entry_name = COMMANDS[command]
    entry = getattr(importlib.import_module(module_name), entry_name)
    saved = sys.argv
    try:
        sys.argv = [command, *args]
        return entry()
    finally:
        sys.argv = saved
