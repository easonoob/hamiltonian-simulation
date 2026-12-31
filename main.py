from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

# avoid oversubscribing BLAS threads when running workers.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
             "RAYON_NUM_THREADS", "QISKIT_NUM_PROCS"):
    os.environ[name] = "1"


def commands(out, workers, smoke=False):
    large = "smoke" if smoke else "full"
    small = "smoke" if smoke else "small"
    setup = out / "accuracy" / "confirmation_setup.json"
    costs = out / "costs" / "accuracy_costs.csv"
    quick = ["--smoke"] if smoke else []
    jobs = ["--workers", workers]
    return [
        ["primary", "all", "--profile", large, "--results", out / "primary", *jobs],
        ["validate", "all", "--profile", large, "--out", out / "validation", *jobs],
        ["confirm", "all", "--profile", small, "--out", out / "accuracy", *jobs],
        ["refine_cadence_calibration", "--profile", small, "--out", out / "controlled", *jobs],
        ["check_costs", "--setup", setup, "--infidelity", 0.0003, "--out", costs, *jobs],
        ["refine_calibration", "--profile", "small", "--setup", setup, "--out", out / "calibration",
         *(["--offset-points", 3, "--budget-points", 5] if smoke else [])],
        ["study_hardware", "--profile", small, "--setup", setup, "--out", out / "hardware", *jobs],
        ["study_reset", "--setup", setup, "--out", out / "hardware" / "reset.csv"],
        ["study_scaling", "--six-spin", "--setup", setup, "--out", out / "scaling", *jobs, *quick],
        ["study_method_selection", "--setup", setup, "--profile", "focused",
         "--out", out / "selection", *quick],
        ["study_method_selection", "--setup", setup, "--profile", "figure", "--screen-only",
         "--out", out / "selection_grid", *quick],
        ["study_method_selection", "--setup", setup, "--profile", "full", "--screen-only",
         "--out", out / "selection_scaling", *quick],
        ["audit_crossovers", "--primary", out / "primary" / "figures",
         "--out", out / "audits" / "crossovers"],
        ["audit_accuracy", "--controlled", out / "controlled", "--accuracy", out / "accuracy" / "figures",
         "--validation", out / "validation" / "figures", "--out", out / "audits" / "accuracy"],
        ["render_paper", "--run", out],
        ["report_results", "--run", out],
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate all simulation data, figures and tables.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--plan", action="store_true", help="list commands without running them")
    parser.add_argument("--work-dir", type=Path,
                        help="optional separate working directory (kept for resuming or debugging)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = (args.out or ROOT / "results" / args.profile).resolve()
    if ROOT.is_relative_to(out) or any(out.is_relative_to(ROOT / d) for d in ("code", ".git", ".github")):
        parser.error("use a separate results directory")

    if not args.plan and out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("the output directory must be empty; choose a fresh --out")
    if args.work_dir is not None:
        work = args.work_dir.resolve()
        if (work.is_relative_to(out) or out.is_relative_to(work)
                or ROOT.is_relative_to(work)
                or any(work.is_relative_to(ROOT / d) for d in ("code", ".git", ".github"))):
            parser.error("use a separate working directory outside the output and source files")
    elif args.plan:
        work = out.parent / ("." + out.name + "-work")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="." + out.name + "-work-", dir=out.parent))

    if args.plan:
        for job in commands(work, args.workers, args.profile == "smoke"):
            cmd = [sys.executable, str(Path(__file__).resolve()), *map(str, job)]
            print(" ".join(cmd), flush=True)
        print(f"Publish figures/, data/, tables/ and numbers.txt to {out}")
        return



    work.mkdir(parents=True, exist_ok=True)
    try:
        for job in commands(work, args.workers, args.profile == "smoke"):
            cmd = [sys.executable, str(Path(__file__).resolve()), *map(str, job)]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
        from benchmark.publication import publish_results
        publish_results(work, out)
    except BaseException:
        print(f"Run incomplete. Working files preserved at {work}; "
              "retry with --work-dir pointing to that directory.", file=sys.stderr, flush=True)
        raise
    if args.work_dir is None:
        shutil.rmtree(work)
    print(f"Paper results saved to {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and (sys.argv[1] == "--commands" or not sys.argv[1].startswith("-")):
        from benchmark.cli import dispatch

        raise SystemExit(dispatch([] if sys.argv[1] == "--commands" else sys.argv[1:]))
    main()
