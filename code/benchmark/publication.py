from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

FIGURES = (
    "crossover", "bias_accuracy", "exact_accuracy", "resources",
    "syndrome_readout", "routing", "method_selection", "noise_codes",
    "equal_budget", "cadence_calibration", "qdrift", "bias_variance",
    "normalization", "heldout", "finite_checks", "calibration",
)

PRIMARY = "primary/figures/"
VALIDATION = "validation/figures/"
RENDERED = "figure_data/"
DATA_EXPORTS = {
    "crossover_curves.csv": PRIMARY + "decision_rule.data.csv",
    "crossover_overhead.csv": PRIMARY + "overhead.data.csv",
    "crossover_final.csv": PRIMARY + "crossover_test.data.csv",
    "crossover_prefixes.csv": PRIMARY + "prefix_test.data.csv",
    "bias_accuracy_bias_law.csv": PRIMARY + "bias_law.data.csv",
    "bias_accuracy_observables.csv": PRIMARY + "bias_law_observables.data.csv",
    "bias_accuracy_threshold.csv": PRIMARY + "accuracy_threshold.data.csv",
    "bias_accuracy_pooled.csv": PRIMARY + "accuracy.data.csv",
    "bias_accuracy_finite_curves.csv": PRIMARY + "finite_curves.data.csv",
    "noise_codes_polarization.csv": PRIMARY + "polarization.data.csv",
    "noise_codes_channel_variance.csv": PRIMARY + "channel_variance.data.csv",
    "noise_codes_code_curves.csv": PRIMARY + "code_curves.data.csv",
    "qdrift.csv": PRIMARY + "l2_algorithmic_and_noise_bias.data.csv",
    "exact_accuracy.csv": RENDERED + "exact_accuracy.data.csv",
    "resources_convergence.csv": RENDERED + "resources.convergence.csv",
    "resources_overhead.csv": RENDERED + "resources.overhead.csv",
    "resources_attainment.csv": RENDERED + "resources.attainment.csv",
    "resources_target_costs.csv": RENDERED + "resources.target_costs.csv",
    "syndrome_readout.csv": "hardware/results.csv",
    "syndrome_readout_crossovers.csv": RENDERED + "hardware_crossovers.csv",
    "routing.csv": "primary/routing_circuits.csv",
    "routing_summary.csv": "primary/connectivity.csv",
    "method_selection.csv": "selection_grid/decisions.csv",
    "equal_budget.csv": RENDERED + "equal_budget.data.csv",
    "cadence_calibration_sweeps.csv": RENDERED + "cadence_calibration.sweeps.csv",
    "cadence_calibration_offsets.csv": RENDERED + "cadence_calibration.calibration.csv",
    "bias_variance.csv": RENDERED + "bias_variance.data.csv",
    "normalization.csv": RENDERED + "normalization.data.csv",
    "heldout_confusion.csv": VALIDATION + "heldout_decisions.confusion.csv",
    "heldout_agreement.csv": VALIDATION + "heldout_decisions.agreement.csv",
    "heldout_accuracy.csv": VALIDATION + "heldout_decisions.accuracy.csv",
    "heldout_mean_excess.csv": RENDERED + "heldout.mean_excess.csv",
    "finite_checks.csv.gz": RENDERED + "finite_checks.data.csv.gz",
    "calibration.csv.gz": RENDERED + "calibration.data.csv.gz",
}
OPTIONAL_DATA = {
    "crossover_wide_prefixes.csv": PRIMARY + "wide_prefixes.data.csv",
}


def _copy(source, destination):
    if not source.is_file() or not source.stat().st_size:
        raise FileNotFoundError(f"Required paper output is missing or empty: {source}")
    shutil.copyfile(source, destination)


def _summary_lines(values, depth=0):
    indent = "  " * depth
    if isinstance(values, dict):
        for key, value in values.items():
            heading = str(key).replace("_", " ")
            if isinstance(value, (dict, list)):
                yield f"{indent}{heading}:"
                yield from _summary_lines(value, depth + 1)
            else:
                yield f"{indent}{heading}: {value}"
    elif isinstance(values, list):
        for value in values:
            if isinstance(value, dict) and all(not isinstance(v, (list, dict)) for v in value.values()):
                yield indent + "; ".join(f"{k}={v}" for k, v in value.items())
            elif isinstance(value, (dict, list)):
                yield from _summary_lines(value, depth + 1)
            else:
                yield f"{indent}{value}"


def publish_results(work: Path, out: Path):
    work, out = work.resolve(), out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=out.parent) as temp:
        stage = Path(temp) / "results"
        for directory in ("figures", "data", "tables"):
            (stage / directory).mkdir(parents=True)
        for name in FIGURES:
            _copy(work / "figures" / f"{name}.pdf", stage / "figures" / f"{name}.pdf")
        for name, source in DATA_EXPORTS.items():
            _copy(work / source, stage / "data" / name)
        for name, source in OPTIONAL_DATA.items():
            if (work / source).is_file():
                _copy(work / source, stage / "data" / name)
        tables = sorted((work / "tables").glob("*.csv"))
        if not tables:
            raise FileNotFoundError("No numerical tables were generated")
        for table in tables:
            _copy(table, stage / "tables" / table.name)
        _copy(work / "hardware/reset.csv", stage / "tables/reset_error.csv")
        _copy(work / "audits/accuracy/heldout_accuracy_gain.csv", stage / "tables/heldout_accuracy_gain.csv")
        _copy(work / "audits/accuracy/matched_exposure.csv", stage / "tables/matched_exposure.csv")
        summary = json.loads((work / "tables/numerical_results.json").read_text())
        primary = json.loads((work / "primary/figures/redraw_manifest.json").read_text())
        statistics = list(_summary_lines(summary))
        statistics += ["", "Crossover and primary-benchmark statistics", ""]
        statistics += [str(line) for line in primary["statistics"]]
        (stage / "numbers.txt").write_text("\n".join(statistics) + "\n", encoding="utf-8")
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Output directory changed while running: {out}")
        stage.rename(out)