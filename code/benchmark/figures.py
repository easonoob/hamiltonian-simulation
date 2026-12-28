from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter
from matplotlib.ticker import LogLocator
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import NullFormatter
from matplotlib.ticker import ScalarFormatter
import pandas as pd
import colorsys
from matplotlib.colors import to_hex
from matplotlib.colors import to_rgb
from matplotlib.ticker import AutoMinorLocator
import tempfile
from types import SimpleNamespace
from itertools import product
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import ListedColormap
import shutil

import benchmark.figures as paper
from benchmark.runtime import CHANNELS
from benchmark.runtime import CODES as paper_figures_CODES
from benchmark.runtime import atomic_json
from benchmark.experiments import validation_design_ARMS as validation_report_ARMS
from benchmark.experiments import BASELINE_RATE
from benchmark.experiments import PRIMARY_ARMS
from benchmark.experiments import conditions
from benchmark.experiments import FIN
from benchmark.experiments import POP
from benchmark.experiments import PRED
from benchmark.experiments import validation_metrics_RULES as validation_report_RULES
from benchmark.experiments import PREDICTION_FILE
from benchmark.experiments import RESULT_FILE
from benchmark.experiments import validation_study_records as records
from benchmark.runtime import READ_SCHEMAS
from benchmark.runtime import read_checkpoint
from benchmark.experiments import confirmation_core_ARMS as confirmation_report_ARMS
from benchmark.experiments import confirmation_design_RULES as confirmation_report_RULES
from benchmark.experiments import RISK
from benchmark.experiments import SAMPLED
from benchmark.experiments import confirmation_study_records as confirmation_report_records
import benchmark.figures as draw

ROOT = Path(__file__).resolve().parents[2]

LEGACY_SOURCE = "c6f70eb7c7cf6c6d3f6e73f097d5eecd928677c0ffee2d1a6345bc284c8fbfed"
OLD_STATS = (
    "mae_ideal",
    "se_ideal",
    "rmse_ideal",
    "mae_exact",
    "se_exact",
    "rmse_exact",
    "mean",
    "std",
    "frac_empty",
)
NEW_STATS = OLD_STATS + ("raw_mean", "raw_std", "frac_outside", "frac_nonpositive_den")
PAPER_INPUTS = (
    "overhead",
    "dynamics",
    "bias",
    "finite-ratio",
    "variance",
    "error-budget",
    "resources",
    "acceptance",
)
DEFAULT_ARMS = ("bare", "pec", "zne_rich", "det", "det_zrich", "det_pec")
C = {
    "ink": "#3D4248",
    "blue": "#1F5A85",
    "vermilion": "#B64B35",
    "purple": "#775783",
    "gold": "#9B7B27",
    "lightblue": "#6897B6",
    "lightred": "#CB806B",
}
ARM = {
    "bare": (C["ink"], "o", "-", "Bare"),
    "pec": (C["blue"], "s", "-", "PEC"),
    "pec_lo": (C["lightblue"], "v", "--", "PEC (-20%)"),
    "pec_hi": (C["lightblue"], "^", ":", "PEC (+20%)"),
    "zne_lin": (C["gold"], "D", "--", "ZNE lin."),
    "zne_rich": (C["gold"], "d", "-", "ZNE Rich."),
    "sym": (C["lightblue"], "P", "-", "Symmetry"),
    "sym_zlin": (C["lightblue"], "p", "--", "Sym. + ZNE lin."),
    "sym_zrich": (C["lightblue"], "X", "-", "Sym. + ZNE"),
    "det": (C["vermilion"], "^", "-", "Detection"),
    "det_zlin": (C["lightred"], "<", "--", "Det. + ZNE lin."),
    "det_zrich": (C["purple"], ">", "-", "Det. + ZNE"),
    "det_pec": ("#007788", "h", "--", "Det. + PEC"),
}
MODEL_NAMES = {
    "xxz": "XXZ",
    "xxz_stag": "XXZ + field",
    "xy_stag": "XY + field",
    "tfim": "TFIM",
    "mfim": "MFIM",
    "cluster": "Cluster",
    "fermi_ring": "Fermion ring",
    "lossy_xy": "Lossy XY",
    "lossy_xxz": "Lossy XXZ",
    "imag_tfim": "Imag.-time TFIM",
    "lossy_tfim": "Lossy TFIM",
    "lossy_cluster": "Lossy cluster",
}
NOISE_NAMES = {
    "depol": "Depolarising",
    "hw_realistic": "Memory + readout",
    "idle_stress": "Strong memory",
    "zz_biased": "Correlated ZZ",
    "hw_1q": "1-qubit gates",
    "inhomog": "Inhomogeneous",
    "twirled_ad": "Twirled damping",
    "dephasing": "Dephasing",
    "amplitude_damping": "Amplitude damping",
    "phase": "Phase",
    "decoherence": "T1/T2",
    "correlated_zz": "Correlated ZZ",
}
MODEL_ORDER = tuple(MODEL_NAMES)
MODEL_STYLES = [
    (C[x], m)
    for x, m in zip(
        ("blue", "blue", "blue", "vermilion", "vermilion", "purple", "ink"),
        ("o", "s", "D", "^", "v", "P", "X"),
    )
]
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.55,
    "axes.edgecolor": "#596068",
    "axes.labelcolor": "#202327",
    "text.color": "#202327",
    "xtick.color": "#41474D",
    "ytick.color": "#41474D",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.05,
    "lines.markersize": 3.8,
    "lines.markeredgewidth": 0.65,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.065,
    "figure.constrained_layout.h_pad": 0.065,
    "axes.titlelocation": "left",
    "axes.titlepad": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": None,
}
W2 = 180 / 25.4


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class CheckedArchive:
    def __init__(self, archive, meta):
        self.archive, self.files = (archive, archive.files)
        self.hashes = meta.get("array_hashes", {})
        if meta.get("schema") in (
            "detection-mitigation/4",
            "detection-mitigation/5",
            "detection-mitigation/6",
            "detection-mitigation/7",
        ):
            if set(self.hashes) != set(self.files) - {"meta"}:
                raise ValueError("checkpoint array inventory differs from its checksums")

    def __getitem__(self, name):
        value = self.archive[name]
        if name in self.hashes:
            array = np.ascontiguousarray(value)
            if array.dtype.hasobject:
                raise ValueError("object arrays are not permitted")
            digest = hashlib.sha256(json.dumps([array.dtype.str, array.shape]).encode())
            if array.size:
                digest.update(memoryview(array).cast("B"))
            if digest.hexdigest() != self.hashes[name]:
                raise ValueError(f"checkpoint array checksum differs: {name}")
        return value


def get_array(z, prefix, key, required=True):
    name = prefix + key
    if name not in z.files:
        if required:
            raise ValueError(f"missing saved field {name}")
        return None
    return z[name]


def saved_text(value):
    """Decode the two standard NumPy string representations without guessing."""
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="strict")
    if isinstance(value, (str, np.str_)):
        return str(value)
    raise ValueError("saved schema labels must be text, not numeric/object values")


@dataclass
class Record:
    path: Path
    meta: dict
    level: int
    schema: str
    data: dict
    finite: dict | None
    budget: str | None

    @property
    def model(self):
        return str(self.meta["model"])

    @property
    def n(self):
        return int(self.meta["n"])

    @property
    def noise(self):
        return str(self.meta.get("noise", "depol"))

    @property
    def code(self):
        return str(self.meta.get("code", "iceberg"))


def choose_budget(budgets, wanted, allow_fallback):
    kind, value = wanted.split(":")
    match = [
        i
        for i, b in enumerate(budgets)
        if b.split(":")[0] == kind and float(b.split(":")[1]) == float(value)
    ]
    if match:
        return match[0]
    if not allow_fallback:
        return None
    same = [i for i, b in enumerate(budgets) if b.split(":")[0] == kind]
    return (
        min(same, key=lambda i: abs(np.log(float(budgets[i].split(":")[1]) / float(value))))
        if same
        else None
    )


def read_record(path, args):
    """Read each requested member once; never load probability tensors or chunks."""
    before = path.stat()
    level = int(path.name[1])
    prefix = "fs_" if level < 3 else ""
    finite_needed = bool(
        set(getattr(args, "computed", args.figures))
        & {"finite-error", "finite-ratio", "paired-error", "size", "failures"}
    )
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"].item()))
        z = CheckedArchive(archive, meta)
        if "configuration" not in meta and getattr(args, "run_config", None):
            meta["configuration"] = args.run_config
        if not isinstance(meta, dict) or meta.get("id") != path.stem:
            raise ValueError("metadata id differs from the checkpoint filename")
        if not isinstance(meta.get("model"), str) or not isinstance(meta.get("n"), int) or meta["n"] < 1:
            raise ValueError("invalid model/register metadata")
        code = str(meta.get("code", "iceberg"))
        suffix = "" if code == "iceberg" else "_" + code
        expected_id = f"L{level}_{meta.get('noise', 'depol')}{suffix}_{meta['model']}_n{meta['n']}"
        if expected_id != path.stem or meta.get("kind") != ("L3final" if level == 3 else f"L{level}"):
            raise ValueError(
                "level/model/size/noise metadata disagree with the final-checkpoint identity"
            )
        labels = z["stat_names"]
        if labels.ndim != 1:
            raise ValueError(f"stat_names must be a text vector, got shape {labels.shape}")
        stat_names = tuple((saved_text(x) for x in labels))
        projection = get_array(z, prefix, "estimator_projection", False)
        if projection is not None and projection.size != 1:
            raise ValueError("estimator_projection must contain a single text policy")
        projection_policy = saved_text(projection.item()) if projection is not None else None
        if stat_names == OLD_STATS and projection_policy in (None, "physical"):
            schema = "legacy_projected"
        elif stat_names == NEW_STATS and projection_policy == "none":
            schema = "declared_unprojected"
        else:
            raise ValueError(
                f"unrecognised estimator schema: stat_names={stat_names!r}; {prefix}estimator_projection={projection_policy!r}; source_sha256={meta.get('src')!r}. Expected the known nine-stat legacy layout with an absent/'physical' policy, or the thirteen-stat layout with an explicit 'none' policy; no source-hash allowlist is used."
            )
        data = {k: z[k] for k in ("t", "exact", "obs_names", "obs_setting", "lams", "arms", "cx_bare")}
        for k in ("ideal", "inf", "varG", "acc"):
            data[k] = get_array(z, prefix, k)
        for k in (
            "cx_det",
            "cx_det_Z",
            "cx_det_X",
            "cx_det_Y",
            "n_one_body",
            "n_two_body",
            "record_steps",
            "dt",
            "syn_every",
            "cx_det_last_full_check",
            "full_check_rounds",
            "noise_description",
            "two_qubit_infidelity",
            "requested_gate_infidelity",
            "N_phys",
        ):
            if k in z.files:
                data[k] = z[k]
        data["settings"] = get_array(z, prefix, "settings", False)
        if data["settings"] is None:
            data["settings"] = np.array([s for s in ("Z", "X", "Y") if s in data["obs_setting"]])
        A, L, K, O = (len(data["arms"]), len(data["lams"]), len(data["t"]), len(data["obs_names"]))
        if K < 1 or not np.isfinite(data["t"]).all() or np.any(np.diff(data["t"]) <= 0):
            raise ValueError("recorded times are missing, nonfinite or not strictly increasing")
        if (
            data["lams"].shape != (L,)
            or not np.isfinite(data["lams"]).all()
            or np.any(data["lams"] <= 0)
            or (len(set(data["lams"].tolist())) != L)
        ):
            raise ValueError("noise strengths must be finite, positive and unique")
        if len(set(map(str, data["arms"]))) != A or len(set(map(str, data["obs_names"]))) != O:
            raise ValueError("duplicate method/observable names")
        for k in ("ideal", "exact"):
            if data[k].shape != (K, O) or not np.isfinite(data[k]).all():
                raise ValueError(f"{k}: missing/nonfinite reference or incorrect shape")
        for k in ("inf", "varG"):
            if data[k].shape != (A, L, K, O) or np.isinf(data[k]).any():
                raise ValueError(f"{k}: incorrect shape or infinite values")
        if data["obs_setting"].shape != (O,) or data["acc"].shape != (A, L, K, len(data["settings"])):
            raise ValueError("measurement-setting/acceptance dimensions differ")
        if not set(map(str, data["obs_setting"])).issubset(set(map(str, data["settings"]))):
            raise ValueError("observable has no recorded measurement setting")
        for k, v in data.items():
            if k.startswith("cx_") and (v.shape != (K,) or not np.isfinite(v).all() or np.any(v < 0)):
                raise ValueError(f"{k}: incorrect or nonfinite resource counts")
        acc = data["acc"][np.isfinite(data["acc"])]
        if np.isinf(data["acc"]).any() or np.any(acc < -1e-08) or np.any(acc > 1 + 1e-08):
            raise ValueError("saved acceptance is outside the probability range")
        data["trivial"] = np.ptp(data["ideal"], axis=0) < 1e-06
        finite = None
        budget = None
        if finite_needed:
            budgets = list(map(str, get_array(z, prefix, "budgets")))
            bi = choose_budget(budgets, args.budget, args.allow_budget_fallback)
            if bi is not None:
                budget = budgets[bi]
                ks = z["fs_ks"] if prefix else np.arange(K)
                if (
                    ks.ndim != 1
                    or ks.dtype.kind not in "iu"
                    or np.any(ks < 0)
                    or np.any(ks >= K)
                    or np.any(np.diff(ks) <= 0)
                ):
                    raise ValueError("finite-shot record indices are invalid")
                all_stats = get_array(z, prefix, "stats")
                if all_stats.shape != (len(budgets), A, L, len(ks), O, len(stat_names)):
                    raise ValueError("finite-shot statistic dimensions differ")
                if np.isinf(all_stats).any():
                    raise ValueError("finite-shot statistics contain infinities")
                st = all_stats[bi].copy()
                extra = {}
                for requested in getattr(args, "extra_budgets", ()):
                    index = choose_budget(budgets, requested, False)
                    if index is not None and index != bi:
                        extra[budgets[index]] = all_stats[index].copy()
                del all_stats
                present = np.isfinite(st[..., 0])
                if not np.isfinite(st[..., :9][present]).all():
                    raise ValueError("partially missing finite-shot statistic row")
                if schema == "declared_unprojected":
                    if st.dtype != np.dtype("float64") or not np.isfinite(st[..., :12][present]).all():
                        raise ValueError(
                            "unprojected summaries require complete double-precision statistics"
                        )
                    if not np.array_equal(st[..., 6][present], st[..., 9][present]):
                        raise ValueError("reported finite-shot mean differs from raw unprojected mean")
                    if not np.array_equal(st[..., 7][present], st[..., 10][present]):
                        raise ValueError(
                            "reported finite-shot spread differs from raw unprojected spread"
                        )
                for j in (0, 1, 2, 3, 4, 5, 7):
                    if np.any(st[..., j][present] < 0):
                        raise ValueError("negative recorded error/spread statistic")
                for j in (8, 11, 12) if schema == "declared_unprojected" else (8,):
                    v = st[..., j][np.isfinite(st[..., j])]
                    if np.any((v < 0) | (v > 1)):
                        raise ValueError("recorded diagnostic fractions lie outside [0,1]")
                finite = {"stats": st, "ks": ks, "stat_names": stat_names}
                if extra:
                    finite["extra_budgets"] = extra
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("input checkpoint changed while being read")
    return Record(path, meta, level, schema, data, finite, budget)


def model_style(name):
    i = MODEL_ORDER.index(name) if name in MODEL_ORDER else 0
    return MODEL_STYLES[i % len(MODEL_STYLES)]


def model_order(name):
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)


def arm_style(arm):
    if arm in ARM:
        return ARM[arm]
    m = re.fullmatch("det_s(\\d+)", arm)
    if m:
        cadence = int(m[1])
        return (
            C["vermilion"],
            "^",
            "--",
            "Final check only" if cadence == 0 else f"Every {cadence} layers",
        )
    raise ValueError(f"unknown method {arm}")


def handles(arms, projected=False):
    out = []
    for a in arms:
        c, m, ls, label = arm_style(a)
        if projected and (not is_bounded_arm(a)):
            label = "Clipped " + label
        out.append(Line2D([], [], color=c, marker=m, ls=ls, mfc="white", label=label))
    return out


def figures_legend(fig, hs):
    if hs:
        fig.legend(
            handles=hs,
            loc="outside upper center",
            ncol=min(3, len(hs)),
            columnspacing=1.3,
            handlelength=2,
            handletextpad=0.55,
        )


def panels(n, per_row=3, height=2.3):
    rows, cols = (int(np.ceil(n / per_row)), min(n, per_row))
    fig, axes = plt.subplots(rows, cols, figsize=(W2, rows * height + 0.72), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return (fig, list(axes.ravel()[:n]))


def axis_style(ax, logx=False, logy=False):
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="both", which="major", color="#D9DDE1", linewidth=0.5)
    if logx or logy:
        ax.grid(axis="both", which="minor", color="#EAEDF0", linewidth=0.35, linestyle=":")
    ax.set_axisbelow(True)


def figures_curve(ax, x, y, arm=None, *, color=None, marker=None, ls="-", positive=False):
    x, y = (np.asarray(x, float), np.asarray(y, float))
    if arm is not None:
        color, marker, ls, _ = arm_style(arm)
    y = np.where(np.isfinite(y) & (y > 0 if positive else True), y, np.nan)
    ax.plot(x, y, color=color or C["ink"], marker=marker, ls=ls, mfc="white", zorder=3)


def scatter(
    ax, x, y, arm=None, *, color=None, marker="o", positive=False, size=15, alpha=1, hollow=False
):
    """Show saved independent configurations without interpolating between them."""
    x, y = (np.asarray(x, float), np.asarray(y, float))
    if arm is not None:
        color, marker, _, _ = arm_style(arm)
    valid = np.isfinite(x) & np.isfinite(y)
    if positive:
        valid &= y > 0
    color = color or C["ink"]
    ax.scatter(
        x[valid],
        y[valid],
        marker=marker,
        s=size,
        facecolors="none" if hollow else color,
        edgecolors=color,
        linewidths=0.55,
        alpha=alpha,
        zorder=3,
        rasterized=int(valid.sum()) > 2500,
    )


def pick_lambda(record, args):
    lams = record.data["lams"]
    hit = np.flatnonzero(lams == args.lam)
    if len(hit):
        return int(hit[0])
    if args.allow_lambda_fallback:
        return int(np.argmin(np.abs(np.log(lams / args.lam))))
    return None


def selected_lambda_caption(records, args):
    values = sorted(
        {
            float(r.data["lams"][pick_lambda(r, args)])
            for r in records
            if pick_lambda(r, args) is not None
        }
    )
    return " Selected saved noise strength(s): " + ", ".join((f"{v:g}" for v in values)) + "."


def preferred(records, level, args, noise="depol"):
    subset = [r for r in records if r.level == level and r.noise == noise]
    models = sorted({r.model for r in subset}, key=model_order)
    out = []
    for m in models:
        g = [r for r in subset if r.model == m]
        out.append(min(g, key=lambda r: (abs(r.n - args.n), r.n, r.path.name)))
    return out


def eligible_asym(r):
    return r.level < 3 or r.schema == "declared_unprojected"


def eligible_variance(r, arm):
    return (
        r.schema == "declared_unprojected"
        or (r.level < 3 and r.noise == "depol" and is_bounded_arm(arm))
        or (r.level == 1 and r.noise == "depol" and (arm == "pec"))
    )


def is_bounded_arm(arm):
    return arm in ("bare", "sym", "det") or re.fullmatch("det_s\\d+", arm) is not None


def finite_arms(r, args, projected=False):
    if r.finite is None:
        return []
    available = [a for a in args.arms if a in r.data["arms"]]
    if projected:
        return available if r.schema == "legacy_projected" else []
    if r.schema == "declared_unprojected":
        return available
    return [a for a in available if r.level < 3 and is_bounded_arm(a)]


def method_indices(r, arms):
    return [list(map(str, r.data["arms"])).index(a) for a in arms]


class Output:
    def __init__(self, directory, args, data_only=False):
        self.directory, self.args, self.data_only = (Path(directory), args, data_only)
        self.figures, self.skipped, self.failed = ([], [], [])

    def skip(self, selection, reason):
        self.skipped.append({"selection": selection, "reason": reason})
        print(f"[skip] {selection}: {reason}", flush=True)

    def save(self, fig, name, caption, sources, rows):
        """Export after checking every drawn text, marker and external legend."""
        if not rows:
            plt.close(fig)
            raise ValueError("no eligible saved values; refusing to export an empty scientific figure")
        if self.data_only:
            plt.close(fig)
            csv_path = self.directory / f"{name}.data.csv"
            keys = list(dict.fromkeys((k for row in rows for k in row)))
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
            atomic_text(csv_path, buf.getvalue())
            self.figures.append(
                {
                    "name": name,
                    "caption": caption,
                    "files": [],
                    "data_only": True,
                    "source_checkpoints": sorted({r.path.name for r in sources}),
                    "data_csv": str(csv_path.resolve()),
                    "rows": len(rows),
                }
            )
            print(f"[data] {name}", flush=True)
            return
        for ax in fig.axes:
            if ax.get_visible():
                ax.margins(x=0.075, y=0.13)
                for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
                    if scale != "log":
                        continue
                    low, high = sorted(axis.get_view_interval())
                    if low > 0 and np.log10(high / low) < 0.85:
                        axis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
                        formatter = ScalarFormatter(useMathText=True, useOffset=False)
                        formatter.set_powerlimits((-2, 2))
                        axis.set_major_formatter(formatter)
                    else:
                        axis.set_major_locator(LogLocator(base=10, numticks=5))
                    axis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=12))
                    axis.set_minor_formatter(NullFormatter())
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        omitted_text = set()
        for ax in fig.axes:
            if not ax.get_visible():
                omitted_text.update((id(t) for t in ax.findobj(match=matplotlib.text.Text)))
            for axis in (ax.xaxis, ax.yaxis):
                low, high = sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    if not low <= tick.get_loc() <= high:
                        omitted_text.update((id(tick.label1), id(tick.label2)))
        outside = []
        for text in fig.findobj(match=matplotlib.text.Text):
            if id(text) not in omitted_text and text.get_visible() and text.get_text():
                b = text.get_window_extent(renderer)
                if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.x1 + 1 or (b.y1 > fig.bbox.y1 + 1):
                    outside.append(text.get_text())
        overlaps = sum(
            (
                lg.get_window_extent(renderer).overlaps(ax.bbox)
                for lg in fig.legends
                for ax in fig.axes
                if ax.get_visible()
            )
        )
        clipped, nonpositive = (0, 0)
        for ax in fig.axes:
            if not ax.get_visible():
                continue
            for line in ax.lines:
                if line.get_transform() != ax.transData:
                    continue
                xy = np.asarray(line.get_xydata(), float)
                valid = np.isfinite(xy).all(axis=1)
                for j, scale in enumerate((ax.get_xscale(), ax.get_yscale())):
                    if scale == "log":
                        nonpositive += int(np.sum(valid & (xy[:, j] <= 0)))
                        valid &= xy[:, j] > 0
                pix = ax.transData.transform(xy[valid])
                if pix.size:
                    clipped += int(
                        np.sum(
                            (pix[:, 0] < ax.bbox.x0 - 1)
                            | (pix[:, 0] > ax.bbox.x1 + 1)
                            | (pix[:, 1] < ax.bbox.y0 - 1)
                            | (pix[:, 1] > ax.bbox.y1 + 1)
                        )
                    )
            for points in ax.collections:
                if (
                    not isinstance(points, PathCollection)
                    or points.get_offset_transform() != ax.transData
                ):
                    continue
                xy = np.asarray(np.ma.filled(points.get_offsets(), np.nan), float)
                valid = np.isfinite(xy).all(axis=1)
                for j, scale in enumerate((ax.get_xscale(), ax.get_yscale())):
                    if scale == "log":
                        nonpositive += int(np.sum(valid & (xy[:, j] <= 0)))
                        valid &= xy[:, j] > 0
                pix = ax.transData.transform(xy[valid])
                if pix.size:
                    clipped += int(
                        np.sum(
                            (pix[:, 0] < ax.bbox.x0 - 1)
                            | (pix[:, 0] > ax.bbox.x1 + 1)
                            | (pix[:, 1] < ax.bbox.y0 - 1)
                            | (pix[:, 1] > ax.bbox.y1 + 1)
                        )
                    )
        if outside or overlaps or clipped:
            plt.close(fig)
            raise RuntimeError(
                f"layout rejected: text={outside}, legend overlaps={overlaps}, clipped points={clipped}"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for ext in self.args.formats:
            buffer = io.BytesIO()
            fig.savefig(buffer, format=ext, dpi=self.args.dpi, bbox_inches=None)
            data = buffer.getvalue()
            valid = (
                data.startswith(b"%PDF-") and b"%%EOF" in data[-128:]
                if ext == "pdf"
                else data.startswith(b"\x89PNG\r\n\x1a\n")
                if ext == "png"
                else b"<svg" in data[:1024]
            )
            if not valid:
                raise RuntimeError(f"invalid {ext} export")
            path = self.directory / f"{name}.{ext}"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            paths.append(str(path.resolve()))
        plt.close(fig)
        csv_path = self.directory / f"{name}.data.csv"
        if rows:
            keys = list(dict.fromkeys((k for row in rows for k in row)))
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
            atomic_text(csv_path, buf.getvalue())
        self.figures.append(
            {
                "name": name,
                "caption": caption,
                "files": paths,
                "source_checkpoints": sorted({r.path.name for r in sources}),
                "data_csv": str(csv_path.resolve()) if rows else None,
                "qa": {
                    "outside_text": outside,
                    "legend_axes_overlaps": int(overlaps),
                    "clipped_points": clipped,
                    "nonpositive_log_points": nonpositive,
                },
                "width_mm": float(fig.get_size_inches()[0] * 25.4),
                "rows": len(rows),
            }
        )
        print(f"[drawn] {name}", flush=True)


def source_row(r, **values):
    return dict(
        checkpoint=r.path.name, level=r.level, model=r.model, n=r.n, noise=r.noise, code=r.code, **values
    )


def draw_overhead(records, args, out):
    data = [
        r
        for r in records
        if r.level == 1 and r.noise == "depol" and ("cx_det" in r.data) and (r.data["cx_bare"][-1] > 0)
    ]
    if not data:
        return out.skip("overhead", "no saved L1 encoded/bare CX counts")
    fig, axes = panels(2, height=2.35)
    rows, hs = ([], [])
    for model in sorted({r.model for r in data}, key=model_order):
        g = sorted([r for r in data if r.model == model], key=lambda r: r.n)
        bare, encoded, y, ns = ([], [], [], [])
        for r in g:
            omega = float(r.data["cx_det"][-1] / r.data["cx_bare"][-1])
            bare.append(float(r.data["cx_bare"][-1]))
            encoded.append(float(r.data["cx_det"][-1]))
            y.append(omega)
            ns.append(r.n)
            rows.append(
                source_row(
                    r, t=float(r.data["t"][-1]), cx_bare=bare[-1], cx_encoded=encoded[-1], overhead=omega
                )
            )
        c, m = model_style(model)
        scatter(axes[0], ns, y, color=c, marker=m, hollow=True)
        scatter(axes[1], bare, encoded, color=c, marker=m, hollow=True)
        hs.append(
            Line2D(
                [], [], color=c, marker=m, mfc="white", ls="none", label=MODEL_NAMES.get(model, model)
            )
        )
    axis_style(axes[0])
    axes[0].axhline(1, color=C["ink"], lw=0.7, ls="--")
    axes[0].set_ylabel("Encoding overhead $\\Omega$")
    lo = min((row["cx_bare"] for row in rows))
    hi = max((row["cx_encoded"] for row in rows))
    axes[1].plot([lo, hi], [lo, hi], color=C["ink"], lw=0.7, ls="--")
    axis_style(axes[1], True, True)
    axes[0].set_xticks(sorted({r.n for r in data}))
    axes[0].set_xlabel("Logical qubits")
    axes[1].set_xlabel("Bare CX count")
    axes[1].set_ylabel("Encoded CX count")
    axes[0].set_title("(a) Overhead")
    axes[1].set_title("(b) Circuit costs")
    figures_legend(fig, hs)
    out.save(
        fig,
        "fig01_overhead",
        'Compiled overhead',
        data,
        rows,
    )


def draw_dynamics(records, args, out):
    for level in (1, 2, 3):
        chosen = [
            r
            for r in preferred(records, level, args)
            if eligible_asym(r) and pick_lambda(r, args) is not None
        ]
        if not chosen:
            out.skip(
                f"dynamics L{level}",
                "no eligible saved infinite-shot records at the requested noise strength",
            )
            continue
        fig, axes = panels(len(chosen))
        rows, shown = ([], [])
        for i, (ax, r) in enumerate(zip(axes, chosen)):
            d, li = (r.data, pick_lambda(r, args))
            valid_obs = np.flatnonzero(~d["trivial"])
            if args.obs is not None:
                valid_obs = [j for j in valid_obs if str(d["obs_names"][j]) == args.obs]
            if len(valid_obs) == 0:
                ax.set_visible(False)
                continue
            j = int(valid_obs[0])
            obs = str(d["obs_names"][j])
            t = d["t"]
            figures_curve(ax, t, d["exact"][:, j], color="#222B34", ls="--")
            figures_curve(ax, t, d["ideal"][:, j], color=C["ink"], ls=":")
            for k, time in enumerate(t):
                rows.append(
                    source_row(
                        r,
                        t=float(time),
                        lam=float(d["lams"][li]),
                        obs=obs,
                        arm="exact",
                        expectation=float(d["exact"][k, j]),
                    )
                )
                rows.append(
                    source_row(
                        r,
                        t=float(time),
                        lam=float(d["lams"][li]),
                        obs=obs,
                        arm="noiseless",
                        expectation=float(d["ideal"][k, j]),
                    )
                )
            for arm in args.arms:
                if arm not in d["arms"]:
                    continue
                ai = method_indices(r, [arm])[0]
                y = d["inf"][ai, li, :, j]
                if not np.isfinite(y).any():
                    continue
                figures_curve(ax, t, y, arm)
                if arm not in shown:
                    shown.append(arm)
                rows.extend(
                    (
                        source_row(
                            r,
                            t=float(time),
                            lam=float(d["lams"][li]),
                            obs=obs,
                            arm=arm,
                            expectation=float(value),
                        )
                        for time, value in zip(t, y)
                        if np.isfinite(value)
                    )
                )
            ax.set_title(f"({chr(97 + i)}) {MODEL_NAMES.get(r.model, r.model)}, n={r.n}")
            ax.set_xlabel("Time $t$")
            ax.set_ylabel(f"{obs} expectation")
            axis_style(ax)
        if not rows:
            plt.close(fig)
            out.skip(
                f"dynamics L{level}", "requested observable absent or constant over the saved time range"
            )
            continue
        figures_legend(
            fig,
            [
                Line2D([], [], color="#222B34", ls="--", label="Exact"),
                Line2D([], [], color=C["ink"], ls=":", label="Noiseless"),
            ]
            + handles(shown),
        )
        out.save(
            fig,
            f"fig02_l{level}_infinite_shot_dynamics",
            'Infinite-shot dynamics',
            chosen,
            rows,
        )


def common_values(r, arms, values, obs_mask=None):
    """Complete paired support. Shape of values is method x lambda x record x obs."""
    idx = method_indices(r, arms)
    selected = np.asarray(values[idx], dtype=np.float64)
    mask = np.isfinite(selected).all(axis=0)
    if obs_mask is None:
        obs_mask = ~r.data["trivial"]
    mask &= obs_mask[None, None, :]
    return (selected, mask)


def draw_bias(records, args, out):
    for level in (1, 2, 3):
        chosen = [r for r in records if r.level == level and r.noise == "depol" and eligible_asym(r)]
        models = sorted({r.model for r in chosen}, key=model_order)
        if not models:
            out.skip(f"bias L{level}", "no eligible saved asymptotic data")
            continue
        fig, axes = panels(len(models))
        rows = []
        sources = []
        shown = []
        for i, (ax, model) in enumerate(zip(axes, models)):
            g = [r for r in chosen if r.model == model]
            arms = [a for a in args.arms if all((a in r.data["arms"] for r in g))]
            buckets = {}
            for r in g:
                values = np.abs(r.data["inf"] - r.data["ideal"][None, None])
                v, ok = common_values(r, arms, values)
                for ai, arm in enumerate(arms):
                    for li, lam in enumerate(r.data["lams"]):
                        buckets.setdefault((arm, float(lam)), []).extend(v[ai, li][ok[li]].tolist())
                sources.append(r)
            for arm in arms:
                xy = sorted(
                    (
                        (lam, float(np.median(v)), len(v))
                        for (a, lam), v in buckets.items()
                        if a == arm and v
                    )
                )
                if not xy:
                    continue
                figures_curve(ax, [q[0] for q in xy], [q[1] for q in xy], arm, positive=True)
                if arm not in shown:
                    shown.append(arm)
                rows.extend(
                    (
                        dict(
                            level=level,
                            model=model,
                            arm=arm,
                            lam=x,
                            median_bias=y,
                            configurations=n,
                            log_visible=y > 0,
                        )
                        for x, y, n in xy
                    )
                )
            ax.set_title(f"({chr(97 + i)}) {MODEL_NAMES.get(model, model)}")
            ax.set_xlabel("CX noise $\\lambda$")
            ax.set_ylabel("Median hardware bias")
            axis_style(ax, True, True)
        figures_legend(fig, handles(shown))
        out.save(
            fig,
            f"fig03_l{level}_asymptotic_bias",
            'Asymptotic bias',
            sources,
            rows,
        )


def draw_finite(records, args, out, selection, projected=False):
    for level in (1, 2, 3):
        statuses = ("legacy_projected",) if projected else ("legacy_projected", "declared_unprojected")
        for status in statuses:
            chosen = [
                r
                for r in records
                if r.level == level
                and r.noise == "depol"
                and (r.schema == status)
                and (r.finite is not None)
                and finite_arms(r, args, projected)
            ]
            if not chosen:
                continue
            for budget in sorted({r.budget for r in chosen}):
                group = [r for r in chosen if r.budget == budget]
                models = sorted({r.model for r in group}, key=model_order)
                fig, axes = panels(len(models))
                rows, sources, shown = ([], [], [])
                for i, (ax, model) in enumerate(zip(axes, models)):
                    g = [r for r in group if r.model == model]
                    arms = [
                        a for a in args.arms if all((a in finite_arms(r, args, projected) for r in g))
                    ]
                    if not arms:
                        ax.set_visible(False)
                        continue
                    size_lambda = args.lam
                    if selection == "size":
                        common_lams = set.intersection(*(set(map(float, r.data["lams"])) for r in g))
                        if args.lam not in common_lams:
                            if not args.allow_lambda_fallback or not common_lams:
                                ax.set_visible(False)
                                continue
                            size_lambda = min(common_lams, key=lambda v: abs(np.log(v / args.lam)))
                    if selection == "finite-ratio" and "bare" not in arms:
                        ax.set_visible(False)
                        continue
                    buckets = {}
                    for r in g:
                        st = r.finite["stats"]
                        values = st[..., 0 if args.reference == "ideal" else 3]
                        v, mask = common_values(r, arms, values)
                        if selection == "size":
                            li = list(map(float, r.data["lams"])).index(size_lambda)
                            for ai, a in enumerate(arms):
                                buckets.setdefault((a, r.n), []).extend(v[ai, li][mask[li]].tolist())
                        else:
                            for li, lam in enumerate(r.data["lams"]):
                                if selection == "finite-ratio":
                                    bare = v[arms.index("bare"), li]
                                    ok = mask[li] & (bare > 0)
                                else:
                                    ok = mask[li]
                                for ai, a in enumerate(arms):
                                    vals = v[ai, li][ok]
                                    if selection == "finite-ratio":
                                        vals = vals / bare[ok]
                                    buckets.setdefault((a, float(lam)), []).extend(vals.tolist())
                        sources.append(r)
                    for arm in arms:
                        if selection == "finite-ratio" and arm == "bare":
                            continue
                        xy = sorted(
                            (
                                (x, float(np.median(v)), len(v))
                                for (a, x), v in buckets.items()
                                if a == arm and v
                            )
                        )
                        if not xy:
                            continue
                        if selection in ("finite-ratio", "size"):
                            scatter(
                                ax,
                                [q[0] for q in xy],
                                [q[1] for q in xy],
                                arm,
                                positive=True,
                                hollow=True,
                            )
                        else:
                            figures_curve(ax, [q[0] for q in xy], [q[1] for q in xy], arm, positive=True)
                        if arm not in shown:
                            shown.append(arm)
                        rows.extend(
                            (
                                dict(
                                    level=level,
                                    model=model,
                                    arm=arm,
                                    n=x if selection == "size" else "pooled",
                                    lam=size_lambda if selection == "size" else x,
                                    budget=budget,
                                    reference=args.reference,
                                    schema=status,
                                    summary="median_paired_MAE_ratio"
                                    if selection == "finite-ratio"
                                    else "median_saved_MAE",
                                    value=y,
                                    configurations=n,
                                    log_visible=y > 0,
                                )
                                for x, y, n in xy
                            )
                        )
                    ax.set_title(f"({chr(97 + i)}) {MODEL_NAMES.get(model, model)}")
                    ax.set_xlabel("Logical qubits" if selection == "size" else "CX noise $\\lambda$")
                    ax.set_ylabel("Median MAE ratio" if selection == "finite-ratio" else "Median MAE")
                    axis_style(ax, selection != "size", True)
                    if selection == "size":
                        ax.set_xticks(sorted({r.n for r in g}))
                    if selection == "finite-ratio":
                        ax.axhline(1, color=C["ink"], ls="--", lw=0.7)
                if not rows:
                    plt.close(fig)
                    continue
                label = (
                    "Legacy clipped estimates"
                    if projected
                    else "Saved bounded estimates"
                    if status == "legacy_projected"
                    else "Saved unprojected estimates"
                )
                fig.supxlabel(
                    ("Clipped estimates | " if projected else "")
                    + budget_label(budget, nominal=status == "legacy_projected"),
                    fontsize=8,
                )
                figures_legend(fig, handles(shown, projected=projected))
                num = (
                    "04"
                    if selection == "finite-ratio"
                    else "12"
                    if selection == "size"
                    else {1: "03b", 2: "13b", 3: "14"}[level]
                )
                output_status = (
                    "legacy_bounded" if status == "legacy_projected" and (not projected) else status
                )
                name = f"fig{num}_l{level}_{selection.replace('-', '_')}_{args.reference}_{output_status}_{budget.replace(':', '_')}"
                caption = label
                out.save(fig, name, caption, sources, rows)


def budget_label(budget, nominal=False):
    kind, value = budget.split(":")
    v = float(value)
    prefix = "Nominal " if nominal and kind == "gates" else ""
    if v > 0 and np.isclose(v, 10 ** round(np.log10(v))):
        val = "$10^{%d}$" % round(np.log10(v))
    else:
        val = f"{v:g}"
    return prefix + val + (" CX / setting" if kind == "gates" else " attempted shots / setting")


def bracketed_crossover(lams, log_ratios):
    """First sampled downward crossing, interpolated in log(lambda), no extrapolation."""
    order = np.argsort(lams)
    x, y = (np.asarray(lams, float)[order], np.asarray(log_ratios, float)[order])
    valid = np.isfinite(x) & (x > 0) & np.isfinite(y)
    for i in range(len(x)):
        if valid[i] and y[i] == 0:
            return (float(x[i]), float(x[i]), float(x[i]), "on_grid")
        if i and valid[i - 1] and valid[i] and (y[i - 1] > 0 > y[i]):
            fraction = y[i - 1] / (y[i - 1] - y[i])
            value = np.exp(np.log(x[i - 1]) + fraction * (np.log(x[i]) - np.log(x[i - 1])))
            return (float(value), float(x[i - 1]), float(x[i]), "bracketed")
    status = (
        "unresolved"
        if not valid.all() or not len(x)
        else "below_grid"
        if (y < 0).all()
        else "above_grid"
        if (y > 0).all()
        else "no_downward_crossing"
    )
    return (None, None, None, status)


def draw_variance(records, args, out):
    chosen = [
        r
        for r in records
        if r.level == 1
        and r.noise == "depol"
        and ("cx_det" in r.data)
        and all((a in r.data["arms"] and eligible_variance(r, a) for a in ("pec", "det")))
    ]
    if not chosen:
        return out.skip("variance", "no saved L1 PEC and detection variance-cost arrays")
    fig, axes = panels(2, height=2.65)
    rows, hs, used = ([], [], [])
    for model in sorted({r.model for r in chosen}, key=model_order):
        c, marker = model_style(model)
        xs, ys, om, crosses = ([], [], [], [])
        for r in sorted([q for q in chosen if q.model == model], key=lambda q: q.n):
            d = r.data
            ip, idet = method_indices(r, ["pec", "det"])
            vp, vd = d["varG"][[ip, idet]]
            final_log = None
            final_support = 0
            for k, time in enumerate(d["t"]):
                if d["cx_bare"][k] <= 0:
                    continue
                ok = ~d["trivial"] & (
                    np.isfinite(vp[:, k]) & np.isfinite(vd[:, k]) & (vp[:, k] > 0) & (vd[:, k] > 0)
                ).all(axis=0)
                if not ok.any():
                    continue
                logs = np.mean(np.log(vd[:, k][:, ok]) - np.log(vp[:, k][:, ok]), axis=-1)
                with np.errstate(over="ignore", under="ignore"):
                    ratios = np.exp(logs)
                for li, lam in enumerate(d["lams"]):
                    exposure = float(lam * d["cx_bare"][k])
                    ratio = float(ratios[li])
                    xs.append(exposure)
                    ys.append(ratio)
                    rows.append(
                        source_row(
                            r,
                            panel="cost_ratio",
                            t=float(time),
                            lam=float(lam),
                            circuit_noise=exposure,
                            geometric_mean_cost_ratio=ratio,
                            mean_ln_cost_ratio=float(logs[li]),
                            observables=int(ok.sum()),
                            log_visible=bool(np.isfinite(ratio) and ratio > 0),
                            cx_bare_recorded=float(d["cx_bare"][k]),
                            cx_encoded_recorded=float(d["cx_det"][k]),
                        )
                    )
                if k == len(d["t"]) - 1:
                    final_log, final_support = (logs, int(ok.sum()))
            if final_log is None or d["cx_bare"][-1] <= 0:
                continue
            omega = float(d["cx_det"][-1] / d["cx_bare"][-1])
            crossing, low, high, status = bracketed_crossover(d["lams"], final_log)
            exposure_crossing = crossing * float(d["cx_bare"][-1]) if crossing is not None else None
            low_exposure = low * float(d["cx_bare"][-1]) if low is not None else None
            high_exposure = high * float(d["cx_bare"][-1]) if high is not None else None
            rows.append(
                source_row(
                    r,
                    panel="crossover",
                    t=float(d["t"][-1]),
                    overhead=omega,
                    crossing_status=status,
                    crossover_lambda=crossing,
                    crossover_exposure=exposure_crossing,
                    bracket_low=low_exposure,
                    bracket_high=high_exposure,
                    observables=final_support,
                )
            )
            if exposure_crossing is not None and exposure_crossing > 0 and (omega > 0):
                om.append(omega)
                crosses.append(exposure_crossing)
                axes[1].vlines(omega, low_exposure, high_exposure, color=c, lw=0.65, alpha=0.6)
        if xs:
            scatter(axes[0], xs, ys, color=c, marker=marker, positive=True, size=13, alpha=0.6)
            scatter(axes[1], om, crosses, color=c, marker=marker, positive=True, size=23, hollow=True)
            hs.append(
                Line2D([], [], color=c, marker=marker, ls="none", label=MODEL_NAMES.get(model, model))
            )
            used.extend((q for q in chosen if q.model == model))
    if not any((row["panel"] == "cost_ratio" for row in rows)):
        plt.close(fig)
        return out.skip("variance", "no positive finite paired nonconstant variance moments")
    axes[0].axhline(1, color=C["ink"], ls="--", lw=0.75)
    axis_style(axes[0], True, True)
    axis_style(axes[1], False, True)
    axes[0].set_title("(a) Cost comparison")
    axes[1].set_title("(b) Crossover")
    axes[0].set_xlabel("Noise exposure $\\Lambda$")
    axes[0].set_ylabel("Cost ratio, detection / PEC")
    axes[1].set_xlabel("Encoding overhead $\\Omega$")
    axes[1].set_ylabel("Crossover $\\Lambda^*$")
    if not any((row.get("crossover_exposure") for row in rows)):
        axes[1].text(
            0.5, 0.5, "No bracketed crossover", ha="center", va="center", transform=axes[1].transAxes
        )
    figures_legend(fig, hs)
    out.save(
        fig,
        "fig05_decision_rule",
        'Variance crossover',
        used,
        rows,
    )


def draw_error_budget(records, args, out):
    for level in (1, 2, 3):
        chosen = [
            r
            for r in preferred(records, level, args)
            if eligible_asym(r) and pick_lambda(r, args) is not None
        ]
        if not chosen:
            continue
        fig, axes = panels(len(chosen))
        rows, shown = ([], [])
        for i, (ax, r) in enumerate(zip(axes, chosen)):
            d, li = (r.data, pick_lambda(r, args))
            arms = [a for a in args.arms if a in d["arms"]]
            vv, mask = common_values(r, arms, np.abs(d["inf"] - d["exact"][None, None]))
            floor = np.abs(d["ideal"] - d["exact"])
            x, y = ([], [])
            for k, t in enumerate(d["t"]):
                ok = mask[li, k]
                if not ok.any():
                    continue
                x.append(float(t))
                y.append(float(np.median(floor[k, ok])))
                rows.append(
                    source_row(
                        r,
                        t=float(t),
                        lam=float(d["lams"][li]),
                        arm="noiseless",
                        median_absolute_error=y[-1],
                        observables=int(ok.sum()),
                    )
                )
            figures_curve(ax, x, y, color="#222B34", ls=":", positive=True)
            for ai, a in enumerate(arms):
                x, y = ([], [])
                for k, t in enumerate(d["t"]):
                    ok = mask[li, k]
                    if not ok.any():
                        continue
                    x.append(float(t))
                    y.append(float(np.median(vv[ai, li, k, ok])))
                    rows.append(
                        source_row(
                            r,
                            t=float(t),
                            lam=float(d["lams"][li]),
                            arm=a,
                            median_absolute_error=y[-1],
                            observables=int(ok.sum()),
                        )
                    )
                if x:
                    figures_curve(ax, x, y, a, positive=True)
                    if a not in shown:
                        shown.append(a)
            axis_style(ax, False, True)
            ax.set_xlabel("Time $t$")
            ax.set_ylabel("Median bias to exact")
            ax.set_title(f"({chr(97 + i)}) {MODEL_NAMES.get(r.model, r.model)}, n={r.n}")
        figures_legend(
            fig, [Line2D([], [], color="#222B34", ls=":", label="Algorithmic floor")] + handles(shown)
        )
        out.save(
            fig,
            f"fig06_l{level}_algorithmic_and_noise_bias",
            'Algorithmic and noise bias',
            chosen,
            rows,
        )


def draw_resources(records, args, out):
    chosen = [r for r in records if r.level == 1 and r.noise == "depol"]
    if not chosen:
        return out.skip("resources", "no saved L1 depolarising records")
    arms = [
        a
        for a in args.arms
        if a in ("bare", "pec", "sym", "det", "det_pec") and all((a in r.data["arms"] for r in chosen))
    ]
    if not arms:
        return out.skip("resources", "no requested methods with an eligible saved variance convention")
    fig, axes = panels(2)
    rows, shown = ([], [])
    buckets = {}
    for r in chosen:
        values = np.abs(r.data["inf"] - r.data[args.reference][None, None])
        bias, ok = common_values(r, arms, values)
        idx = method_indices(r, arms)
        var = r.data["varG"][idx]
        ok &= np.isfinite(var).all(axis=0) & (var >= 0).all(axis=0)
        for ai, a in enumerate(arms):
            if not eligible_variance(r, a):
                continue
            for li, lam in enumerate(r.data["lams"]):
                b, v = (bias[ai, li][ok[li]], var[ai, li][ok[li]])
                if not len(b):
                    continue
                reach = b < args.eps
                needed = np.full(len(b), np.inf)
                needed[reach] = v[reach] / (args.eps**2 - b[reach] ** 2)
                if np.isnan(needed).any():
                    raise ValueError("resource estimate is undefined")
                buckets.setdefault((a, float(lam)), []).extend(needed.tolist())
    for a in arms:
        points = sorted(((lam, v) for (arm, lam), v in buckets.items() if arm == a and v))
        if not points:
            continue
        shown.append(a)
        xs, meds, fractions = ([], [], [])
        for lam, v in points:
            values = np.sort(np.asarray(v))
            n = len(values)
            middle = values[n // 2] if n % 2 else values[n // 2 - 1] / 2 + values[n // 2] / 2
            fraction = float(np.isfinite(values).mean())
            xs.append(lam)
            meds.append(middle)
            fractions.append(100 * fraction)
            rows.append(
                dict(
                    arm=a,
                    lam=lam,
                    eps=args.eps,
                    reference=args.reference,
                    median_required_expected_CX="unattainable" if np.isinf(middle) else float(middle),
                    attainable_fraction=fraction,
                    configurations=n,
                    log_visible=bool(np.isfinite(middle) and middle > 0),
                )
            )
        figures_curve(axes[0], xs, meds, a, positive=True)
        figures_curve(axes[1], xs, fractions, a)
    axis_style(axes[0], True, True)
    axis_style(axes[1], True, False)
    axes[0].set_title(f"(a) RMSE target {args.eps:g}")
    axes[1].set_title("(b) Reachability")
    for ax in axes:
        ax.set_xlabel("CX noise $\\lambda$")
    axes[0].set_ylabel("Expected CX / setting")
    axes[1].set_ylabel("Attainable (%)")
    figures_legend(fig, handles(shown))
    out.save(
        fig,
        f"fig07_resources_eps{args.eps:g}_{args.reference}",
        'Asymptotic resource costs',
        chosen,
        rows,
    )


def draw_acceptance(records, args, out):
    for level in (1, 2, 3):
        chosen = [r for r in preferred(records, level, args) if eligible_asym(r)]
        if not chosen:
            continue
        fig, axes = panels(len(chosen))
        rows, shown = ([], [])
        for i, (ax, r) in enumerate(zip(axes, chosen)):
            d = r.data
            for a in ("sym", "det"):
                if a not in d["arms"]:
                    continue
                ai = method_indices(r, [a])[0]
                for si, setting in enumerate(d["settings"]):
                    y = d["acc"][ai, :, -1, si]
                    if not np.isfinite(y).any():
                        continue
                    c, m, _, lab = arm_style(a)
                    ls = {"Z": "-", "X": "--", "Y": ":"}.get(str(setting), "-")
                    figures_curve(ax, d["lams"], y, color=c, marker=m, ls=ls, positive=True)
                    key = (a, str(setting))
                    if key not in shown:
                        shown.append(key)
                    rows.extend(
                        (
                            source_row(
                                r,
                                t=float(d["t"][-1]),
                                lam=float(lam),
                                arm=a,
                                setting=str(setting),
                                acceptance=float(v),
                            )
                            for lam, v in zip(d["lams"], y)
                            if np.isfinite(v)
                        )
                    )
            ax.set_title(f"({chr(97 + i)}) {MODEL_NAMES.get(r.model, r.model)}, n={r.n}")
            ax.set_xlabel("CX noise $\\lambda$")
            ax.set_ylabel("Acceptance")
            axis_style(ax, True, True)
        hs = [
            Line2D(
                [],
                [],
                color=arm_style(a)[0],
                marker=arm_style(a)[1],
                ls={"Z": "-", "X": "--", "Y": ":"}.get(s, "-"),
                mfc="white",
                label=f"{arm_style(a)[3]} ({s})",
            )
            for a, s in shown
        ]
        figures_legend(fig, hs)
        out.save(
            fig,
            f"fig08_l{level}_recorded_acceptance",
            'Recorded acceptance',
            chosen,
            rows,
        )


P_KAPPA, P_KAPPA_READOUT = (0.75, 0.5)
P_CHECK_EVERY, P_STEPS = (5, 50)
P_SEED, P_BOOT = (20261010, 20000)
P_COL, P_FULL = (252 / 72, 510.236 / 72)
P_CROSSED = ("bracketed", "on_grid")
figures_P_MODELS = {
    "xxz": ("XXZ", "#332288", "o"),
    "xxz_stag": ("XXZ-s", "#88CCEE", "s"),
    "xy_stag": ("XY-s", "#44AA99", "D"),
    "tfim": ("TFIM", "#117733", "^"),
    "mfim": ("MFIM", "#999933", "v"),
    "cluster": ("Cluster", "#CC6677", "P"),
    "fermi_ring": ("Fermion ring", "#0077BB", "X"),
}
P_ARMS = {
    "bare": ("Bare", "0.45", "-", "o"),
    "pec": ("PEC", "k", "--", "s"),
    "det": ("Detection", "#882255", "-", "^"),
    "zne_rich": ("ZNE", "#999933", "-.", "D"),
    "det_zrich": ("Det. + ZNE", "#AA4499", ":", ">"),
    "det_pec": ("Det. + PEC", "#007788", "-.", "h"),
}
P_CAPTIONS = {
    "noise_comparison": "Noise comparison",
    "code_comparison": "Code comparison",
    "noise_and_codes": "Noise and codes",
    "hybrid_comparison": "Hybrid comparison",
    "law_main": "Crossover and overhead",
    "bias_accuracy": "Bias and accuracy",
    "qdrift_1col": "qDrift",
    "routing_1col": "Connectivity and routing",
}
try:
    from scipy.optimize import brentq as figures_brentq
except ImportError:
    figures_brentq = None


class PaperLog:
    """Prints the quoted statistics and keeps them for the manifest."""

    def __init__(self):
        self.lines = []

    def __call__(self, *parts):
        text = " ".join((str(p) for p in parts))
        self.lines.append(text)
        print(text, flush=True)


def paper_rc(font_dir=None):
    from matplotlib import font_manager

    if font_dir is not None:
        for f in sorted(Path(font_dir).iterdir()):
            if f.suffix.lower() in (".ttf", ".otf"):
                font_manager.fontManager.addfont(str(f))
    family = "DejaVu Serif"
    for candidate in ("Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "Liberation Serif"):
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=candidate), fallback_to_default=False
            )
        except ValueError:
            continue
        if Path(path).suffix.lower() in (".ttf", ".ttc"):
            family = candidate
            break
    return (
        family,
        {
            "font.family": "serif",
            "font.serif": [family, "DejaVu Serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.cal": f"{family}:italic",
            "mathtext.sf": family,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "grid.color": "0.88",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "svg.hashsalt": "detection-mitigation",
            "axes.grid": True,
            "axes.axisbelow": True,
            "figure.constrained_layout.use": False,
        },
    )


def p_style(model):
    return figures_P_MODELS.get(model, (MODEL_NAMES.get(model, model), "0.5", "*"))


def p_models(frame):
    known = [m for m in figures_P_MODELS if m in set(frame.model)]
    return known + sorted(set(frame.model) - set(known))


def p_median(values):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    return float(np.median(values)) if values.size else np.nan


def p_tag(ax, s, inside=False):
    if inside:
        ax.text(0.03, 0.95, s, transform=ax.transAxes, ha="left", va="top", weight="bold")
    else:
        ax.text(0.0, 1.03, s, transform=ax.transAxes, ha="left", va="bottom")


def p_model_handles(models, ms=5):
    return [
        Line2D([], [], color=p_style(m)[1], marker=p_style(m)[2], ls="none", ms=ms, label=p_style(m)[0])
        for m in models
    ]


def p_crossing(L, r):
    """First downward crossing of r through 1, with the rule of the recorded table."""
    with np.errstate(divide="ignore", invalid="ignore"):
        value, low, high, status = bracketed_crossover(
            np.asarray(L, float), np.log(np.asarray(r, float))
        )
    if value is None:
        return (status, np.nan, np.nan, np.nan)
    return (status, value, low, high)


def p_law_ratio(omega, L, kappa=P_KAPPA):
    """First-order cost ratio, Eq. (4)."""
    return omega * np.exp(-(3.75 - kappa * omega) * L)


def p_law_crossing(omega, kappa=P_KAPPA):
    den = 3.75 - kappa * omega
    return np.log(omega) / den if omega > 1 and den > 0 else np.nan


def p_ln_gamma2(lam, cb):
    """ln Gamma^2 for the exact PEC norm gamma = (16 + 14 lam) / [16 (1 - lam)]."""
    return 2 * cb * (np.log1p(14 * lam / 16) - np.log1p(-lam))


def p_ln_acceptance(lam, c_full, rounds, c_last):
    """Acceptance under ideal checks: `rounds` full checks sharing c_full CNOTs equally,
    then c_last CNOTs that only the readout parity checks (Eq. 2)."""
    lam = np.asarray(lam, float)
    out = np.zeros_like(lam)
    if rounds > 0:
        out += rounds * np.log((1 + 3 * np.exp(c_full / rounds * np.log1p(-lam))) / 4)
    if c_last > 0:
        out += np.log((1 + np.exp(c_last * np.log1p(-lam))) / 2)
    return out


def p_ln_ratio_finite(lam, omega, cb, c_full, rounds, c_last):
    """Finite-noise cost ratio with nu = 1: exact Gamma^2 and equal-round ideal-check acceptance."""
    return np.log(omega) - p_ln_acceptance(lam, c_full, rounds, c_last) - p_ln_gamma2(lam, cb)


def p_continuous_crossing(omega, cb, c_full, rounds, c_last):
    f = lambda x: float(p_ln_ratio_finite(np.array([np.exp(x)]), omega, cb, c_full, rounds, c_last)[0])
    lo, hi = (np.log(1e-12), np.log(0.4))
    if omega <= 1 or f(hi) > 0 or f(lo) < 0:
        return np.nan
    if figures_brentq is not None:
        return float(np.exp(figures_brentq(f, lo, hi))) * cb
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return float(np.exp(0.5 * (lo + hi))) * cb


def p_field_cnots(model, n, s):
    """Encoded CNOTs the bare circuit does not need after s steps: (s + 1) a_f + s b_f.
    Known for the seven manuscript models only; None otherwise."""
    outer = {
        "xxz": 0,
        "xxz_stag": 2 * n,
        "xy_stag": 2 * n,
        "tfim": 2 * n,
        "mfim": 2 * n,
        "cluster": 2 * n,
        "fermi_ring": 0,
    }
    inner = {
        "xxz": 0,
        "xxz_stag": 0,
        "xy_stag": 0,
        "tfim": 0,
        "mfim": 2 * n,
        "cluster": 2 * (n - 2),
        "fermi_ring": 4 * (4 - n),
    }
    if model not in outer:
        return None
    return (s + 1) * outer[model] + s * inner[model]


def p_data_qubits(n):
    return n + n % 2 + 2


def p_reconstructed_cnots(model, n, s, cb_s):
    """C_d = C_b + C_f + (N + 1) + 2 N R: flagged preparation and R full checks."""
    cf = p_field_cnots(model, n, s)
    if cf is None:
        return None
    big_n = p_data_qubits(n)
    return cb_s + cf + (big_n + 1) + 2 * big_n * (s // P_CHECK_EVERY)


def p_boot_ci(dev):
    rng = np.random.default_rng(P_SEED)
    med = [np.median(rng.choice(dev, dev.size, replace=True)) for _ in range(P_BOOT)]
    return np.percentile(med, [2.5, 97.5])


def p_cluster_ci(dev, groups):
    rng = np.random.default_rng(P_SEED)
    dev, groups = (np.asarray(dev), np.asarray(groups))
    labels = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in labels}
    med = [
        np.median(np.concatenate([dev[idx[g]] for g in rng.choice(labels, labels.size)]))
        for _ in range(P_BOOT)
    ]
    return np.percentile(med, [2.5, 97.5])


def p_report(log, label, dev, models, circuits=None):
    dev, models = (np.asarray(dev, float), np.asarray(models))
    if not dev.size:
        return log(f"{label}: no crossings")
    lomo = [np.median(dev[models != m]) for m in np.unique(models) if np.any(models != m)]
    lo, hi = p_cluster_ci(dev, models)
    txt = f"{label}: n={dev.size} median {np.median(dev):.3f} IQR {np.percentile(dev, 25):.3f}-{np.percentile(dev, 75):.3f} <25% {np.sum(dev < 0.25)}; model-cluster CI {lo:.3f}-{hi:.3f}"
    if lomo:
        txt += f"; leave-one-model-out {min(lomo):.3f}-{max(lomo):.3f}"
    c_lo, c_hi = p_boot_ci(dev) if circuits is None else p_cluster_ci(dev, circuits)
    txt += f"; {('circuit' if circuits is None else 'circuit-cluster')} CI {c_lo:.3f}-{c_hi:.3f}"
    log(txt)


def p_outside_text(fig):
    """Visible text that leaves the canvas (tick labels outside the view are not drawn)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    hidden.update((id(tick.label1), id(tick.label2)))
    out = []
    for text in fig.findobj(match=matplotlib.text.Text):
        if id(text) not in hidden and text.get_visible() and text.get_text():
            b = text.get_window_extent(renderer)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.x1 + 1 or (b.y1 > fig.bbox.y1 + 1):
                out.append(text.get_text())
    return out


def p_tight_layout(fig, **kw):
    """Use PDF text metrics for layout."""
    from matplotlib.backends.backend_pdf import FigureCanvasPdf

    canvas, dpi = (fig.canvas, fig.dpi)
    FigureCanvasPdf(fig)
    try:
        fig.tight_layout(**kw)
    finally:
        fig.set_canvas(canvas)
        fig.dpi = dpi


def p_save(fig, ctx, stem, inputs, level=None):
    if "accuracy_axes" in ctx:
        from benchmark.figures import fine_grid

        for ax in fig.axes:
            fine_grid(ax)
    for text in fig.findobj(match=matplotlib.text.Text):
        text.set_fontsize(text.get_fontsize() * ctx["args"].font_scale)
    outside = p_outside_text(fig)
    if outside:
        plt.close(fig)
        raise RuntimeError(f"figure text leaves the canvas: {outside}")
    views = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        xlim, ylim = (ax.get_xlim(), ax.get_ylim())
        omitted = 0
        arrays = [
            np.asarray(line.get_xydata(), float)
            for line in ax.lines
            if line.get_transform() == ax.transData
        ]
        arrays += [
            np.asarray(np.ma.filled(points.get_offsets(), np.nan), float)
            for points in ax.collections
            if isinstance(points, PathCollection) and points.get_offset_transform() == ax.transData
        ]
        for xy in arrays:
            finite = np.isfinite(xy).all(axis=1)
            omitted += int(
                np.sum(
                    finite
                    & (
                        (xy[:, 0] < min(xlim))
                        | (xy[:, 0] > max(xlim))
                        | (xy[:, 1] < min(ylim))
                        | (xy[:, 1] > max(ylim))
                    )
                )
            )
        views.append(
            dict(
                xlim=list(map(float, xlim)),
                ylim=list(map(float, ylim)),
                artist_points_outside_view=omitted,
            )
        )
    paths = []
    formats = ctx["args"].formats
    formats = formats.split(",") if isinstance(formats, str) else list(formats)
    for ext in dict.fromkeys(["pdf"] + formats):
        buffer = io.BytesIO()
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {"Date": None}
            if ext == "svg"
            else None
        )
        fig.savefig(buffer, format=ext, dpi=ctx["args"].dpi, metadata=metadata)
        path = ctx["dst"] / f"{stem}.{ext}"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(buffer.getvalue())
        os.replace(tmp, path)
        paths.append(str(path.resolve()))
    plt.close(fig)
    ctx["out"].figures.append(
        {
            "name": f"paper/{stem}",
            "caption": P_CAPTIONS[stem],
            "files": paths,
            "source_checkpoints": ctx.get("figure_sources", {}).get(stem, ctx["sources"].get(level, [])),
            "inputs": sorted((str(Path(p).resolve()) for p in inputs)),
            "qa": {"outside_text": outside, "views": views, "font_scale": ctx["args"].font_scale},
            "width_mm": float(fig.get_size_inches()[0] * 25.4),
        }
    )
    if outside:
        ctx["log"](f"[warning] {stem}: text outside the figure: {outside}")
    print(f"[drawn] paper/{stem}", flush=True)


def p_write(ctx, frame, name):
    path = ctx["dst"] / name
    atomic_text(path, frame.to_csv(index=False))
    ctx["tables"].append(str(path.resolve()))


def p_input(ctx, name):
    path = ctx["src"] / name
    if not path.exists():
        raise FileNotFoundError(f"missing export {path.name}; run the corresponding selection")
    return ctx["pd"].read_csv(path)


def p_finite_ratio_file(ctx):
    files = sorted(ctx["src"].glob(f"fig04_l1_finite_ratio_{ctx['args'].reference}_*.data.csv"))
    if not files:
        raise FileNotFoundError("missing export fig04_l1_finite_ratio_*; run the finite-ratio selection")
    kind, value = ctx["args"].budget.split(":")

    def matches(path):
        tail = path.name.rsplit("_", 2)
        try:
            return tail[-2] == kind and float(tail[-1].replace(".data.csv", "")) == float(value)
        except ValueError:
            return False

    chosen = [f for f in files if matches(f)]
    if not chosen:
        raise FileNotFoundError("no finite-ratio export matches the requested budget")
    chosen.sort(key=lambda f: ("legacy_bounded" in f.name, f.name))
    return chosen[0]


def p_record(ctx, model, n):
    found = [
        r
        for r in ctx["records"]
        if r.level == 1 and r.noise == "depol" and (r.model == model) and (r.n == n)
    ]
    if len(found) != 1:
        raise ValueError(f"ambiguous prefix metadata for {model} n={n}")
    return found[0]


def p_step(ctx, model, n, time):
    r = p_record(ctx, model, n)
    index = np.flatnonzero(np.isclose(r.data["t"], time, atol=1e-12, rtol=0))
    if len(index) != 1:
        raise ValueError("time is absent from the saved prefix grid")
    if "record_steps" in r.data:
        return int(r.data["record_steps"][index[0]])
    dt = float(r.meta.get("configuration", {}).get("dt", 0.1))
    return int(round(time / dt))


def p_rounds(ctx, model, n, step):
    r = p_record(ctx, model, n)
    cadence = int(r.data.get("syn_every", r.meta.get("configuration", {}).get("syn_every", 5)))
    return step // cadence if cadence else 0


def p_closing_cnots(model, n):
    if model in ("xxz_stag", "xy_stag", "tfim", "mfim", "cluster"):
        return 2 * n
    if model in ("xxz", "fermi_ring"):
        return 0 if n == 2 and model == "xxz" else 6 * (n // 2)
    raise ValueError(f"unknown legacy closing group for {model}")


def p_prefix_counts(ctx, cost, ov):
    """Bare and encoded CNOTs of every recorded prefix and the CNOTs up to the last full check."""
    log, mode = (ctx["log"], ctx["args"].prefix_counts)
    recorded = "cx_encoded_recorded" in cost and cost.cx_encoded_recorded.notna().all()
    if mode == "recorded" and (not recorded):
        raise ValueError(
            "--prefix-counts recorded: the variance export has no recorded per-prefix counts"
        )
    use_recorded = recorded and mode != "reconstructed"
    cb = cost.groupby(["model", "n", "s"]).cx_bare_s.first().to_dict()
    cd_rec = (
        cost.groupby(["model", "n", "s"]).cx_encoded_recorded.first().round().astype(int).to_dict()
        if recorded
        else {}
    )
    last = cost.groupby(["model", "n"]).s.max().to_dict()
    worst = 0
    cd = {}
    for (model, n, s), cb_s in cb.items():
        rec = cd_rec.get((model, n, s))
        con = p_reconstructed_cnots(model, n, s, cb_s)
        if rec is not None and con is not None:
            worst = max(worst, abs(rec - con))
        if use_recorded:
            cd[model, n, s] = rec
        elif con is None:
            raise ValueError(f"no CNOT decomposition for model {model}; use --prefix-counts recorded")
        else:
            cd[model, n, s] = con
    for r in ov.itertuples():
        key = (r.model, r.n, last.get((r.model, r.n)))
        if key in cd and cd[key] != int(r.cx_encoded):
            raise ValueError(f"encoded CNOT count of {r.model} n={r.n} differs from the overhead export")
    if recorded:
        log(
            f"prefix counts: {('recorded' if use_recorded else 'reconstructed')}; largest |recorded - reconstructed| over all prefixes of known models: {worst}"
        )
    else:
        log("prefix counts: reconstructed (the variance export carries no recorded per-prefix counts)")
    full = {}
    for model, n, s in cb:
        r = p_record(ctx, model, n)
        if "cx_det_last_full_check" in r.data:
            steps = r.data["record_steps"]
            full[model, n, s] = float(r.data["cx_det_last_full_check"][np.flatnonzero(steps == s)[0]])
            continue
        rounds = p_rounds(ctx, model, n, s)
        if not rounds:
            full[model, n, s] = 0
            continue
        cadence = int(r.data.get("syn_every", r.meta.get("configuration", {}).get("syn_every", 5)))
        m = cadence * rounds
        if (model, n, m) in cd:
            full[model, n, s] = cd[model, n, m] - p_closing_cnots(model, n)
        elif (model, n, m - 1) in cd and (model, n, m + 1) in cd:
            if use_recorded:
                big_n = p_data_qubits(n)
                lo, hi = (cd[model, n, m - 1], cd[model, n, m + 1])
                full[model, n, s] = (
                    lo + (hi - lo - 2 * big_n) / 2 + 2 * big_n - p_closing_cnots(model, n)
                )
            else:
                cb_m = (cb[model, n, m - 1] + cb[model, n, m + 1]) / 2
                full[model, n, s] = p_reconstructed_cnots(model, n, m, cb_m) - p_closing_cnots(model, n)
        else:
            raise ValueError(f"cannot locate the check after step {m} of {model} n={n}")
    return (cb, cd, full)


def p_tables(ctx):
    pd = ctx["pd"]
    d = p_input(ctx, "fig05_decision_rule.data.csv")
    ov = p_input(ctx, "fig01_overhead.data.csv")
    ov = ov[(ov.level == 1) & (ov.noise == "depol")] if "noise" in ov else ov
    cost = d[d.panel == "cost_ratio"].drop(columns="overhead", errors="ignore").copy()
    cost["s"] = [p_step(ctx, m, n, t) for m, n, t in zip(cost.model, cost.n, cost.t)]
    cost["cx_bare_s"] = np.rint(cost.circuit_noise / cost.lam).astype(int)
    if cost.groupby(["model", "n", "s"]).cx_bare_s.nunique().max() != 1:
        raise ValueError("bare CNOT counts inferred from the exposure differ between noise strengths")
    cb_map, cd_map, full_map = p_prefix_counts(ctx, cost, ov)
    recorded = d[d.panel == "crossover"].set_index(["model", "n"])
    rows = []
    for (model, n, s), g in cost.groupby(["model", "n", "s"]):
        g = g.sort_values("lam")
        lam, L = (g.lam.to_numpy(), g.circuit_noise.to_numpy())
        r = g.geometric_mean_cost_ratio.to_numpy()
        cb, cd, c_full = (cb_map[model, n, s], cd_map[model, n, s], full_map[model, n, s])
        omega = cd / cb
        rounds = p_rounds(ctx, model, n, s)
        c_last = cd - c_full
        kappa_eff = (P_KAPPA * c_full + P_KAPPA_READOUT * c_last) / cd
        status, obs, lo, hi = p_crossing(L, r)
        row = dict(
            model=model,
            n=n,
            s=s,
            t=float(g.t.iloc[0]),
            cx_bare=cb,
            cx_encoded=cd,
            omega=omega,
            checks=rounds,
            cx_readout_only=c_last,
            kappa_eff=kappa_eff,
            status=status,
            observed=obs,
            bracket_low=lo,
            bracket_high=hi,
            L_min=L[0],
            L_max=L[-1],
        )
        for name, k in [("k0.75", P_KAPPA), ("k0.5", 0.5), ("seg", kappa_eff)]:
            st, pred, _, _ = p_crossing(L, p_law_ratio(omega, L, k))
            row[f"grid_status_{name}"], row[f"grid_pred_{name}"] = (st, pred)
            row[f"law_{name}"] = p_law_crossing(omega, k)
        st, pred, _, _ = p_crossing(L, np.exp(p_ln_ratio_finite(lam, omega, cb, c_full, rounds, c_last)))
        row["grid_status_fin"], row["grid_pred_fin"] = (st, pred)
        row["law_fin"] = p_continuous_crossing(omega, cb, c_full, rounds, c_last)
        rows.append(row)
    pre = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(figures_P_MODELS)}
    fin = (
        pre[pre.s == pre.groupby(["model", "n"]).s.transform("max")]
        .assign(_o=lambda x: x.model.map(order).fillna(len(order)))
        .sort_values(["_o", "model", "n"])
        .drop(columns="_o")
        .reset_index(drop=True)
    )
    for _, rr in fin.iterrows():
        rec = recorded.loc[rr.model, rr.n]
        if rr.status != rec.crossing_status or (
            rr.status in P_CROSSED and (not np.isclose(rr.observed, rec.crossover_exposure, rtol=1e-09))
        ):
            raise ValueError(f"crossing of {rr.model} n={rr.n} differs from the recorded table")
        if not np.isclose(rr.omega, ov.set_index(["model", "n"]).overhead.loc[rr.model, rr.n]):
            raise ValueError(f"overhead of {rr.model} n={rr.n} differs from the overhead export")
    return (pre, fin, cost)


def p_fig1(ctx):
    log = ctx["log"]
    pre, fin, cost = p_tables(ctx)
    wide_keys = ctx.get("wide_keys", set())
    wide = pre.loc[[(m, n) in wide_keys for m, n in zip(pre.model, pre.n)]].copy()
    if wide_keys:
        pre = pre.loc[[(m, n) not in wide_keys for m, n in zip(pre.model, pre.n)]]
        fin = fin.loc[[(m, n) not in wide_keys for m, n in zip(fin.model, fin.n)]]
        cost = cost.loc[[(m, n) not in wide_keys for m, n in zip(cost.model, cost.n)]]
    final_s = fin.set_index(["model", "n"]).s.to_dict()
    cols = [
        "model",
        "n",
        "omega",
        "cx_bare",
        "status",
        "observed",
        "bracket_low",
        "bracket_high",
        "law_k0.75",
        "grid_status_k0.75",
        "grid_pred_k0.75",
        "law_k0.5",
        "grid_status_k0.5",
        "grid_pred_k0.5",
        "law_fin",
        "grid_status_fin",
        "grid_pred_fin",
    ]
    p_write(ctx, fin[cols], "fig05b_crossover_test.data.csv")
    p_write(ctx, pre.drop(columns=["L_min", "L_max"]), "fig05c_prefix_test.data.csv")
    if wide_keys:
        p_write(ctx, wide, "fig01_wide_prefixes.data.csv")
    res = fin[fin.status.isin(P_CROSSED)].copy()
    log(
        f"final time: {len(fin)} circuits, {len(res)} crossing, {(fin.status == 'below_grid').sum()} below, {(fin.status == 'above_grid').sum()} above; crossings {res.observed.min():.3f}-{res.observed.max():.2f}"
    )
    for name, label in [
        ("k0.75", "first order"),
        ("k0.5", "first order, kappa=1/2"),
        ("fin", "finite noise"),
    ]:
        ok = res[res[f"grid_status_{name}"].isin(P_CROSSED)]
        dev = (ok.observed / ok[f"grid_pred_{name}"] - 1).abs()
        p_report(log, f"  grid-matched, {label}", dev, ok.model)
        inside = (
            (ok[f"grid_pred_{name}"] >= ok.bracket_low) & (ok[f"grid_pred_{name}"] <= ok.bracket_high)
        ).sum()
        agree = (fin.status == fin[f"grid_status_{name}"]).sum()
        log(f"    same interval {inside}/{len(res)}; outcomes {agree}/{len(fin)}")
    for name, label in [("k0.75", "first order"), ("fin", "finite noise")]:
        ok = res[res[f"law_{name}"].notna()]
        p_report(log, f"  continuous, {label}", (ok.observed / ok[f"law_{name}"] - 1).abs(), ok.model)
    log(
        f"  continuous obs/law median {(res.observed / res['law_k0.75']).median():.3f}; grid/law median for the law itself {p_median(res['grid_pred_k0.75'] / res['law_k0.75']):.3f}"
    )
    by = res.assign(fo=res.observed / res["grid_pred_k0.75"], fn=res.observed / res.grid_pred_fin)
    log(
        "  median observed/predicted by model (first order, finite noise):",
        {m: (round(p_median(g.fo), 3), round(p_median(g.fn), 3)) for m, g in by.groupby("model")},
    )
    lamstar = res.observed / res.cx_bare
    g2 = np.exp(p_ln_gamma2(lamstar, res.cx_bare))
    if len(g2):
        log(f"  PEC overhead Gamma^2 at the crossings {g2.min():.2f}-{g2.max():.1f}")
    for rr in fin[fin.status == "above_grid"].itertuples():
        log(
            f"  above the grid: {rr.model} n={rr.n}, law {p_law_crossing(rr.omega):.2f}, largest sampled exposure {rr.L_max:.2f}"
        )
    final_of = np.array([final_s[m, n] for m, n in zip(pre.model, pre.n)])
    early_all = pre[pre.s.to_numpy() < final_of]
    if wide_keys:
        early_all = ctx["pd"].concat([early_all, wide], ignore_index=True)
    pb = early_all[early_all.status.isin(P_CROSSED)]
    if len(early_all):
        log(
            f"prefixes before the final time: {len(early_all)} circuits, Omega {early_all.omega.min():.2f}-{early_all.omega.max():.2f}, {len(pb)} crossing, {(early_all.status == 'below_grid').sum()} below, {(early_all.status == 'above_grid').sum()} above; checks 0-{early_all.checks.max()}"
        )
    circ = pb.model + pb.n.astype(str)
    for name, label in [
        ("k0.75", "first order, kappa=3/4"),
        ("seg", "first order, segment kappa"),
        ("fin", "finite noise"),
    ]:
        ok = pb[pb[f"grid_status_{name}"].isin(P_CROSSED)]
        dev = (ok.observed / ok[f"grid_pred_{name}"] - 1).abs()
        p_report(log, f"  {label}", dev, ok.model, circuits=circ[ok.index])
        agree = (early_all.status == early_all[f"grid_status_{name}"]).sum()
        inside = (
            (ok[f"grid_pred_{name}"] >= ok.bracket_low) & (ok[f"grid_pred_{name}"] <= ok.bracket_high)
        ).sum()
        ro = ok[ok.checks == 0]
        log(
            f"    outcomes {agree}/{len(early_all)}; same interval {inside}/{len(ok)}; within 25% {(np.mean(dev < 0.25) if len(dev) else np.nan):.2f}; readout-only circuits: {len(ro)}/{(pb.checks == 0).sum()} median {p_median((ro.observed / ro[f'grid_pred_{name}'] - 1).abs()):.3f}"
        )
    weakest = cost.lam.min()
    lo_q = cost[cost.lam == weakest].merge(pre[["model", "n", "s", "omega"]], on=["model", "n", "s"])
    q = lo_q.geometric_mean_cost_ratio / p_law_ratio(lo_q.omega, lo_q.circuit_noise)
    log(
        f"  count check: r({weakest:g})/law median {q.median():.4f}, IQR {q.quantile(0.25):.4f}-{q.quantile(0.75):.4f}, within 1% {np.mean(abs(q - 1) < 0.01):.2f}"
    )
    acc = p_input(ctx, "fig08_l1_recorded_acceptance.data.csv").merge(
        fin[["model", "n", "cx_bare", "cx_encoded", "checks"]], on=["model", "n"]
    )
    sym = acc.arm == "sym"
    iceberg = np.exp(
        [
            p_ln_acceptance(np.array([l]), c, max(int(k), 1), 0)[0]
            for l, c, k in zip(acc.lam, acc.cx_encoded, acc.checks)
        ]
    )
    acc["predicted"] = np.where(sym, (1 + (1 - acc.lam) ** acc.cx_bare) / 2, iceberg)
    acc["relative_error"] = acc.acceptance / acc.predicted - 1
    acc["kappa_eff"] = -np.log(acc.acceptance) / (acc.lam * np.where(sym, acc.cx_bare, acc.cx_encoded))
    p_write(ctx, acc.drop(columns="checks"), "fig05d_acceptance_test.data.csv")
    sz = acc[sym & (acc.setting == "Z")]
    if len(sz):
        log(
            f"acceptance: parity verification (Z readout), {sz.model.nunique()} models x {sz.lam.nunique()} noise values, max |rel. error| {sz.relative_error.abs().max():.1e}"
        )
    dd = acc[acc.arm == "det"]
    log(
        "  Iceberg, equal rounds: rel. error by lambda",
        {
            float(l): (round(float(g.relative_error.min()), 4), round(float(g.relative_error.max()), 4))
            for l, g in dd.groupby("lam")
        },
    )
    weak = dd[dd.lam == dd.lam.min()]
    log(f"  kappa_eff at lambda={dd.lam.min():g}: {weak.kappa_eff.min():.3f}-{weak.kappa_eff.max():.3f}")
    final = cost.merge(fin[["model", "n", "s", "omega", "cx_encoded"]], on=["model", "n", "s"])
    det = (
        acc[acc.arm == "det"]
        .groupby(["model", "n", "lam"])
        .acceptance.mean()
        .reset_index()
        .merge(final, on=["model", "n", "lam"])
    )
    det["kappa_eff"] = -np.log(det.acceptance) / (det.lam * det.cx_encoded)
    det["variance_ratio"] = (
        det.geometric_mean_cost_ratio
        * det.acceptance
        * np.exp(p_ln_gamma2(det.lam, det.cx_bare_s))
        / det.omega
    )
    p_write(
        ctx,
        det[["model", "n", "lam", "acceptance", "kappa_eff", "variance_ratio"]],
        "fig05b_crossover_test_n4.data.csv",
    )
    low = det[det.lam <= 0.001]
    if len(low):
        log(
            f"implied v_d/v_p (lambda<=1e-3) {low.variance_ratio.min():.3f}-{low.variance_ratio.max():.3f}"
        )
    col = final[(final.omega > 1) & (final.omega < 3.75 / P_KAPPA)].copy()
    col["Lstar"] = np.log(col.omega) / (3.75 - P_KAPPA * col.omega)
    col["X"] = col.circuit_noise / col.Lstar
    col["Y"] = np.log(col.geometric_mean_cost_ratio) / np.log(col.omega)
    near = col[col.X <= 2]
    log(
        f"collapse X<=2: {len(near)} points, |dY|<0.2 {np.mean((near.Y - (1 - near.X)).abs() < 0.2):.2f}; {col[['model', 'n']].drop_duplicates().shape[0]} circuits"
    )
    models = p_models(fin)
    fig = plt.figure(figsize=(P_FULL, 4.95))
    gs = GridSpec(
        2,
        6,
        figure=fig,
        height_ratios=[1.0, 1.0],
        hspace=0.62,
        wspace=1.35,
        left=0.112,
        right=0.985,
        top=0.885,
        bottom=0.125,
    )
    ax_a, ax_b = (fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:]))
    ax_c, ax_d, ax_e = (
        fig.add_subplot(gs[1, 0:2]),
        fig.add_subplot(gs[1, 2:4]),
        fig.add_subplot(gs[1, 4:6]),
    )
    for (m, n), g in final.groupby(["model", "n"]):
        label, c, mk = p_style(m)
        g = g.sort_values("circuit_noise")
        ax_a.plot(
            g.circuit_noise,
            g.geometric_mean_cost_ratio,
            color=c,
            marker=mk,
            ms=2.6,
            lw=0.7,
            alpha=0.85,
            markevery=max(1, len(g) // 12) if wide_keys else None,
        )
    ax_a.axhline(1, color="k", lw=0.8)
    ax_a.set(
        xscale="log",
        yscale="log",
        xlabel="Bare exposure $\\Lambda=\\lambda C_b$",
        ylabel="Cost ratio $r$",
    )
    if wide_keys:
        ax_a.set_ylim(0.001, max(5, 1.12 * final.geometric_mean_cost_ratio.max()))
    om = np.linspace(1.0005, 4.995, 400)
    bd = np.log(om) / (3.75 - P_KAPPA * om)
    ylo, yhi = (min(0.0025, float(fin.L_min.min()) / 4), max(15, 3 * float(fin.L_max.max())))
    ax_b.fill_between(om, np.clip(bd, ylo, yhi), yhi, color="#E6EFF6", lw=0, zorder=0)
    ax_b.fill_between(
        [min(0.8, 0.95 * float(fin.omega.min())), 1.0], ylo, yhi, color="#E6EFF6", lw=0, zorder=0
    )
    ax_b.plot(om, bd, color="k", lw=0.9, zorder=2)
    for x in (1.0, 5.0):
        ax_b.axvline(x, color="0.35", ls="--", lw=0.7, zorder=1)
    ax_b.text(1.6, 4.2, "Lower QED variance", fontsize=7.5, ha="left")
    ax_b.text(3.05, 0.012, "Lower PEC variance", fontsize=7.5, ha="left")
    ax_b.text(4.93, 0.0045, "$\\Omega_{\\max}$", fontsize=7.5, ha="right")
    for m in models:
        label, c, mk = p_style(m)
        s = fin[(fin.model == m) & fin.status.isin(P_CROSSED)]
        ax_b.scatter(s.omega, s.observed, s=16, c=c, marker=mk, lw=0, zorder=3)
        for _, rr in fin[(fin.model == m) & fin.status.isin(["below_grid", "above_grid"])].iterrows():
            y = rr.L_min if rr.status == "below_grid" else rr.L_max
            dy = -0.45 if rr.status == "below_grid" else 0.45
            ax_b.scatter(rr.omega, y, s=16, facecolors="none", edgecolors=c, marker=mk, lw=0.8, zorder=3)
            ax_b.annotate(
                "",
                xy=(rr.omega, y * np.exp(dy * 2.3)),
                xytext=(rr.omega, y),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7, mutation_scale=6),
                zorder=3,
            )
    ax_b.set(
        yscale="log",
        xlim=(min(0.8, 0.95 * float(fin.omega.min())), max(5.25, 1.08 * float(fin.omega.max()))),
        ylim=(ylo, yhi),
        xlabel="Encoding overhead $\\Omega$",
        ylabel="Crossing exposure $\\Lambda^*$",
    )
    ax_b.grid(False)
    xs = np.linspace(0, 3, 50)
    ax_c.plot(xs, 1 - xs, color="k", lw=0.9, zorder=2)
    ax_c.axhline(0, color="0.6", lw=0.6, zorder=1)
    ax_c.axvline(1, color="0.6", lw=0.6, zorder=1)
    for m in models:
        label, c, mk = p_style(m)
        s = col[(col.model == m) & (col.X >= 0) & (col.X <= 3)]
        ax_c.scatter(s.X, s.Y, s=11, c=c, marker=mk, lw=0, zorder=3)
    ax_c.set(xlim=(0, 3), xlabel="$\\Lambda/\\Lambda^*$", ylabel="$\\ln r\\,/\\ln\\Omega$")
    for ax, lim in ((ax_d, (0.012, 3.0)), (ax_e, (0.003, 3.0))):
        values = (
            np.r_[res.observed, res["grid_pred_k0.75"], res.grid_pred_fin]
            if ax is ax_d
            else np.r_[pb.observed, pb.grid_pred_seg]
        )
        values = values[np.isfinite(values) & (values > 0)]
        if values.size:
            lim = (min(lim[0], values.min() / 1.2), max(lim[1], values.max() * 1.2))
        ax.fill_between(
            lim,
            [lim[0] * 0.75, lim[1] * 0.75],
            [lim[0] * 1.25, lim[1] * 1.25],
            color="0.9",
            lw=0,
            zorder=0,
        )
        ax.plot(lim, lim, color="k", lw=0.8, zorder=1)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, ylabel="Observed $\\Lambda^*$")
        ax.grid(False, which="minor")
    for m in models:
        label, c, mk = p_style(m)
        s = res[res.model == m]
        ax_d.hlines(
            s.observed, s.grid_pred_fin, s["grid_pred_k0.75"], color=c, lw=0.6, alpha=0.6, zorder=2
        )
        ax_d.scatter(s["grid_pred_k0.75"], s.observed, s=13, c=c, marker=mk, lw=0, zorder=3)
        ax_d.scatter(
            s.grid_pred_fin,
            s.observed,
            s=13,
            facecolors="none",
            edgecolors=c,
            marker=mk,
            lw=0.7,
            zorder=3,
        )
        p = pb[(pb.model == m) & pb.grid_status_seg.isin(P_CROSSED) & ~pb.n.isin(wide.n)]
        ax_e.scatter(p.grid_pred_seg, p.observed, s=5, c=c, marker=mk, lw=0, alpha=0.7, zorder=3)
    if wide_keys:
        shown = wide[wide.status.isin(P_CROSSED) & wide.grid_status_seg.isin(P_CROSSED)]
        for n, marker in zip(sorted(wide.n.unique()), ("o", "s", "D", "^", "v")):
            points = shown[shown.n == n]
            if not points.empty:
                ax_e.scatter(
                    points.grid_pred_seg,
                    points.observed,
                    s=17,
                    facecolors="none",
                    edgecolors="k",
                    marker=marker,
                    lw=0.65,
                    label=f"$n={n}$",
                    zorder=4,
                )
        if not shown.empty:
            ax_e.legend(
                loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.2
            )
    ax_d.set_xlabel("Predicted $\\Lambda^*$, final time")
    ax_e.set_xlabel("Predicted $\\Lambda^*$, earlier prefixes")
    proxy = [
        Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5, label="first order"),
        Line2D([], [], color="0.3", marker="o", ls="none", ms=3.5, mfc="none", label="finite noise"),
    ]
    ax_d.legend(handles=proxy, loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
    for a, t in zip([ax_a, ax_b, ax_c, ax_d, ax_e], "abcde"):
        p_tag(a, f"({t})")
    fig.legend(
        handles=p_model_handles(models),
        loc="upper center",
        ncol=len(models),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    if wide_keys:
        inputs = [ctx["src"] / "fig01_wide_prefixes.data.csv"]
    else:
        inputs = []
    p_save(
        fig,
        ctx,
        "law_main",
        [ctx["src"] / "fig05_decision_rule.data.csv", ctx["src"] / "fig01_overhead.data.csv", *inputs],
        level=1,
    )
    return (fin, pre)


def p_bias_tables(ctx, fin, pre):
    log = ctx["log"]
    b = p_input(ctx, "fig03_l1_asymptotic_bias.data.csv")
    p = b.pivot_table(index=["model", "lam"], columns="arm", values="median_bias").reset_index()
    p["omega_median"] = p.model.map(fin.groupby("model").omega.median())
    p["ratio"] = p.det / p.bare
    p["predicted"] = (1 - 0.8) * p.omega_median
    p["ratio_over_predicted"] = p.ratio / p.predicted
    p_write(
        ctx,
        p[["model", "lam", "bare", "det", "ratio", "omega_median", "predicted", "ratio_over_predicted"]],
        "fig03c_bias_law.data.csv",
    )
    w = p[p.lam <= 0.0001]
    if len(w):
        log(
            f"bias law, pooled, lambda<=1e-4: det/bare {w.ratio.min():.3f}-{w.ratio.max():.3f}; ratio/(Omega/5) {w.ratio_over_predicted.min():.3f}-{w.ratio_over_predicted.max():.3f}"
        )
    d = p_input(ctx, "fig02_l1_infinite_shot_dynamics.data.csv")
    o = d.pivot_table(
        index=["model", "n", "t", "lam", "obs"], columns="arm", values="expectation"
    ).reset_index()
    o["s"] = [p_step(ctx, m, n, t) for m, n, t in zip(o.model, o.n, o.t)]
    o = o.merge(
        pre[["model", "n", "s", "omega", "cx_bare", "cx_encoded", "cx_readout_only", "checks"]],
        on=["model", "n", "s"],
    )
    o["exposure"] = o.lam * o.cx_bare
    o["b0"] = o.bare - o.noiseless
    o["bd"] = o.det - o.noiseless
    o["undetected"] = (
        (o.cx_encoded - o.cx_readout_only) / 5 + 7 * o.cx_readout_only / 15
    ) / o.cx_encoded
    o["predicted"] = o.undetected * o.omega * o.b0
    p_write(
        ctx,
        o[
            [
                "model",
                "n",
                "t",
                "s",
                "lam",
                "obs",
                "exposure",
                "omega",
                "undetected",
                "b0",
                "bd",
                "predicted",
            ]
        ],
        "fig02b_bias_law_observables.data.csv",
    )
    p_bias_fit(log, "  representative observable", o)
    return (b, p, o)


def p_bias_fit(log, label, o):
    fits = {
        m: (
            float(g.predicted @ g.bd / (g.predicted @ g.predicted)),
            float(np.corrcoef(g.predicted, g.bd)[0, 1]) if len(g) > 2 else np.nan,
            float(g.exposure.max()),
        )
        for m, g in o.groupby("model")
    }
    log(
        f"{label}: slope, correlation, max exposure by model",
        {m: tuple((round(x, 3) for x in v)) for m, v in fits.items()},
    )
    ok = o[(o.b0.abs() > 0.01) & (o.exposure <= 0.3)]
    q = ok.bd / ok.predicted
    if len(q):
        log(
            f"{label}: exposure<=0.3, |b0|>0.01: n={len(ok)} median obs/pred {q.median():.3f} IQR {q.quantile(0.25):.3f}-{q.quantile(0.75):.3f} within 25% {np.mean(abs(q - 1) < 0.25):.2f}; sign agreement (all) {np.mean(np.sign(o.bd) == np.sign(o.b0)):.2f}"
        )


def p_bias_all_observables(ctx, pre):
    """Signed bias law for every nonconstant observable of the representative records."""
    pd, args = (ctx["pd"], ctx["args"])
    counts = pre.set_index(["model", "n", "s"])
    rows = []
    for r in ctx["records"]:
        if r.level != 1 or r.noise != "depol" or r.n != args.n:
            continue
        d, li = (r.data, pick_lambda(r, args))
        arms = list(map(str, d["arms"]))
        if li is None or "bare" not in arms or "det" not in arms:
            continue
        ib, idet = (arms.index("bare"), arms.index("det"))
        for k, time in enumerate(d["t"]):
            key = (r.model, r.n, p_step(ctx, r.model, r.n, time))
            if key not in counts.index:
                continue
            c = counts.loc[key]
            u = ((c.cx_encoded - c.cx_readout_only) / 5 + 7 * c.cx_readout_only / 15) / c.cx_encoded
            for j in np.flatnonzero(~d["trivial"]):
                b0 = float(d["inf"][ib, li, k, j] - d["ideal"][k, j])
                bd = float(d["inf"][idet, li, k, j] - d["ideal"][k, j])
                if not (np.isfinite(b0) and np.isfinite(bd)):
                    continue
                rows.append(
                    dict(
                        model=r.model,
                        n=r.n,
                        t=float(time),
                        s=key[2],
                        lam=float(d["lams"][li]),
                        obs=str(d["obs_names"][j]),
                        exposure=float(d["lams"][li] * c.cx_bare),
                        omega=float(c.omega),
                        undetected=float(u),
                        b0=b0,
                        bd=bd,
                        predicted=float(u * c.omega * b0),
                    )
                )
    if not rows:
        return ctx["log"]("bias law, all observables: no representative bare/detection records")
    frame = pd.DataFrame(rows)
    p_write(ctx, frame, "fig02c_bias_law_all_observables.data.csv")
    p_bias_fit(ctx["log"], f"  all {frame.obs.nunique()} observable types", frame)


def p_legacy_accuracy(ctx, axes):
    pd, log, eps = (ctx["pd"], ctx["log"], ctx["args"].eps)
    rs = p_input(ctx, f"fig07_resources_eps{ctx['args'].eps:g}_{ctx['args'].reference}.data.csv")
    fr_path = p_finite_ratio_file(ctx)
    fr = pd.read_csv(fr_path)
    fr = fr[fr.arm.isin(["det", "det_pec"])]
    models = p_models(fr)
    log(f"finite-shot ratios from {fr_path.name}")
    att = rs.pivot(index="lam", columns="arm", values="attainable_fraction")
    bud = (
        rs[rs.median_required_expected_CX != "unattainable"]
        .pivot(index="lam", columns="arm", values="median_required_expected_CX")
        .astype(float)
    )
    if "det" in att and "pec" in bud:
        log(
            "attainable det:",
            att.det.round(2).to_dict(),
            "; budget det/pec:",
            (bud.reindex(columns=["det", "pec"]).det / bud.pec).round(2).to_dict(),
        )
    for arm in [a for a in ("bare", "pec", "det", "det_pec") if a in set(rs.arm)]:
        label, c, ls, mk = P_ARMS[arm]
        s = rs[rs.arm == arm].sort_values("lam")
        axes[0].plot(
            s.lam,
            100 * s.attainable_fraction,
            color=c,
            ls=ls,
            marker=mk,
            ms=3,
            lw=1.0,
            mfc="none",
            label=label,
        )
        f = s[s.median_required_expected_CX != "unattainable"]
        axes[1].plot(
            f.lam,
            f.median_required_expected_CX.astype(float),
            color=c,
            ls=ls,
            marker=mk,
            ms=3,
            lw=1.0,
            mfc="none",
            label=label,
        )
    axes[0].set(
        xscale="log",
        ylim=(0, 105),
        xlabel="CNOT noise $\\lambda$",
        ylabel=f"Attainable at $\\epsilon={eps:g}$ (%)",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        xlabel="CNOT noise $\\lambda$",
        ylabel="Median CNOTs to reach $\\epsilon$",
    )
    axes[1].legend(loc="upper left", frameon=False, handlelength=2.2)
    for m in models:
        label, c, mk = p_style(m)
        for arm in ("det", "det_pec"):
            s = fr[(fr.model == m) & (fr.arm == arm)].sort_values("lam")
            if not s.empty:
                axes[2].plot(
                    s.lam,
                    s.value,
                    color=c,
                    marker=mk,
                    ms=3,
                    lw=1.0,
                    ls="-" if arm == "det" else "--",
                    mfc=c if arm == "det" else "none",
                )
    axes[2].axhline(1, color="k", lw=0.8)
    axes[2].set(
        xscale="log",
        xlabel="CNOT noise $\\lambda$",
        ylabel="Protocol / bare MAE" if (fr.arm == "det_pec").any() else "Detection / bare MAE",
    )
    if (fr.arm == "det_pec").any():
        axes[2].set_yscale("log")
        axes[2].legend(
            handles=[
                Line2D([], [], color="0.4", label="Detection"),
                Line2D([], [], color="0.4", ls="--", label="Det. + PEC"),
            ],
            fontsize=6.5,
            loc="best",
            frameon=False,
        )
    return [ctx["src"] / f"fig07_resources_eps{eps:g}_{ctx['args'].reference}.data.csv", fr_path]


def p_fig2(ctx, fin, pre):
    log = ctx["log"]
    b, p, o = p_bias_tables(ctx, fin, pre)
    if ctx["records"]:
        p_bias_all_observables(ctx, pre)
    res = fin[fin.status.isin(P_CROSSED)].copy()
    res["lambda_star"] = res.observed / res.cx_bare

    def at(model, n, lam, arm):
        if "accuracy_axes" in ctx:
            data = p_record(ctx, model, n).data
            active = ~data["trivial"]
            index = list(data["arms"]).index(arm)
            bias = np.median(np.abs(data["inf"][index, :, -1] - data["ideal"][-1])[:, active], axis=1)
            return float(np.interp(np.log(lam), np.log(data["lams"]), bias))
        g = b[(b.model == model) & (b.arm == arm)].sort_values("lam")
        return float(np.exp(np.interp(np.log(lam), np.log(g.lam), np.log(g.median_bias))))

    res["det_bias_at_crossing"] = [
        at(m, n, l, "det") for m, n, l in zip(res.model, res.n, res.lambda_star)
    ]
    res["bare_bias_at_crossing"] = [
        at(m, n, l, "bare") for m, n, l in zip(res.model, res.n, res.lambda_star)
    ]
    p_write(
        ctx,
        res[
            [
                "model",
                "n",
                "omega",
                "observed",
                "lambda_star",
                "det_bias_at_crossing",
                "bare_bias_at_crossing",
            ]
        ],
        "fig07b_accuracy_threshold.data.csv",
    )
    eps = ctx["args"].eps
    log(
        "accuracy threshold (median detection bias at the crossing):",
        {
            m: (
                round(float(g.det_bias_at_crossing.min()), 4),
                round(float(g.det_bias_at_crossing.max()), 4),
            )
            for m, g in res.groupby("model")
        },
    )
    log(
        f"  below {eps:g}: {(res.det_bias_at_crossing < eps).sum()}/{len(res)} {res[res.det_bias_at_crossing < eps].model.value_counts().to_dict()}"
    )
    models = p_models(fin)
    fig, axs = plt.subplots(2, 3, figsize=(P_FULL, 4.55))
    ax = axs[0, 0]
    for m in models:
        label, c, mk = p_style(m)
        q = p[p.model == m].sort_values("lam")
        ax.plot(
            q.lam,
            q.ratio,
            color=c,
            marker=mk,
            ms=3,
            lw=1.0,
            markevery=max(1, len(q) // 10) if "accuracy_axes" in ctx else None,
        )
        ax.plot([8e-06, 0.000125], [q.predicted.iloc[0]] * 2, color=c, ls="--", lw=1.0, alpha=0.9)
    ax.set(xscale="log", yscale="log", xlabel="CNOT noise $\\lambda$", ylabel="Detection / bare bias")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(0.97, 0.05, "dashed: $\\Omega/5$", transform=ax.transAxes, ha="right", fontsize=7)
    ax = axs[0, 1]
    values = np.r_[o.predicted, o.bd]
    values = values[np.isfinite(values)]
    lim = (
        (min(-0.16, 1.1 * values.min()), max(0.14, 1.1 * values.max())) if values.size else (-0.16, 0.14)
    )
    ax.plot(lim, lim, color="k", lw=0.8, zorder=1)
    ax.axhline(0, color="0.75", lw=0.6, zorder=0)
    ax.axvline(0, color="0.75", lw=0.6, zorder=0)
    for m in models:
        label, c, mk = p_style(m)
        g = o[o.model == m]
        ax.scatter(g.predicted, g.bd, s=11, c=c, marker=mk, lw=0, alpha=0.85, zorder=3)
    ax.set(xlim=lim, ylim=lim, xlabel="Bias law $(1-f)\\,\\Omega\\, b_0$", ylabel="Detection bias $b_d$")
    ax.set_aspect("equal", adjustable="box")
    ax = axs[0, 2]
    ax.axhline(eps, color="k", ls="--", lw=0.8, zorder=1)
    ax.text(
        0.97, 0.05, f"$\\epsilon={eps:g}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7
    )
    for m in models:
        label, c, mk = p_style(m)
        s = res[res.model == m]
        ax.scatter(s.omega, s.det_bias_at_crossing, s=14, c=c, marker=mk, lw=0, zorder=3)
    ax.set(
        yscale="log",
        xlabel="Encoding overhead $\\Omega$",
        ylabel="Detection bias at $\\Lambda^*$"
        if "accuracy_axes" in ctx
        else "Pooled detection bias at $\\Lambda^*$",
    )
    accuracy_paths = ctx.get("accuracy_axes", p_legacy_accuracy)(ctx, axs[1])
    for a, t in zip(axs.ravel(), "abcdef"):
        p_tag(a, f"({t})")
    fig.legend(
        handles=p_model_handles(models, 4.5),
        loc="upper center",
        ncol=len(models),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    p_tight_layout(fig, rect=(0, 0, 1, 0.95), w_pad=1.0, h_pad=1.0)
    p_save(
        fig,
        ctx,
        "bias_accuracy",
        [
            ctx["src"] / "fig03_l1_asymptotic_bias.data.csv",
            ctx["src"] / "fig02_l1_infinite_shot_dynamics.data.csv",
            *accuracy_paths,
        ],
        level=1,
    )


def p_fig3(ctx):
    d = p_input(ctx, "fig06_l2_algorithmic_and_noise_bias.data.csv")
    arms = [
        ("noiseless", "Noiseless library", "0.6", ":", 1.1),
        ("bare", "Bare", P_ARMS["bare"][1], "-", 1.1),
        ("pec", "PEC", "k", "--", 1.1),
        ("zne_rich", "ZNE", "#999933", "-.", 1.1),
        ("det", "Detection", P_ARMS["det"][1], "-", 1.3),
        ("det_zrich", "Det. + ZNE", "#AA4499", ":", 1.3),
        ("det_pec", "Det. + PEC", P_ARMS["det_pec"][1], "-.", 1.3),
    ]
    models = [m for m in ("tfim", "mfim") if m in set(d.model)] or sorted(set(d.model))[:2]
    integrated = "accuracy_axes" in ctx
    fig, axs = plt.subplots(
        1, len(models), figsize=(P_COL, 2.48 if integrated else 2.25), sharey=True, squeeze=False
    )
    axs = axs[0]
    for i, (ax, m) in enumerate(zip(axs, models)):
        for arm, label, c, ls, lw in arms:
            s = d[(d.model == m) & (d.arm == arm)].sort_values("t")
            if s.empty:
                continue
            ax.plot(
                s.t,
                s.median_absolute_error,
                color=c,
                ls=ls,
                lw=lw,
                label=label,
                marker="o" if integrated and arm in ("bare", "det_pec") else None,
                markevery=max(1, len(s) // 7),
                ms=2.0,
                mfc="none",
            )
        ax.set(yscale="log", xlabel="Time $t$")
        n = int(d[d.model == m].n.iloc[0])
        p_tag(ax, f"({chr(97 + i)}) {MODEL_NAMES.get(m, m)}, $n={n}$")
    axs[0].set_ylabel("Median error to exact")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.53, 1.0),
        handlelength=2.0,
        columnspacing=1.0,
    )
    p_tight_layout(fig, rect=(0, 0, 1, 0.77 if integrated else 0.8), w_pad=0.6)
    last = d[d.t == d.groupby("model").t.transform("max")]
    ctx["log"](
        "qDrift final-time noiseless/exact:",
        {
            m: (float(g.t.iloc[0]), round(float(g.median_absolute_error.iloc[0]), 4))
            for m, g in last[last.arm == "noiseless"].groupby("model")
        },
    )
    p_save(
        fig, ctx, "qdrift_1col", [ctx["src"] / "fig06_l2_algorithmic_and_noise_bias.data.csv"], level=2
    )


def p_fig4(ctx):
    path = ctx["args"].connectivity_csv or ctx["src"] / "15_connectivity_compilation.data.csv"
    if not Path(path).exists():
        raise FileNotFoundError(f"connectivity export not found ({path}); pass --connectivity-csv")
    d = ctx["pd"].read_csv(path)
    order = {"fermi_ring": 0, "tfim": 1, "xxz": 2}
    circuits = sorted(set(zip(d.model, d.n)), key=lambda key: (order.get(key[0], 3), *key))
    samples_path = ctx.get("routing_samples_csv")
    samples = ctx["pd"].read_csv(samples_path) if samples_path else None
    names = {"fermi_ring": "Ferm.", "tfim": "TFIM", "xxz": "XXZ"}
    topo = [
        ("all_to_all", "All-to-all", "#332288", "o", -0.22),
        ("line", "Line", "#882255", "s", 0.0),
        ("ibm_guadalupe", "Guadalupe", "#AA4499", "^", 0.22),
    ]
    fig, axs = plt.subplots(2, 1, figsize=(P_COL, 3.18 if samples_path else 3.0), sharex=True)
    for ax, metric in zip(axs, ["omega_cx", "max_gadget_logical_faults"]):
        for t, label, c, mk, dx in topo:
            for i, (m, n) in enumerate(circuits):
                sel = d[(d.model == m) & (d.n == n) & (d.topology == t) & (d.metric == metric)]
                if sel.empty:
                    continue
                r = sel.iloc[0]
                if samples is not None:
                    group = samples[
                        (samples.model == m) & (samples.n == n) & (samples.topology == t)
                    ].sort_values("seed")
                    if len(group) != int(r["seeds"]):
                        raise ValueError(f"incomplete routing seeds for {m} n={n} on {t}")
                    offsets = np.linspace(-0.055, 0.055, len(group)) if len(group) > 1 else np.zeros(1)
                    ax.scatter(
                        i + dx + offsets, group[metric], c=c, s=5, alpha=0.55, linewidths=0, zorder=3
                    )
                ax.errorbar(
                    i + dx,
                    r["median"],
                    yerr=[[r["median"] - r["min"]], [r["max"] - r["median"]]],
                    color=c,
                    marker=mk,
                    ms=4,
                    mfc="none",
                    lw=0.9,
                    capsize=1.8,
                    label=label if i == 0 else None,
                )
    for y, x, dy, va, txt in [
        (1.0, 0.33, 0.3, "bottom", "$\\Omega=1$"),
        (5.0, 0.67, 0.3, "bottom", "$\\Omega_{\\max}=5$"),
    ]:
        axs[0].axhline(y, color="0.3", ls="--", lw=0.8, zorder=1)
        axs[0].text(
            x, y + dy, txt, transform=axs[0].get_yaxis_transform(), ha="center", va=va, fontsize=7
        )
    ymax = d[d.metric == "omega_cx"]["max"].max()
    fmax = d[d.metric == "max_gadget_logical_faults"]["max"].max()
    axs[0].set(ylabel="CNOT overhead $\\Omega$", ylim=(0, max(12.5, 1.12 * ymax)))
    axs[1].set(ylabel="Fault witnesses", ylim=(-8, max(180, 1.12 * fmax)))
    axs[1].set_xticks(range(len(circuits)))
    axs[1].set_xticklabels([f"{names.get(m, m)}\n$n={n}$" for m, n in circuits])
    axs[1].set_xlim(-0.5, len(circuits) - 0.5)
    p_tag(axs[0], "(a)", inside=True)
    p_tag(axs[1], "(b)", inside=True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0))
    p_tight_layout(fig, rect=(0, 0, 1, 0.93), h_pad=0.4)
    p_save(fig, ctx, "routing_1col", [path] + ([samples_path] if samples_path else []))


def draw_paper(records, args, out, all_records=None):
    """Manuscript Figs. 1-4 and their derived tables, written to --paper-dir."""
    try:
        import pandas as pd
    except ImportError:
        out.failed.append({"selection": "paper", "reason": "the manuscript stage needs pandas"})
        return print("[failed] paper: the manuscript stage needs pandas", file=sys.stderr, flush=True)
    src = out.directory
    dst = Path(args.paper_dir).resolve() if args.paper_dir else src / "paper"
    dst.mkdir(parents=True, exist_ok=True)
    log = PaperLog()
    all_records = records if all_records is None else all_records
    used = {lv: sorted((r.path.name for r in all_records if r.level == lv)) for lv in (1, 2)}
    ctx = dict(
        pd=pd,
        args=args,
        out=out,
        src=src,
        dst=dst,
        log=log,
        records=records,
        all_records=all_records,
        sources=used,
        tables=[],
    )
    family, rc = paper_rc(args.paper_fonts)
    log(f"[paper] font {family}; inputs {src}; output {dst}")
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(rc)
        fin = pre = None
        for label, step in (
            ("paper/law_main", lambda: p_fig1(ctx)),
            ("paper/bias_accuracy", lambda: p_fig2(ctx, fin, pre)),
            ("paper/qdrift_1col", lambda: p_fig3(ctx)),
            ("paper/routing_1col", lambda: p_fig4(ctx)),
        ):
            if label == "paper/bias_accuracy" and fin is None:
                out.skip(label, "needs the cost-law tables of law_main")
                continue
            try:
                result = step()
                if label == "paper/law_main":
                    fin, pre = result
            except Exception as e:
                plt.close("all")
                out.failed.append({"selection": label, "reason": repr(e)})
                print(f"[failed] {label}: {e}", file=sys.stderr, flush=True)
        try:
            from benchmark.figures import plots_draw as draw_extensions

            styles = {r.model: p_style(r.model) for r in all_records}
            draw_extensions(ctx, p_save, p_tight_layout, p_tag, P_FULL, styles, P_ARMS, NOISE_NAMES)
        except Exception as e:
            plt.close("all")
            out.failed.append({"selection": "paper/extensions", "reason": repr(e)})
            print(f"[failed] paper/extensions: {e}", file=sys.stderr, flush=True)
    out.paper = {"statistics": log.lines, "tables": ctx["tables"], "directory": str(dst)}


def parser():
    p = argparse.ArgumentParser(
        description="Draw manuscript figures and available extension studies from saved results."
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--raw-dir", type=Path)
    p.add_argument("--figures-dir", type=Path)
    p.add_argument("--paper-dir", type=Path)
    p.add_argument("--figures", choices=("paper",), default="paper")
    p.add_argument("--connectivity-csv", type=Path)
    p.add_argument("--paper-fonts", type=Path)
    p.add_argument("--lam", type=float, default=0.001)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--budget", default="gates:1e6")
    p.add_argument("--reference", choices=("ideal", "exact"), default="ideal")
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--formats", default="pdf,svg,png")
    p.add_argument("--dpi", type=int, default=400)
    p.add_argument("--prefix-counts", choices=("auto", "recorded"), default="auto")
    p.add_argument("--font-scale", type=float, default=0.9)
    return p


def main(argv=None):
    import tempfile

    p = parser()
    args = p.parse_args(argv)
    args.figures, args.computed, args.arms = (["paper"], list(PAPER_INPUTS), list(DEFAULT_ARMS))
    args.allow_budget_fallback = args.allow_lambda_fallback = False
    args.obs = None
    args.run_config = None
    run_manifest = None
    for candidate in (args.out / "run_manifest.json", args.out / "config.json"):
        if candidate.exists():
            saved = json.loads(candidate.read_text(encoding="utf-8"))
            args.run_config = saved.get("config", saved)
            if candidate.name == "run_manifest.json":
                run_manifest = saved
            break
    args.formats = list(dict.fromkeys(args.formats.split(",")))
    if not args.formats or any((x not in ("pdf", "svg", "png") for x in args.formats)):
        p.error("formats must be pdf,svg,png")
    if (
        not np.isfinite(args.lam)
        or args.lam <= 0
        or (not np.isfinite(args.eps))
        or (args.eps <= 0)
        or (args.n < 2)
        or (args.dpi < 72)
        or (not np.isfinite(args.font_scale))
        or (not 0.5 <= args.font_scale <= 1.2)
    ):
        p.error("invalid noise strength, accuracy target, size or resolution")
    try:
        kind, value = args.budget.split(":")
        if kind not in ("gates", "shots") or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError
    except ValueError:
        p.error("budget must be gates:positive_number or shots:positive_number")
    raw = (args.raw_dir or args.out / "raw").resolve()
    figdir = (args.figures_dir or args.out / "figures").resolve()
    destination = (args.paper_dir or figdir).resolve()
    if figdir == raw or raw in figdir.parents or destination == raw or (raw in destination.parents):
        p.error("figure output must be outside the raw input directory")
    connectivity = (args.connectivity_csv or args.out / "connectivity.csv").resolve()
    if not connectivity.exists():
        print(
            f"Missing routing input: {connectivity}. Plot mode does not compile or simulate.",
            file=sys.stderr,
        )
        return 2
    args.connectivity_csv = connectivity
    paths = sorted((path for path in raw.glob("*.npz") if re.fullmatch("L[12]_.+", path.stem)))
    if run_manifest is not None and "expected" in run_manifest:
        ids = list(run_manifest["expected"])
        if any(("/" in name or "\\" in name for name in ids)):
            raise ValueError("manifest checkpoint identifiers must be plain filenames")
        paths = [raw / (name + ".npz") for name in sorted(ids) if re.fullmatch("L[12]_.+", name)]
    if not paths:
        print(f"No final L1/L2 checkpoints in {raw}.", file=sys.stderr)
        return 2
    records, rejected = ([], [])
    for path in paths:
        try:
            records.append(read_record(path, args))
        except Exception as error:
            rejected.append({"checkpoint": path.name, "reason": str(error)})
    if rejected:
        for error in rejected:
            print(f"[rejected] {error['checkpoint']}: {error['reason']}", file=sys.stderr)
        return 1
    print(f"[read] {len(records)} saved checkpoints; no simulation or shot sampling", flush=True)
    baseline = [record for record in records if record.code == "iceberg" and record.noise == "depol"]
    figdir.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    operations = (
        draw_overhead,
        draw_dynamics,
        draw_bias,
        lambda rr, aa, oo: draw_finite(rr, aa, oo, "finite-ratio"),
        draw_variance,
        draw_error_budget,
        draw_resources,
        draw_acceptance,
    )
    with tempfile.TemporaryDirectory(prefix="plot-", dir=figdir) as temporary:
        stage = Path(temporary)
        data_out = Output(stage, args, data_only=True)
        out = Output(stage, args)
        args.paper_dir = stage
        for operation in operations:
            try:
                operation(baseline, args, data_out)
            except Exception as error:
                plt.close("all")
                data_out.failed.append({"stage": "input table", "reason": repr(error)})
        draw_paper(baseline, args, out, all_records=records)
        failures = data_out.failed + out.failed
        expected = {"paper/law_main", "paper/bias_accuracy", "paper/qdrift_1col", "paper/routing_1col"}
        from benchmark.figures import stems as extension_stems

        expected.update(("paper/" + name for name in extension_stems(records)))
        if {entry["name"] for entry in out.figures} != expected:
            failures.append(
                {"stage": "figures", "reason": "one or more manuscript figures could not be generated"}
            )
        manifest = dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            raw_directory=str(raw),
            selected_figures=["paper"],
            simulation_calls=0,
            shot_sampling_calls=0,
            bootstrap={"seed": P_SEED, "resamples": P_BOOT, "scope": "derived crossover statistics"},
            inputs=[
                dict(
                    checkpoint=r.path.name,
                    schema=r.schema,
                    source=r.meta.get("src"),
                    time_range=[float(r.data["t"][0]), float(r.data["t"][-1])],
                )
                for r in records
            ],
            routing_input=str(connectivity),
            figures=out.figures,
            tables=data_out.figures,
            skipped=data_out.skipped + out.skipped,
            failures=failures,
            paper=getattr(out, "paper", None),
            status="failed" if failures else "complete",
        )
        if failures:
            atomic_text(
                figdir / "redraw_manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n"
            )
            return 1
        for source in stage.iterdir():
            os.replace(source, destination / source.name)
        payload = json.dumps(manifest, indent=2, allow_nan=False).replace(str(stage), str(destination))
        atomic_text(figdir / "redraw_manifest.json", payload + "\n")
    print(f"[complete] {len(expected)} manuscript figures in {destination}", flush=True)
    return 0


def entry_figures():
    raise SystemExit(main())


COLORS = ("#332288", "#117733", "#CC6677", "#0077BB", "#AA4499", "#999933", "#44AA99")
CODE_LABELS = {
    "iceberg": "Iceberg",
    "repetition_bit": "Bit repetition",
    "repetition_phase": "Phase repetition",
    "five_qubit": "Five-qubit",
}


def eligible(records):
    return [
        r
        for r in records
        if r.noise == "depol"
        or r.meta.get("schema")
        in ("detection-mitigation/5", "detection-mitigation/6", "detection-mitigation/7")
    ]


def stems(records):
    records = eligible(records)
    names = set()
    if any((r.level == 1 and r.code == "iceberg" and (r.noise != "depol") for r in records)):
        names.add("noise_comparison")
    if any((r.level == 1 and r.code != "iceberg" for r in records)):
        names.add("code_comparison")
    if any(
        (
            r.level == 1
            and r.code == "iceberg"
            and (r.noise == "depol")
            and ("det_pec" in r.data["arms"])
            for r in records
        )
    ):
        names.add("hybrid_comparison")
    return names


def _geomean(values):
    values = np.asarray(values, float)
    if np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("geometric means require finite nonnegative values")
    return 0.0 if np.any(values == 0) else float(np.exp(np.mean(np.log(values))))


def _infidelity(record, li):
    d = record.data
    error = d.get("requested_gate_infidelity", d.get("two_qubit_infidelity"))
    if error is None:
        if record.noise != "depol":
            raise ValueError(f"missing gate-infidelity metadata: {record.path.name}")
        value = 0.75 * d["lams"][li]
    else:
        value = error[li]
    return round(float(value), 14)


def observations(records, epsilon, reference, *, finite_sampling=True):
    rows, finite = ([], [])
    for record in records:
        if record.level != 1:
            continue
        d = record.data
        arms = list(map(str, d["arms"]))
        if not {"bare", "pec", "det"} <= set(arms):
            raise ValueError(f"missing comparison methods: {record.path.name}")
        selected = [arm for arm in ("bare", "pec", "det", "det_pec") if arm in arms]
        indices = [arms.index(arm) for arm in selected]
        target = d[reference][-1]
        for li, lam in enumerate(d["lams"]):
            common = ~d["trivial"] & np.isfinite(d["varG"][indices, li, -1]).all(axis=0)
            common &= np.isfinite(d["inf"][indices, li, -1]).all(axis=0)
            common &= (d["varG"][indices, li, -1] >= 0).all(axis=0)
            common &= d["varG"][arms.index("pec"), li, -1] > 0
            for oi in np.flatnonzero(common):
                setting = list(d["settings"]).index(d["obs_setting"][oi])
                identity = dict(
                    checkpoint=record.path.name,
                    model=record.model,
                    n=record.n,
                    code=record.code,
                    noise=record.noise,
                    lam=float(f"{float(lam):.12g}"),
                    infidelity=_infidelity(record, li),
                    t=float(d["t"][-1]),
                    observable=str(d["obs_names"][oi]),
                    setting=str(d["obs_setting"][oi]),
                    reference=reference,
                )
                for arm in selected:
                    ai = arms.index(arm)
                    cost = float(d["varG"][ai, li, -1, oi])
                    bias = abs(float(d["inf"][ai, li, -1, oi] - target[oi]))
                    denominator = epsilon**2 - bias**2
                    required = cost / denominator if denominator > 0 else np.inf
                    acceptance = float(d["acc"][ai, li, -1, setting])
                    rows.append(
                        dict(
                            identity,
                            arm=arm,
                            variance_cost=cost,
                            ratio_pec=cost / d["varG"][arms.index("pec"), li, -1, oi],
                            absolute_bias=bias,
                            acceptance=acceptance,
                            attainable=bool(denominator > 0),
                            required_CX=required,
                        )
                    )
            if not finite_sampling or record.finite is None or "det_pec" not in arms:
                continue
            f = record.finite
            statistic = f["stat_names"].index("mae_" + reference)
            nonpositive = f["stat_names"].index("frac_nonpositive_den")
            for ki, k in enumerate(f["ks"]):
                det = f["stats"][arms.index("det"), li, ki, :, statistic]
                hybrid = f["stats"][arms.index("det_pec"), li, ki, :, statistic]
                fraction = f["stats"][arms.index("det_pec"), li, ki, :, nonpositive]
                support = (
                    ~d["trivial"]
                    & np.isfinite(det)
                    & (det > 0)
                    & np.isfinite(hybrid)
                    & np.isfinite(fraction)
                )
                for oi in np.flatnonzero(support):
                    finite.append(
                        dict(
                            checkpoint=record.path.name,
                            model=record.model,
                            n=record.n,
                            code=record.code,
                            noise=record.noise,
                            infidelity=_infidelity(record, li),
                            lam=float(lam),
                            t=float(d["t"][k]),
                            observable=str(d["obs_names"][oi]),
                            budget=record.budget,
                            reference=reference,
                            mae_ratio=float(hybrid[oi] / det[oi]),
                            nonpositive=float(fraction[oi]),
                        )
                    )
    return (pd.DataFrame(rows), pd.DataFrame(finite))


def matched(frame, category, keys):
    categories = sorted(set(frame[category]))
    support = None
    for name in categories:
        present = set(map(tuple, frame.loc[frame[category] == name, keys].to_numpy()))
        support = present if support is None else support & present
    result = frame.loc[[tuple(row) in (support or set()) for row in frame[keys].to_numpy()]].copy()
    if result.empty:
        raise ValueError(f"no matched circuit/observable support across {category}: {categories}")
    return result


def _pool(frame, keys):
    rows = []
    for values, group in frame.groupby(keys, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        requirements = group.required_CX.to_numpy()
        rows.append(
            dict(
                zip(keys, values),
                ratio_pec=_geomean(group.ratio_pec),
                absolute_bias=float(group.absolute_bias.median()),
                acceptance=float(group.acceptance.dropna().median())
                if group.acceptance.notna().any()
                else np.nan,
                attainable=float(group.attainable.mean()),
                required_CX=float(np.median(requirements)),
                observations=len(group),
                circuits=group.checkpoint.nunique(),
            )
        )
    return pd.DataFrame(rows)


def _curve(ax, data, x, y, **style):
    data = data.sort_values(x)
    values = data[y].to_numpy(float)
    if ax.get_yscale() == "log":
        values = np.where(np.isfinite(values) & (values > 0), values, np.nan)
    ax.plot(data[x], values, lw=0.95, ms=3, marker="o", **style)


def _canvas(fullwidth):
    fig, axes = plt.subplots(2, 3, figsize=(fullwidth, 4.9))
    return (fig, axes.ravel())


def _finish(fig, axes, ctx, name, paths, save, layout, tag):
    for letter, ax in zip("abcdef", axes):
        tag(ax, f"({letter})")
        ax.tick_params(which="both", direction="out")
    layout(fig, rect=(0, 0, 1, 0.93), w_pad=1.0, h_pad=1.1)
    save(fig, ctx, name, paths, level=1)


def _study(ctx, frame, name, category, x, labels, save, layout, tag, fullwidth):
    channels = ["noise"] if category == "code" else []
    keys = [category] + channels + [x, "arm"]
    pooled = _pool(frame, keys)
    raw_path, curve_path = (ctx["dst"] / f"{name}.data.csv", ctx["dst"] / f"{name}_curves.data.csv")
    frame.to_csv(raw_path, index=False)
    pooled.to_csv(curve_path, index=False)
    fig, axes = _canvas(fullwidth)
    secondary = "det_pec" if "det_pec" in set(frame.arm) else "bare"
    secondary_label = "Det. + PEC" if secondary == "det_pec" else "Bare"
    metrics = [
        ("det", "ratio_pec", "Detection / PEC cost", True),
        (secondary, "ratio_pec", secondary_label + " / PEC cost", True),
        ("det", "acceptance", "Detection acceptance", False),
        ("det", "absolute_bias", "Detection absolute bias", False),
        (secondary, "absolute_bias", secondary_label + " absolute bias", False),
        (secondary, "attainable", secondary_label + " attainable fraction", False),
    ]
    xlabel = (
        "Average CX infidelity $1-F_{\\rm avg}$"
        if x == "infidelity"
        else "Native noise parameter $\\lambda$"
    )
    categories = sorted(set(frame[category]))
    styles = {value: COLORS[i % len(COLORS)] for i, value in enumerate(categories)}
    for ax, (arm, metric, ylabel, logarithmic) in zip(axes, metrics):
        ax.set(xscale="log", xlabel=xlabel, ylabel=ylabel)
        if logarithmic:
            ax.set_yscale("log")
            ax.axhline(1, color="k", lw=0.65)
        elif metric == "absolute_bias":
            ax.set_yscale("symlog", linthresh=1e-07)
            ax.axhline(ctx["args"].eps, color="0.5", ls=":", lw=0.75)
        else:
            ax.set_ylim(-0.03, 1.03)
        for value in categories:
            part = pooled[(pooled[category] == value) & (pooled.arm == arm)]
            for noise, curve in part.groupby("noise") if channels else [(None, part)]:
                _curve(
                    ax,
                    curve,
                    x,
                    metric,
                    color=styles[value],
                    ls="--" if noise == "phase" else "-",
                    mfc="none" if noise == "phase" else styles[value],
                )
    handles = [
        Line2D([], [], color=styles[value], marker="o", lw=1, ms=3, label=labels.get(value, value))
        for value in categories
    ]
    if channels:
        handles += [
            Line2D(
                [], [], color="0.4", ls="--" if noise == "phase" else "-", label=labels.get(noise, noise)
            )
            for noise in sorted(set(frame.noise))
        ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=min(5, len(handles)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.0,
        handlelength=1.8,
    )
    _finish(fig, axes, ctx, name, [raw_path, curve_path], save, layout, tag)


def _hybrid(ctx, frame, finite, save, layout, tag, fullwidth, model_styles, arm_styles):
    frame = frame[(frame.code == "iceberg") & (frame.noise == "depol")]
    if frame.empty or "det_pec" not in set(frame.arm):
        raise ValueError("hybrid comparison requires primary depolarizing results")
    keys = ["checkpoint", "infidelity", "observable", "t"]
    frame = matched(frame, "arm", keys)
    pooled = _pool(frame, ["model", "infidelity", "arm"])
    overall = _pool(frame, ["infidelity", "arm"])
    pivot = frame.pivot(index=keys, columns="arm", values="variance_cost")
    ratios = (
        (pivot.det_pec / pivot.det.where(pivot.det > 0)).rename("hybrid_over_detection").reset_index()
    )
    identities = frame[["checkpoint", "model"]].drop_duplicates()
    ratios = ratios.merge(identities, on="checkpoint", validate="many_to_one")
    ratio_curves = (
        ratios.dropna()
        .groupby(["model", "infidelity"])
        .hybrid_over_detection.agg(_geomean)
        .reset_index()
    )
    paths = []
    for suffix, data in [
        ("data", frame),
        ("curves", pooled),
        ("overall", overall),
        ("ratios", ratios),
        ("ratio_curves", ratio_curves),
    ]:
        path = ctx["dst"] / f"hybrid_comparison_{suffix}.csv"
        data.to_csv(path, index=False)
        paths.append(path)
    fig, axes = _canvas(fullwidth)
    for ax in axes:
        ax.set(xscale="log", xlabel="Average CX infidelity $1-F_{\\rm avg}$")
    axes[0].set(yscale="log", ylabel="Hybrid / detection cost")
    axes[0].axhline(1, color="k", lw=0.65)
    axes[1].set_ylabel(
        "Absolute circuit bias" if ctx["args"].reference == "ideal" else "Absolute exact-dynamics bias"
    )
    axes[1].set_yscale("symlog", linthresh=1e-07)
    axes[1].axhline(ctx["args"].eps, color="0.5", ls=":", lw=0.75)
    models = sorted(set(frame.model))
    for model in models:
        label, color, marker = model_styles[model]
        _curve(
            axes[0],
            ratio_curves[ratio_curves.model == model],
            "infidelity",
            "hybrid_over_detection",
            color=color,
        )
        for arm in ("det", "det_pec"):
            _curve(
                axes[1],
                pooled[(pooled.model == model) & (pooled.arm == arm)],
                "infidelity",
                "absolute_bias",
                color=color,
                ls="-" if arm == "det" else "--",
            )
    axes[2].set(ylabel="Attainable fraction", ylim=(-0.03, 1.03))
    axes[3].set(yscale="log", ylabel="Median CNOTs to accuracy")
    for arm in ("bare", "pec", "det", "det_pec"):
        label, color, linestyle, marker = arm_styles[arm]
        part = overall[overall.arm == arm]
        _curve(axes[2], part, "infidelity", "attainable", color=color, ls=linestyle, label=label)
        _curve(axes[3], part, "infidelity", "required_CX", color=color, ls=linestyle)
    axes[2].legend(loc="best", frameon=False, fontsize=6)
    axes[4].set(ylabel="Nonpositive signed denominator", ylim=(-0.03, 1.03))
    axes[5].set(yscale="log", ylabel="Hybrid / detection MAE")
    axes[5].axhline(1, color="k", lw=0.65)
    if finite.empty:
        raise ValueError("hybrid comparison requires finite-budget results for the selected budget")
    finite = finite[(finite.code == "iceberg") & (finite.noise == "depol")]
    finite_path = ctx["dst"] / "hybrid_comparison_finite.csv"
    finite.to_csv(finite_path, index=False)
    paths.append(finite_path)
    finite_curves = (
        finite.groupby(["model", "infidelity"])
        .agg(mae_ratio=("mae_ratio", _geomean), nonpositive=("nonpositive", "mean"))
        .reset_index()
    )
    path = ctx["dst"] / "hybrid_comparison_finite_curves.csv"
    finite_curves.to_csv(path, index=False)
    paths.append(path)
    for model in models:
        color = model_styles[model][1]
        part = finite_curves[finite_curves.model == model]
        _curve(axes[4], part, "infidelity", "nonpositive", color=color)
        _curve(axes[5], part, "infidelity", "mae_ratio", color=color)
    handles = [
        Line2D([], [], color=model_styles[m][1], marker="o", lw=1, ms=3, label=model_styles[m][0])
        for m in models
    ]
    handles += [
        Line2D([], [], color="0.4", ls="-", label="Detection"),
        Line2D([], [], color="0.4", ls="--", label="Det. + PEC"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=min(5, len(handles)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=0.9,
        handlelength=1.6,
    )
    _finish(fig, axes, ctx, "hybrid_comparison", paths, save, layout, tag)


def plots_draw(ctx, save, layout, tag, fullwidth, model_styles, arm_styles, noise_labels):
    expected = stems(ctx["all_records"])
    if not expected:
        return
    frame, finite = observations(eligible(ctx["all_records"]), ctx["args"].eps, ctx["args"].reference)
    if "noise_comparison" in expected:
        noise = frame[frame.code == "iceberg"]
        noise = matched(noise, "noise", ["model", "n", "infidelity", "t", "observable", "arm"])
        _study(
            ctx,
            noise,
            "noise_comparison",
            "noise",
            "infidelity",
            noise_labels,
            save,
            layout,
            tag,
            fullwidth,
        )
    if "code_comparison" in expected:
        codes = matched(frame, "code", ["noise", "model", "n", "lam", "t", "observable", "arm"])
        _study(
            ctx,
            codes,
            "code_comparison",
            "code",
            "lam",
            dict(noise_labels, **CODE_LABELS),
            save,
            layout,
            tag,
            fullwidth,
        )
    if "hybrid_comparison" in expected:
        _hybrid(ctx, frame, finite, save, layout, tag, fullwidth, model_styles, arm_styles)


def muted(color):
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return to_hex(colorsys.hls_to_rgb(h, l, 0.78 * s))


plot_style_METHODS = {
    "bare": ("Bare", "0.45", "-", "o"),
    "pec": ("PEC", "k", "--", "s"),
    "det": ("QED", "#882255", "-", "^"),
    "det_pec": ("QED + PEC (full)", "#007788", "-.", "h"),
    "residual": ("QED + PEC (conditional)", "#117733", "-", "D"),
    "spacetime1": ("QED + PEC (generator)", "#CC6677", "--", "v"),
}
plot_style_METHODS = {k: (v[0], muted(v[1]), *v[2:]) for k, v in plot_style_METHODS.items()}
MODELS = {
    "xxz": ("XXZ", "#332288", "o"),
    "xxz_stag": ("XXZ-s", "#88CCEE", "s"),
    "xy_stag": ("XY-s", "#44AA99", "D"),
    "tfim": ("TFIM", "#117733", "^"),
    "mfim": ("MFIM", "#999933", "v"),
    "cluster": ("Cluster", "#CC6677", "P"),
    "fermi_ring": ("Fermion ring", "#0077BB", "X"),
}
MODELS = {k: (v[0], muted(v[1]), v[2]) for k, v in MODELS.items()}
plot_style_CHANNEL_STYLE = {
    "depol": (muted("#332288"), "o"),
    "phase": (muted("#44AA99"), "D"),
    "correlated_zz": (muted("#0077BB"), "X"),
}
RULES = {
    "bias_variance": ("Bias and variance", muted("#4477AA"), "-", "o"),
    "variance": ("Variance only", muted("#AA8833"), "--", "^"),
    "fixed_pec": (
        "PEC",
        plot_style_METHODS["pec"][1],
        plot_style_METHODS["pec"][2],
        plot_style_METHODS["pec"][3],
    ),
}


def fine_grid(ax):
    if ax.images:
        ax.grid(False, which="both")
        return
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "log":
            axis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
            axis.set_minor_formatter(NullFormatter())
        elif scale == "linear":
            axis.set_minor_locator(AutoMinorLocator(2))
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="0.86", linewidth=0.45, alpha=0.8)
    ax.grid(True, which="minor", color="0.93", linewidth=0.3, alpha=0.85)
    ax.tick_params(which="minor", direction="in", length=1.5, width=0.4)


paper_figures_CHANNEL_STYLE = dict(
    zip(
        CHANNELS,
        (
            ("Depolarizing", "#332288", "o"),
            ("Amplitude damping", "#CC6677", "s"),
            ("Dephasing", "#44AA99", "D"),
            ("$T_1/T_2$", "#999933", "v"),
            ("Correlated $ZZ$", "#0077BB", "X"),
        ),
    )
)
CODE_STYLE = dict(
    zip(
        paper_figures_CODES,
        (
            ("Iceberg", "#117733", "^"),
            ("Bit repetition", "#CC6677", "s"),
            ("Phase repetition", "#0077BB", "D"),
            ("Five-qubit", "#332288", "o"),
        ),
    )
)
NOISE_LINE = {"depol": "-", "phase": "--"}
NOISE_MARK = {"depol": "full", "phase": "none"}
paper_figures_INFIDELITY_LABEL = "CNOT infidelity"


def paired_observations(records, category, epsilon):
    frame, _ = observations(records, epsilon, "ideal", finite_sampling=False)
    coordinates = ["model", "n", "infidelity", "t", "observable", "arm"]
    if category == "code":
        coordinates.append("noise")
    selected = matched(frame, category, coordinates)
    counts = selected.groupby("checkpoint").infidelity.nunique()
    generations = {len(r.data["requested_gate_infidelity"]) for r in records}
    if len(generations) != 1 or len(counts) != len(records) or set(counts) != generations:
        raise ValueError(f"a sampled point is missing from the matched {category} comparison")
    return selected


def finite_pairs(records, support, budgets):
    rows = []
    keep = set(
        support[support.arm == "det"][["checkpoint", "infidelity", "observable"]].itertuples(
            index=False, name=None
        )
    )
    for record in records:
        data, f = (record.data, record.finite)
        if f is None or f["ks"][-1] != len(data["t"]) - 1:
            raise ValueError(f"missing final-time shot sampling in {record.path.name}")
        stats = {record.budget: f["stats"], **f.get("extra_budgets", {})}
        if set(stats) != set(budgets):
            raise ValueError(f"missing budget in {record.path.name}")
        pec, det, hybrid = (list(data["arms"]).index(method) for method in ("pec", "det", "det_pec"))
        rmse = f["stat_names"].index("rmse_ideal")
        empty = f["stat_names"].index("frac_empty")
        nonpositive = f["stat_names"].index("frac_nonpositive_den")
        for budget, values in stats.items():
            for i, _ in enumerate(data["lams"]):
                strength = _infidelity(record, i)
                for j, obs in enumerate(data["obs_names"]):
                    if (record.path.name, strength, obs) not in keep:
                        continue
                    det_error = values[det, i, -1, j, rmse]
                    hyb_error = values[hybrid, i, -1, j, rmse]
                    pec_error = values[pec, i, -1, j, rmse]
                    zero = values[hybrid, i, -1, j, empty]
                    fail = values[hybrid, i, -1, j, nonpositive]
                    if (
                        not np.isfinite([det_error, hyb_error, pec_error, zero, fail]).all()
                        or min(det_error, hyb_error, pec_error) < 0
                        or (not 0 <= zero <= fail <= 1)
                    ):
                        raise ValueError(f"invalid finite sampling in {record.path.name}")
                    rows.append(
                        dict(
                            noise=record.noise,
                            model=record.model,
                            n=record.n,
                            infidelity=strength,
                            budget=float(budget.split(":")[1]),
                            observable=obs,
                            setting=data["obs_setting"][j],
                            t=float(data["t"][-1]),
                            rmse_detection=det_error,
                            rmse_hybrid=hyb_error,
                            rmse_pec=pec_error,
                            rmse_ratio=hyb_error / det_error if det_error > 0 else np.nan,
                            detection_over_pec=det_error / pec_error if pec_error > 0 else np.nan,
                            hybrid_over_pec=hyb_error / pec_error if pec_error > 0 else np.nan,
                            zero_denominator=zero,
                            negative_denominator=fail - zero,
                            nonpositive_denominator=fail,
                        )
                    )
    return pd.DataFrame(rows)


def paper_figures_curve(ax, frame, x, y, color, marker, linestyle="-", fill="full", label=None):
    points = frame.sort_values(x)
    values = points[y].to_numpy(float)
    if ax.get_yscale() == "log":
        values = np.where(np.isfinite(values) & (values > 0), values, np.nan)
    ax.plot(
        points[x],
        values,
        color=color,
        marker=marker,
        ls=linestyle,
        ms=3,
        lw=1.0,
        markevery=max(1, len(points) // 9),
        fillstyle=fill,
        label=label,
    )


def accuracy_axes(ctx, axes):
    records = ctx["channels"]
    matched_noise = ctx["noise_data"]
    pooled = _pool(matched_noise, ["infidelity", "arm"])
    by_noise = _pool(matched_noise, ["noise", "infidelity", "arm"])
    finite = finite_pairs(records, matched_noise, ctx["budgets"])
    finite_curves = finite.groupby(["budget", "infidelity"], as_index=False).agg(
        ratio=("rmse_ratio", "median"),
        observations=("rmse_ratio", "count"),
        detection_over_pec=("detection_over_pec", "median"),
        hybrid_over_pec=("hybrid_over_pec", "median"),
        pec_comparisons=("detection_over_pec", "count"),
    )
    settings = finite.drop_duplicates(["noise", "model", "n", "infidelity", "budget", "t", "setting"])
    instabilities = settings.groupby(["noise", "budget", "infidelity"], as_index=False).agg(
        nonpositive_denominator=("nonpositive_denominator", "mean"),
        zero_denominator=("zero_denominator", "mean"),
        negative_denominator=("negative_denominator", "mean"),
        settings=("setting", "count"),
    )
    for frame, name in (
        (pooled, "fig02_accuracy.data.csv"),
        (by_noise, "fig02_accuracy_by_channel.data.csv"),
        (finite, "fig02_finite_pairs.data.csv"),
        (finite_curves, "fig02_finite_curves.data.csv"),
        (instabilities, "fig02_signed_denominators.data.csv"),
    ):
        paper.p_write(ctx, frame, name)
    eps = ctx["args"].eps
    axes[0].set(
        xscale="log",
        ylim=(-4, 104),
        xlabel=paper_figures_INFIDELITY_LABEL,
        ylabel=f"Reachable at $\\epsilon={eps:g}$ (%)",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        xlabel=paper_figures_INFIDELITY_LABEL,
        ylabel="Median CNOTs to reach $\\epsilon$",
    )
    axes[2].set(
        xscale="log", yscale="log", xlabel=paper_figures_INFIDELITY_LABEL, ylabel="Protocol / PEC RMSE"
    )
    for arm in ("bare", "pec", "det", "det_pec"):
        label, color, ls, shape = paper.P_ARMS[arm]
        frame = pooled[pooled.arm == arm].assign(percent=lambda d: 100 * d.attainable)
        paper_figures_curve(axes[0], frame, "infidelity", "percent", color, shape, ls, "none", label)
        paper_figures_curve(axes[1], frame, "infidelity", "required_CX", color, shape, ls, "none", label)
    axes[1].legend(loc="upper left", frameon=False, handlelength=2.0, fontsize=7.1)
    axes[2].axhline(1, color="k", lw=0.8)
    from itertools import cycle

    for budget, ls in zip(sorted(finite.budget.unique()), cycle(("-", "--", ":", "-."))):
        exponent = int(np.log10(budget))
        label = f"$10^{{{exponent}}}$" if 10**exponent == budget else f"{budget:g}"
        for arm, name, metric in (
            ("det", "Det.", "detection_over_pec"),
            ("det_pec", "Hybrid", "hybrid_over_pec"),
        ):
            _, color, _, marker = paper.P_ARMS[arm]
            paper_figures_curve(
                axes[2],
                finite_curves[finite_curves.budget == budget],
                "infidelity",
                metric,
                color,
                marker,
                ls,
                "none",
                f"{name} {label}",
            )
    axes[2].legend(
        loc="best",
        frameon=False,
        handlelength=1.25,
        fontsize=6.4,
        ncols=2,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    return [ctx["src"] / name for name in ("fig02_accuracy.data.csv", "fig02_finite_curves.data.csv")]


def polarization(records, reference, n):
    rows = []
    for record in records:
        if record.model != "tfim" or record.n != n:
            continue
        d = record.data
        matches = [i for i, _ in enumerate(d["lams"]) if _infidelity(record, i) == reference]
        if len(matches) != 1:
            raise ValueError(f"missing reference infidelity in {record.path.name}")
        i = matches[0]
        o = list(d["obs_names"]).index("MZ")
        for arm, means in zip(d["arms"], d["inf"][:, i, :, o]):
            for k, (t, mean) in enumerate(zip(d["t"], means)):
                rows.append(
                    dict(
                        noise=record.noise,
                        n=n,
                        infidelity=reference,
                        native_strength=d["lams"][i],
                        arm=arm,
                        t=t,
                        polarization=mean,
                        ideal=d["ideal"][k, o],
                        exact=d["exact"][k, o],
                        bias=mean - d["ideal"][k, o],
                    )
                )
    frame = pd.DataFrame(rows)
    if set(frame.noise) != set(CHANNELS):
        raise ValueError("the polarization figure requires the matched noise channels")
    return frame


def noise_and_codes(ctx):
    eps, n = (ctx["args"].eps, ctx["args"].n)
    reference = round(0.75 * ctx["args"].lam, 14)
    traces = polarization(ctx["channels"], reference, n)
    channel_curves = _pool(ctx["noise_data"].query("arm == 'det'"), ["noise", "infidelity"])
    code_rows = paired_observations(ctx["codes"], "code", eps)
    code_curves = _pool(code_rows.query("arm == 'det'"), ["code", "noise", "infidelity"])
    acc = code_rows.query("arm == 'det'").drop_duplicates(["checkpoint", "infidelity", "setting"])
    acc = acc.groupby(["code", "noise", "infidelity"], as_index=False).acceptance.median()
    code_curves = code_curves.drop(columns="acceptance").merge(
        acc, on=["code", "noise", "infidelity"], validate="one_to_one"
    )
    at_ref = code_curves[code_curves.infidelity == reference]
    if len(at_ref) != len(paper_figures_CODES) * len(NOISE_LINE):
        raise ValueError(
            "the code trade-off plot is missing a channel or code at the reference infidelity"
        )
    paths = [
        "fig03_polarization.data.csv",
        "fig03_channel_variance.data.csv",
        "fig03_code_curves.data.csv",
    ]
    for frame, name in zip((traces, channel_curves, code_curves), paths):
        paper.p_write(ctx, frame, name)
    fig, grid = plt.subplots(2, 3, figsize=(paper.P_FULL, 5.45))
    fig.subplots_adjust(left=0.112, right=0.986, bottom=0.096, top=0.874, wspace=0.57, hspace=0.83)
    axes = grid.ravel()
    for ax, arm in zip(axes[:2], ("det", "det_pec")):
        ax.axhline(0, color="0.35", lw=0.7)
        ax.set(xlabel="Time $t$", ylabel="Polarization bias $b_z$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for noise, (_, color, mark) in paper_figures_CHANNEL_STYLE.items():
            paper_figures_curve(
                ax, traces[(traces.noise == noise) & (traces.arm == arm)], "t", "bias", color, mark
            )
    axes[2].set(
        xscale="log", yscale="log", xlabel=paper_figures_INFIDELITY_LABEL, ylabel="Detection / PEC cost"
    )
    axes[2].axhline(1, color="k", lw=0.8)
    for noise, (_, color, mark) in paper_figures_CHANNEL_STYLE.items():
        paper_figures_curve(
            axes[2],
            channel_curves[channel_curves.noise == noise],
            "infidelity",
            "ratio_pec",
            color,
            mark,
        )
    axes[2].set_ylim(0.001, max(5, 1.15 * channel_curves.ratio_pec.max()))
    axes[3].set(
        xscale="log", yscale="log", xlabel=paper_figures_INFIDELITY_LABEL, ylabel="Detection bias"
    )
    axes[3].axhline(eps, color="k", ls="--", lw=0.8)
    axes[4].set(
        xscale="log", xlabel=paper_figures_INFIDELITY_LABEL, ylabel="Acceptance (%)", ylim=(-4, 104)
    )
    axes[5].set(xscale="log", yscale="log", xlabel="Detection / PEC cost", ylabel="Detection bias")
    axes[5].axhline(eps, color="k", ls="--", lw=0.8)
    axes[5].axvline(1, color="k", lw=0.8)
    for code, (_, color, mark) in CODE_STYLE.items():
        for noise, ls in NOISE_LINE.items():
            group = code_curves[(code_curves.code == code) & (code_curves.noise == noise)].assign(
                percent=lambda d: 100 * d.acceptance
            )
            fill = NOISE_MARK[noise]
            paper_figures_curve(axes[3], group, "infidelity", "absolute_bias", color, mark, ls, fill)
            paper_figures_curve(axes[4], group, "infidelity", "percent", color, mark, ls, fill)
            ref = at_ref[(at_ref.code == code) & (at_ref.noise == noise)]
            axes[5].plot(
                ref.ratio_pec,
                ref.absolute_bias,
                ls="none",
                marker=mark,
                ms=4.3,
                mew=0.8,
                color=color,
                fillstyle=fill,
            )
    for ax, tag in zip(axes, ("(a) Detection", "(b) Det. + PEC", "(c)", "(d)", "(e)", "(f)")):
        paper.p_tag(ax, tag)
    for styles, y, noise_keys in (
        (paper_figures_CHANNEL_STYLE, 0.99, []),
        (CODE_STYLE, 0.487, list(NOISE_LINE)),
    ):
        handles = [
            Line2D([], [], color=color, marker=mark, ms=4, lw=0.9, label=label)
            for label, color, mark in styles.values()
        ]
        handles += [
            Line2D(
                [],
                [],
                color="0.25",
                marker="o",
                label=paper_figures_CHANNEL_STYLE[key][0],
                fillstyle=NOISE_MARK[key],
                ls=NOISE_LINE[key],
                ms=3,
                lw=0.8,
            )
            for key in noise_keys
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.54, y),
            ncol=len(handles),
            frameon=False,
            columnspacing=1.0,
            handlelength=1.5,
            handletextpad=0.45,
        )
    paper.p_save(fig, ctx, "noise_and_codes", [ctx["src"] / p for p in paths], level=1)


def draw_manuscript(root, manifest, fonts=None):
    if manifest["status"] not in ("results_complete", "complete", "figures_failed"):
        raise ValueError("the manuscript figures require a completed set of benchmark checkpoints")
    cfg = manifest["config"]
    settings = cfg["paper_plot"]
    budgets = [f"gates:{b:g}" for b in cfg["gate_budgets"]]
    args = SimpleNamespace(
        lam=settings["reference_lambda"],
        n=settings["reference_size"],
        eps=settings["epsilon"],
        budget=budgets[0],
        extra_budgets=budgets[1:],
        reference="ideal",
        prefix_counts="recorded",
        computed=["finite-ratio"],
        figures=["paper"],
        arms=list(paper.DEFAULT_ARMS),
        obs=None,
        allow_budget_fallback=False,
        allow_lambda_fallback=False,
        connectivity_csv=root / "connectivity.csv",
        formats=["pdf", "svg", "png"],
        dpi=400,
        font_scale=1.0,
        run_config=cfg,
    )
    records = []
    for identity in sorted(manifest["expected"]):
        if Path(identity).name != identity:
            raise ValueError("checkpoint identifiers must be plain filenames")
        record = paper.read_record(root / "raw" / (identity + ".npz"), args)
        if record.meta["fp"] != manifest["expected"][identity]:
            raise ValueError(f"checkpoint fingerprint differs for {identity}")
        record.data["trivial"] = np.ptp(record.data["exact"], axis=0) < 1e-06
        records.append(record)
    groups = {
        name: [r for r in records if name in r.meta["cohorts"]]
        for name in ("baseline", "wide", "channels", "codes", "qdrift")
    }
    base, wide = (groups["baseline"], groups["wide"])
    figure_sources = {
        name: sorted({r.path.name for key in cohorts for r in groups[key]})
        for name, cohorts in (
            ("law_main", ("baseline", "wide")),
            ("bias_accuracy", ("baseline", "channels")),
            ("noise_and_codes", ("channels", "codes")),
            ("qdrift_1col", ("qdrift",)),
            ("routing_1col", ()),
        )
    }
    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="paper-", dir=destination) as directory:
        stage = Path(directory)
        data_out = paper.Output(stage, args, data_only=True)
        out = paper.Output(stage, args)
        ctx = dict(
            pd=pd,
            log=paper.PaperLog(),
            args=args,
            out=out,
            src=stage,
            dst=stage,
            tables=[],
            records=base + wide,
            wide_keys={(r.model, r.n) for r in wide},
            sources={},
            figure_sources=figure_sources,
            accuracy_axes=accuracy_axes,
            budgets=budgets,
            channels=groups["channels"],
            codes=groups["codes"],
            routing_samples_csv=root / "routing_circuits.csv",
        )
        ctx["noise_data"] = paired_observations(groups["channels"], "noise", args.eps)
        with plt.rc_context():
            plt.rcParams.update(paper.STYLE)
            for operation, inputs in (
                (paper.draw_overhead, base + wide),
                (paper.draw_variance, base + wide),
                (paper.draw_dynamics, base),
                (paper.draw_bias, base),
                (paper.draw_acceptance, base),
                (paper.draw_error_budget, groups["qdrift"]),
            ):
                operation(inputs, args, data_out)
        from benchmark.figures import MODELS
        from benchmark.figures import muted

        paper.figures_P_MODELS = MODELS
        paper.P_ARMS.update({k: (v[0], muted(v[1]), *v[2:]) for k, v in paper.P_ARMS.items()})
        family, rc = paper.paper_rc(fonts)
        with plt.rc_context(rc):
            fin, pre = paper.p_fig1(ctx)
            ctx["records"] = base
            paper.p_fig2(ctx, fin, pre)
            noise_and_codes(ctx)
            paper.p_fig3(ctx)
            if manifest["routing"].get("status") != "skipped":
                paper.p_fig4(ctx)
        metadata = dict(
            status="complete",
            scope=manifest["scope"],
            font=family,
            figures=out.figures,
            statistics=ctx["log"].lines,
            inputs=[r.path.name for r in records],
        )
        paper.atomic_text(
            stage / "redraw_manifest.json",
            json.dumps(metadata, indent=2, allow_nan=False).replace(str(stage), str(destination)) + "\n",
        )
        for source in stage.iterdir():
            source.replace(destination / source.name)
    print(f"[complete] {len(out.figures)} primary figures in {destination}", flush=True)
    return 0


ARMS_STYLE = {**P_ARMS, "residual": ("Det. + residual PEC", "#117733", "-", "D")}
CHANNEL_LABELS = {
    "depol": "Depolarizing",
    "phase": "Dephasing",
    "correlated_zz": "Correlated $ZZ$",
    "amplitude_damping": "Amplitude damping",
    "decoherence": "$T_1/T_2$",
}
BUDGET_LABEL = "Attempted CNOTs"
validation_style_INFIDELITY_LABEL = "Average CNOT infidelity"


def scientific(number):
    exponent = len(str(int(number))) - 1
    coefficient = number / 10**exponent
    return f"$10^{{{exponent}}}$" if coefficient == 1 else f"${coefficient:g}\\times10^{{{exponent}}}$"


def method_handle(arm, *, line=None, label=None):
    name, color, ls, marker = ARMS_STYLE[arm]
    return Line2D(
        [],
        [],
        color=color,
        ls=ls if line is None else line,
        marker=marker,
        ms=3.5,
        lw=1,
        label=name if label is None else label,
    )


def method_line(ax, x, y, arm, *, marker=True, ls=None):
    _, color, line, symbol = ARMS_STYLE[arm]
    return ax.plot(
        x,
        y,
        color=color,
        ls=line if ls is None else ls,
        lw=1.05,
        marker=symbol if marker else None,
        ms=3,
        markevery=max(1, len(x) // 8),
    )[0]


def validation_style_legend(fig, handles, ncol=None):
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=ncol or len(handles),
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.35,
        bbox_to_anchor=(0.5, 0.005),
    )


def validation_style_layout(ax, tag, xlabel=None, ylabel=None):
    p_tag(ax, tag)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", width=0.7, length=2.5)
    ax.margins(x=0.04)


def validation_style_save(fig, out, stem, *, footer=0.09):
    p_tight_layout(fig, rect=(0, footer, 1, 1), pad=0.6, w_pad=1.05, h_pad=1.05)
    outside = p_outside_text(fig)
    if outside:
        plt.close(fig)
        raise RuntimeError(f"{stem}: figure text leaves the canvas: {outside}")
    filenames = []
    for suffix in ("pdf", "svg", "png"):
        path = Path(out) / f"{stem}.{suffix}"
        tmp = path.with_suffix(f".tmp.{suffix}")
        fig.savefig(tmp, dpi=240)
        tmp.replace(path)
        filenames.append(path.name)
    plt.close(fig)
    return filenames


VALIDATION_FIGURES = (
    "fig06_equal_budget",
    "fig07_residual_cost",
    "fig08_signed_denominators",
    "fig09_cadence_calibration",
    "fig10_heldout_decisions",
)
RATIO_LABEL = "Residual / full hybrid RMSE"
validation_report_RULE_STYLE = {
    "bias_variance": ("Bias + variance", "#007788", "o", "-"),
    "variance": ("Variance only", "#882255", "^", "--"),
    "fixed_pec": ("Always PEC", "k", "s", ":"),
}
SHORT_METHOD = {"pec": "PEC", "det": "Det.", "det_pec": "Full", "residual": "Residual"}


def _points(case, data, grid, dimensions):
    """Flatten array axes in the manifest order, retaining case and outcome identity."""
    c = case.circuit
    rate, offset = np.array(grid).T
    axes = {"condition": np.arange(len(grid)), "arm": list(validation_report_ARMS), "obs": data["obs"]}
    axes.update(dimensions)
    table = pd.MultiIndex.from_product(axes.values(), names=axes).to_frame(index=False)
    ix = table.pop("condition").to_numpy()
    table["rate"], table["offset"] = (rate[ix], offset[ix])
    return table.assign(
        case=case.id,
        circuit=c.id,
        split=case.split,
        channel=case.channel,
        model=c.model,
        n=c.n,
        steps=c.steps,
        time=c.time,
        cadence=c.cadence,
    )


def _decision_rows(case, prediction, measured, cfg, grid):
    outcomes = measured["sampled"]
    i_rate = {r: i for i, r in enumerate(cfg["rates"])}
    rate_indices = [i_rate[r] for r, _ in grid]
    predicted = prediction["decision"][rate_indices]
    scores = prediction["estimate"][rate_indices]
    arms = np.array([validation_report_ARMS.index(a) for a in PRIMARY_ARMS])
    first, second = [outcomes[..., FIN.index(key)] for key in ("rmse_first", "rmse_second")]
    winner = arms[np.argmin(first[:, :, arms], axis=2)]
    i, b, o = np.indices(winner.shape)
    oracle = second[i, b, winner, o]
    rate, offset = np.array(grid).T
    rows = []
    for k, rule in enumerate(validation_report_RULES):
        decision = predicted[..., k]
        sample = second[i, b, decision, o]
        forecast = scores[i, b, decision, o]
        rows.append(
            pd.DataFrame(
                {
                    "case": case.id,
                    "circuit": case.circuit.id,
                    "channel": case.channel,
                    "family": f"{case.circuit.model}_{case.circuit.n}_{case.circuit.steps}_{case.circuit.time:g}",
                    "model": case.circuit.model,
                    "cadence": case.circuit.cadence,
                    "rate": rate[i.ravel()],
                    "offset": offset[i.ravel()],
                    "budget": np.asarray(cfg["budgets"])[b.ravel()],
                    "obs": measured["obs"][o.ravel()],
                    "rule": rule,
                    "choice": np.asarray(validation_report_ARMS)[decision.ravel()],
                    "winner": np.asarray(validation_report_ARMS)[winner.ravel()],
                    "agree": (decision == winner).ravel(),
                    "rmse": sample.ravel(),
                    "oracle_rmse": oracle.ravel(),
                    "excess_rmse": (sample - oracle).ravel(),
                    "predicted_rmse": np.sqrt(forecast[..., PRED.index("risk")]).ravel(),
                    "predicted_denominator_snr": forecast[..., PRED.index("denominator_snr")].ravel(),
                    "zero": outcomes[i, b, decision, o, FIN.index("zero")].ravel(),
                    "negative": outcomes[i, b, decision, o, FIN.index("negative")].ravel(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _tables(out, cfg, cases, fp):
    grid = conditions(cfg)
    pop, sampled, decisions = ([], [], [])
    for case, pred, measured in records(out, cfg, cases, fp):
        if case.split == "heldout":
            decisions.append(_decision_rows(case, pred, measured, cfg, grid))
            continue
        p = _points(case, measured, grid, {})
        for k, col in enumerate(POP):
            p[col] = measured["population"][..., k].ravel()
        pop.append(p)
        a = _points(case, measured, grid, {"budget": cfg["budgets"]})
        a["rmse"] = np.moveaxis(measured["sampled"][..., FIN.index("rmse")], 1, -1).ravel()
        for col in ("zero", "negative", "rmse_exact"):
            a[col] = np.moveaxis(measured["sampled"][..., FIN.index(col)], 1, -1).ravel()
        sampled.append(a)
    return tuple((pd.concat(part, ignore_index=True) for part in (pop, sampled, decisions)))


def _paired(frame, column, denominator, arms, index):
    wide = frame.pivot(index=index, columns="arm", values=column)
    usable = np.isfinite(wide[[denominator, *arms]]).all(axis=1) & (wide[denominator] > 0)
    ratio = wide.loc[usable, arms].div(wide.loc[usable, denominator], axis=0)
    return ratio.reset_index().melt(id_vars=index, var_name="arm", value_name="ratio")


def _median(frame, keys, value):
    within = frame.groupby([*keys, "case"], observed=True)[value].median()
    return within.groupby(level=keys).agg(value="median", cases="count").reset_index()


def _finite_figure(sampled, cfg, dst, stem):
    budgets, channels = (cfg["figure_budgets"], cfg["channels"])
    sel = sampled[(sampled.offset == 0) & sampled.budget.isin(budgets)]
    keys = ["channel", "rate", "budget", "arm"]
    data = _median(sel, keys, "rmse").rename(columns={"value": "rmse_trotter"})
    exact = _median(sel, keys, "rmse_exact").rename(columns={"value": "rmse_exact"})
    data.merge(exact.drop(columns="cases"), on=keys, validate="one_to_one").to_csv(
        dst / f"{stem}.data.csv", index=False
    )
    fig, axes = plt.subplots(2, len(channels), figsize=(P_FULL, 3.8), sharey="row", squeeze=False)
    for i, j in product(range(2), range(len(channels))):
        channel, budget = (channels[j], budgets[i])
        ax = axes[i, j]
        subset = data[(data.channel == channel) & (data.budget == budget)]
        for arm in validation_report_ARMS:
            x = subset[subset.arm == arm].sort_values("rate")
            method_line(ax, x.rate, x.rmse_trotter.where(x.rmse_trotter > 0), arm)
        validation_style_layout(
            ax,
            f"({chr(97 + i * len(channels) + j)})",
            validation_style_INFIDELITY_LABEL if i == 1 else None,
            f"RMSE\n{scientific(budget)} CNOTs" if j == 0 else None,
        )
        ax.set(xscale="log", yscale="log")
        if i == 0:
            ax.set_title(CHANNEL_LABELS[channel], pad=5)
    validation_style_legend(fig, [method_handle(a) for a in validation_report_ARMS])
    return validation_style_save(fig, dst, stem)


def _mechanism_figure(pop, cfg, dst, stem):
    pop = pop[pop.offset == 0].copy()
    pop["absolute_bias"] = pop.bias.abs()
    enc = ("det", "det_pec", "residual")
    pop_index = ["case", "channel", "rate", "obs"]
    costs = _paired(pop, "variance_cost", "pec", list(enc), pop_index)
    out = _median(pop[pop.arm.isin(enc)], ["channel", "rate", "arm"], "absolute_bias").assign(
        metric="bias"
    )
    ratio = _median(costs, ["channel", "rate", "arm"], "ratio").assign(metric="variance_cost_ratio")
    table = pd.concat((out, ratio))
    table.to_csv(dst / f"{stem}.data.csv", index=False)
    reach = []
    for threshold in cfg["targets"]:
        target = threshold**2 - pop.bias**2
        valid = np.isfinite(pop.variance_cost) & np.isfinite(target) & (target > 0)
        p = pop.assign(
            target=threshold,
            reachable=valid,
            cnot=np.divide(pop.variance_cost, target, out=np.full(len(pop), np.inf), where=valid),
        )
        reach.append(p[["case", "channel", "rate", "arm", "obs", "target", "reachable", "cnot"]])
    pd.concat(reach).to_csv(dst / "accuracy_targets.data.csv.gz", index=False)
    fig, axes = plt.subplots(2, len(cfg["channels"]), figsize=(P_FULL, 3.8), sharey="row", squeeze=False)
    for j, channel in enumerate(cfg["channels"]):
        for i, metric in enumerate(("bias", "variance_cost_ratio")):
            ax = axes[i, j]
            for arm in enc:
                z = table[
                    (table.channel == channel) & (table.metric == metric) & (table.arm == arm)
                ].sort_values("rate")
                y = z.value if i == 0 else z.value.where(z.value > 0)
                method_line(ax, z.rate, y, arm)
            validation_style_layout(
                ax,
                f"({chr(97 + i * len(cfg['channels']) + j)})",
                validation_style_INFIDELITY_LABEL if i else None,
                ("Absolute bias" if i == 0 else "Variance cost / PEC") if j == 0 else None,
            )
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(CHANNEL_LABELS[channel], pad=5)
                ax.set_yscale("symlog", linthresh=1e-07)
                ax.set_ylim(bottom=0)
            else:
                ax.set_yscale("log")
                ax.axhline(1, color=".45", lw=0.7, ls=":")
    validation_style_legend(fig, [method_handle(a) for a in enc])
    return validation_style_save(fig, dst, stem)


def _denominator_figure(sampled, cfg, dst, stem):
    arms = ("det_pec", "residual")
    budgets = cfg["figure_budgets"]
    d = sampled[(sampled.offset == 0) & sampled.arm.isin(arms) & (sampled.obs == "CZZ")].copy()
    d = (
        d.groupby(["channel", "rate", "budget", "arm"], observed=True)
        .agg(zero=("zero", "mean"), negative=("negative", "mean"), cases=("case", "size"))
        .reset_index()
    )
    d.to_csv(dst / f"{stem}.data.csv", index=False)
    fig, axs = plt.subplots(2, len(cfg["channels"]), figsize=(P_FULL, 3.8), squeeze=False)
    for i, metric in enumerate(("zero", "negative")):
        for j, channel in enumerate(cfg["channels"]):
            a = axs[i, j]
            for arm, budget in product(arms, budgets):
                x = d[(d.channel == channel) & (d.arm == arm) & (d.budget == budget)].sort_values("rate")
                method_line(a, x.rate, x[metric], arm, ls="-" if budget == budgets[0] else "--")
            a.set_xscale("log")
            a.set_ylim(-0.014, max(0.1, d[metric].max() * 1.12))
            validation_style_layout(
                a,
                f"({chr(97 + i * len(cfg['channels']) + j)})",
                validation_style_INFIDELITY_LABEL if i else None,
                ("Zero fraction" if i == 0 else "Negative fraction") if j == 0 else None,
            )
            if i == 0:
                a.set_title(CHANNEL_LABELS[channel], pad=5)
    validation_style_legend(fig, [method_handle(a) for a in arms], ncol=2)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=".3", ls=ls, label=f"{scientific(b)} CNOTs")
        for b, ls in zip(budgets, ("-", "--"), strict=True)
    ]
    fig.legends[0].set_bbox_to_anchor((0.32, 0.006))
    fig.legend(handles=handles, frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.78, 0.006))
    return validation_style_save(fig, dst, stem)


def _sweep_data(pairs, variable):
    available = sorted(pairs[variable].unique())
    match = ["model", "n", "steps", "time", "cadence", "channel", "obs"]
    match.remove(variable)
    if len(available) > 1:
        support = pairs.groupby(match, observed=True)[variable].transform("nunique")
        maximum = support.max()
        pairs = pairs[support == maximum]
        if maximum < len(available):
            options = pairs.groupby(match, observed=True)[variable].agg(lambda v: tuple(sorted(set(v))))
            keep = options.value_counts().index[0]
            pairs = pairs[pairs[variable].isin(keep)]
            pairs = pairs[
                pairs.groupby(match, observed=True)[variable].transform("nunique") == len(keep)
            ]
    return (
        _median(pairs, ["channel", variable], "ratio")
        .rename(columns={variable: "x"})
        .assign(sweep=variable)
    )


def _robustness_figure(sampled, cfg, dst, stem):
    from benchmark.figures import figures_P_MODELS as P_MODELS
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    budget = cfg["figure_budgets"][1]
    subset = sampled[sampled.budget == budget]
    fields = ["case", "channel", "model", "n", "steps", "time", "cadence", "rate", "offset", "obs"]
    pairs = _paired(subset, "rmse", "det_pec", ["residual"], fields)
    baseline = pairs[(pairs.rate == BASELINE_RATE) & (pairs.offset == 0)]
    runs = pd.concat(
        [_sweep_data(baseline, var) for var in ("cadence", "n", "steps")], ignore_index=True
    )
    stress = _median(pairs[pairs.rate.isin(cfg["stress_rates"])], ["channel", "rate", "offset"], "ratio")
    runs.assign(budget=budget, rate=BASELINE_RATE).to_csv(dst / f"{stem}.sweeps.csv", index=False)
    stress.assign(budget=budget).to_csv(dst / f"{stem}.calibration.csv", index=False)
    fig, axs = plt.subplots(2, 3, figsize=(P_FULL, 3.9), sharey="row")
    colors = [P_MODELS[x][1] for x in ("tfim", "xxz", "cluster")]
    markers = ("o", "^", "s")
    for j, (var, name) in enumerate(
        (("cadence", "Steps per check"), ("n", "Logical spins"), ("steps", "Trotter steps"))
    ):
        ax = axs[0, j]
        for i, channel in enumerate(cfg["channels"]):
            d = runs[(runs.sweep == var) & (runs.channel == channel)].sort_values("x")
            ax.plot(
                d.x,
                d.value,
                marker=markers[i],
                color=colors[i],
                ms=4,
                lw=0.95,
                label=CHANNEL_LABELS[channel],
            )
        ax.set_xticks(sorted(runs.loc[runs.sweep == var, "x"].unique()))
        ax.axhline(1, color=".45", lw=0.7, ls=":")
        validation_style_layout(ax, f"({chr(97 + j)})", name, RATIO_LABEL if j == 0 else None)
    for j, channel in enumerate(cfg["channels"]):
        ax = axs[1, j]
        for i, (rate, d) in enumerate(stress[stress.channel == channel].groupby("rate", sort=True)):
            d = d.sort_values("offset")
            ax.plot(
                d.offset,
                d.value,
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                ms=4,
                lw=0.95,
            )
        ax.axhline(1, color=".45", lw=0.7, ls=":")
        ax.set_xticks(cfg["calibration_offsets"])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_title(CHANNEL_LABELS[channel], pad=4)
        validation_style_layout(
            ax, f"({chr(100 + j)})", "Calibration offset", RATIO_LABEL if j == 0 else None
        )
    for j in range(len(cfg["channels"]), 3):
        axs[1, j].set_visible(False)
    channel_handles = [
        Line2D([], [], color=colors[i], marker=markers[i], lw=0.95, ms=3.5, label=CHANNEL_LABELS[c])
        for i, c in enumerate(cfg["channels"])
    ]
    rate_handles = [
        Line2D(
            [],
            [],
            color=colors[i % len(colors)],
            marker=markers[i % len(markers)],
            lw=0.95,
            ms=3.5,
            label=f"{rate:g}",
        )
        for i, rate in enumerate(sorted(cfg["stress_rates"]))
    ]
    fig.legend(
        handles=channel_handles,
        title="(a–c)",
        frameon=False,
        ncols=len(channel_handles),
        loc="lower center",
        bbox_to_anchor=(0.28, 0.005),
    )
    fig.legend(
        handles=rate_handles,
        title="(d–f) Nominal infidelity",
        frameon=False,
        ncols=min(3, len(rate_handles)),
        loc="lower center",
        bbox_to_anchor=(0.77, 0.005),
    )
    return validation_style_save(fig, dst, stem, footer=0.13)


def validation_report_rule_line(ax, x, y, rule, **kwargs):
    label, color, marker, ls = validation_report_RULE_STYLE[rule]
    return ax.plot(x, y, color=color, marker=marker, ls=ls, ms=3.5, lw=1, label=label, **kwargs)


def _bootstrap_decisions(frame, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for (budget, rule), group in frame.groupby(["budget", "rule"], sort=True):
        family = group.groupby("family", observed=True).agree.mean().to_numpy()
        resampled = family[rng.integers(len(family), size=(2000, len(family)))].mean(axis=1)
        lo, hi = np.quantile(resampled, [0.025, 0.975])
        rows.append(
            dict(
                budget=budget, rule=rule, agreement=family.mean(), low=lo, high=hi, families=len(family)
            )
        )
    return pd.DataFrame(rows)


def _heldout_target_costs(decisions, cfg):
    """Find the first measured budget meeting a target on independent repeats."""
    keys = ["case", "circuit", "family", "channel", "model", "cadence", "rate", "offset", "obs", "rule"]
    rows = []
    for target in cfg["targets"]:
        grid = decisions.assign(
            chosen_cnot=np.where(decisions.rmse <= target, decisions.budget, np.inf),
            oracle_cnot=np.where(decisions.oracle_rmse <= target, decisions.budget, np.inf),
        )
        measured = grid.groupby(keys, observed=True)[["chosen_cnot", "oracle_cnot"]].min().reset_index()
        chosen, oracle = (measured.chosen_cnot, measured.oracle_cnot)
        both = np.isfinite(chosen) & np.isfinite(oracle)
        ratio = np.full(len(measured), np.nan)
        ratio[both] = chosen[both] / oracle[both]
        rows.append(
            measured.assign(
                target=target,
                chosen_reaches=np.isfinite(chosen),
                oracle_reaches=np.isfinite(oracle),
                cost_ratio=ratio,
            )
        )
    return pd.concat(rows, ignore_index=True)


def _decision_figure(decisions, cfg, dst, stem):
    decisions.to_csv(dst / f"{stem}.pairs.csv.gz", index=False)
    _heldout_target_costs(decisions, cfg).to_csv(dst / f"{stem}.target_costs.csv.gz", index=False)
    matched = decisions[decisions.offset == 0].copy()
    budget = cfg["figure_budgets"][1]
    chosen = matched[(matched.budget == budget) & (matched.rule == "bias_variance")]
    matrix = pd.crosstab(chosen.winner, chosen.choice).reindex(
        index=PRIMARY_ARMS, columns=PRIMARY_ARMS, fill_value=0
    )
    matrix.to_csv(dst / f"{stem}.confusion.csv")
    fractions = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
    matched["case"] = matched.circuit
    gaps = _median(matched[matched.budget == budget], ["rule", "rate"], "excess_rmse")
    gaps.to_csv(dst / f"{stem}.regret.csv", index=False)
    intervals = _bootstrap_decisions(matched, cfg["seed"])
    intervals.to_csv(dst / f"{stem}.agreement.csv", index=False)
    target = min(cfg["targets"], key=lambda value: abs(value - 0.01))
    hit = matched.assign(reach=matched.rmse <= target)
    rates = (
        hit.groupby(["rule", "budget", "circuit"])
        .reach.mean()
        .groupby(level=[0, 1])
        .mean()
        .reset_index()
    )
    rates.assign(target=target).to_csv(dst / f"{stem}.accuracy.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(P_FULL, 4.2))
    a, b, c, d = axs.ravel()
    a.imshow(fractions, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    a.grid(False)
    ticks = [SHORT_METHOD[x] for x in PRIMARY_ARMS]
    a.set_xticks(range(len(ticks)), ticks)
    a.set_yticks(range(len(ticks)), ticks)
    for i, j in product(range(len(ticks)), repeat=2):
        value = fractions.iloc[i, j]
        if np.isfinite(value):
            a.text(
                j,
                i,
                f"{value:.0%}",
                color="white" if value >= 0.55 else "black",
                ha="center",
                va="center",
            )
        else:
            a.text(j, i, "–", ha="center", va="center")
    validation_style_layout(
        a, "(a)", f"Predicted choice ({scientific(budget)} CNOTs)", "First-half winner"
    )
    b.axhline(0, color=".55", lw=0.7, ls=":")
    for rule in validation_report_RULES:
        q = gaps[gaps.rule == rule].sort_values("rate")
        validation_report_rule_line(b, q.rate, q.value, rule, markevery=max(1, len(q) // 8))
        q = intervals[intervals.rule == rule].sort_values("budget")
        validation_report_rule_line(c, q.budget, q.agreement, rule)
        c.fill_between(
            q.budget, q.low, q.high, color=validation_report_RULE_STYLE[rule][1], linewidth=0, alpha=0.11
        )
        q = rates[rates.rule == rule].sort_values("budget")
        validation_report_rule_line(d, q.budget, q.reach, rule)
    b.set_xscale("log")
    validation_style_layout(b, "(b)", validation_style_INFIDELITY_LABEL, "Excess RMSE")
    for ax, label, tag in ((c, "Winner agreement", "(c)"), (d, f"RMSE ≤ {target:g} fraction", "(d)")):
        ax.set_xscale("log")
        ax.set_ylim(-0.025, 1.025)
        validation_style_layout(ax, tag, BUDGET_LABEL, label)
    handles, _ = b.get_legend_handles_labels()
    validation_style_legend(fig, handles)
    return validation_style_save(fig, dst, stem)


def validation_report_render(out, cfg, cases, fp, profile, font_dir=None):
    pop, sampled, decisions = _tables(out, cfg, cases, fp)
    dst = out / "figures"
    dst.mkdir(exist_ok=True)
    font, rc = paper_rc(font_dir)
    generators = (
        (_finite_figure, sampled),
        (_mechanism_figure, pop),
        (_denominator_figure, sampled),
        (_robustness_figure, sampled),
        (_decision_figure, decisions),
    )
    finished = []
    with matplotlib.rc_context(rc):
        for (generate, table), stem in zip(generators, VALIDATION_FIGURES, strict=True):
            finished.extend(generate(table, cfg, dst, stem))
    atomic_json(
        dst / "validation_figures.json",
        {
            "profile": profile,
            "font": font,
            "fingerprint": fp,
            "predictions": PREDICTION_FILE,
            "measurements": RESULT_FILE,
            "figures": finished,
            "budget_panels": cfg["figure_budgets"],
        },
    )
    print(f"Wrote {len(VALIDATION_FIGURES)} validation figures to {dst}", flush=True)


_PATTERN = re.compile("L1_(.+)_(tfim|mfim)_n[0-9]+")
_METHODS = ("pec", "det", "det_pec")
_COORDINATES = ["model", "n", "step", "time", "observable", "setting", "rate", "budget"]


def _read_source(source):
    path = source / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    if manifest.get("schema") not in READ_SCHEMAS or manifest.get("status") not in (
        "results_complete",
        "complete",
    ):
        raise ValueError("paper-results needs a completed manuscript run with verified raw checkpoints")
    points, provenance = ([], [])
    for name, fp in sorted(manifest["expected"].items()):
        match = _PATTERN.fullmatch(name)
        if match is None or match[1] not in CHANNELS:
            continue
        raw = source / "raw" / f"{name}.npz"
        relative = f"raw/{raw.name}"
        with np.load(raw, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"].item()))
        if "channels" not in meta.get("cohorts", []):
            continue
        d = read_checkpoint(raw, fp=fp)
        if str(d["fs_estimator_projection"].item()) != "none" or not len(d["fs_budgets"]):
            raise ValueError(f"expected the unprojected finite-budget data in {relative}")
        provenance.append(relative)
        points.extend(_checkpoint_rows(meta, d))
    return pd.DataFrame(points), provenance


def _checkpoint_rows(meta, d):
    label = list(map(str, d["stat_names"]))
    arms = [list(d["arms"]).index(name) for name in _METHODS]
    settings = list(d["fs_settings"])
    stats = d["fs_stats"]
    indices = {
        k: label.index(k)
        for k in ("rmse_ideal", "mae_ideal", "rmse_exact", "frac_empty", "frac_nonpositive_den")
    }
    rates = d["requested_gate_infidelity"]
    if not np.allclose(rates, d["two_qubit_infidelity"], atol=1e-12, rtol=0):
        raise ValueError(f"incorrectly matched channel: {meta['id']}")
    active = np.ptp(d["fs_ideal"], axis=0) >= 1e-06
    for b, setting in enumerate(d["fs_budgets"]):
        kind, value = str(setting).split(":")
        if kind != "gates":
            continue
        budget = int(float(value))
        for k, ix in enumerate(d["fs_ks"]):
            for i, rate in enumerate(rates):
                for j, obs in enumerate(d["obs_names"]):
                    if not active[j]:
                        continue
                    basis = str(d["obs_setting"][j])
                    s = settings.index(basis)
                    x = stats[b, arms, i, k, j, :]
                    if np.isfinite(x[:, indices["rmse_ideal"]]).sum() != len(arms):
                        raise ValueError(f"missing paired finite shots: {meta['id']}")
                    zero = x[2, indices["frac_empty"]]
                    fail = x[2, indices["frac_nonpositive_den"]]
                    if not np.isfinite(zero) or not np.isfinite(fail) or (not 0 <= zero <= fail <= 1):
                        raise ValueError(f"invalid signed denominator counts: {meta['id']}")
                    row = dict(
                        checkpoint=meta["id"],
                        model=meta["model"],
                        n=meta["n"],
                        channel=meta["noise"],
                        rate=rate,
                        time=d["t"][ix],
                        step=d["record_steps"][ix],
                        budget=budget,
                        observable=str(obs),
                        setting=basis,
                        hybrid_zero=zero,
                        hybrid_negative=fail - zero,
                        ideal=d["fs_ideal"][ix, j],
                    )
                    for p, arm in enumerate(_METHODS):
                        attempts = int(d["fs_shots_by_setting"][b, arms[p], i, k, s])
                        cost = int(d["fs_cx_attempt"][arms[p], ix, s])
                        if not cost > 0 or attempts != budget // cost:
                            raise ValueError(f"incorrect CNOT budget in {meta['id']} for {arm}")
                        row[f"attempts_{arm}"] = attempts
                        row[f"cnot_per_attempt_{arm}"] = cost
                        for metric in ("rmse_ideal", "mae_ideal", "rmse_exact"):
                            row[f"{metric}_{arm}"] = x[p, indices[metric]]
                    yield row


def export(source, dst):
    table, provenance = _read_source(source)
    if table.empty or set(table.channel) != set(CHANNELS):
        raise ValueError(
            "provide the main manuscript results with all five matched noise channels and saved finite shots"
        )
    if table.duplicated([*_COORDINATES, "channel"]).any():
        raise ValueError("duplicate paper result on the paired finite-shot support")
    grouped = table.groupby(_COORDINATES, sort=False)
    if (grouped.channel.transform("nunique") != len(CHANNELS)).any():
        raise ValueError("incomplete five-channel pairing in the saved finite-shot data")
    if (grouped.ideal.transform("max") - grouped.ideal.transform("min") > 1e-09).any():
        raise ValueError("ideal references differ across channels")
    # Compare methods on the same finite-shot support.
    for arm in _METHODS[1:]:
        good = table.rmse_ideal_pec > 0
        table[f"rmse_{arm}_over_pec"] = np.divide(
            table[f"rmse_ideal_{arm}"], table.rmse_ideal_pec, out=np.full(len(table), np.nan), where=good
        )
    dst.mkdir(parents=True, exist_ok=True)
    pairs = "paper_finite_pec_pairs.data.csv.gz"
    curves = "paper_finite_pec_curves.data.csv"
    diagnostics = "paper_finite_pec_denominators.data.csv"
    table.to_csv(dst / pairs, index=False)
    table.groupby(["channel", "budget", "rate", "time"]).agg(
        detection_over_pec=("rmse_det_over_pec", "median"),
        hybrid_over_pec=("rmse_det_pec_over_pec", "median"),
        pairs=("rmse_det_over_pec", "count"),
    ).to_csv(dst / curves)
    identified = table.drop_duplicates(["checkpoint", "step", "rate", "budget", "setting"])
    identified.groupby(["channel", "budget", "rate", "time"]).agg(
        zero_denominator=("hybrid_zero", "mean"),
        negative_denominator=("hybrid_negative", "mean"),
        settings=("setting", "size"),
    ).to_csv(dst / diagnostics)
    atomic_json(
        dst / "paper_finite_pec_manifest.json",
        {
            "source": str(source),
            "source_files": provenance,
            "paired_observations": len(table),
            "exports": [pairs, curves, diagnostics],
        },
    )
    print(
        f"Exported {len(table):,} paired paper observations across {len(CHANNELS)} channels.", flush=True
    )


ARMS_STYLE["spacetime1"] = ("First-order spacetime PEC", "#CC6677", "--", "v")
SHORT = ("Bare", "PEC", "Det.", "Full hybrid", "Residual", "Spacetime")
confirmation_report_RULE_STYLE = {
    "nominal": ("Nominal forecast", "#007788", "o", "-"),
    "envelope": ("Calibration envelope", "#117733", "D", "-"),
    "always_pec": ("Always PEC", "k", "s", "--"),
    "always_spacetime1": ("Always spacetime PEC", "#CC6677", "v", ":"),
}
def tables(out, setup, cases):
    cfg = setup["design"]
    rows, decisions = ([], [])
    for case, p, m in confirmation_report_records(out, setup, cases):
        E, F, B, A, O = (
            len(cfg["exposures"]),
            len(cfg["test_offsets"]),
            len(cfg["budgets"]),
            len(confirmation_report_ARMS),
            len(m["obs"]),
        )
        risk = m["risk"].reshape(E, F, B, A, O, len(RISK))
        sample = m["sampled"].reshape(E, F, B, A, O, len(SAMPLED))
        for e, exposure in enumerate(cfg["exposures"]):
            for f, offset in enumerate(cfg["test_offsets"]):
                for b, budget in enumerate(cfg["budgets"]):
                    for o, observable in enumerate(m["obs"]):
                        base = dict(
                            case=case.id,
                            family=case.family,
                            model=case.model,
                            n=case.n,
                            steps=case.steps,
                            cadence=case.cadence,
                            channel=case.channel,
                            exposure=exposure,
                            rate=exposure / m["cost"][0],
                            offset=offset,
                            budget=budget,
                            obs=observable,
                            exact=m["exact"][o],
                            ideal=m["ideal"][o],
                        )
                        for j, arm in enumerate(confirmation_report_ARMS):
                            record = {
                                **base,
                                "arm": arm,
                                "cnot_per_attempt": int(m["cost"][j]),
                                **dict(zip(RISK, risk[e, f, b, j, o], strict=True)),
                                **{
                                    "sample_" + name: value
                                    for name, value in zip(SAMPLED, sample[e, f, b, j, o], strict=True)
                                },
                            }
                            rows.append(record)
                        oracle = int(np.argmin(risk[e, f, b, :, o, 0]))
                        for r, rule in enumerate(confirmation_report_RULES):
                            j = int(p["decision"][e, b, o, r])
                            decisions.append(
                                dict(
                                    **base,
                                    rule=rule,
                                    choice=confirmation_report_ARMS[j],
                                    best=confirmation_report_ARMS[oracle],
                                    agree=j == oracle,
                                    mse=risk[e, f, b, j, o, 0],
                                    best_mse=risk[e, f, b, oracle, o, 0],
                                    sample_second=sample[e, f, b, j, o, SAMPLED.index("mse_second")],
                                    sample_second_se=sample[
                                        e, f, b, j, o, SAMPLED.index("mse_second_se")
                                    ],
                                )
                            )
    return (pd.DataFrame(rows), pd.DataFrame(decisions))


def _family_summary(frame, keys, value, seed):
    """Keep all channel, observable, cadence and exposure rows of a family together."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in frame.groupby(keys, sort=True, observed=True):
        values = g.groupby("family", observed=True)[value].mean().to_numpy()
        boot = values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            dict(zip(keys, key, strict=True), value=values.mean(), low=lo, high=hi, families=len(values))
        )
    return pd.DataFrame(rows)


def _line(ax, frame, x, y, arm):
    data = frame.sort_values(x)
    method_line(ax, data[x], data[y], arm)


def confirmation_report_rule_line(ax, data, x, rule, y="value", band=True):
    data = data.sort_values(x)
    label, color, marker, ls = confirmation_report_RULE_STYLE[rule]
    ax.plot(data[x], data[y], label=label, color=color, marker=marker, ls=ls, ms=3, lw=1)
    if band and "low" in data:
        ax.fill_between(data[x], data.low, data.high, color=color, alpha=0.1, lw=0)


def accuracy(frame, cfg, dst):
    budget = max(cfg["budgets"])
    selected = frame[
        (frame.n == 4) & (frame.cadence == 4) & (frame.offset == 0) & (frame.budget == budget)
    ]
    selected = selected[selected.obs.isin(("MZs", "MZ"))].copy()
    selected["rmse"] = np.sqrt(selected.mse_exact)
    selected["sample_rmse"] = np.sqrt(selected.sample_mse_exact)
    selected.to_csv(dst / "accuracy_boundary.data.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(P_FULL, 3.85), sharex=True, sharey=True)
    for i, model in enumerate(("xxz", "fermi_ring")):
        for j, ch in enumerate(cfg["channels"]):
            ax = axes[i, j]
            data = selected[(selected.model == model) & (selected.channel == ch)]
            for arm in confirmation_report_ARMS:
                group = data[data.arm == arm].sort_values("exposure")
                _, color, _, marker = ARMS_STYLE[arm]
                method_line(ax, group.exposure, group.rmse, arm, marker=False)
                ax.scatter(
                    group.exposure,
                    group.sample_rmse,
                    s=8,
                    color=color,
                    marker=marker,
                    linewidths=0.4,
                    facecolors="none" if arm == "spacetime1" else color,
                    zorder=3,
                )
            ax.axhline(0.01, color=".4", lw=0.7, ls=":")
            ax.set(xscale="log", yscale="log")
            label = ("XXZ" if model == "xxz" else "Fermion ring") + " RMSE"
            validation_style_layout(
                ax,
                f"({chr(97 + i * 3 + j)})",
                "Bare exposure $\\delta C_b$" if i else None,
                label if j == 0 else None,
            )
            if i == 0:
                ax.set_title(CHANNEL_LABELS[ch], pad=5)
    validation_style_legend(fig, [method_handle(a) for a in confirmation_report_ARMS], ncol=3)
    return validation_style_save(fig, dst, "accuracy_boundary", footer=0.12)


def finite_validation(frame, cfg, dst):
    nominal = frame[frame.offset == 0].copy()
    nominal["zscore"] = (nominal.sample_mse_exact - nominal.mse_exact) / nominal.sample_mse_se.replace(
        0, np.nan
    )
    nominal["rmse"] = np.sqrt(nominal.mse_exact)
    nominal.to_csv(dst / "finite_shot_validation.data.csv.gz", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(P_FULL, 4.2))
    a, b, c, d = axes.ravel()
    for arm in confirmation_report_ARMS:
        data = nominal[nominal.arm == arm]
        show = data.iloc[:: max(1, len(data) // 400)]
        color = ARMS_STYLE[arm][1]
        a.scatter(show.mse_exact, show.sample_mse_exact, s=4, color=color, alpha=0.45, linewidths=0)
    positive = nominal[["mse_exact", "sample_mse_exact"]].to_numpy()
    positive = positive[positive > 0]
    lo, hi = (np.min(positive), np.max(positive))
    a.plot([lo, hi], [lo, hi], color=".4", ls=":", lw=0.7)
    a.set(xscale="log", yscale="log")
    validation_style_layout(a, "(a)", "Calculated MSE", "Repeat-experiment MSE")
    for arm in ("bare", "pec", "det"):
        values = nominal.loc[nominal.arm == arm, "zscore"].dropna()
        b.hist(
            values,
            bins=np.linspace(-5, 5, 31),
            density=True,
            histtype="step",
            color=ARMS_STYLE[arm][1],
            lw=1,
            label=ARMS_STYLE[arm][0],
        )
    x = np.linspace(-5, 5, 101)
    b.plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), color=".4", ls=":", lw=0.7)
    validation_style_layout(b, "(b)", "MSE residual / standard error", "Density")
    chosen = nominal[
        (nominal.budget == cfg["figure_budget"]) & (nominal.obs == "CZZ") & (nominal.channel == "depol")
    ]
    for ax, metric, tag in ((c, "zero", "(c)"), (d, "negative", "(d)")):
        for arm in ("det_pec", "residual", "spacetime1"):
            g = (
                chosen[chosen.arm == arm]
                .groupby("exposure", as_index=False)[[metric, "sample_" + metric]]
                .mean()
            )
            method_line(ax, g.exposure, g[metric], arm, marker=False)
            ax.scatter(
                g.exposure,
                g["sample_" + metric],
                s=8,
                color=ARMS_STYLE[arm][1],
                marker=ARMS_STYLE[arm][3],
            )
        ax.set_xscale("log")
        validation_style_layout(
            ax,
            tag,
            "Bare exposure $\\delta C_b$",
            "Zero fraction" if metric == "zero" else "Negative fraction",
        )
    validation_style_legend(fig, [method_handle(a) for a in confirmation_report_ARMS], ncol=3)
    return validation_style_save(fig, dst, "finite_shot_validation", footer=0.12)


def optimal(frame, decisions, cfg, dst):
    fig, axes = plt.subplots(1, 2, figsize=(P_FULL, 2.7))
    palette = [ARMS_STYLE[a][1] for a in confirmation_report_ARMS]
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(
        np.arange(len(confirmation_report_ARMS) + 1) - 0.5, len(confirmation_report_ARMS)
    )
    for i, model in enumerate(("xxz", "fermi_ring")):
        obs = "MZs"
        q = frame[
            (frame.model == model)
            & (frame.n == 4)
            & (frame.cadence == 4)
            & (frame.channel == "depol")
            & (frame.offset == 0.1)
            & (frame.obs == obs)
        ]
        if q.empty:
            axes[i].set_visible(False)
            continue
        win = q.loc[q.groupby(["budget", "exposure"]).mse_exact.idxmin()].copy()
        win["index"] = win.arm.map({a: j for j, a in enumerate(confirmation_report_ARMS)})
        matrix = win.pivot(index="budget", columns="exposure", values="index").reindex(
            index=cfg["budgets"], columns=cfg["exposures"]
        )
        ax = axes[i]
        ax.imshow(
            matrix.to_numpy(),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
        ax.grid(False)
        good = win.pivot(index="budget", columns="exposure", values="mse_exact").reindex(
            index=cfg["budgets"], columns=cfg["exposures"]
        )
        fail = np.argwhere(good.to_numpy() > 0.01**2)
        if len(fail):
            ax.scatter(fail[:, 1], fail[:, 0], marker=".", s=7, color="white")
        f = decisions[
            (decisions.model == model)
            & (decisions.n == 4)
            & (decisions.cadence == 4)
            & (decisions.channel == "depol")
            & (decisions.offset == 0.1)
            & (decisions.obs == obs)
            & (decisions.rule == "envelope")
        ]
        wrong = f[~f.agree]
        xi = {x: j for j, x in enumerate(cfg["exposures"])}
        yi = {x: j for j, x in enumerate(cfg["budgets"])}
        ax.scatter(
            wrong.exposure.map(xi), wrong.budget.map(yi), marker="x", s=15, color="white", linewidths=0.6
        )
        ax.set_yticks(range(len(cfg["budgets"])), [scientific(x) for x in cfg["budgets"]])
        ticks = np.unique(np.linspace(0, len(cfg["exposures"]) - 1, 5, dtype=int))
        ax.set_xticks(ticks, [f"{cfg['exposures'][j]:.2g}" for j in ticks])
        validation_style_layout(
            ax, f"({chr(97 + i)})", "Bare exposure $\\delta C_b$", "Attempted CNOTs" if i == 0 else None
        )
        ax.set_title("XXZ" if model == "xxz" else "Fermion ring", pad=5)
        win.assign(model=model).to_csv(dst / f"optimal_methods_{model}.data.csv", index=False)
    handles = [
        Line2D([], [], color=palette[j], marker="s", ls="none", ms=5, label=SHORT[j])
        for j in range(len(confirmation_report_ARMS))
    ]
    validation_style_legend(fig, handles, ncol=3)
    return validation_style_save(fig, dst, "optimal_methods", footer=0.18)


def calibration(decisions, cfg, dst):
    target = 0.01
    data = decisions.assign(hit=decisions.mse <= target**2, rmse=np.sqrt(decisions.mse))
    data.to_csv(dst / "frozen_decisions.data.csv.gz", index=False)
    summary = _family_summary(data[data.offset == 0], ["budget", "rule"], "hit", cfg["seed"])
    offsets = _family_summary(
        data[data.budget == cfg["figure_budget"]], ["offset", "rule"], "hit", cfg["seed"]
    )
    agree = _family_summary(
        data[data.budget == cfg["figure_budget"]], ["offset", "rule"], "agree", cfg["seed"]
    )
    joined = data.pivot(
        index=["case", "family", "exposure", "budget", "offset", "obs"], columns="rule", values="rmse"
    ).reset_index()
    joined["ratio"] = joined.envelope / joined.always_pec
    ratios = (
        joined[joined.budget == cfg["figure_budget"]]
        .groupby(["family", "offset"])
        .ratio.median()
        .reset_index()
    )
    summary.to_csv(dst / "calibration_accuracy.budgets.csv", index=False)
    offsets.to_csv(dst / "calibration_accuracy.offsets.csv", index=False)
    agree.to_csv(dst / "calibration_accuracy.agreement.csv", index=False)
    ratios.to_csv(dst / "calibration_accuracy.ratios.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(P_FULL, 4.15))
    a, b, c, d = axes.ravel()
    for rule in confirmation_report_RULES:
        confirmation_report_rule_line(a, summary[summary.rule == rule], "budget", rule)
        confirmation_report_rule_line(b, offsets[offsets.rule == rule], "offset", rule)
        confirmation_report_rule_line(d, agree[agree.rule == rule], "offset", rule)
    for family, g in ratios.groupby("family"):
        c.plot(g.offset, g.ratio, color=".6", marker="o", lw=0.65, ms=2.5, alpha=0.7)
    med = ratios.groupby("offset").ratio.median()
    c.plot(med.index, med, color="#117733", marker="D", lw=1.2, ms=3)
    c.axhline(1, color=".35", ls=":", lw=0.7)
    a.set_xscale("log")
    for ax in (a, b, d):
        ax.set_ylim(-0.025, 1.025)
    from matplotlib.ticker import PercentFormatter

    for ax in (b, c, d):
        ax.set_xticks(cfg["test_offsets"])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    validation_style_layout(a, "(a)", "Attempted CNOTs", "RMSE ≤ 0.01 fraction")
    validation_style_layout(b, "(b)", "Calibration offset", "RMSE ≤ 0.01 fraction")
    validation_style_layout(c, "(c)", "Calibration offset", "Selected / PEC RMSE")
    validation_style_layout(d, "(d)", "Calibration offset", "Best-method agreement")
    validation_style_legend(fig, a.get_legend_handles_labels()[0], ncol=2)
    return validation_style_save(fig, dst, "calibration_accuracy", footer=0.12)


def resource(frame, decisions, setup, dst):
    cfg = setup["design"]
    data = frame[frame.offset == 0].copy()
    keys = ["case", "family", "model", "n", "steps", "cadence", "channel", "exposure", "obs"]
    first = []
    for target in cfg["targets"]:
        p = data.assign(reaches=np.where(data.mse_exact <= target**2, data.budget, np.inf))
        q = p.groupby(keys + ["arm"], observed=True).reaches.min().reset_index()
        first.append(q.assign(target=target))
    first = pd.concat(first, ignore_index=True)
    first.to_csv(dst / "resource_accuracy.target_costs.csv.gz", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(P_FULL, 4.1))
    a, b, c, d = axes.ravel()
    from benchmark.figures import figures_P_MODELS as P_MODELS

    conv = pd.DataFrame(setup["convergence"])
    for (model, n), g in conv.groupby(["model", "n"]):
        a.plot(
            g.steps,
            g.max_error,
            color=P_MODELS.get(model, ("", ".5", "o"))[1],
            marker="o",
            ms=2.5,
            lw=0.7,
            alpha=0.75,
        )
    a.axhline(cfg["trotter_tolerance"], color=".4", ls=":", lw=0.7)
    a.set(xscale="log", yscale="log")
    validation_style_layout(a, "(a)", "Trotter steps", "Largest observable error")
    overhead = (
        data[data.arm == "det"]
        .drop_duplicates("case")
        .merge(
            data[data.arm == "bare"].drop_duplicates("case")[["case", "cnot_per_attempt"]],
            on="case",
            suffixes=("_encoded", "_bare"),
            validate="one_to_one",
        )
    )
    overhead["overhead"] = overhead.cnot_per_attempt_encoded / overhead.cnot_per_attempt_bare
    models = list(dict.fromkeys([s["model"] for s in setup["selected"]]))
    for i, model in enumerate(models):
        q = overhead[overhead.model == model].drop_duplicates(["n", "cadence"])
        b.scatter(
            np.full(len(q), i) + (q.cadence - q.cadence.mean()) * 0.018,
            q.overhead,
            marker=P_MODELS[model][2],
            color=P_MODELS[model][1],
            s=15,
        )
    b.set_xticks(range(len(models)), [P_MODELS[m][0] for m in models])
    validation_style_layout(b, "(b)", None, "CNOT overhead $\\Omega$")
    from itertools import cycle

    for target, style in zip(cfg["targets"], cycle((":", "-", "--"))):
        rule = decisions[(decisions.rule == "envelope") & (decisions.offset == 0)].assign(
            hit=lambda q: q.mse <= target**2
        )
        g = rule.groupby(["family", "budget"]).hit.mean().groupby("budget").mean()
        c.plot(g.index, g, ls=style, color="#117733", marker="D", ms=3, lw=1, label=f"{target:g}")
    c.set(xscale="log", ylim=(-0.025, 1.025))
    c.legend(title="RMSE target", frameon=False, fontsize=6.5)
    validation_style_layout(c, "(c)", "Attempted CNOTs", "Selected attainment fraction")
    pairs = first[first.target == 0.01].pivot(index=keys, columns="arm", values="reaches").reset_index()
    finite = np.isfinite(pairs.pec) & np.isfinite(pairs.residual)
    for model, g in pairs[finite].groupby("model"):
        d.scatter(
            g.pec,
            g.residual,
            s=7,
            color=P_MODELS[model][1],
            marker=P_MODELS[model][2],
            alpha=0.4,
            linewidths=0,
        )
    d.plot(
        [min(cfg["budgets"]), max(cfg["budgets"])],
        [min(cfg["budgets"]), max(cfg["budgets"])],
        color=".4",
        ls=":",
        lw=0.7,
    )
    d.set(xscale="log", yscale="log")
    validation_style_layout(d, "(d)", "PEC CNOTs to RMSE 0.01", "Residual PEC CNOTs")
    conv.to_csv(dst / "trotter_convergence.data.csv", index=False)
    overhead.to_csv(dst / "compiled_overhead.data.csv", index=False)
    return validation_style_save(fig, dst, "resource_accuracy", footer=0.04)


def assessment(frame, decisions, setup, profile, dst):
    cfg = setup["design"]
    target = 0.01
    n = decisions[decisions.offset == 0]
    selected = n.assign(hit=n.mse <= target**2, rmse=np.sqrt(n.mse))
    summary = _family_summary(selected, ["budget", "rule"], "hit", cfg["seed"])
    useful = frame[
        (frame.n == 4)
        & (frame.cadence == 4)
        & (frame.offset == 0)
        & (frame.obs == "MZs")
        & (frame.budget == max(cfg["budgets"]))
        & frame.model.isin(("xxz", "fermi_ring"))
    ]
    keys = ["case", "family", "model", "channel", "exposure", "rate", "budget", "obs"]
    wide = useful.pivot(index=keys, columns="arm", values="mse_exact").reset_index()
    wide["best_existing"] = wide[["bare", "pec", "det", "det_pec", "spacetime1"]].min(axis=1)
    wide["residual_gain"] = wide.residual < wide.best_existing
    wide["improvement"] = np.sqrt(wide.residual / wide.best_existing)
    gain = wide.groupby("model").agg(
        evaluated=("exposure", "size"),
        residual_wins=("residual_gain", "sum"),
        median_ratio_to_best_existing=("improvement", "median"),
    )
    all_case = (
        frame[frame.offset == 0]
        .pivot(
            index=["case", "family", "model", "channel", "exposure", "rate", "budget", "obs"],
            columns="arm",
            values="mse_exact",
        )
        .reset_index()
    )
    best_existing = all_case[["bare", "pec", "det", "det_pec", "spacetime1"]].min(axis=1)
    all_case["new_accuracy"] = (all_case.residual <= target**2) & (best_existing > target**2)
    success = all_case.groupby("model").new_accuracy.agg(["sum", "count"])
    paired = decisions.pivot(
        index=["family", "case", "exposure", "offset", "budget", "obs"], columns="rule", values="mse"
    ).reset_index()
    delta = []
    selected_budget = paired[paired.budget == cfg["figure_budget"]]
    rng = np.random.default_rng(cfg["seed"])
    for rule in ("nominal", "envelope"):
        for baseline in ("always_pec", "always_spacetime1"):
            for offset, group in selected_budget.groupby("offset", sort=True):
                improvement = (group[rule] <= target**2).astype(float) - (
                    group[baseline] <= target**2
                ).astype(float)
                family = (
                    group.assign(improvement=improvement).groupby("family").improvement.mean().to_numpy()
                )
                bootstrap = family[rng.integers(len(family), size=(10000, len(family)))].mean(axis=1)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                delta.append(
                    dict(
                        rule=rule,
                        baseline=baseline,
                        offset=offset,
                        budget=cfg["figure_budget"],
                        attainment_gain=family.mean(),
                        low=low,
                        high=high,
                        families=len(family),
                    )
                )
    delta = pd.DataFrame(delta)
    delta.to_csv(dst / "assessment_paired_gains.csv", index=False)
    summary.to_csv(dst / "assessment_accuracy.csv", index=False)
    wide.to_csv(dst / "assessment_paired_baselines.csv", index=False)
    gain.to_csv(dst / "assessment_residual_gains.csv")
    success.to_csv(dst / "assessment_new_accuracy.csv")
    difference = frame.sample_mse_exact - frame.mse_exact
    scale = frame.sample_mse_se
    regular = (scale > 0) & (frame.zero + frame.negative < 0.001)
    validation = ((difference[regular].abs() <= 4 * scale[regular]) + 0).mean()
    maximum = max((s["error"] for s in setup["selected"]))

    return dict(
        profile=profile,
        cases=len(setup["cases"]),
        maximum_trotter_bias=maximum,
        mse_validation_fraction=float(validation),
        new_accuracy={str(k): int(v) for k, v in success["sum"].items()},
    )


def confirmation_report_render(out, setup, cases, profile, font_dir=None):
    frame, decisions = tables(out, setup, cases)
    dst = out / "figures"
    dst.mkdir(exist_ok=True)
    frame.to_csv(dst / "all_method_risks.csv.gz", index=False)
    font, rc = paper_rc(font_dir)
    files = []
    cfg = setup["design"]
    with matplotlib.rc_context(rc):
        files += accuracy(frame, cfg, dst)
        files += finite_validation(frame, cfg, dst)
        files += optimal(frame, decisions, cfg, dst)
        files += calibration(decisions, cfg, dst)
        files += resource(frame, decisions, setup, dst)
    result = assessment(frame, decisions, setup, profile, dst)
    atomic_json(
        dst / "confirmation_figures.json",
        dict(
            **result,
            font=font,
            setup="confirmation_setup.json",
            forecast="forecast_manifest.json",
            measured="measured_manifest.json",
            figures=files,
        ),
    )
    print(f"Wrote five confirmation figures to {dst}", flush=True)


figures_P_MODELS = MODELS
_, RC = paper_rc()
RC.update(
    {
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "svg.fonttype": "none",
    }
)
plt.rcParams.update(RC)
WIDTH = 7.087
draw_figures_CHANNELS = {
    "depol": "Depolarizing",
    "phase": "Dephasing",
    "correlated_zz": "Correlated $ZZ$",
}
META = {}


def method_handles(arms):
    return [
        Line2D(
            [],
            [],
            label=plot_style_METHODS[a][0],
            color=plot_style_METHODS[a][1],
            ls=plot_style_METHODS[a][2],
            marker=plot_style_METHODS[a][3],
            ms=3,
            lw=1,
        )
        for a in arms
    ]


def method_curve(ax, g, x, y, arm, sampled=None):
    g = g.sort_values(x)
    _, color, ls, marker = plot_style_METHODS[arm]
    vals = g[y].to_numpy(float)
    if ax.get_yscale() == "log":
        vals = np.where(vals > 0, vals, np.nan)
    ax.plot(
        g[x],
        vals,
        color=color,
        ls=ls,
        lw=1.05,
        marker=None if sampled else marker,
        markevery=max(1, len(g) // 10),
        ms=2.8,
    )
    if sampled:
        ax.scatter(
            g[x],
            g[sampled],
            marker=marker,
            s=9,
            edgecolors=color,
            facecolors="none",
            linewidths=0.45,
            zorder=3,
        )


def axes_style(ax, tag, xlabel=None, ylabel=None, title=None):
    ax.text(0, 1.035, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=7, fontsize=9)
    ax.tick_params(direction="in", length=2.6, width=0.7)
    ax.margins(x=0.035)


def bottom_legend(fig, items, columns=3):
    fig.legend(
        handles=items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncols=columns,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.15,
    )


def finish(fig, out, stem, num, caption, sources, bottom=0.16, top=1):
    for ax in fig.axes:
        fine_grid(ax)
    fig.tight_layout(rect=(0, bottom, 1, top), pad=0.65, w_pad=1.0, h_pad=1.15)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(limits)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo <= tick.get_loc() <= hi:
                    excluded.update((tick.label1, tick.label2))
    outside = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text() and (t not in excluded):
            box = t.get_window_extent(renderer)
            if (
                box.width
                and box.height
                and (
                    box.x0 < -0.8
                    or box.y0 < -0.8
                    or box.x1 > fig.bbox.x1 + 0.8
                    or (box.y1 > fig.bbox.y1 + 0.8)
                )
            ):
                outside.append(t.get_text())
    if outside:
        raise ValueError(f"Text leaves {stem}: {outside}")
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=300)
    plt.close(fig)
    META[stem] = {
        "number": str(num),
        "width": WIDTH,
        "caption": caption,
        "source_tables": sources,
        "origin": "computed from generated experiment tables",
    }


def family_summary(frame, keys, value, seed=191126):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in frame.groupby(keys, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        f = g.groupby("family", observed=True)[value].mean().to_numpy()
        draws = f[rng.integers(len(f), size=(4000, len(f)))].mean(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "value": f.mean(),
                "low": lo,
                "high": hi,
                "families": len(f),
            }
        )
    return pd.DataFrame(rows)


def validation(out, path, dense):
    d = pd.read_csv(path / "fig06_equal_budget.data.csv")
    arms = ("bare", "pec", "det", "det_pec", "residual")
    budgets = sorted(d.budget.unique())
    assert len(budgets) == 2
    counts = d.groupby(["channel", "budget", "arm"], observed=True).rate.nunique()
    assert counts.nunique() == 1 and len(counts) == 30
    npoints = int(counts.iloc[0])
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.05), sharey="row")
    for i, budget in enumerate(budgets):
        for j, ch in enumerate(draw_figures_CHANNELS):
            ax = axes[i, j]
            ax.set(xscale="log", yscale="log")
            for arm in arms:
                method_curve(
                    ax,
                    d[(d.channel == ch) & (d.budget == budget) & (d.arm == arm)],
                    "rate",
                    "rmse_trotter",
                    arm,
                )
            axes_style(
                ax,
                f"({chr(97 + i * 3 + j)})",
                "Average CNOT infidelity" if i else None,
                f"RMSE\\n$G=10^{{{int(np.log10(budget))}}}$".replace("\\n", "\n") if j == 0 else None,
                draw_figures_CHANNELS[ch] if i == 0 else None,
            )
    bottom_legend(fig, method_handles(arms), 3)
    d.to_csv(out / "fig04_equal_budget.data.csv", index=False)
    finish(
        fig,
        out,
        "fig04_equal_budget",
        4,
        'Equal-budget comparison',
        ["validation/fig06_equal_budget.data.csv"],
        0.18,
    )
    dense_figure5(out, dense)
    m = pd.read_csv(path / "fig07_residual_cost.data.csv")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.05), sharey="row")
    for j, ch in enumerate(draw_figures_CHANNELS):
        for i, metric in enumerate(("bias", "variance_cost_ratio")):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=1e-07) if i == 0 else ax.set_yscale("log")
            for arm in ("det", "det_pec", "residual"):
                g = m[(m.channel == ch) & (m.metric == metric) & (m.arm == arm)]
                assert len(g) == npoints
                method_curve(ax, g, "rate", "value", arm)
            if i:
                ax.axhline(1, color=".4", ls=":", lw=0.7)
            axes_style(
                ax,
                f"({chr(97 + 3 * i + j)})",
                "Average CNOT infidelity" if i else None,
                ("Absolute bias" if i == 0 else "Variance coefficient / PEC") if j == 0 else None,
                draw_figures_CHANNELS[ch] if i == 0 else None,
            )
    bottom_legend(fig, method_handles(("det", "det_pec", "residual")), 3)
    m.to_csv(out / "figS1_bias_variance.data.csv", index=False)
    finish(
        fig,
        out,
        "figS1_bias_variance",
        "S1",
        'Bias and variance',
        ["validation/fig07_residual_cost.data.csv"],
        0.17,
    )
    z = pd.read_csv(path / "fig08_signed_denominators.data.csv")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), sharey="row")
    for j, ch in enumerate(draw_figures_CHANNELS):
        for i, metric in enumerate(("zero", "negative")):
            for arm in ("det_pec", "residual"):
                for budget, ls in zip(budgets, ("-", "--"), strict=True):
                    g = z[(z.channel == ch) & (z.arm == arm) & (z.budget == budget)].sort_values("rate")
                    axes[i, j].plot(
                        g.rate,
                        g[metric],
                        color=plot_style_METHODS[arm][1],
                        ls=ls,
                        lw=1,
                        marker=plot_style_METHODS[arm][3],
                        markevery=max(1, len(g) // 9),
                        ms=2.8,
                    )
            axes[i, j].set_xscale("log")
            axes_style(
                axes[i, j],
                f"({chr(97 + 3 * i + j)})",
                "Average CNOT infidelity" if i else None,
                ("$\\Pr(D=0)$" if i == 0 else "$\\Pr(D<0)$") if j == 0 else None,
                draw_figures_CHANNELS[ch] if i == 0 else None,
            )
    h = method_handles(("det_pec", "residual")) + [
        Line2D([], [], color=".3", ls=ls, label=f"$G=10^{{{int(np.log10(b))}}}$")
        for b, ls in zip(budgets, ("-", "--"), strict=True)
    ]
    bottom_legend(fig, h, 2)
    z.to_csv(out / "figS2_normalization.data.csv", index=False)
    finish(
        fig,
        out,
        "figS2_normalization",
        "S2",
        'Signed denominators',
        ["validation/fig08_signed_denominators.data.csv"],
        0.2,
    )
    heldout(out, path)


def verified_routing(out, path):
    d = pd.read_csv(path / "connectivity.csv")
    samples = pd.read_csv(path / "routing_circuits.csv")
    run = json.loads((path / "run_manifest.json").read_text())
    info = run["routing"]
    assert len(samples) == info["circuits"]
    assert not samples.duplicated(["model", "n", "topology", "seed"]).any()
    order = {"fermi_ring": 0, "tfim": 1, "xxz": 2}
    circuits = sorted(set(zip(d.model, d.n)), key=lambda v: (order[v[0]], v[1]))
    names = {"fermi_ring": "Ferm.", "tfim": "TFIM", "xxz": "XXZ"}
    styles = (
        ("all_to_all", "All-to-all", muted("#332288"), "o", -0.22),
        ("line", "Line", muted("#882255"), "s", 0.0),
        ("ibm_guadalupe", "Guadalupe", muted("#AA4499"), "^", 0.22),
    )
    with plt.rc_context(
        {
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.8,
        }
    ):
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.18), sharex=True)
        for row, metric in enumerate(("omega_cx", "max_gadget_logical_faults")):
            ax = axes[row]
            for topology, label, color, marker, dx in styles:
                for i, (model, n) in enumerate(circuits):
                    g = samples[
                        (samples.model == model) & (samples.n == n) & (samples.topology == topology)
                    ].sort_values("seed")
                    assert len(g) == len(run["config"]["routing_seeds"])
                    value = g[metric].to_numpy()
                    lo, median, hi = (value.min(), np.median(value), value.max())
                    ax.scatter(
                        i + dx + np.linspace(-0.055, 0.055, len(g)),
                        value,
                        color=color,
                        s=4,
                        alpha=0.5,
                        linewidths=0,
                        zorder=3,
                    )
                    ax.errorbar(
                        i + dx,
                        median,
                        yerr=[[median - lo], [hi - median]],
                        color=color,
                        marker=marker,
                        ms=3.3,
                        mfc="none",
                        lw=0.8,
                        capsize=1.6,
                        label=label if i == 0 else None,
                    )
            ax.tick_params(direction="in", length=2.4, width=0.7)
            ax.text(
                0.015,
                0.99,
                f"({chr(97 + row)})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )
        for value in (1, 5):
            axes[0].axhline(value, color=".4", ls="--", lw=0.7, zorder=1)
        axes[0].text(
            0.68, 5.35, "$\\Omega=5$", transform=axes[0].get_yaxis_transform(), ha="center", fontsize=6.7
        )
        axes[0].set(ylabel="CNOT overhead $\\Omega$", ylim=(0, max(12.5, 1.12 * samples.omega_cx.max())))
        axes[1].set(
            ylabel="Undetected faults",
            ylim=(-8, max(180, 1.12 * samples.max_gadget_logical_faults.max())),
        )
        axes[1].set_xticks(range(len(circuits)), [f"{names[m]}\n$n={n}$" for m, n in circuits])
        axes[1].set_xlim(-0.5, len(circuits) - 0.5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.54, 1.005),
            ncols=3,
            frameon=False,
            handletextpad=0.15,
            columnspacing=0.7,
        )
        finish(
            fig,
            out,
            "fig09_routing",
            9,
            'Connectivity and routing',
            [
                "routing_verified/routing_circuits.csv",
                "routing_verified/connectivity.csv",
                "routing_verified/routing_audit.json",
            ],
            0,
            0.93,
        )
        META["fig09_routing"]["width"] = 3.5
        META["fig09_routing"]["origin"] = (
            "Compiler and fault enumeration"
        )


def dense_figure5(out, path):
    s = pd.read_csv(path / "sweeps.csv")
    c = pd.read_csv(path / "calibration.csv")
    info = json.loads((path / "design.json").read_text())
    if not {"xxz", "tfim"} <= set(info["models"]):
        raise ValueError("Figure 5 requires both XXZ and TFIM results")
    s = s[s.model.isin(("xxz", "tfim"))]
    c = c[c.model.isin(("xxz", "tfim"))]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.35))
    for j, (sweep, label) in enumerate(
        (("cadence", "Steps per check"), ("width", "Logical spins"), ("depth", "Trotter steps"))
    ):
        for ch, (color, marker) in plot_style_CHANNEL_STYLE.items():
            for model, ls in (("xxz", "-"), ("tfim", "--")):
                g = s[(s.sweep == sweep) & (s.channel == ch) & (s.model == model)].sort_values("x")
                assert len(g) == len(info["grids"][sweep])
                axes[0, j].plot(
                    g.x,
                    g.ratio,
                    color=color,
                    ls=ls,
                    marker=marker,
                    ms=2.7,
                    lw=1,
                    markerfacecolor=color if model == "xxz" else "white",
                    markeredgewidth=0.6,
                )
        axes[0, j].axhline(1, color=".5", ls=":", lw=0.7)
        ticks = info["grids"][sweep]
        if sweep == "cadence":
            ticks = [1] + list(
                range(2 if len(ticks) <= 12 else 4, max(ticks) + 1, 2 if len(ticks) <= 12 else 4)
            )
        elif len(ticks) > 8:
            ticks = ticks[::2]
        axes[0, j].set_xticks(ticks)
        axes_style(axes[0, j], f"({chr(97 + j)})", label, "Conditional / full RMSE" if j == 0 else None)
    rates = sorted(c.rate.unique())
    rate_styles = list(plot_style_CHANNEL_STYLE.values())
    for j, ch in enumerate(draw_figures_CHANNELS):
        for rate, (color, marker) in zip(rates, rate_styles, strict=True):
            for model, ls in (("xxz", "-"), ("tfim", "--")):
                g = c[(c.channel == ch) & (c.rate == rate) & (c.model == model)].sort_values("offset")
                assert len(g) == len(info["offsets"])
                axes[1, j].plot(
                    100 * g.offset,
                    g.ratio,
                    color=color,
                    ls=ls,
                    marker=marker,
                    lw=1,
                    ms=2.7,
                    markerfacecolor=color if model == "xxz" else "white",
                    markeredgewidth=0.6,
                )
        axes[1, j].axhline(1, color=".5", ls=":", lw=0.7)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xticks([-20, -10, 0, 10, 20])
        axes_style(
            axes[1, j],
            f"({chr(100 + j)})",
            "Calibration offset (%)",
            "Conditional / full RMSE" if j == 0 else None,
            draw_figures_CHANNELS[ch],
        )
    h = [
        Line2D([], [], color=col, marker=mk, lw=1, ms=3, label=draw_figures_CHANNELS[ch] + " (a-c)")
        for ch, (col, mk) in plot_style_CHANNEL_STYLE.items()
    ]
    h += [
        Line2D([], [], color=col, marker=mk, lw=1, ms=3, label=f"$\\delta={r:g}$ (d-f)")
        for r, (col, mk) in zip(rates, rate_styles, strict=True)
    ]
    bottom_legend(fig, h, 3)
    fig.legend(
        handles=[
            Line2D([], [], color=".3", ls=ls, label=label, lw=1.1)
            for ls, label in (("-", "XXZ"), ("--", "TFIM"))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.004),
        ncols=2,
        frameon=False,
        columnspacing=2,
        handlelength=3,
    )
    s.to_csv(out / "fig05_cadence_calibration.sweeps.csv", index=False)
    c.to_csv(out / "fig05_cadence_calibration.calibration.csv", index=False)
    finish(
        fig,
        out,
        "fig05_cadence_calibration",
        5,
        'Circuit parameters',
        ["figure5_dense/sweeps.csv", "figure5_dense/calibration.csv"],
        0.13,
        0.945,
    )
    META["fig05_cadence_calibration"]["origin"] = (
        "Controlled channel simulations"
    )
    META["fig05_cadence_calibration"]["design"] = info


def heldout(out, path):
    confusion = pd.read_csv(path / "fig10_heldout_decisions.confusion.csv").set_index("winner")
    agreement = pd.read_csv(path / "fig10_heldout_decisions.agreement.csv")
    pairs = pd.read_csv(path / "fig10_heldout_decisions.pairs.csv.gz")
    paired = pairs[(pairs.budget == 1000000) & (pairs.offset == 0)]
    circuit_excess = (
        paired.groupby(["case", "rate", "rule"], observed=True).excess_rmse.mean().reset_index()
    )
    regret = (
        circuit_excess.groupby(["rule", "rate"], observed=True)
        .excess_rmse.mean()
        .rename("value")
        .reset_index()
    )
    regret.to_csv(out / "figS3_heldout.mean_excess.csv", index=False)
    accuracy = pd.read_csv(path / "fig10_heldout_decisions.accuracy.csv")
    order = [a for a in ("pec", "det", "det_pec", "residual") if a in confusion.index]
    mat = confusion.loc[order, order].to_numpy(float)
    mat = np.divide(
        mat,
        mat.sum(axis=1, keepdims=True),
        out=np.zeros_like(mat),
        where=mat.sum(axis=1, keepdims=True) > 0,
    )
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.65))
    a, b, c, d = axes.ravel()
    im = a.imshow(
        mat,
        vmin=0,
        vmax=1,
        cmap=matplotlib.colors.ListedColormap([muted(plt.cm.Blues(v)) for v in np.linspace(0, 1, 256)]),
        aspect="auto",
    )
    short = {"pec": "PEC", "det": "QED", "det_pec": "Full", "residual": "Conditional"}
    a.set_xticks(range(len(order)), [short[x] for x in order], rotation=18, ha="right")
    a.set_yticks(range(len(order)), [short[x] for x in order])
    for i in range(len(order)):
        for j in range(len(order)):
            a.text(
                j,
                i,
                f"{100 * mat[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if mat[i, j] > 0.5 else "k",
            )
    axes_style(a, "(a)", "Model choice", "First-half reference")
    for rule, (label, color, ls, marker) in RULES.items():
        g = regret[regret.rule == rule].sort_values("rate")
        b.plot(
            g.rate,
            g.value,
            color=color,
            ls=ls,
            lw=1,
            marker=marker,
            markevery=max(1, len(g) // 9),
            ms=2.8,
        )
        g = agreement[agreement.rule == rule].sort_values("budget")
        c.plot(g.budget, g.agreement, color=color, ls=ls, lw=1, marker=marker, ms=3)
        c.fill_between(g.budget, g.low, g.high, color=color, alpha=0.08, lw=0)
        g = accuracy[accuracy.rule == rule].sort_values("budget")
        d.plot(g.budget, g.reach, color=color, ls=ls, lw=1, marker=marker, ms=3)
    b.set(xscale="log", yscale="symlog")
    b.set_yscale("symlog", linthresh=0.0001)
    top = 10.0 ** np.ceil(np.log10(max(0.001, regret.value.max())))
    b.set_yticks([-0.0001, 0] + [10.0**power for power in range(-3, int(np.log10(top)) + 1, 2)])
    b.set_ylim(min(-0.00015, 1.25 * regret.value.min()), top)
    b.axhline(0, color=".5", lw=0.7, ls=":")
    c.set(xscale="log", ylim=(0, 1.02))
    d.set(xscale="log", ylim=(0, 1.02))
    axes_style(b, "(b)", "Average CNOT infidelity", "Mean RMSE difference")
    axes_style(c, "(c)", "Attempted CNOTs", "Selection agreement")
    axes_style(d, "(d)", "Attempted CNOTs", "Fraction below $\\epsilon=0.01$")
    bottom_legend(
        fig,
        [
            Line2D([], [], label=x[0], color=x[1], ls=x[2], marker=x[3], lw=1, ms=3)
            for x in RULES.values()
        ],
        3,
    )
    finish(
        fig,
        out,
        "figS3_heldout",
        "S3",
        'Held-out selection',
        [
            "validation/fig10_heldout_decisions.confusion.csv",
            "validation/fig10_heldout_decisions.pairs.csv.gz",
            "validation/fig10_heldout_decisions.agreement.csv",
            "validation/fig10_heldout_decisions.accuracy.csv",
        ],
        0.16,
    )


def exact_accuracy(out, frame, setup):
    pts = len(setup["design"]["exposures"])
    selected = frame[
        (frame.n == 4)
        & (frame.cadence == 4)
        & (frame.offset == 0)
        & (frame.budget == 100000000)
        & (frame.obs == "MZs")
        & frame.model.isin(("xxz", "fermi_ring"))
    ].copy()
    selected["rmse"] = np.sqrt(selected.mse_exact)
    selected["sample_rmse"] = np.sqrt(selected.sample_mse_exact)
    assert len(selected) == 2 * 3 * 6 * pts
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.5), sharey=True)
    for i, model in enumerate(("xxz", "fermi_ring")):
        for j, ch in enumerate(draw_figures_CHANNELS):
            ax = axes[i, j]
            ax.set(xscale="log", yscale="log")
            for arm in plot_style_METHODS:
                g = selected[
                    (selected.model == model) & (selected.channel == ch) & (selected.arm == arm)
                ]
                assert g.rate.nunique() == pts
                method_curve(ax, g, "rate", "rmse", arm, "sample_rmse")
            ax.axhline(0.01, color=".4", ls=":", lw=0.7)
            axes_style(
                ax,
                f"({chr(97 + i * 3 + j)})",
                "Average CNOT infidelity" if i else None,
                ("XXZ RMSE" if i == 0 else "Fermion-ring RMSE") if j == 0 else None,
                draw_figures_CHANNELS[ch] if i == 0 else None,
            )
    bottom_legend(fig, method_handles(plot_style_METHODS), 3)
    selected.to_csv(out / "fig06_exact_accuracy.data.csv", index=False)
    finish(
        fig,
        out,
        "fig06_exact_accuracy",
        6,
        'Exact-reference RMSE',
        ["accuracy/all_method_risks.csv.gz"],
        0.19,
    )


def resources(out, frame, setup, accuracy_path, cost_path):
    conv = pd.read_csv(accuracy_path / "trotter_convergence.data.csv")
    conv = conv[conv.model.isin(("xxz", "fermi_ring", "tfim")) & conv.n.isin((3, 4))].copy()
    c = frame[(frame.channel == "depol") & (frame.arm == "det")].drop_duplicates(["family", "cadence"])
    bare = frame[(frame.channel == "depol") & (frame.arm == "bare")].drop_duplicates(
        ["family", "cadence"]
    )
    c = c.merge(
        bare[["family", "cadence", "cnot_per_attempt"]],
        on=["family", "cadence"],
        validate="one_to_one",
        suffixes=("_det", "_bare"),
    )
    c["overhead"] = c.cnot_per_attempt_det / c.cnot_per_attempt_bare
    nominal = frame[frame.offset == 0].copy()
    nominal["hit"] = (nominal.mse_exact <= 0.0001).astype(float)
    attain = family_summary(nominal, ["budget", "arm"], "hit")
    costs = pd.read_csv(cost_path)
    pairs = costs.pivot(
        index=["model", "channel"], columns="method", values="required_cnot"
    ).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.65))
    a, b, cc, d = axes.ravel()
    for (model, n), g in conv.groupby(["model", "n"]):
        g = g.sort_values("steps")
        a.plot(
            g.steps,
            g.max_error,
            color=figures_P_MODELS[model][1],
            ls="-" if n == 3 else "--",
            marker="o" if n == 3 else "s",
            lw=0.9,
            ms=2.7,
            label=f"{figures_P_MODELS[model][0]}, {n}",
        )
    a.set(xscale="log", yscale="log")
    a.axhline(0.001, color=".5", ls=":", lw=0.7)
    a.legend(frameon=False, fontsize=6.4, loc="upper right", ncols=1)
    axes_style(a, "(a)", "Trotter steps", "Maximum observable error")
    order = [(m, n) for m in ("xxz", "fermi_ring") for n in (3, 4)] + [("tfim", 4)]
    x = np.arange(len(order))
    for cadence, shift, color in ((4, -0.17, muted("#007788")), (8, 0.17, muted("#88CCEE"))):
        y = [c[(c.model == m) & (c.n == n) & (c.cadence == cadence)].overhead.iloc[0] for m, n in order]
        b.bar(x + shift, y, 0.31, color=color, zorder=3, label=f"{cadence} steps/check")
    b.set_xticks(x, ["XXZ\n3", "XXZ\n4", "Ring\n3", "Ring\n4", "TFIM\n4"])
    b.grid(axis="x", visible=False)
    b.axhline(1, color=".5", ls=":", lw=0.7)
    b.legend(frameon=False, fontsize=6.7, loc="upper left")
    axes_style(b, "(b)", "Hamiltonian and logical spins", "$C_d/C_b$")
    for arm in plot_style_METHODS:
        method_curve(cc, attain[attain.arm == arm], "budget", "value", arm)
    cc.set(xscale="log", ylim=(-0.02, 1.02))
    axes_style(cc, "(c)", "Attempted CNOTs", "Fraction with RMSE $\\leq0.01$")
    markers = {"depol": "o", "phase": "s", "correlated_zz": "D"}
    for (model, ch), row in pairs.set_index(["model", "channel"]).iterrows():
        d.scatter(
            row.pec, row.spacetime1, color=figures_P_MODELS[model][1], marker=markers[ch], s=22, zorder=4
        )
    visible = pairs[["pec", "spacetime1"]].to_numpy(float)
    visible = visible[np.isfinite(visible) & (visible > 0)]
    if not len(visible):
        raise ValueError("no finite target costs for the scatter")
    low, high = (visible.min() / 1.5, visible.max() * 1.5)
    t = np.geomspace(low, high, 100)
    d.plot(t, t, color=".5", ls=":", lw=0.8)
    d.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
    for model, text, fx, fy in (
        ("tfim", "TFIM", 1.2, 1.35),
        ("fermi_ring", "Fermion ring", 0.48, 0.42),
        ("xxz", "XXZ", 0.44, 0.65),
    ):
        g = pairs[(pairs.model == model) & np.isfinite(pairs.pec) & np.isfinite(pairs.spacetime1)]
        if len(g):
            d.annotate(
                text,
                (g.pec.median(), g.spacetime1.median()),
                xytext=(3, 3),
                textcoords="offset points",
                color=figures_P_MODELS[model][1],
                fontsize=7,
            )
    d.legend(
        handles=[
            Line2D([], [], color=".4", marker=mk, ls="", label=draw_figures_CHANNELS[ch], ms=3.5)
            for ch, mk in markers.items()
        ],
        loc="upper left",
        frameon=False,
        fontsize=6.5,
    )
    axes_style(d, "(d)", "PEC CNOT cost", "Hybrid CNOT cost")
    bottom_legend(fig, method_handles(plot_style_METHODS), 3)
    conv.to_csv(out / "fig07_resources.convergence.csv", index=False)
    c.to_csv(out / "fig07_resources.overhead.csv", index=False)
    attain.to_csv(out / "fig07_resources.attainment.csv", index=False)
    costs.to_csv(out / "fig07_resources.target_costs.csv", index=False)
    finish(
        fig,
        out,
        "fig07_resources",
        7,
        'Resource costs',
        [
            "accuracy/trotter_convergence.data.csv",
            "accuracy/all_method_risks.csv.gz",
            "accuracy/accuracy_costs.csv",
        ],
        0.2,
    )
    return attain


def finite_checks(out, frame, setup):
    d = frame[frame.offset == 0].copy()
    d["nonpositive"] = d.zero + d.negative
    regular = d[(d.nonpositive < 0.001) & (d.sample_mse_se > 0)].copy()
    regular["zscore"] = (regular.sample_mse_exact - regular.mse_exact) / regular.sample_mse_se
    within = float((regular.zscore.abs() <= 4).mean())
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.5))
    a, b, c, e = axes.ravel()
    for arm in plot_style_METHODS:
        g = regular[regular.arm == arm].sort_values(["case", "exposure", "budget", "obs"])
        show = g.iloc[:: max(1, len(g) // 250)]
        a.scatter(
            show.mse_exact,
            show.sample_mse_exact,
            s=5,
            color=plot_style_METHODS[arm][1],
            marker=plot_style_METHODS[arm][3],
            alpha=0.4,
            linewidths=0,
        )
    t = np.geomspace(1e-07, 10, 100)
    a.plot(t, t, color=".5", ls=":", lw=0.7)
    a.set(xscale="log", yscale="log")
    axes_style(a, "(a)", "Calculated MSE", "Empirical MSE")
    for arm in ("bare", "pec", "det"):
        g = regular[regular.arm == arm]
        b.hist(
            g.zscore,
            bins=np.linspace(-5, 5, 35),
            density=True,
            histtype="step",
            color=plot_style_METHODS[arm][1],
            lw=1,
        )
    x = np.linspace(-5, 5, 150)
    b.plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), color=".5", ls=":", lw=0.7)
    axes_style(b, "(b)", "MSE difference / MC standard error", "Density")
    stress = d[
        (d.model == "tfim")
        & (d.n == 4)
        & (d.cadence == 4)
        & (d.channel == "depol")
        & (d.budget == 1000000)
        & (d.obs == "MZ")
    ]
    for ax, col, tag in ((c, "zero", "(c)"), (e, "negative", "(d)")):
        for arm in ("det_pec", "residual", "spacetime1"):
            g = stress[stress.arm == arm].sort_values("rate")
            method_curve(ax, g, "rate", col, arm)
        ax.set_xscale("log")
        axes_style(ax, tag, "Average CNOT infidelity", "$\\Pr(D=0)$" if col == "zero" else "$\\Pr(D<0)$")
    bottom_legend(fig, method_handles(plot_style_METHODS), 3)
    d.to_csv(out / "figS4_finite_checks.data.csv.gz", index=False)
    finish(
        fig,
        out,
        "figS4_finite_checks",
        "S4",
        'Finite-sample MSE',
        ["accuracy/all_method_risks.csv.gz"],
        0.19,
    )
    return within


def calibration_sensitivity(out, path):
    for suffix in ("budgets", "offsets", "ratios", "agreement"):
        (out / f"figS5_calibration.{suffix}.csv").unlink(missing_ok=True)
    d = pd.read_csv(path / "dense_risks.csv.gz")
    d = d[(d.n == 4) & (d.channel == "depol") & np.isclose(d.rate, 0.0003) & (d.obs == "MZs")]
    arms = ("bare", "pec", "det", "spacetime1")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharey="row")
    for j, model in enumerate(("xxz", "fermi_ring")):
        top, bottom = axes[:, j]
        for arm in arms:
            q = d[(d.model == model) & (d.arm == arm)]
            g = q[np.isclose(q.offset, 0)].sort_values("budget").copy()
            g["rmse"] = np.sqrt(g.mse)
            assert g.budget.nunique() >= 3
            method_curve(top, g, "budget", "rmse", arm)
            top.lines[-1].set_markevery(1)
            g = q[q.budget == 100000000].sort_values("offset").copy()
            g["percent"] = 100 * g.offset
            g["rmse"] = np.sqrt(g.mse)
            assert g.offset.nunique() >= 3
            method_curve(bottom, g, "percent", "rmse", arm)
        for ax in (top, bottom):
            ax.set_yscale("log")
            ax.axhline(0.01, color=".4", ls=":", lw=0.8)
        top.set_xscale("log")
        bottom.set_xticks([-20, -10, 0, 10, 20])
        axes_style(
            top,
            f"({chr(97 + j)})",
            "Attempted CNOTs",
            "RMSE" if j == 0 else None,
            figures_P_MODELS[model][0],
        )
        axes_style(
            bottom, f"({chr(99 + j)})", "Actual calibration offset (%)", "RMSE" if j == 0 else None
        )
    bottom_legend(fig, method_handles(arms), 4)
    d.to_csv(out / "figS5_calibration.data.csv.gz", index=False)
    finish(
        fig,
        out,
        "figS5_calibration",
        "S5",
        'Calibration sensitivity',
        ["calibration_dense/dense_risks.csv.gz"],
        0.15,
    )


draw_hardware_MODELS_TO_SHOW = ("xxz", "fermi_ring", "tfim")
POLICIES = (("scheduled", "--", "Full circuit"), ("abort", "-", "Early termination"))


def crossover(grid, ratio):
    crossing = np.flatnonzero((ratio[:-1] > 1) & (ratio[1:] <= 1))
    if not len(crossing):
        return np.nan
    i = crossing[0]
    x = np.log(grid[i : i + 2])
    y = np.log(ratio[i : i + 2])
    return float(np.exp(x[0] + (x[1] - x[0]) * y[0] / (y[0] - y[1])))


def draw_hardware_draw(out, data):
    frame = pd.read_csv(data / "results.csv")
    rows = frame[frame.suite.eq("readout")]
    cross = frame[frame.suite.eq("crossover") & frame.model.eq("xxz")]
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(7.087, 4.4))
        a, b, c, d = axes.flat
        for model in draw_hardware_MODELS_TO_SHOW:
            label, color, marker = MODELS[model]
            selected = rows[rows.model.eq(model)]
            enc = selected[selected.arm.eq("spacetime1")].sort_values("readout")
            pec = selected[selected.arm.eq("pec")].sort_values("readout")
            x = 100 * enc.readout.to_numpy()
            a.plot(
                x,
                100 * enc.absolute_acceptance,
                label=label,
                color=color,
                marker=marker,
                lw=1.15,
                ms=3.5,
            )
            b.plot(
                x,
                100 * enc.mean_abort_cnot / enc.scheduled_cnot,
                color=color,
                marker=marker,
                lw=1.15,
                ms=3.5,
            )
            for col, linestyle, _ in POLICIES:
                c.plot(
                    x,
                    enc["target_" + col + "_cnot"].to_numpy() / pec.target_scheduled_cnot.to_numpy(),
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    lw=1.15,
                    ms=3.5,
                    markerfacecolor=color if col == "abort" else "white",
                )
        crossover_rows = []
        readout_colors = (".35", muted("#332288"))
        for (readout, group), color in zip(cross.groupby("readout"), readout_colors):
            for col, linestyle, _ in POLICIES:
                paired = group.pivot(index="infidelity", columns="arm", values="V_" + col)
                x, ratio = (paired.index.to_numpy(), (paired.det / paired.pec).to_numpy())
                crossing = crossover(x, ratio)
                crossover_rows.append(
                    dict(
                        readout=readout,
                        policy=col,
                        infidelity=crossing,
                        bare_exposure=crossing * (4 / 3) * group.bare_cnot.iloc[0],
                    )
                )
                shown = x <= 0.0003
                d.plot(
                    x[shown],
                    ratio[shown],
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    markerfacecolor=color if col == "abort" else "white",
                    lw=1.0,
                    ms=3.0,
                )
        a.set(ylabel="Accepted attempts (%)")
        b.set(ylabel="Executed CNOTs (%)")
        c.set(ylabel="Hybrid CNOT cost / PEC", yscale="log")
        d.set(ylabel="QED variance / PEC", xlabel="Mean CNOT infidelity", xscale="log", yscale="log")
        for ax in (a, b, c):
            ax.set_xlabel("Syndrome assignment error (%)")
            ax.set_xticks(np.linspace(0, 1, 5))
        c.set_yticks([0.2, 0.5, 1, 2, 4], labels=["0.2", "0.5", "1", "2", "4"])
        c.axhline(1, color=".55", lw=0.8, ls=":")
        d.axhline(1, color=".55", lw=0.8, ls=":")
        d.legend(
            handles=[
                Line2D([], [], color=color, lw=1.3, label=f"{100 * p:g}% assignment error")
                for p, color in zip(sorted(cross.readout.unique()), readout_colors)
            ],
            loc="lower left",
            fontsize=7.1,
            frameon=False,
        )
        for label, ax in zip("abcd", axes.flat):
            ax.text(-0.16, 1.04, f"({label})", transform=ax.transAxes, fontsize=9)
            fine_grid(ax)
        handles, _ = a.get_legend_handles_labels()
        handles += [Line2D([], [], color=".3", ls=ls, lw=1.2, label=name) for _, ls, name in POLICIES]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=5,
            fontsize=8,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.3,
            bbox_to_anchor=(0.51, 0.995),
        )
        fig.subplots_adjust(left=0.101, right=0.982, top=0.898, bottom=0.11, wspace=0.37, hspace=0.7)
        out.mkdir(parents=True, exist_ok=True)
        stem = "fig10_syndrome_readout"
        fig.savefig(out / (stem + ".pdf"))
        fig.savefig(out / (stem + ".svg"))
        fig.savefig(out / (stem + ".png"), dpi=300)
        plt.close(fig)
    return pd.DataFrame(crossover_rows)


def entry_draw_hardware():
    parser = argparse.ArgumentParser(
        description="Draw the noisy-readout and early-termination comparison from its tables."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    crossings = draw_hardware_draw(args.out, args.data)
    crossings.to_csv(args.data / "crossovers.csv", index=False)
    print(crossings.to_string(index=False))


draw_method_selection_MODELS_TO_SHOW = ("xxz", "fermi_ring", "tfim")
METHOD_STYLES = {
    "conditional": ("Conditional hybrid", plot_style_METHODS["residual"][1]),
    "pec": ("PEC", plot_style_METHODS["pec"][1]),
}
ASSIGNMENT_STYLES = {0.0: "-", 0.001: "--", 0.01: ":"}


def draw_method_selection_draw(out, source):
    frame = pd.read_csv(source / "decisions.csv")
    frame["ratio"] = frame.cnot_cost / frame.pec_pauli_lower_bound
    design = json.loads((source / "design.json").read_text())
    expected = len(design["infidelities"]) * len(design["assignment_errors"])
    if (
        set(frame.model) != set(draw_method_selection_MODELS_TO_SHOW)
        or not frame.groupby("model").size().eq(expected).all()
    ):
        raise ValueError("the figure requires the 25-point grid at three readout errors")
    styles = {
        **METHOD_STYLES,
        "det": ("QED", plot_style_METHODS["det"][1]),
        "generator": ("Generator hybrid", plot_style_METHODS["spacetime1"][1]),
        "papic": ("Local hybrid", plot_style_METHODS["det_pec"][1]),
    }
    if not set(frame.arm) <= set(styles) | {"uncertified"}:
        raise ValueError("unknown method")
    styles = {k: v for k, v in styles.items() if k in set(frame.arm)}
    positive = frame.ratio[np.isfinite(frame.ratio) & (frame.ratio > 0)]
    if positive.empty:
        raise ValueError("no certified budgets on the tested grid")
    limits = (min(0.29, positive.min() / 1.2), max(12.7, positive.max() * 1.2))
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 3, figsize=(7.087, 2.52), sharey=True)
        for i, (ax, model) in enumerate(zip(axes, draw_method_selection_MODELS_TO_SHOW)):
            for error, group in frame[frame.model.eq(model)].groupby("assignment_error"):
                group = group.sort_values("infidelity")
                ax.plot(
                    10000.0 * group.infidelity,
                    group.ratio,
                    color=".4",
                    ls=ASSIGNMENT_STYLES[error],
                    lw=0.85,
                )
                for arm, results in group.groupby("arm"):
                    if arm == "uncertified":
                        continue
                    color = styles[arm][1]
                    ax.scatter(
                        10000.0 * results.infidelity,
                        results.ratio,
                        s=9,
                        facecolors=color,
                        edgecolors="white",
                        linewidths=0.24,
                        zorder=3,
                    )
            ax.set_title(MODELS[model][0], fontsize=9, pad=5)
            ax.text(0, 1.035, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=9, va="bottom")
            ax.set(yscale="log", ylim=limits, xlim=(0.36, 6.64), xlabel="CNOT infidelity ($10^{-4}$)")
            ax.set_xticks([1, 2, 3, 4, 5, 6])
            ax.set_yticks([0.4, 1, 2, 5, 10])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.axhline(1, color=".3", lw=0.75, ls="-.", zorder=2)
            ax.tick_params(axis="both", which="major", direction="in", length=2.7)
            fine_grid(ax)
        axes[0].set_ylabel("Sufficient cost / PEC lower bound")
        methods = [
            Line2D([], [], color=color, ls="", marker="o", ms=3.25, label=label)
            for label, color in styles.values()
        ]
        assignments = [
            Line2D([], [], color=".4", ls=style, lw=1.0, label=f"{100 * p:g}%")
            for p, style in ASSIGNMENT_STYLES.items()
        ]
        fig.legend(
            handles=methods + assignments,
            loc="lower center",
            ncols=5,
            frameon=False,
            fontsize=7.5,
            columnspacing=1.35,
            bbox_to_anchor=(0.53, 0.009),
        )
        fig.subplots_adjust(left=0.093, right=0.995, bottom=0.25, top=0.885, wspace=0.14)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / ("fig11_method_selection." + ext), dpi=300)
        plt.close(fig)


def entry_draw_method_selection():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    draw_method_selection_draw(args.out, args.data)


FIG2 = (
    510.236,
    327.6,
    (
        (38.89, 35.733237, 117.664415, 106.087329),
        (214.14096, 35.733237, 106.087329, 106.087329),
        (377.814833, 35.733237, 117.664415, 106.087329),
        (38.89, 186.879019, 117.664415, 106.087329),
        (208.352417, 186.879019, 117.664415, 106.087329),
        (377.814833, 186.879019, 117.664415, 106.087329),
    ),
)
FIGS1 = (
    510.236,
    392.4,
    tuple(
        (
            (left, top, 107.716489, 107.875336)
            for top in (49.4424, 246.854264)
            for left in (57.146432, 226.26132, 395.376207)
        )
    ),
)
ARMS = ("bare", "pec", "det", "det_pec")
draw_thermal_revision_CHANNELS = {
    key: (name, muted(color), marker)
    for key, (name, color, marker) in paper_figures_CHANNEL_STYLE.items()
}
CODES = {key: (name, muted(color), marker) for key, (name, color, marker) in CODE_STYLE.items()}
draw_thermal_revision_METHODS = {
    key: (name, muted(color), ls, marker) for key, (name, color, ls, marker) in P_ARMS.items()
}


def data(directory, name):
    return pd.read_csv(directory / (name + ".data.csv"), float_precision="round_trip")


def draw_thermal_revision_layout(spec):
    w, h, positions = spec
    fig = plt.figure(figsize=(w / 72, h / 72))
    axes = [
        fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h])
        for x, y, width, height in positions
    ]
    return (fig, axes)


def line(ax, frame, x, y, color, marker, ls="-", fill="full", label=None):
    frame = frame.sort_values(x)
    values = frame[y].to_numpy(float)
    values = np.where(np.isfinite(values), values, np.nan)
    if ax.get_yscale() == "log":
        values = np.where(values > 0, values, np.nan)
    ax.plot(
        frame[x],
        values,
        color=color,
        ls=ls,
        marker=marker,
        ms=3.0,
        lw=1.0,
        markevery=max(1, len(frame) // 9),
        fillstyle=fill,
        label=label,
    )


def tag(ax, label):
    ax.text(0.0, 1.025, label, transform=ax.transAxes, fontsize=8.0, ha="left", va="bottom")


def draw_thermal_revision_save(fig, axes, out, name):
    for ax in axes:
        fine_grid(ax)
        ax.tick_params(axis="both", which="major", direction="in", length=2.5)
    fig.savefig(out / (name + ".pdf"), format="pdf")
    fig.savefig(out / (name + ".svg"), format="svg")
    fig.savefig(out / (name + ".png"), dpi=300)
    plt.close(fig)


def figure2(original, updated, out):
    p = data(original, "fig03c_bias_law")
    o = data(original, "fig02b_bias_law_observables")
    cross = data(original, "fig07b_accuracy_threshold")
    pooled = data(updated, "fig02_accuracy")
    finite = data(updated, "fig02_finite_curves")
    fig, axes = draw_thermal_revision_layout(FIG2)
    a, b, c, d, e, f = axes
    a.set(xscale="log", yscale="log", xlabel="CNOT noise $\\lambda$", ylabel="Detection / bare bias")
    a.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.text(0.97, 0.05, "dashed: $\\Omega/5$", transform=a.transAxes, ha="right", fontsize=7.0)
    lim = (
        min(-0.16, 1.1 * o[["predicted", "bd"]].min().min()),
        max(0.14, 1.1 * o[["predicted", "bd"]].max().max()),
    )
    b.plot(lim, lim, color="k", lw=0.8)
    b.axhline(0, color=".75", lw=0.6)
    b.axvline(0, color=".75", lw=0.6)
    b.set(xlim=lim, ylim=lim, xlabel="Single-fault bias estimate", ylabel="Detection bias $b_d$")
    c.set(yscale="log", xlabel="Encoding overhead $\\Omega$", ylabel="Detection bias at $\\Lambda^*$")
    c.axhline(0.01, color="k", ls="--", lw=0.8)
    c.text(0.97, 0.05, "$\\epsilon=0.01$", transform=c.transAxes, ha="right", fontsize=7.0)
    available = {m: v for m, v in MODELS.items() if m in set(p.model)}
    for model, (label, color, marker) in available.items():
        group = p[p.model.eq(model)]
        line(a, group, "lam", "ratio", color, marker)
        a.plot([8e-06, 0.000125], [group.predicted.iloc[0]] * 2, color=color, ls="--", lw=1.0)
        group = o[o.model.eq(model)]
        b.scatter(group.predicted, group.bd, s=11, c=color, marker=marker, lw=0, alpha=0.85)
        group = cross[cross.model.eq(model)]
        c.scatter(group.omega, group.det_bias_at_crossing, s=14, c=color, marker=marker, lw=0)
    handles = [
        Line2D([], [], color=color, marker=mark, ms=4, lw=0, label=name)
        for name, color, mark in available.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handletextpad=0.3,
        columnspacing=1.1,
    )
    d.set(
        xscale="log",
        ylim=(-4, 104),
        xlabel="CNOT infidelity",
        ylabel="Reachable at $\\epsilon=0.01$ (%)",
    )
    e.set(
        xscale="log", yscale="log", xlabel="CNOT infidelity", ylabel="Median CNOTs to reach $\\epsilon$"
    )
    f.set(xscale="log", yscale="log", xlabel="CNOT infidelity", ylabel="Hybrid / detection RMSE")
    f.axhline(1.0, color="k", lw=0.8)
    for arm in ARMS:
        label, color, ls, marker = draw_thermal_revision_METHODS[arm]
        group = pooled[pooled.arm.eq(arm)].assign(percent=lambda x: 100 * x.attainable)
        line(d, group, "infidelity", "percent", color, marker, ls, "none", label)
        line(e, group, "infidelity", "required_CX", color, marker, ls, "none", label)
    e.legend(loc="upper left", frameon=False, fontsize=7.0, handlelength=1.9)
    color = draw_thermal_revision_METHODS["det_pec"][1]
    for (budget, group), (marker, ls) in zip(finite.groupby("budget"), (("o", "-"), ("s", "--"))):
        exp = int(np.log10(budget))
        line(f, group, "infidelity", "ratio", color, marker, ls, "none", f"$10^{{{exp}}}$ CNOTs")
    f.legend(loc="upper left", frameon=False, fontsize=7.0, handlelength=1.6)
    for ax, numbers in (
        (a, (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)),
        (f, (0.5, 0.8, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0)),
    ):
        lo, hi = ax.get_ylim()
        ticks = [v for v in numbers if lo <= v <= hi]
        if len(ticks) >= 2:
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    for ax, letter in zip(axes, "abcdef"):
        tag(ax, f"({letter})")
    draw_thermal_revision_save(fig, axes, out, "fig02_bias_accuracy")


def figure_s1(original, updated, out):
    traces = data(updated, "fig03_polarization")
    channel = data(updated, "fig03_channel_variance")
    codes = data(original, "fig03_code_curves")
    at_ref = codes[np.isclose(codes.infidelity, 0.00075, rtol=0, atol=1e-14)]
    fig, axes = draw_thermal_revision_layout(FIGS1)
    a, b, c, d, e, f = axes
    for ax, arm in zip((a, b), ("det", "det_pec")):
        ax.axhline(0, color=".35", lw=0.7)
        ax.set(xlabel="Time $t$", ylabel="Polarization bias $b_z$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for noise, (_, color, marker) in draw_thermal_revision_CHANNELS.items():
            line(ax, traces[traces.noise.eq(noise) & traces.arm.eq(arm)], "t", "bias", color, marker)
    c.set(xscale="log", yscale="log", xlabel="CNOT infidelity", ylabel="Detection / PEC cost")
    c.axhline(1, color="k", lw=0.8)
    for noise, (_, color, marker) in draw_thermal_revision_CHANNELS.items():
        line(c, channel[channel.noise.eq(noise)], "infidelity", "ratio_pec", color, marker)
    c.set_ylim(0.001, max(5, 1.15 * channel.ratio_pec.max()))
    d.set(xscale="log", yscale="log", xlabel="CNOT infidelity", ylabel="Detection bias")
    d.axhline(0.01, color="k", ls="--", lw=0.8)
    e.set(xscale="log", xlabel="CNOT infidelity", ylabel="Acceptance (%)", ylim=(-4, 104))
    f.set(xscale="log", yscale="log", xlabel="Detection / PEC cost", ylabel="Detection bias")
    f.axhline(0.01, color="k", ls="--", lw=0.8)
    f.axvline(1, color="k", lw=0.8)
    for code, (_, color, marker) in CODES.items():
        for noise, ls in NOISE_LINE.items():
            group = codes[codes.code.eq(code) & codes.noise.eq(noise)].assign(
                percent=lambda x: 100 * x.acceptance
            )
            fill = NOISE_MARK[noise]
            line(d, group, "infidelity", "absolute_bias", color, marker, ls, fill)
            line(e, group, "infidelity", "percent", color, marker, ls, fill)
            ref = at_ref[at_ref.code.eq(code) & at_ref.noise.eq(noise)]
            f.plot(
                ref.ratio_pec,
                ref.absolute_bias,
                ls="none",
                marker=marker,
                ms=4.3,
                mew=0.8,
                color=color,
                fillstyle=fill,
            )
    for ax, label in zip(axes, ("(a) Detection", "(b) Det. + PEC", "(c)", "(d)", "(e)", "(f)")):
        tag(ax, label)
    lo, hi = f.get_ylim()
    f.set_yticks([v for v in (0.002, 0.003, 0.004, 0.006, 0.01) if lo <= v <= hi])
    f.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    for styles, y, with_noise in ((draw_thermal_revision_CHANNELS, 0.99, False), (CODES, 0.487, True)):
        handles = [
            Line2D([], [], label=name, color=color, marker=marker, ms=4.0, lw=0.9)
            for name, color, marker in styles.values()
        ]
        if with_noise:
            handles.extend(
                [
                    Line2D(
                        [],
                        [],
                        color=".25",
                        marker="o",
                        ms=3.0,
                        lw=0.8,
                        label=label,
                        ls=ls,
                        fillstyle=fill,
                    )
                    for label, ls, fill in (("Solid", "-", "full"), ("Dashed", "--", "none"))
                ]
            )
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.54, y),
            ncol=len(handles),
            frameon=False,
            fontsize=7.5,
            columnspacing=1.0,
            handlelength=1.5,
            handletextpad=0.45,
        )
    draw_thermal_revision_save(fig, axes, out, "fig03_noise_codes")


def entry_draw_thermal_revision():
    parser = argparse.ArgumentParser(
        description="Redraw Fig. S1 and Fig. 2 using the manuscript's original panel layout."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, rc = paper_rc()
    with plt.rc_context(rc):
        figure2(args.data, args.data, args.out)
        figure_s1(args.data, args.data, args.out)


FIGURES = {
    "Fig1": ("law_main", "Crossover and overhead"),
    "Fig2": ("fig02_bias_accuracy", "Bias and accuracy"),
    "Fig3": ("fig06_exact_accuracy", "Exact-reference RMSE"),
    "Fig4": ("fig07_resources", "Resource costs"),
    "Fig5": ("fig10_syndrome_readout", "Syndrome readout"),
    "Fig6": ("fig09_routing", "Connectivity and routing"),
    "Fig7": ("fig11_method_selection", "Method selection"),
    "FigS1": ("fig03_noise_codes", "Noise and codes"),
    "FigS2": ("fig04_equal_budget", "Equal-budget comparison"),
    "FigS3": ("fig05_cadence_calibration", "Circuit parameters"),
    "FigS4": ("qdrift_1col", "qDrift"),
    "FigS5": ("figS1_bias_variance", "Bias and variance"),
    "FigS6": ("figS2_normalization", "Signed denominators"),
    "FigS7": ("figS3_heldout", "Held-out selection"),
    "FigS8": ("figS4_finite_checks", "Finite-sample MSE"),
    "FigS9": ("figS5_calibration", "Calibration sensitivity"),
}
FORMATS = ("pdf", "svg", "png")


def render_paper_render(root, *, skip_routing=False):
    root = root.resolve()
    main = root / "primary"
    primary = main / "figures"
    validation = root / "validation" / "figures"
    accuracy = root / "accuracy" / "figures"
    controlled = root / "controlled"
    calibration = root / "calibration"
    setup = json.loads((root / "accuracy" / "confirmation_setup.json").read_text())
    m = json.loads((main / "run_manifest.json").read_text())
    if skip_routing != (m["routing"].get("status") == "skipped"):
        raise ValueError("routing flag disagrees with the primary manifest")
    frame = pd.read_csv(
        accuracy / "all_method_risks.csv.gz",
        dtype={x: "category" for x in ("case", "family", "model", "channel", "obs", "arm")},
    )
    if frame.duplicated(["case", "exposure", "offset", "budget", "obs", "arm"]).any():
        raise ArithmeticError("duplicate exact-reference risk")
    if not np.isfinite(frame[["mse_exact", "sample_mse_exact"]]).all().all():
        raise ArithmeticError("nonfinite exact-reference risk")
    if (frame[["mse_exact", "sample_mse_exact"]] < 0).any().any():
        raise ArithmeticError("negative MSE")
    draw.META.clear()
    out = root / "figures"
    if out.exists() and any(out.iterdir()):
        stale = [
            p.name
            for p in out.iterdir()
            if p.name
            not in {f"{k}.{ext}" for k in FIGURES for ext in FORMATS}
            | {"figure_manifest.json", "figures.tex"}
        ]
        if stale:
            raise ValueError(f"unexpected files in figure output: {stale}")
    out.mkdir(exist_ok=True)
    data_out = root / "figure_data"
    data_out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="render-", dir=root) as d:
        stage = Path(d)
        for name in ("law_main", "qdrift_1col"):
            for ext in FORMATS:
                shutil.copyfile(primary / f"{name}.{ext}", stage / f"{name}.{ext}")
        _, rc = paper_rc()
        with plt.rc_context(rc):
            figure2(primary, primary, stage)
            figure_s1(primary, primary, stage)
        draw.validation(stage, validation, controlled)
        draw.exact_accuracy(stage, frame, setup)
        draw.resources(stage, frame, setup, accuracy, root / "costs" / "accuracy_costs.csv")
        draw.finite_checks(stage, frame, setup)
        draw.calibration_sensitivity(stage, calibration)
        cross = draw_hardware_draw(stage, root / "hardware")
        cross.to_csv(data_out / "hardware_crossovers.csv", index=False)
        draw_method_selection_draw(stage, root / "selection_grid")
        if not skip_routing:
            draw.verified_routing(stage, main)
        for f in stage.iterdir():
            if f.name.endswith((".csv", ".csv.gz")):
                shutil.copyfile(f, data_out / f.name)
        rendered = set()
        for key, (stem, _) in FIGURES.items():
            if key == "Fig6" and skip_routing:
                continue
            for ext in FORMATS:
                f = stage / f"{stem}.{ext}"
                if not f.is_file() or f.stat().st_size == 0:
                    raise FileNotFoundError(f"generated figure is missing: {f.name}")
                shutil.copyfile(f, out / f"{key}.{ext}")
            rendered.add(key)
        if rendered != set(FIGURES) - ({"Fig6"} if skip_routing else set()):
            raise ArithmeticError("figure coverage incomplete")
    print(f"Rendered {len(rendered)} figures.")


def entry_render_paper():
    p = argparse.ArgumentParser(
        description="Render all final figures."
    )
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--skip-routing", action="store_true")
    a = p.parse_args()
    render_paper_render(a.run, skip_routing=a.skip_routing)
