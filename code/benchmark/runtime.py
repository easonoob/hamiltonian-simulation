from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
from contextlib import contextmanager
from datetime import datetime
from datetime import timezone
from importlib.metadata import version
from importlib.metadata import PackageNotFoundError
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import os
import platform
import random
import traceback
import numpy as np
from collections import defaultdict
import heapq
import statistics
import threading
import time
import argparse
import io
import shutil
import tempfile
import zipfile
from collections import Counter
from itertools import product
import csv

from benchmark.physics import L1_MODELS
from benchmark.physics import NoiseModel
from benchmark.physics import _P1
from benchmark.physics import propagate
from benchmark.physics import IcebergCode
from benchmark.physics import build_model
from benchmark.physics import Rec
from benchmark.physics import Rot
from benchmark.physics import Syn
from benchmark.physics import trotter2_program

SCHEMA = "detection-mitigation/7"
READ_SCHEMAS = (SCHEMA, "detection-mitigation/6", "detection-mitigation/5", "detection-mitigation/4")


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        return  version(name)
    except PackageNotFoundError:
        return None


def environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            p: package_version(p)
            for p in ("numpy", "scipy", "pandas", "matplotlib", "qiskit", "qiskit-aer", "rustworkx")
        },
    )


def source_hashes():
    return {
        p.name: file_hash(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.name in ("physics.py", "runtime.py", "experiments.py")
    }


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = set(json.loads((Path(__file__).parents[1] / "config.json").read_text()))
    if not isinstance(cfg, dict):
        raise ValueError("configuration must be a JSON object")
    if set(cfg) != expected:
        raise ValueError(
            f"configuration keys differ: missing={expected - set(cfg)}, extra={set(cfg) - expected}"
        )
    integers = (
        "seed",
        "n_steps",
        "record_every",
        "shot_every",
        "syn_every",
        "repeats",
        "qd_circuits",
        "qd_syn_every",
        "l3_steps",
        "l3_record_every",
        "l3_syn_every",
    )
    for key in integers:
        value = cfg[key]
        lower = 0 if key in ("seed", "syn_every", "qd_syn_every", "l3_syn_every") else 1
        if type(value) is not int or value < lower:
            raise ValueError(f"{key} must be an integer >= {lower}")
    if cfg["repeats"] < 2 or cfg["estimator_projection"] != "none" or cfg["l3_mass_cut"] != 0:
        raise ValueError("use >=2 repeats, unprojected estimators, and all LCHS pairs")
    for key in ("det_zne", "save_repeats"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key in ("dt", "qd_angle", "qd_tmax", "qd_record_dt", "l3_K", "l3_h", "l3_dt", "mem_per_task_gb"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not np.isclose(cfg["l3_K"] / cfg["l3_h"], round(cfg["l3_K"] / cfg["l3_h"])):
        raise ValueError("l3_K must be an integer multiple of l3_h")
    from benchmark.physics import L1_MODELS
    from benchmark.physics import L3_MODELS
    from benchmark.physics import MODELS

    for key in ("l1_models", "rob_models", "real_models", "l2_models", "routing_models"):
        if not set(cfg[key]) <= set(L1_MODELS):
            raise ValueError(f"unknown model in {key}")
    if not set(cfg["l3_models"]) <= set(L3_MODELS):
        raise ValueError("unknown non-Hermitian model")
    for key in ("rob_noises", "real_noises"):
        if not set(cfg[key]) <= set(MODELS) - {"depol"}:
            raise ValueError(f"unknown or duplicated primary noise family in {key}")
    from benchmark.physics import CODE_NAMES
    from benchmark.physics import BASE_ARMS

    if not set(cfg["noise_models"] + cfg["code_noises"]) <= set(MODELS):
        raise ValueError("unknown expansion noise family")
    if not set(cfg["code_names"]) <= set(CODE_NAMES) - {"iceberg"}:
        raise ValueError("unknown alternative detection code")
    if not set(cfg["methods"] + cfg["qdrift_methods"]) <= set(BASE_ARMS) | {"det_pec"} or any(
        (not {"bare", "pec", "det"} <= set(cfg[key]) for key in ("methods", "qdrift_methods"))
    ):
        raise ValueError("methods and qdrift_methods must include bare, pec, and det")
    if not set(cfg["noise_models_hamiltonians"] + cfg["code_models"]) <= set(L1_MODELS):
        raise ValueError("unknown expansion Hamiltonian")
    if (
        type(cfg["schedule_seed"]) is not int
        or cfg["schedule_seed"] < 0
        or type(cfg["enable_large"]) is not bool
    ):
        raise ValueError("invalid scheduling seed or large-size flag")
    for key in ("code_mem_per_task_gb", "large_mem_per_task_gb"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"invalid {key}")
    for family, parameters in cfg["noise_parameters"].items():
        from benchmark.physics import NoiseModel

        NoiseModel(family, {family: parameters})
    for key, value in cfg.items():
        if isinstance(value, list) and len(value) != len(set(value)):
            raise ValueError(f"duplicate entries in {key}")
        if key.endswith("sizes") and any((type(n) is not int or n < 2 for n in value)):
            raise ValueError(f"{key} must contain integer system sizes >= 2")
        if key.endswith("lams"):
            if any((not np.isfinite(x) or not 0 < x < 0.1 for x in value)):
                raise ValueError(f"{key} must contain noise strengths in (0, 0.1)")
        if key.endswith("budgets") and any((not np.isfinite(x) or x <= 0 for x in value)):
            raise ValueError(f"invalid budget in {key}")
    if any((not np.isfinite(x) or not 0 < x < 0.1 for x in cfg["noise_infidelities"])):
        raise ValueError("noise_infidelities must contain strengths in (0, 0.1)")
    if (
        any((type(c) is not int or c < 0 for c in cfg["extra_cadences"]))
        or cfg["syn_every"] in cfg["extra_cadences"]
    ):
        raise ValueError(
            "extra cadences must be distinct nonnegative integers excluding the primary cadence"
        )
    if cfg["routing_optimization_level"] not in (0, 1, 2, 3):
        raise ValueError("invalid routing optimization level")
    if any((type(s) is not int or s < 0 for s in cfg["routing_seeds"])) or not cfg["routing_seeds"]:
        raise ValueError("routing seeds must be distinct nonnegative integers")
    if any((n + n % 2 + 4 > 16 for n in cfg["routing_sizes"])):
        raise ValueError("the routed code and its ancillas exceed the 16-qubit Guadalupe graph")
    if not set(cfg["l3_det_zne_lams"]) <= set(cfg["l3_lams"]):
        raise ValueError("LCHS folded noise strengths must be in l3_lams")
    if any((not np.isfinite(v) or v <= 0 for v in cfg["l3_mem_gb"].values())):
        raise ValueError("invalid LCHS workspace target")
    return cfg


def legacy_build_tasks(cfg):
    from benchmark.physics import make_grid

    tasks, finals = ([], [])
    for model in cfg["l1_models"]:
        for n in cfg["l1_sizes"]:
            tasks.append(
                dict(
                    id=f"L1_depol_{model}_n{n}",
                    kind="L1",
                    model=model,
                    n=n,
                    noise="depol",
                    cadences=n in cfg["cadence_sizes"],
                )
            )
    for prefix in ("rob", "real"):
        for noise in cfg[f"{prefix}_noises"]:
            for model in cfg[f"{prefix}_models"]:
                for n in cfg[f"{prefix}_sizes"]:
                    tasks.append(
                        dict(
                            id=f"L1_{noise}_{model}_n{n}",
                            kind="L1",
                            model=model,
                            n=n,
                            noise=noise,
                            cadences=False,
                            lams=cfg[f"{prefix}_lams"],
                        )
                    )
    for model in cfg["l2_models"]:
        for n in cfg["l2_sizes"]:
            tasks.append(dict(id=f"L2_depol_{model}_n{n}", kind="L2", model=model, n=n, noise="depol"))
    grid = make_grid(cfg["l3_K"], cfg["l3_h"]) if cfg["l3_models"] else None
    for model in cfg["l3_models"]:
        for n in cfg["l3_sizes"]:
            deps = []
            for part in ("unenc", "enc"):
                logical = n + 1
                physical = logical if part == "unenc" else logical + logical % 2 + 2
                variants = (
                    1 + 8 * len(cfg["l3_lams"])
                    if part == "unenc"
                    else 1 + len(cfg["l3_lams"]) + 2 * len(cfg["l3_det_zne_lams"])
                )
                target = cfg["l3_mem_gb"].get(str(n), cfg["mem_per_task_gb"])
                pair_memory = variants * 16 * (1 << physical) ** 2 * 16
                batch = int(target * 1000000000.0 // pair_memory)
                if batch < 1:
                    raise MemoryError(
                        f"LCHS n={n} {part} needs a workspace target of at least {pair_memory / 1000000000.0:.3f} GB"
                    )
                for i, lo in enumerate(range(0, len(grid.I), batch)):
                    tid = f"L3{part[0]}_{model}_n{n}_c{i:04d}"
                    tasks.append(
                        dict(
                            id=tid,
                            kind="L3chunk",
                            model=model,
                            n=n,
                            part=part,
                            lo=lo,
                            hi=min(len(grid.I), lo + batch),
                        )
                    )
                    deps.append(tid)
            finals.append(
                dict(
                    id=f"L3_depol_{model}_n{n}",
                    kind="L3final",
                    model=model,
                    n=n,
                    noise="depol",
                    deps=deps,
                )
            )
    if len({t["id"] for t in tasks + finals}) != len(tasks + finals):
        raise ValueError("duplicate tasks in the configured scope")
    return (tasks, finals)


def build_tasks(cfg):
    tasks = []

    def add(level, model, n, noise="depol", code="iceberg", lams=None, memory=None):
        suffix = "" if code == "iceberg" else "_" + code
        task = dict(
            id=f"L{level}_{noise}{suffix}_{model}_n{n}",
            kind=f"L{level}",
            model=model,
            n=n,
            noise=noise,
            code=code,
            cadences=False,
        )
        if lams is not None:
            task["lams"] = lams
        if memory is not None:
            task["memory_gb"] = memory
        tasks.append(task)

    for model in cfg["l1_models"]:
        sizes = cfg["l1_sizes"] + (cfg["large_sizes"] if cfg["enable_large"] else [])
        for n in dict.fromkeys(sizes):
            if model == "cluster" and n == 2:
                continue
            add(
                1,
                model,
                n,
                memory=cfg["large_mem_per_task_gb"]
                if n in cfg["large_sizes"]
                else cfg["mem_per_task_gb"],
            )
            tasks[-1]["cadences"] = n in cfg["cadence_sizes"] and bool(cfg["extra_cadences"])
    for noise in cfg["noise_models"]:
        from benchmark.physics import NoiseModel

        model_noise = NoiseModel(noise, cfg["noise_parameters"])
        calibrated = [
            model_noise.parameter_for_infidelity(target) for target in cfg["noise_infidelities"]
        ]
        for model in cfg["noise_models_hamiltonians"]:
            for n in cfg["noise_sizes"]:
                add(1, model, n, noise, lams=calibrated)
                tasks[-1]["target_gate_infidelities"] = cfg["noise_infidelities"]
                tasks[-1]["finite_sampling"] = False
    for code in cfg["code_names"]:
        for noise in cfg["code_noises"]:
            for model in cfg["code_models"]:
                for n in cfg["code_sizes"]:
                    add(1, model, n, noise, code, cfg["code_lams"], cfg["code_mem_per_task_gb"])
                    tasks[-1]["finite_sampling"] = False
    for noise in cfg["code_noises"]:
        for model in cfg["code_models"]:
            for n in cfg["code_sizes"]:
                control = next(
                    (task for task in tasks if task["id"] == f"L1_{noise}_{model}_n{n}"), None
                )
                if control is None:
                    add(1, model, n, noise, lams=cfg["code_lams"])
                    tasks[-1]["finite_sampling"] = False
                else:
                    control["lams"] = sorted(
                        set(control.get("lams", cfg["lams"])) | set(cfg["code_lams"])
                    )
                    if "target_gate_infidelities" in control:
                        from benchmark.physics import NoiseModel

                        channel = NoiseModel(noise, cfg["noise_parameters"])
                        control["target_gate_infidelities"] = [
                            channel.average_infidelity(lam) for lam in control["lams"]
                        ]
    sizes = cfg["l2_sizes"]
    selected = min(sizes, key=lambda n: (abs(n - 4), n)) if sizes else None
    models = [model for model in ("tfim", "mfim") if model in cfg["l2_models"]]
    for model in models or sorted(cfg["l2_models"])[:2]:
        if selected is not None:
            add(2, model, selected)
            tasks[-1]["methods"] = cfg["qdrift_methods"]
            tasks[-1]["finite_sampling"] = False
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate primary/expansion circuit tasks")
    return (tasks, [])


def computation_config(task, cfg):
    cfg = {**cfg, **task.get("overrides", {})}
    common = (
        "seed",
        "estimator_projection",
        "shot_every",
        "det_zne",
        "gate_budgets",
        "shot_budgets",
        "repeats",
        "methods",
    )
    keys = common + (
        ("dt", "n_steps", "record_every", "syn_every")
        if task["kind"] == "L1"
        else ("qd_angle", "qd_tmax", "qd_record_dt", "qd_circuits", "qd_syn_every")
    )
    result = {key: cfg[key] for key in keys}
    result.update(
        lams=task.get("lams", cfg["lams"]),
        methods=task.get("methods", cfg["methods"]),
        finite_sampling=task.get("finite_sampling", True),
        extra_cadences=cfg["extra_cadences"]
        if task["kind"] == "L1" and task.get("cadences", False)
        else [],
        detection_code=task.get("code", "iceberg"),
        noise_parameters=cfg.get("noise_parameters", {}).get(task["noise"], {}),
        mem_per_task_gb=task.get("memory_gb", cfg["mem_per_task_gb"]),
    )
    return result


def fingerprint(task, cfg, context=None):
    context = (
        dict(context)
        if context is not None
        else dict(
            config=cfg,
            sources=source_hashes(),
            schema=SCHEMA,
            versions=environment()["packages"],
            python=platform.python_version(),
        )
    )
    context["config"] = computation_config(task, cfg) if task["kind"] in ("L1", "L2") else cfg
    numerical_task = (
        {key: task[key] for key in ("id", "kind", "model", "n", "noise")}
        if task["kind"] in ("L1", "L2")
        else task
    )
    identity = dict(task=numerical_task, **context)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    if array.dtype.hasobject:
        raise ValueError("object arrays are not permitted")
    h = hashlib.sha256(json.dumps([array.dtype.str, array.shape]).encode())
    if array.size:
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def validate_arrays(data, kind):
    required = {"t"}
    if kind == "L3chunk":
        required |= {"pair_idx", "P", "specs", "mix_Z", "cx_Z"}
    else:
        prefix = "fs_" if kind in ("L1", "L2") else ""
        required |= {"exact", "obs_names", "obs_setting", "arms", "lams", "stat_names", "cx_bare"}
        required |= {
            prefix + k
            for k in ("ideal", "inf", "varG", "acc", "stats", "settings", "estimator_projection")
        }
    if missing := (required - data.keys()):
        raise ValueError(f"incomplete checkpoint: {sorted(missing)}")
    if not len(data["t"]) or not np.isfinite(data["t"]).all() or np.any(np.diff(data["t"]) <= 0):
        raise ValueError("invalid recorded times")
    for key, arr in data.items():
        if arr.dtype.kind in "fc" and (
            np.isinf(arr).any() or (key.startswith(("p_", "mix_")) and (not np.isfinite(arr).all()))
        ):
            raise ValueError(f"nonfinite values in {key}")
        if key.startswith(("p_", "mix_")):
            physical = arr
            if key.startswith("p_eff"):
                continue
            if (
                key.startswith("mix_")
                and key != "mix_sym_Z"
                and (arr.shape[1] == len(data.get("specs", [])))
            ):
                physical = arr[:, [not str(s).startswith("eff") for s in data["specs"]]]
            if np.any(physical < -1e-08) or np.any(physical.sum(axis=-1) > 1 + 1e-08):
                raise ValueError(f"invalid outcome distribution in {key}")
    if kind == "L3chunk":
        if int(data["P"]) != len(data["pair_idx"]) or len(np.unique(data["pair_idx"])) != int(data["P"]):
            raise ValueError("invalid pair coverage")
        return
    a, l, k, o = (len(data["arms"]), len(data["lams"]), len(data["t"]), len(data["obs_names"]))
    if data["exact"].shape != (k, o) or data[prefix + "ideal"].shape != (k, o):
        raise ValueError("reference dimensions disagree")
    if not np.isfinite(data["exact"]).all() or not np.isfinite(data[prefix + "ideal"]).all():
        raise ValueError("nonfinite references")
    for key in ("inf", "varG"):
        if data[prefix + key].shape != (a, l, k, o):
            raise ValueError(f"incorrect {key} dimensions")
    if np.any(data[prefix + "varG"] < -1e-08):
        raise ValueError("negative variance cost")
    if kind == "L2" and "library_term_indices" not in data:
        raise ValueError("missing qDrift library")
    arms = list(data["arms"])
    if kind in ("L1", "L2") and "pec" in arms:
        if not np.allclose(
            data[prefix + "inf"][arms.index("pec")], data[prefix + "ideal"][None], atol=2e-10, rtol=0
        ):
            raise ValueError("exact PEC does not recover the ideal circuit")
    if kind in ("L1", "L2"):
        for setting in data[prefix + "settings"]:
            encoded = data[f"p_detnoiseless_{setting}"]
            unencoded = data[f"p_noiseless_{setting}"]
            if setting == "Y" and str(data.get("code_name", "iceberg")) == "iceberg":
                encoded = encoded + encoded[..., ::-1]
                unencoded = unencoded + unencoded[..., ::-1]
            if not np.allclose(encoded, unencoded, atol=2e-10, rtol=0):
                raise ValueError("noiseless encoding changes logical outcomes")
        if "det_pec" in arms and "hybrid_log_gamma" in data:
            library = "library_" if kind == "L2" else ""
            log_gamma = data[library + "hybrid_log_gamma"]
            if not np.isfinite(log_gamma).all() or np.any(log_gamma < -1e-12):
                raise ValueError("invalid hybrid quasiprobability normalization")
            for setting in data[prefix + "settings"]:
                absolute = data[f"{library}p_hyb_abs_{setting}"]
                target = data[f"{library}p_hyb_eff_{setting}"]
                if np.any(absolute + 1e-09 < np.abs(target) * np.exp(-log_gamma)[..., None]):
                    raise ValueError("hybrid joint sign/outcome probabilities are invalid")
    elif not np.allclose(data["enc_noiseless_check"], data["ideal"], atol=2e-10, rtol=0):
        raise ValueError("noiseless LCHS encoding changes logical outcomes")
    for arm in ("bare", "pec", "det"):
        if arm not in arms or not np.isfinite(data[prefix + "inf"][arms.index(arm)]).all():
            raise ValueError(f"missing primary estimator: {arm}")
    accepted = data[prefix + "acc"]
    finite = accepted[np.isfinite(accepted)]
    if np.any(finite < -1e-08) or np.any(finite > 1 + 1e-08):
        raise ValueError("invalid acceptance probabilities")


def write_checkpoint(path, data, task, fp, cfg):
    if task["kind"] in ("L1", "L2") and str(data.get("code_name", "iceberg")) != task.get(
        "code", "iceberg"
    ):
        raise ValueError("checkpoint detection-code identity differs from its task")
    if "target_gate_infidelities" in task and (
        not np.allclose(
            data["two_qubit_infidelity"], task["target_gate_infidelities"], atol=1e-12, rtol=0
        )
    ):
        raise ValueError("the calibrated noise channel misses its requested gate infidelity")
    if not cfg.get("save_repeats", False):
        from benchmark.runtime import compact_raw_write_checkpoint as compact_write

        return compact_write(path, data, task, fp, cfg)
    validate_arrays(data, task["kind"])
    meta = dict(
        task,
        schema=SCHEMA,
        fp=fp,
        src=hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode()).hexdigest(),
        configuration=cfg,
        computation=computation_config(task, cfg) if task["kind"] in ("L1", "L2") else cfg,
        array_hashes={k: array_hash(v) for k, v in data.items()},
    )
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data, meta=np.array(json.dumps(meta)))
    tmp.replace(path)


def read_checkpoint(path, task=None, fp=None):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"].item()))
        data = {k: archive[k] for k in archive.files if k != "meta"}
    if meta.get("schema") not in READ_SCHEMAS or meta.get("id") != path.stem:
        raise ValueError("unverified or mismatched checkpoint identity")
    if task is not None and (meta.get("id") != task["id"] or meta.get("kind") != task["kind"]):
        raise ValueError("checkpoint task identity differs")
    if fp is not None and meta.get("fp") != fp:
        raise ValueError("checkpoint fingerprint differs")
    if meta.get("array_hashes") != {k: array_hash(v) for k, v in data.items()}:
        raise ValueError("checkpoint array checksums differ")
    validate_arrays(data, meta["kind"])
    return data


def execute(task, cfg, raw, fps):
    try:
        if task["kind"] in ("L1", "L2"):
            from benchmark.physics import run_task

            cc = {**cfg, **task.get("overrides", {})}
            cc["lams"] = task.get("lams", cfg["lams"])
            cc["detection_code"] = task.get("code", "iceberg")
            cc["methods"] = task.get("methods", cfg["methods"])
            cc["finite_sampling"] = task.get("finite_sampling", True)
            cc["mem_per_task_gb"] = task.get("memory_gb", cfg["mem_per_task_gb"])
            if not task.get("cadences", False):
                cc["extra_cadences"] = []
            level = int(task["kind"][1])
            seed = (
                cfg["seed"] + 1000 * level + 7 * task["n"] + sum(map(ord, task["model"] + task["noise"]))
            )
            data = run_task(level, task["model"], task["n"], task["noise"], cc, seed)
            if "target_gate_infidelities" in task:
                data["requested_gate_infidelity"] = np.array(task["target_gate_infidelities"])
        elif task["kind"] == "L3chunk":
            from benchmark.physics import simulate_chunk

            data = simulate_chunk(
                task["model"], task["n"], task["part"], np.arange(task["lo"], task["hi"]), cfg
            )
        else:
            from benchmark.physics import assemble
            from benchmark.physics import finalize
            from benchmark.physics import make_grid

            parts = {"L3u": [], "L3e": []}
            for dep in task["deps"]:
                parts[dep[:3]].append(read_checkpoint(raw / (dep + ".npz"), fp=fps[dep]))
            u, e = (assemble(parts["L3u"]), assemble(parts["L3e"]))
            expected = np.arange(len(make_grid(cfg["l3_K"], cfg["l3_h"]).I))
            if not np.array_equal(u["pair_idx"], expected) or not np.array_equal(
                e["pair_idx"], expected
            ):
                raise ValueError("incomplete LCHS pair coverage")
            data = finalize(task["model"], task["n"], u, e, cfg, cfg["seed"])
        write_checkpoint(raw / (task["id"] + ".npz"), data, task, fps[task["id"]], cfg)
        return (task["id"], None)
    except Exception:
        return (task["id"], traceback.format_exc())


def resources():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        q, period = quota.read_text().split()
        if q != "max":
            cpus = min(cpus, max(1, int(q) // int(period)))
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1000000000.0
    except (AttributeError, ValueError, OSError):
        ram = 8.0
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        path = Path(name)
        if path.exists() and path.read_text().strip().isdigit():
            ram = min(ram, int(path.read_text()) / 1000000000.0)
    return (max(1, cpus), 0.8 * ram)


@contextmanager
def output_lock(out):
    path = out / "benchmark.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        try:
            acquire()
        except OSError:
            raise RuntimeError(f"another process is using {out}") from None
        try:
            yield
        finally:
            stream.seek(0)
            release()


def run_all(
    cfg,
    out,
    workers=0,
    progress_interval=30,
    *,
    tasks=None,
    scope="expanded_paper_studies",
    routing=True,
):
    out = Path(out).resolve()
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    return _run_all(cfg, out, raw, workers, progress_interval, tasks, scope, routing)


def _run_all(cfg, out, raw, workers, progress_interval, tasks, scope, routing):
    from benchmark.physics import MODELS
    from benchmark.runtime import Progress
    from benchmark.runtime import physical_size

    tasks, finals = build_tasks(cfg) if tasks is None else (tasks, [])
    all_tasks = tasks + finals
    context = dict(
        config=cfg,
        sources=source_hashes(),
        schema=SCHEMA,
        versions=environment()["packages"],
        python=platform.python_version(),
    )
    # Reuse only matching numerical jobs.
    fps = {t["id"]: fingerprint(t, cfg, context) for t in all_tasks}
    cpus, ram = resources()
    targets = [task.get("memory_gb", cfg["mem_per_task_gb"]) for task in all_tasks]
    for task, target in zip(all_tasks, targets):
        generators = (
            0
            if task.get("code", "iceberg") == "iceberg"
            else task["n"] * (4 if task["code"] == "five_qubit" else 2)
        )
        workspace_arrays = 64 if MODELS[task["noise"]]["kind"] == "kraus" else 16
        minimum = 16 * 4.0 ** physical_size(task) * (workspace_arrays + generators) / 1000000000.0
        if minimum > target:
            raise MemoryError(
                f"{task['id']} needs at least {minimum:.2f} GB workspace; configured {target:.2f} GB"
            )
    reservations = {
        task["id"]: max(0.5, 1.2 * target + 0.15) for task, target in zip(all_tasks, targets)
    }
    largest = max(reservations.values(), default=0.0)
    if largest > ram:
        raise MemoryError(
            f"largest task needs ~{largest:.2f} GB, available scheduling budget {ram:.2f} GB"
        )
    workers = min(workers or max(1, cpus - 1), cpus)
    info = dict(
        schema=SCHEMA,
        config=cfg,
        environment=environment(),
        sources=source_hashes(),
        started_utc=datetime.now(timezone.utc).isoformat(),
        workers=workers,
        status="running",
        scope=scope,
        storage=dict(
            save_repeats=bool(cfg["save_repeats"]), compression_level=6 if cfg["save_repeats"] else 1
        ),
        adapters={name: file_hash(Path(__file__).with_name(name)) for name in ("runtime.py",)},
        schedule_seed=cfg["schedule_seed"],
        expected={t["id"]: fps[t["id"]] for t in all_tasks if t["kind"] != "L3chunk"},
    )
    manifest = out / "run_manifest.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if previous and (
        previous.get("sources") != info["sources"] or previous.get("environment") != info["environment"]
    ):
        raise ValueError(
            "this folder belongs to a different configuration/source/environment; choose another --results folder"
        )
    if previous and any(
        (
            previous.get("expected", {}).get(task["id"], fps[task["id"]]) != fps[task["id"]]
            for task in all_tasks
        )
    ):
        raise ValueError(
            "a shared circuit has changed numerical settings; choose another --results folder"
        )
    atomic_json(manifest, info)
    failures = {}
    for stage in (tasks, finals):
        if not stage:
            continue
        pending = []
        reused = 0
        for task in stage:
            path = raw / (task["id"] + ".npz")
            if path.exists():
                try:
                    read_checkpoint(path, task, fps[task["id"]])
                    reused += 1
                    continue
                except Exception as error:
                    failures[task["id"]] = (
                        f"existing checkpoint rejected: {error}; preserve it elsewhere or choose a new results folder"
                    )
                    continue
            if any((dep in failures for dep in task.get("deps", []))):
                failures[task["id"]] = "a required LCHS chunk failed"
            else:
                pending.append(task)
        random.Random(cfg["schedule_seed"]).shuffle(pending)
        info["job_order"] = [task["id"] for task in pending]
        atomic_json(manifest, info)
        with (
            Progress(stage, pending, reused, failures, workers, cfg, progress_interval) as progress,
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool,
        ):
            active = {}
            queued = list(pending)
            while queued or active:
                available = ram - sum((reservations[task["id"]] for task in active.values()))
                while queued and len(active) < workers:
                    position = next(
                        (i for i, task in enumerate(queued) if reservations[task["id"]] <= available),
                        None,
                    )
                    if position is None:
                        break
                    task = queued.pop(position)
                    needed = {name: fps[name] for name in [task["id"], *task.get("deps", [])]}
                    progress.submitted(task)
                    active[pool.submit(execute, task, cfg, raw, needed)] = task
                    available -= reservations[task["id"]]
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    task = active.pop(future)
                    try:
                        tid, error = future.result()
                    except Exception:
                        tid, error = (task["id"], traceback.format_exc())
                    progress.completed(task, error)
                    if error:
                        failures[tid] = error
                atomic_json(out / "failures.json", failures)
    info.update(status="failed" if failures else "simulation_complete", failures=failures)
    atomic_json(manifest, info)
    if failures:
        raise RuntimeError(f"{len(failures)} benchmark tasks failed; see {out / 'failures.json'}")
    from benchmark.runtime import compile_benchmark

    try:
        info["routing"] = (
            compile_benchmark(cfg, out) if routing else {"circuits": 0, "files": {}, "status": "skipped"}
        )
    except Exception:
        info.update(status="routing_failed", routing_error=traceback.format_exc())
        atomic_json(manifest, info)
        raise
    info.update(status="results_complete", finished_utc=datetime.now(timezone.utc).isoformat())
    info["file_checksums"] = {
        **{f"raw/{tid}.npz": file_hash(raw / (tid + ".npz")) for tid in info["expected"]},
        **info["routing"]["files"],
    }
    atomic_json(manifest, info)
    return info


def runtime_source_hashes():
    from benchmark.runtime import source_hashes as hashes

    return hashes()


def runtime_build_tasks(cfg):
    from benchmark.runtime import build_tasks as tasks

    return tasks(cfg)


def runtime_run_all(cfg, out, workers=0, keep_repeats=False, interval=30):
    from benchmark.runtime import run_all as execute

    return execute(dict(cfg, save_repeats=bool(keep_repeats)), out, workers, interval)


def clock(seconds):
    hours, seconds = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def physical_size(task):
    n, code = (task["n"], task.get("code", "iceberg"))
    return n + n % 2 + 2 if code == "iceberg" else n * (5 if code == "five_qubit" else 3)


def workload(task, cfg):
    from benchmark.physics import make_code
    from benchmark.physics import build_model

    cfg = {**cfg, **task.get("overrides", {})}
    physical = physical_size(task)
    model = build_model(task["model"], task["n"])
    code = make_code(task.get("code", "iceberg"), task["n"])
    paulis = model.paulis()
    costs = [max(1, 2 * (code.encode_gate(pauli).weight - 1)) for pauli in paulis]
    factor = 3 if task["noise"] in ("amplitude_damping", "decoherence") else 1
    if task["kind"] == "L1":
        gate_work = 2 * cfg["n_steps"] * sum(costs)
    else:
        strength = sum((abs(coefficient) for coefficient, _ in model.terms))
        rotations = max(1, cfg["qd_tmax"] * strength / cfg["qd_angle"])
        mean_cost = (
            sum((abs(coefficient) * cost for (coefficient, _), cost in zip(model.terms, costs)))
            / strength
        )
        gate_work = rotations * mean_cost
    circuits = 1 if task["kind"] == "L1" else cfg["qd_circuits"]
    strengths = len(task.get("lams", cfg["lams"]))
    return max(1.0, 4.0**physical * factor * gate_work * circuits * strengths)


def cohort(task):
    return (task["kind"], task["noise"], task.get("code", "iceberg"), physical_size(task))


class Progress:
    def __init__(self, tasks, pending, reused, failures, workers, cfg, interval=30):
        self.tasks = {task["id"]: task for task in tasks}
        self.pending = {task["id"]: task for task in pending}
        self.active = {}
        self.samples = defaultdict(list)
        self.weights = {task["id"]: workload(task, cfg) for task in tasks}
        self.total, self.reused = (len(tasks), reused)
        self.failed, self.finished = (len(failures), 0)
        self.rejected = len(failures)
        self.started = 0
        self.workers, self.interval = (workers, interval)
        self.began = time.monotonic()
        self.lock, self.stop = (threading.RLock(), threading.Event())
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)

    def __enter__(self):
        self.report("START; simulation ETA excludes routing and plotting")
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def submitted(self, task):
        with self.lock:
            self.pending.pop(task["id"], None)
            self.active[task["id"]] = time.monotonic()
            self.started += 1
            number = self.reused + self.rejected + self.started
            self.report(f"STARTED job {number}/{self.total}: {task['id']}")

    def completed(self, task, error):
        with self.lock:
            elapsed = time.monotonic() - self.active.pop(task["id"])
            if not error:
                self.samples[cohort(task)].append(elapsed / self.weights[task["id"]])
            self.finished += 1
            self.failed += bool(error)
            self.report(f"{('FAILED' if error else 'SAVED')} {task['id']} | job={clock(elapsed)}")

    def estimate(self, now):
        remaining = list(self.pending.values()) + [self.tasks[key] for key in self.active]
        if not remaining:
            return "00:00:00"
        unknown = {cohort(task) for task in remaining if not self.samples[cohort(task)]}
        if unknown:
            return f"calibrating ({len(unknown)} unsampled job groups)"
        durations = {
            task["id"]: self.weights[task["id"]] * statistics.median(self.samples[cohort(task)])
            for task in remaining
        }
        if any((now - started > 2 * max(1, durations[key]) for key, started in self.active.items())):
            return "re-estimating; a running job exceeded its prediction"
        loads = [
            max(durations[key] - (now - started), 0.25 * (now - started), 1.0)
            for key, started in self.active.items()
        ]
        loads += [0.0] * max(0, self.workers - len(loads))
        heapq.heapify(loads)
        for task in self.pending.values():
            heapq.heapreplace(loads, loads[0] + durations[task["id"]])
        estimate = max(loads)
        return f"~{clock(estimate)} (rough range {clock(estimate / 2)}-{clock(estimate * 2)})"

    def report(self, message):
        with self.lock:
            now = time.monotonic()
            accounted = self.reused + self.finished + self.rejected
            oldest = max((now - started for started in self.active.values()), default=0.0)
            oldest_id = min(self.active, key=self.active.get) if self.active else "none"
            percent = 100 * accounted / self.total if self.total else 100.0
            print(
                f"[{accounted}/{self.total} | {percent:.1f}%] {message}\n  remaining={len(self.pending) + len(self.active)} | running={len(self.active)} | reused={self.reused} | failed={self.failed}\n  elapsed={clock(now - self.began)} | oldest running={oldest_id} ({clock(oldest)}) | simulation ETA={self.estimate(now)}",
                flush=True,
            )

    def heartbeat(self):
        while not self.stop.wait(self.interval):
            self.report("RUNNING")


REPEAT_KEYS = frozenset(("fs_estimates", "estimates"))


def write_array(archive, key, value):
    import numpy as np

    with archive.open(key + ".npy", "w", force_zip64=True) as member:
        np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)


def compact_raw_write_checkpoint(path, data, task, fp, cfg):
    import numpy as np
    import benchmark.runtime as run
    from benchmark.runtime import runtime_source_hashes as source_hashes

    data = {k: v for k, v in data.items() if k not in REPEAT_KEYS}
    run.validate_arrays(data, task["kind"])
    meta = dict(
        task,
        schema=run.SCHEMA,
        fp=fp,
        src=hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode()).hexdigest(),
        configuration=cfg,
        computation=run.computation_config(task, cfg) if task["kind"] in ("L1", "L2") else cfg,
        array_hashes={k: run.array_hash(v) for k, v in data.items()},
        storage=dict(save_repeats=False, adapter_sha256=run.file_hash(Path(__file__))),
    )
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in data.items():
                write_array(archive, key, value)
            write_array(archive, "meta", np.array(json.dumps(meta)))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def execute_compact(task, cfg, raw, fps):
    import benchmark.runtime as run

    original = run.write_checkpoint
    run.write_checkpoint = lambda path, data, task, fp, ignored: compact_raw_write_checkpoint(
        path, data, task, fp, cfg
    )
    try:
        return run.execute(task, dict(cfg, save_repeats=False), raw, fps)
    finally:
        run.write_checkpoint = original


def compact_file(path, expected_hash=None):
    import numpy as np
    import benchmark.runtime as run

    path = Path(path)
    with zipfile.ZipFile(path) as source:
        meta = json.loads(str(np.load(io.BytesIO(source.read("meta.npy")), allow_pickle=False).item()))
        if meta.get("schema") not in run.READ_SCHEMAS or meta.get("id") != path.stem:
            raise ValueError(f"unverified checkpoint: {path.name}")
        removed = {key for key in REPEAT_KEYS if key + ".npy" in source.namelist()}
        if not removed:
            origin = meta.get("storage", {}).get("compacted_from_sha256")
            if expected_hash and origin == expected_hash:
                run.read_checkpoint(path)
                return (0, run.file_hash(path))
            if expected_hash and run.file_hash(path) != expected_hash:
                raise ValueError(f"saved result checksum differs: {path.name}")
            return (0, None)
        previous_hash = run.file_hash(path)
        if expected_hash and previous_hash != expected_hash:
            raise ValueError(f"saved result checksum differs: {path.name}")
        if set(meta.get("array_hashes", {})) != {
            name[:-4] for name in source.namelist() if name != "meta.npy" and name.endswith(".npy")
        }:
            raise ValueError(f"checkpoint array inventory differs: {path.name}")
        before = path.stat().st_size
        for key in removed:
            del meta["array_hashes"][key]
        meta["storage"] = dict(
            save_repeats=False,
            compacted_from_sha256=previous_hash,
            removed_arrays=sorted(removed),
            adapter_sha256=run.file_hash(Path(__file__)),
        )
        with tempfile.TemporaryDirectory(prefix=".compact-", dir=path.parent) as directory:
            candidate = Path(directory) / path.name
            with zipfile.ZipFile(
                candidate, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as dest:
                for member in source.infolist():
                    if member.filename == "meta.npy" or member.filename[:-4] in removed:
                        continue
                    with (
                        source.open(member) as incoming,
                        dest.open(member.filename, "w", force_zip64=True) as outgoing,
                    ):
                        shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
                write_array(dest, "meta", np.array(json.dumps(meta)))
            run.read_checkpoint(candidate)
            digest = run.file_hash(candidate)
            saved = before - candidate.stat().st_size
            source.close()
            candidate.replace(path)
    return (saved, digest)


def compact_results(out, locked=False):
    import benchmark.runtime as run

    out = Path(out).resolve()
    if not out.is_dir():
        raise FileNotFoundError(out)
    if not locked:
        with run.output_lock(out):
            return compact_results(out, locked=True)
    manifest_path = out / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is not None and manifest.get("schema") not in run.READ_SCHEMAS:
        raise ValueError("compaction requires a verified detection-mitigation checkpoint schema")
    checksums = manifest.get("file_checksums", {}) if manifest is not None else {}
    total = 0
    changed = 0
    for path in sorted((out / "raw").glob("*.npz")):
        name = "raw/" + path.name
        saved, digest = compact_file(path, checksums.get(name))
        if digest is None:
            continue
        if name in checksums and checksums[name] != digest:
            checksums[name] = digest
            run.atomic_json(manifest_path, manifest)
        changed += 1
        total += saved
        print(f"[compact] {path.stem}: freed {saved / 1000000.0:.2f} MB", flush=True)
    if changed:
        print(f"[compact] {changed} files; freed {total / 1000000000.0:.3f} GB", flush=True)
    return dict(files=changed, bytes_saved=total)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Remove optional repeat draws while preserving verified benchmark results."
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    try:
        compact_results(args.results)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"[error] {error}\n")


def entry_compact_raw():
    main()


CHANNELS = ("depol", "amplitude_damping", "phase", "decoherence", "correlated_zz")
CODES = ("iceberg", "repetition_bit", "repetition_phase", "five_qubit")
METHODS = ("bare", "pec", "det")
ROOT = Path(__file__).resolve().parents[1]


def noise_grid(bounds, count, reference):
    lo, hi = bounds
    if type(count) is not int or count < 3 or (not 0 < lo < hi < 0.1) or (not lo <= reference <= hi):
        raise ValueError(
            "a noise grid needs at least three positive points and an in-range reference strength"
        )
    values = np.geomspace(lo, hi, count)
    close = np.isclose(values, reference, rtol=1e-12, atol=0)
    if close.any():
        values[close] = reference
    else:
        values = np.sort(np.append(values, reference))
    return values.tolist()


def task(
    level,
    model,
    n,
    noise,
    code,
    groups,
    lams,
    *,
    targets=None,
    overrides=None,
    methods=METHODS,
    finite=False,
    memory=0.9,
):
    suffix = "" if code == "iceberg" else f"_{code}"
    result = dict(
        id=f"L{level}_{noise}{suffix}_{model}_n{n}",
        kind=f"L{level}",
        model=model,
        n=n,
        noise=noise,
        code=code,
        cohorts=list(groups),
        lams=lams,
        memory_gb=memory,
        methods=list(methods),
        finite_sampling=finite,
        cadences=False,
    )
    if overrides:
        result["overrides"] = overrides
    if targets is not None:
        result["target_gate_infidelities"] = targets
    return result


def design(profile, base_config=None):
    spec = json.loads((ROOT / "paper_profiles.json").read_text(encoding="utf-8"))[profile]
    cfg = load_config(base_config or ROOT / "config.json")
    base_cases = list(product(spec["models"], spec["sizes"]))
    channel_cases = list(product(spec["channel_models"], spec["channel_sizes"]))
    if len(set(base_cases)) != len(base_cases) or not set(channel_cases) <= set(base_cases):
        raise ValueError("noise comparisons need distinct, matched depolarizing control circuits")
    if ("tfim", spec["reference_size"]) not in channel_cases:
        raise ValueError("the polarization comparison requires a TFIM circuit at the reference size")
    if any((n < 3 or model not in L1_MODELS for model, n in base_cases)):
        raise ValueError("the manuscript control needs known models with at least three logical spins")
    if len(set(spec["wide_sizes"])) != len(spec["wide_sizes"]) or set(spec["wide_sizes"]) & set(
        spec["sizes"]
    ):
        raise ValueError(
            "the larger-size prefixes need distinct sizes outside the terminal-time control"
        )
    if any(
        (
            type(spec[x]) is not int or spec[x] < 2
            for x in ("steps", "wide_steps", "code_steps", "repeats")
        )
    ):
        raise ValueError("steps and repeats must be integers of at least two")
    if spec["wide_steps"] > spec["steps"]:
        raise ValueError("the larger-size trials must use an early prefix of the Trotter circuit")
    if not np.isfinite(spec["epsilon"]) or spec["epsilon"] <= 0:
        raise ValueError("epsilon must be finite and positive")
    budgets = spec["gate_budgets"]
    if len(budgets) != 2 or not 0 < budgets[0] < budgets[1] < np.inf:
        raise ValueError("the finite-budget panels require two distinct, increasing CX budgets")
    reference = float(spec["reference_lambda"])
    lambdas = {
        name: noise_grid(spec["native_grid"], spec[count], reference)
        for name, count in (
            ("baseline", "noise_points"),
            ("wide", "wide_points"),
            ("codes", "code_points"),
        )
    }
    infidelities = {name: [0.75 * lam for lam in values] for name, values in lambdas.items()}
    cfg.update(
        l1_models=spec["models"],
        l1_sizes=spec["sizes"],
        lams=lambdas["baseline"],
        n_steps=spec["steps"],
        record_every=1,
        shot_every=spec["shot_every"],
        syn_every=5,
        repeats=spec["repeats"],
        gate_budgets=budgets,
        shot_budgets=[],
        methods=list(METHODS),
        det_zne=False,
        extra_cadences=[],
        routing_models=spec["routing_models"],
        routing_sizes=spec["routing_sizes"],
        routing_seeds=spec["routing_seeds"],
        qd_circuits=spec["qd_circuits"],
        qd_tmax=spec["qd_tmax"],
        qd_record_dt=spec["qd_record_dt"],
        qd_syn_every=spec["qd_syn_every"],
        enable_large=False,
        paper_plot=dict(
            reference_lambda=reference, reference_size=spec["reference_size"], epsilon=spec["epsilon"]
        ),
    )
    tasks = []
    for model, n in base_cases:
        in_comparison = (model, n) in channel_cases
        groups = ("baseline", "channels") if in_comparison else ("baseline",)
        methods = METHODS + ("det_pec",) if in_comparison else METHODS
        tasks.append(
            task(
                1,
                model,
                n,
                "depol",
                "iceberg",
                groups,
                lambdas["baseline"],
                targets=infidelities["baseline"],
                methods=methods,
                finite=in_comparison,
            )
        )
    for noise in CHANNELS[1:]:
        channel = NoiseModel(noise, cfg["noise_parameters"])
        rates = [channel.parameter_for_infidelity(r) for r in infidelities["baseline"]]
        for model, n in channel_cases:
            tasks.append(
                task(
                    1,
                    model,
                    n,
                    noise,
                    "iceberg",
                    ("channels",),
                    rates,
                    targets=infidelities["baseline"],
                    methods=METHODS + ("det_pec",),
                    finite=True,
                )
            )
    for n in spec["wide_sizes"]:
        memory = 4.6 if n >= 9 else cfg["mem_per_task_gb"]
        tasks.append(
            task(
                1,
                "tfim",
                n,
                "depol",
                "iceberg",
                ("wide",),
                lambdas["wide"],
                targets=infidelities["wide"],
                overrides={"n_steps": spec["wide_steps"]},
                memory=memory,
            )
        )
    for noise in ("depol", "phase"):
        channel = NoiseModel(noise, cfg["noise_parameters"])
        rates = (
            lambdas["codes"]
            if noise == "depol"
            else [channel.parameter_for_infidelity(r) for r in infidelities["codes"]]
        )
        for code in CODES:
            tasks.append(
                task(
                    1,
                    "tfim",
                    2,
                    noise,
                    code,
                    ("codes",),
                    rates,
                    targets=infidelities["codes"],
                    overrides={"n_steps": spec["code_steps"], "syn_every": spec["code_syn_every"]},
                    memory=1.0 if code == "five_qubit" else cfg["mem_per_task_gb"],
                )
            )
    for model in ("tfim", "mfim"):
        tasks.append(
            task(
                2,
                model,
                spec["reference_size"],
                "depol",
                "iceberg",
                ("qdrift",),
                [reference],
                methods=cfg["qdrift_methods"],
                overrides={"det_zne": True},
            )
        )
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate manuscript circuit identities")
    return (cfg, tasks)


def describe(cfg, tasks):
    cases = Counter((cohort for t in tasks for cohort in t["cohorts"]))
    points = {group: sorted({len(t["lams"]) for t in tasks if group in t["cohorts"]}) for group in cases}
    return dict(
        unique_checkpoint_jobs=len(tasks),
        circuit_strength_combinations=sum((len(t["lams"]) for t in tasks)),
        checkpoints_by_cohort=dict(cases),
        strengths_per_checkpoint_by_cohort=points,
        routing_compilations=3
        * len(cfg["routing_models"])
        * len(cfg["routing_sizes"])
        * len(cfg["routing_seeds"]),
    )


GUADALUPE_EDGES = (
    (0, 1),
    (1, 2),
    (1, 4),
    (2, 3),
    (3, 5),
    (4, 7),
    (5, 8),
    (6, 7),
    (7, 10),
    (8, 9),
    (8, 11),
    (10, 12),
    (11, 14),
    (12, 13),
    (13, 14),
    (12, 15),
)
TOPOLOGIES = ("all_to_all", "line", "ibm_guadalupe")
GUADALUPE_SOURCE = "https://github.com/Qiskit/qiskit-ibm-runtime/blob/main/qiskit_ibm_runtime/fake_provider/backends/guadalupe/conf_guadalupe.json"


def add_clifford(circuit, gate):
    getattr(circuit, gate[0])(*gate[1:])


def add_rotation(circuit, pauli, angle):
    support = pauli.support()
    if not support:
        return
    for q in support:
        if pauli.letter(q) == "Y":
            circuit.sdg(q)
        if pauli.letter(q) in "XY":
            circuit.h(q)
    pairs = list(zip(support[:-1], support[1:]))
    for a, b in pairs:
        circuit.cx(a, b)
    circuit.rz(pauli.sign() * float(angle), support[-1])
    for a, b in reversed(pairs):
        circuit.cx(a, b)
    for q in reversed(support):
        if pauli.letter(q) in "XY":
            circuit.h(q)
        if pauli.letter(q) == "Y":
            circuit.s(q)


def make_circuit(model, cfg, encoded):
    from qiskit import QuantumCircuit

    code = IcebergCode(model.n) if encoded else None
    nq = code.N + 2 if encoded else model.n
    checks = cfg["n_steps"] // cfg["syn_every"] if encoded and cfg["syn_every"] else 0
    circuit = QuantumCircuit(nq, 1 + 2 * checks + (code.N if encoded else model.n))
    classical = 0
    if encoded:
        circuit.barrier(label="audit:prep:begin")
        gates, flag = code.prep_gates()
        for gate in gates:
            add_clifford(circuit, gate)
        circuit.barrier(label="audit:prep:end")
        circuit.measure(flag, classical)
        circuit.reset(flag)
        classical += 1
        for q in code.init_xflips(model.init_bits):
            circuit.x(q)
    else:
        for q, bit in enumerate(model.init_bits):
            if bit:
                circuit.x(q)
    program = trotter2_program(
        model, cfg["dt"], cfg["n_steps"], cfg["n_steps"], cfg["syn_every"] if encoded else 0
    )
    round_index = 0
    for item in program:
        if isinstance(item, Rot):
            add_rotation(circuit, code.encode_gate(item.P) if encoded else item.P, item.theta)
            circuit.barrier()
        elif isinstance(item, Syn) and encoded:
            label = f"check{round_index}"
            circuit.barrier(label=f"audit:{label}:begin")
            for gate in code.syndrome_circuit().gates:
                add_clifford(circuit, gate)
            circuit.barrier(label=f"audit:{label}:end")
            for q in (code.N, code.N + 1):
                circuit.measure(q, classical)
                circuit.reset(q)
                classical += 1
            round_index += 1
        elif isinstance(item, Rec):
            for rotation in item.closing:
                add_rotation(
                    circuit, code.encode_gate(rotation.P) if encoded else rotation.P, rotation.theta
                )
                circuit.barrier()
    for q in range(code.N if encoded else model.n):
        circuit.measure(q, classical)
        classical += 1
    return circuit


def compile_circuit(circuit, topology, seed, optimization_level=1):
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ApplyLayout
    from qiskit.transpiler.passes import EnlargeWithAncilla
    from qiskit.transpiler.passes import FullAncillaAllocation
    from qiskit.transpiler.passes import SabreLayout
    from qiskit.transpiler.passes import SabreSwap

    basis = ["h", "s", "sdg", "x", "z", "rz", "cx"]
    base = transpile(
        circuit,
        basis_gates=basis,
        optimization_level=optimization_level,
        seed_transpiler=seed,
        num_processes=1,
    )
    if topology == "all_to_all":
        return (base, list(range(base.num_qubits)))
    if topology == "line":
        graph = CouplingMap.from_line(base.num_qubits, bidirectional=True)
    elif topology == "ibm_guadalupe":
        graph = CouplingMap([list(e) for a, b in GUADALUPE_EDGES for e in ((a, b), (b, a))])
    else:
        raise ValueError(topology)
    manager = PassManager(
        [
            SabreLayout(
                graph, seed=seed, max_iterations=2, swap_trials=1, layout_trials=1, skip_routing=True
            ),
            FullAncillaAllocation(graph),
            EnlargeWithAncilla(),
            ApplyLayout(),
            SabreSwap(graph, seed=seed, trials=1),
        ]
    )
    compiled = manager.run(base)
    return (compiled, compiled.layout.initial_index_layout(filter_ancillas=False))


def compiled_gadgets(circuit, initial):
    mapping = list(initial)
    open_gadgets = {}
    gadgets = []
    cx_count = 0
    for instruction in circuit.data:
        operation = instruction.operation
        name = operation.name
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        if name == "barrier":
            label = operation.label or ""
            if label.startswith("audit:"):
                _, key, action = label.split(":")
                if action == "begin":
                    open_gadgets[key] = []
                else:
                    gadgets.append(
                        dict(name=key, gates=open_gadgets.pop(key), final_mapping=list(mapping))
                    )
            continue
        if name == "swap":
            a, b = qubits
            gates = [("cx", a, b), ("cx", b, a), ("cx", a, b)]
            mapping = [b if q == a else a if q == b else q for q in mapping]
            cx_count += 3
        elif name == "cx":
            gates = [("cx", *qubits)]
            cx_count += 1
        elif name in ("h", "s", "sdg", "x", "z"):
            gates = [(name, *qubits)]
        elif name in ("measure", "reset", "rz", "id"):
            if open_gadgets and name != "id":
                raise ValueError(f"unexpected {name} inside an audited Clifford gadget")
            gates = []
        else:
            raise ValueError(f"unexpected compiled operation: {name}")
        for current in open_gadgets.values():
            current.extend(gates)
    if open_gadgets:
        raise ValueError("an audited gadget was not closed")
    return (cx_count, gadgets)


def fault_witnesses(gadget, n_data, n_physical):
    gates = gadget["gates"]
    mapping = gadget["final_mapping"]
    ancillas = [n_data] if gadget["name"] == "prep" else [n_data, n_data + 1]
    witnesses = []
    for gi, gate in enumerate(gates):
        if gate[0] != "cx":
            continue
        suffix = [g if g[0] != "sdg" else ("s", g[1]) for g in gates[gi + 1 :] if g[0] not in ("x", "z")]
        for pc in range(4):
            for pt in range(4):
                if pc == pt == 0:
                    continue
                x, z = (np.zeros(n_physical, bool), np.zeros(n_physical, bool))
                x[gate[1]], z[gate[1]] = _P1[pc]
                x[gate[2]], z[gate[2]] = _P1[pt]
                x, z = propagate(x, z, suffix)
                if any((x[mapping[a]] for a in ancillas)):
                    continue
                ex, ez = (x[mapping[:n_data]], z[mapping[:n_data]])
                if ex.sum() % 2 or ez.sum() % 2:
                    continue
                harmless = ex.sum() in (0, n_data) and (
                    ez.sum() % 2 == 0 if gadget["name"] == "prep" else ez.sum() in (0, n_data)
                )
                if not harmless:
                    witnesses.append(
                        dict(
                            location=gi,
                            control_pauli="IXYZ"[pc],
                            target_pauli="IXYZ"[pt],
                            data_x="".join(map(str, ex.astype(int))),
                            data_z="".join(map(str, ez.astype(int))),
                        )
                    )
    return witnesses


def write_csv(path, rows):
    buffer = io.StringIO(newline="")
    keys = list(dict.fromkeys((k for row in rows for k in row)))
    writer = csv.DictWriter(buffer, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    Path(path).write_text(buffer.getvalue(), encoding="utf-8")


def compile_benchmark(cfg, out):
    import qiskit

    rows, faults, audit = ([], [], [])
    for model_name in cfg["routing_models"]:
        for n in cfg["routing_sizes"]:
            model, code = (build_model(model_name, n), IcebergCode(n))
            bare, encoded = (make_circuit(model, cfg, False), make_circuit(model, cfg, True))
            for topology in TOPOLOGIES:
                for seed in cfg["routing_seeds"]:
                    base, base_map = compile_circuit(
                        bare, topology, seed, cfg["routing_optimization_level"]
                    )
                    detected, initial = compile_circuit(
                        encoded, topology, seed, cfg["routing_optimization_level"]
                    )
                    cb, _ = compiled_gadgets(base, base_map)
                    cd, gadgets = compiled_gadgets(detected, initial)
                    counts = []
                    identity = dict(model=model_name, n=n, topology=topology, seed=seed)
                    for gadget in gadgets:
                        witnesses = fault_witnesses(gadget, code.N, detected.num_qubits)
                        counts.append(len(witnesses))
                        faults.extend(({**identity, "gadget": gadget["name"], **w} for w in witnesses))
                    if not cb:
                        raise ValueError("routing overhead is undefined for a zero-CNOT circuit")
                    row = dict(
                        **identity,
                        cx_bare=cb,
                        cx_encoded=cd,
                        omega_cx=cd / cb,
                        max_gadget_logical_faults=max(counts),
                        audited_gadgets=len(gadgets),
                    )
                    rows.append(row)
                    audit.append(dict(**identity, initial_mapping=initial, gadgets=gadgets))
                    print(
                        f"[routing] {model_name} n={n} {topology} seed={seed}: Omega={cd / cb:.3f}, witnesses={max(counts)}",
                        flush=True,
                    )
    summaries = []
    for model in cfg["routing_models"]:
        for n in cfg["routing_sizes"]:
            for topology in TOPOLOGIES:
                group = [r for r in rows if (r["model"], r["n"], r["topology"]) == (model, n, topology)]
                for metric in ("omega_cx", "max_gadget_logical_faults"):
                    values = np.array([r[metric] for r in group])
                    summaries.append(
                        dict(
                            model=model,
                            n=n,
                            topology=topology,
                            metric=metric,
                            median=float(np.median(values)),
                            min=float(values.min()),
                            max=float(values.max()),
                            seeds=len(group),
                        )
                    )
    write_csv(out / "connectivity.csv", summaries)
    write_csv(out / "routing_circuits.csv", rows)
    write_csv(
        out / "routing_faults.csv",
        faults
        or [
            dict(
                model="",
                n="",
                topology="",
                seed="",
                gadget="",
                location="",
                control_pauli="",
                target_pauli="",
                data_x="",
                data_z="",
            )
        ],
    )
    atomic_json(
        out / "routing_audit.json",
        dict(
            qiskit=qiskit.__version__,
            compiler="SABRE: 1 layout trial, 1 swap trial, 2 layout iterations; three CNOTs per SWAP",
            guadalupe_edges=GUADALUPE_EDGES,
            guadalupe_source=GUADALUPE_SOURCE,
            audit_scope="every compiled flagged-preparation and full-check segment; Pauli faults after CNOTs; measured ancillas accepted; residual data fault commutes with both code stabilizers; preparation compared with its GHZ stabilizer group, checking with the code stabilizer group",
            circuits=audit,
        ),
    )
    return dict(
        circuits=len(rows),
        topology_seeds=cfg["routing_seeds"],
        files={
            name: file_hash(out / name)
            for name in (
                "connectivity.csv",
                "routing_circuits.csv",
                "routing_faults.csv",
                "routing_audit.json",
            )
        },
    )
