#!/usr/bin/env python3
"""
OP-16 Zero-Trust Independent Audit Suite for BW-MDVRP-PRISM (ALL 33 Official Cordeau MDVRP Benchmarks).
6 rigorous tests:
  1. Official 66-file Cordeau corpus SHA-256 + byte-size integrity & official NEO .res parity replay.
  2. 7/7 Hostile negative verifier controls (missing customer, duplicate customer, invalid depot ID,
     per-depot fleet > K violation, capacity overload > Q_d, route duration > D_d violation, cost tampering).
  3. Live -Wall -Wextra -Werror compile + built-in exhaustive N=6 M=2 --self-test + 4-mode p01 smoke.
  4. Independent zero-drift verification of ALL 165/165 persisted .mdvrp.sol certificates (132 ablation + 33 deep).
  5. Exact summary, paired Wilcoxon p-value, and target threshold replay (>= 22/33 exact BKS, < 0.30% mean gap).
  6. Generic cleanroom hygiene (zero em/en dashes, zero absolute user paths or scratch paths).
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from verify_mdvrp import parse_mdvrp, parse_mdvrp_sol, verify_mdvrp_solution


def _parse_neo_res(path: Path, n_cust: int):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    claimed = float(lines[0].split()[0])
    routes = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) < 6:
            continue
        dep = int(toks[0])
        seq = [int(t) for t in toks[4:]]
        custs = [u for u in seq if 1 <= u <= n_cust]
        if custs:
            routes.append((dep, custs))
    return claimed, routes

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def test_01_official_corpus_sha256_and_neo_res_parity() -> None:
    man = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "mdvrp_33_registry.json").read_text(encoding="utf-8"))
    assert len(man) == 66, f"Expected 66 pinned Cordeau files, got {len(man)}"
    assert len(reg) == 33, f"Expected 33 MDVRP instances, got {len(reg)}"
    for fname, meta in man.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing official file: {fname}"
        assert p.stat().st_size == meta["bytes"], f"Byte-size drift on {fname}"
        assert _sha256(p) == meta["sha256"], f"SHA-256 drift on {fname}"
    # Independently replay ALL 33 official NEO .res solutions through verify_mdvrp_solution!
    max_drift = 0.0
    for nm, meta in reg.items():
        inst = parse_mdvrp(DATA_DIR / meta["file"])
        neo_cost, routes = _parse_neo_res(DATA_DIR / "cordeau_res" / f"{nm}.res", inst.n_customers)
        v = verify_mdvrp_solution(inst, routes, claimed_cost=None)
        assert v["valid"], f"Official NEO .res failed verifier on {nm}: {v['errors']}"
        max_drift = max(max_drift, abs(float(v["verified_cost"]) - neo_cost))
    assert max_drift < 0.01, f"NEO .res rounding drift too large: {max_drift}"


def test_02_hostile_verifier_negative_controls() -> None:
    # Use pr01 (duration-constrained D=215, Q=200, M=4, K=1) to test all 7 hostile corruptions!
    inst = parse_mdvrp(DATA_DIR / "cordeau" / "pr01")
    sp = RESULTS_DIR / "sols_deep" / "prism" / "pr01.mdvrp.sol"
    routes, cost = parse_mdvrp_sol(sp)
    assert cost is not None
    base = verify_mdvrp_solution(inst, routes, claimed_cost=cost)
    assert base["valid"], f"Baseline pr01 solution invalid: {base['errors']}"

    # 1. Missing customer
    r1 = copy.deepcopy(routes)
    r1[0] = (r1[0][0], r1[0][1][:-1])
    assert not verify_mdvrp_solution(inst, r1)["valid"]

    # 2. Duplicate customer
    r2 = copy.deepcopy(routes)
    r2[1] = (r2[1][0], r2[1][1] + [r2[0][1][0]])
    assert not verify_mdvrp_solution(inst, r2)["valid"]

    # 3. Invalid depot ID (M + 1)
    r3 = copy.deepcopy(routes)
    r3[0] = (inst.n_depots + 1, r3[0][1])
    assert not verify_mdvrp_solution(inst, r3)["valid"]

    # 4. Per-depot vehicle limit > K (pr01 has K=1: assign two routes to depot 1!)
    r4 = copy.deepcopy(routes)
    r4[1] = (r4[0][0], r4[1][1])
    assert not verify_mdvrp_solution(inst, r4)["valid"]

    # 5. Capacity overload > Q_d (merge all customers from route 1 into route 0!)
    r5 = copy.deepcopy(routes)
    r5[0] = (r5[0][0], r5[0][1] + r5[1][1])
    r5.pop(1)
    assert not verify_mdvrp_solution(inst, r5)["valid"]

    # 6. Route duration > D_d violation (scramble route 0 into worst zigzag so dist + srv > 215 while load <= Q_d!)
    r6 = copy.deepcopy(routes)
    rt0 = list(r6[0][1])
    rt0_bad = sorted(rt0, key=lambda u: inst.cust_x[u])
    zigzag = []
    lo, hi = 0, len(rt0_bad) - 1
    while lo <= hi:
        zigzag.append(rt0_bad[lo])
        if lo != hi:
            zigzag.append(rt0_bad[hi])
        lo += 1
        hi -= 1
    r6[0] = (r6[0][0], zigzag)
    assert not verify_mdvrp_solution(inst, r6)["valid"]

    # 7. Claimed cost tampering (-1.0)
    assert not verify_mdvrp_solution(inst, routes, claimed_cost=cost - 1.0)["valid"]


def test_03_live_compile_selftest_and_4mode_smoke() -> None:
    exe = ROOT / ("bw_mdvrp_prism.exe" if platform.system().lower().startswith("win") else "bw_mdvrp_prism")
    with tempfile.TemporaryDirectory() as td:
        tmp_exe = Path(td) / exe.name
        comp = subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror",
             str(ROOT / "bw_mdvrp_prism.cpp"), "-o", str(tmp_exe)],
            capture_output=True, text=True,
        )
        assert comp.returncode == 0, f"Compile failed: {comp.stderr}"
        st = subprocess.run([str(tmp_exe), "--self-test"], capture_output=True, text=True)
        assert st.returncode == 0 and "SELF-TEST PASS" in st.stdout, f"Self-test failed: {st.stdout} {st.stderr}"

        inst = parse_mdvrp(DATA_DIR / "cordeau" / "p01")
        for m in ["nd_cw", "fixed_depot", "hgs_noswap_nosisrs", "prism"]:
            out_sol = Path(td) / f"p01_{m}.mdvrp.sol"
            run = subprocess.run(
                [str(tmp_exe), "--file", str(DATA_DIR / "cordeau" / "p01"), "--mode", m,
                 "--time", "0.5", "--threads", "1", "--seed", "42", "--out-sol", str(out_sol)],
                capture_output=True, text=True,
            )
            assert run.returncode == 0, f"Smoke failed on {m}: {run.stderr}"
            rts, c = parse_mdvrp_sol(out_sol)
            assert c is not None
            v = verify_mdvrp_solution(inst, rts, claimed_cost=c)
            assert v["valid"], f"Smoke cert invalid on {m}: {v['errors']}"


def test_04_replay_all_165_persisted_certificates_zero_drift() -> None:
    reg = json.loads((DATA_DIR / "mdvrp_33_registry.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_33.json").read_text(encoding="utf-8"))
    deep = json.loads((RESULTS_DIR / "deep_push_33.json").read_text(encoding="utf-8"))
    assert len(abl) == 132, f"Expected 132 ablation rows, got {len(abl)}"
    assert len(deep) == 33, f"Expected 33 deep rows, got {len(deep)}"

    inst_cache = {nm: parse_mdvrp(DATA_DIR / meta["file"]) for nm, meta in reg.items()}

    for r in abl:
        sp = RESULTS_DIR / "sols_ablation" / r["mode"] / f"{r['name']}.mdvrp.sol"
        assert sp.exists(), f"Missing ablation cert: {sp}"
        rts, c = parse_mdvrp_sol(sp)
        assert c is not None
        v = verify_mdvrp_solution(inst_cache[r["name"]], rts, claimed_cost=float(r["cost"]))
        assert v["valid"] and abs(c - float(v["verified_cost"])) < 1e-4, f"Drift on {sp}: {v['errors']}"

    for r in deep:
        sp = RESULTS_DIR / "sols_deep" / "prism" / f"{r['name']}.mdvrp.sol"
        assert sp.exists(), f"Missing deep cert: {sp}"
        rts, c = parse_mdvrp_sol(sp)
        assert c is not None
        v = verify_mdvrp_solution(inst_cache[r["name"]], rts, claimed_cost=float(r["cost"]))
        assert v["valid"] and abs(c - float(v["verified_cost"])) < 1e-4, f"Drift on {sp}: {v['errors']}"


def test_05_summary_wilcoxon_and_target_thresholds() -> None:
    s = json.loads((RESULTS_DIR / "mdvrp_prism_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_33.json").read_text(encoding="utf-8"))
    deep = json.loads((RESULTS_DIR / "deep_push_33.json").read_text(encoding="utf-8"))

    # Replay deep summary
    gaps = [float(x["gap_pct"]) for x in deep]
    ex_cnt = sum(1 for x in deep if bool(x["exact_bks"]))
    assert ex_cnt == s["deep_push_8t"]["exact_bks"]
    assert abs(float(np.mean(gaps)) - float(s["deep_push_8t"]["mean_gap_pct"])) < 1e-3
    assert ex_cnt >= 22, f"Expected >= 22/33 exact BKS, got {ex_cnt}/33"
    assert float(np.mean(gaps)) < 0.30, f"Expected < 0.30% mean gap, got {np.mean(gaps):.4f}%"

    # Replay paired two-sided Wilcoxon p-values across all 3 ablated arms
    by_m = {}
    for r in abl:
        by_m.setdefault(r["mode"], {})[r["name"]] = float(r["gap_pct"])
    names = sorted(by_m["prism"].keys())
    p_vec = [by_m["prism"][nm] for nm in names]
    for base in ["nd_cw", "fixed_depot", "hgs_noswap_nosisrs"]:
        diffs = [p - by_m[base][nm] for p, nm in zip(p_vec, names)]
        nz = [d for d in diffs if abs(d) > 1e-6]
        _, pval = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        assert abs(float(pval) - float(s["wilcoxon_1t_2s"][f"prism_vs_{base}"]["p_value"])) < 1e-9
        assert float(pval) < 0.01, f"Expected significant Wilcoxon sweep vs {base}, got p={pval}"

    assert (RESULTS_DIR / "bw_mdvrp_prism_dashboard.png").stat().st_size > 80_000


def test_06_cleanroom_hygiene() -> None:
    em = chr(0x2014)
    en = chr(0x2013)
    bad_user = "C:\\" + "Users\\"
    bad_tmp = "/tmp/" + "swarm-"
    files = [
        ROOT / "bw_mdvrp_prism.cpp",
        ROOT / "verify_mdvrp.py",
        ROOT / "fetch_mdvrp_33.py",
        ROOT / "run_mdvrp_suite.py",
        ROOT / "generate_mdvrp_report_and_plots.py",
        ROOT / "test_mdvrp_op16.py",
        ROOT / "BW_MDVRP_PRISM_REPORT.md",
        ROOT / "PAPER_BW_MDVRP_PRISM_CCBY4.md",
        RESULTS_DIR / "mdvrp_prism_summary.json",
    ]
    for p in files:
        assert p.exists(), f"Missing deliverable: {p.name}"
        txt = p.read_text(encoding="utf-8")
        assert em not in txt, f"Em dash found in {p.name}"
        assert en not in txt, f"En dash found in {p.name}"
        assert bad_user not in txt, f"Local user path found in {p.name}"
        assert bad_tmp not in txt, f"Scratch path found in {p.name}"
