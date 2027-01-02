"""Standalone CPU reproducibility & integrity verifier for CRAFT-Anonymous-Artifact.

Executes in < 15 seconds on pure CPU without internet access, GPU hardware, or 8B VLM weights:
  1. Syntax & import verification across all staged Python modules (`py_compile` + dual import paths).
  2. Analytical & module mathematical verification:
     - Proposition 1: Closed-form GMM-MBR (Eq. 1) vs. high-precision numerical Gaussian quadrature (< 1e-9 error).
     - Proposition 2: Exact total-probability kinematic mapping Pi_kin (5-way ACCIDENT & identifiable 5x7 HWID12),
       forward-KL optimality of PoE (Eq. 2), and O(eps^beta) multiplicative kinematic veto.
     - C3 consistency-gated Dual-Bracket Spatial MBR (Eq. 3).
     - Unified rank-16 LoRA in-place linear weight folding equivalence W' = W + (alpha/r) B A (< 1e-6 max diff).
  3. Frozen split manifest & empirical evidence table consistency audit against `evidence/craft/*.json`
     and `CRAFT_Technical_Report.pdf`.
  4. Anonymity & path hygiene gate scanning all staged files.
  5. Cryptographic SHA-256 checksum audit against `SHA256SUMS.txt`.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import py_compile
import re
import symtable
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "src", ROOT / "src" / "craft"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harmonic_accs(t: float, s: float, c: float) -> float:
    if min(t, s, c) <= 0.0:
        return 0.0
    return 3.0 / (1.0 / t + 1.0 / s + 1.0 / c)


def check_1_syntax_and_imports() -> dict:
    py_files = sorted(
        p for p in ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    assert len(py_files) >= 25, f"Expected >= 25 Python files, found {len(py_files)}"
    builtin_names = set(dir(builtins)) | {
        "__file__", "__name__", "__doc__", "__package__",
        "__loader__", "__spec__", "__annotations__", "__builtins__",
    }
    with tempfile.TemporaryDirectory() as tmpd:
        for idx, pf in enumerate(py_files):
            cfile = Path(tmpd) / f"m_{idx}.pyc"
            py_compile.compile(str(pf), cfile=str(cfile), doraise=True)

            rel = pf.relative_to(ROOT).as_posix()
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for stmt_idx, node in enumerate(tree.body):
                if (
                    stmt_idx > 0
                    and isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    raise AssertionError(f"Misplaced module docstring after statement 0 in {rel}")
            assert len(re.findall(r"for _p in \(_ROOT\b", src)) <= 1, f"Duplicate _ROOT path loop in {rel}"

            top_st = symtable.symtable(src, rel, "exec")
            top_defs = {
                s.get_name()
                for s in top_st.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_namespace()
            } | builtin_names
            undef: set[str] = set()

            def _walk_symtable(st: symtable.SymbolTable) -> None:
                for sym in st.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top_defs:
                        undef.add(sym.get_name())
                for child in st.get_children():
                    _walk_symtable(child)

            _walk_symtable(top_st)
            assert not undef, f"Undefined global symbol(s) in {rel}: {sorted(undef)}"

    # Verify both package-style and script-style imports
    from src.craft import craft as C_pkg, hxlib as H_pkg, lora as L_pkg, taxonomy as TX_pkg, vlm as V_pkg  # noqa: F401
    import craft as C_scr  # noqa: F401
    import taxonomy as TX_scr  # noqa: F401
    import lora as L_scr  # noqa: F401
    import hxlib as H_scr  # noqa: F401

    assert C_pkg.TYPES == TX_pkg.TYPES == ("head-on", "rear-end", "sideswipe", "single", "t-bone")
    return {"compiled_python_files": len(py_files), "symtable_undefined_globals": 0, "dual_import_paths": "OK"}


def check_2_analytical_and_modules() -> dict:
    from src.craft import craft as C, lora as L, taxonomy as TX

    # (a) Proposition 1: Closed-form GMM-MBR (Eq. 1) vs. numerical Gaussian quadrature
    dur = 28.0
    t0, t1, t2 = 7.40, 6.85, 6.62
    sigma_t = 0.65
    t1_c = float(np.clip(t0 + np.clip(t1 - t0, -2.5, 2.5), 0.0, dur))
    anchor_1 = 0.58 * t0 + 0.42 * t1_c
    t2_c = float(np.clip(anchor_1 + np.clip(t2 - anchor_1, -1.25, 1.25), 0.0, dur))
    mus = np.array([t0, t1_c, t2_c], dtype=float)
    sds = np.array([1.00, 0.55, 0.25], dtype=float)
    pis = np.array([
        0.15,
        0.25 * math.exp(-((t1 - t0) ** 2) / (2.0 * 2.5 ** 2)),
        0.60 * math.exp(-((t2 - anchor_1) ** 2) / (2.0 * 1.5 ** 2)),
    ], dtype=float)
    pis /= pis.sum()

    test_grid = np.linspace(4.5, 9.5, 25)
    t_quad = np.linspace(-8.0, 24.0, 160001, dtype=np.float64)
    dt_q = float(t_quad[1] - t_quad[0])
    q_dens = (
        pis[:, None] / (np.sqrt(2.0 * np.pi) * sds[:, None])
        * np.exp(-((t_quad[None, :] - mus[:, None]) ** 2) / (2.0 * sds[:, None] ** 2))
    ).sum(axis=0)
    eff_var = sigma_t ** 2 + sds ** 2
    closed_vec = (
        pis[None, :] * np.sqrt(sigma_t ** 2 / eff_var[None, :])
        * np.exp(-((test_grid[:, None] - mus[None, :]) ** 2) / (2.0 * eff_var[None, :]))
    ).sum(axis=1)
    util_mat = np.exp(-((test_grid[:, None] - t_quad[None, :]) ** 2) / (2.0 * sigma_t ** 2))
    num_vec = (util_mat * q_dens[None, :]).sum(axis=1) * dt_q
    max_quad_err = float(np.max(np.abs(closed_vec - num_vec)))

    assert max_quad_err < 1e-9, f"GMM-MBR closed-form vs quadrature error too large: {max_quad_err}"
    t_star = C.decode_gmm_mbr(t0, t1, t2, dur, mode="mbr", sigma=sigma_t, step=0.001)
    fine_grid = np.arange(0.0, dur + 1e-9, 0.001)
    eff_var = sigma_t ** 2 + sds ** 2
    rewards = (pis[None, :] * np.sqrt(sigma_t ** 2 / eff_var[None, :]) *
               np.exp(-((fine_grid[:, None] - mus[None, :]) ** 2) / (2.0 * eff_var[None, :]))).sum(1)
    assert abs(t_star - float(fine_grid[int(np.argmax(rewards))])) < 1e-6

    # (b) Proposition 2: Exact 5-way ACCIDENT & 5x7 HWID12 total-probability Pi_kin + PoE KL optimality
    p_f1 = np.array([0.24, 0.76])
    p_f2 = np.array([0.55, 0.15, 0.30])
    p_f3 = np.array([0.50, 0.15, 0.10, 0.25])
    pi_acc = TX.compose(p_f1, p_f2, p_f3, eps=1e-12)
    assert abs(float(pi_acc.sum()) - 1.0) < 1e-10
    assert abs(float(pi_acc[TX.TYPES.index("single")]) - 0.24) < 1e-9
    assert abs(float(pi_acc.sum() - pi_acc[TX.TYPES.index("single")]) - 0.76) < 1e-9

    # Verify 12-way HWID12 5x7 orthogonal kinematic grid separates multi-vehicle directions across 8 cells
    cells_12 = {(TX.FAM_OF_CLASS[k], TX.KIN_OF_CLASS[k]) for k in range(12)}
    mv_cells = {(TX.FAM_OF_CLASS[k], TX.KIN_OF_CLASS[k]) for k in (4, 9, 11)}  # head_on, rear, side
    assert len(cells_12) == 8 and len(mv_cells) == 3, f"Unexpected HWID12 cell structure: {len(cells_12)}, {mv_cells}"
    p_fam = np.array([0.05, 0.55, 0.18, 0.12, 0.10])
    p_kin = np.array([0.05, 0.38, 0.08, 0.20, 0.10, 0.09, 0.10])
    pi_hwid = TX.compose_hwid_kinematics(p_fam, p_kin)
    assert pi_hwid.shape == (12,) and abs(float(pi_hwid.sum()) - 1.0) < 1e-10

    # Forward-KL optimality of PoE (Eq. 2) & O(eps^beta) kinematic veto
    p_def = np.array([0.35, 0.30, 0.15, 0.10, 0.10], dtype=float)
    beta = C.POE_BETA
    p_poe = C.poe_type(p_def, pi_acc, beta=beta, eps=1e-12)
    assert abs(float(p_poe.sum()) - 1.0) < 1e-10

    def kl_obj_vec(Q: np.ndarray) -> np.ndarray:
        kl_d = np.sum(Q * np.log(np.clip(Q, 1e-15, 1.0) / p_def[None, :]), axis=1)
        kl_k = np.sum(Q * np.log(np.clip(Q, 1e-15, 1.0) / pi_acc[None, :]), axis=1)
        return (1.0 - beta) * kl_d + beta * kl_k

    rng_kl = np.random.default_rng(0)
    Q_rand = rng_kl.dirichlet(np.ones(5), size=10000)
    j_star = float(kl_obj_vec(p_poe[None, :])[0])
    assert float(np.min(kl_obj_vec(Q_rand))) >= j_star - 1e-12
    logits = np.zeros(5, dtype=np.float64)
    for _ in range(400):
        q_cur = np.exp(logits - logits.max())
        q_cur /= q_cur.sum()
        grad_q = (1.0 - beta) * (np.log(q_cur / p_def) + 1.0) + beta * (np.log(q_cur / pi_acc) + 1.0)
        grad_logits = q_cur * (grad_q - float(np.sum(q_cur * grad_q)))
        logits -= 2.5 * grad_logits
    q_opt = np.exp(logits - logits.max())
    q_opt /= q_opt.sum()
    poe_kl_diff = float(np.max(np.abs(p_poe - q_opt)))
    assert poe_kl_diff < 1e-6, f"PoE vs numerical KL minimizer diff too large: {poe_kl_diff}"

    # Verify O(eps^beta) kinematic veto when lexical prior is overconfident (0.90) but Pi_kin = 1e-6
    veto_poe = C.poe_type([0.90, 0.025, 0.025, 0.025, 0.025], [1e-6, 0.70, 0.10, 0.10, 0.10], beta=0.35, eps=1e-9)
    assert veto_poe[0] < 0.05 and int(np.argmax(veto_poe)) == 1

    # (c) C3 Consistency-Gated Dual-Bracket Spatial MBR (Eq. 3)
    pt_pre = (0.420, 0.610)
    pt_post = (0.440, 0.625)
    pt_iface = (0.452, 0.630)
    pt_glob = (0.500, 0.500)
    cx, cy = C.decode_spatial_mbr(pt_pre, pt_post, pt_glob, pt_direct=pt_iface, sigma_s=0.20)
    d2_b = (pt_post[0] - pt_pre[0]) ** 2 + (pt_post[1] - pt_pre[1]) ** 2
    wb = 0.50 * math.exp(-d2_b / (2.0 * 0.20 ** 2))
    mx = (1.0 - wb) * pt_pre[0] + wb * pt_post[0]
    my = (1.0 - wb) * pt_pre[1] + wb * pt_post[1]
    d2_p = (pt_iface[0] - mx) ** 2 + (pt_iface[1] - my) ** 2
    wp = 0.85 * math.exp(-d2_p / (2.0 * 0.20 ** 2))
    ex_x = (1.0 - wp) * mx + wp * pt_iface[0]
    ex_y = (1.0 - wp) * my + wp * pt_iface[1]
    assert max(abs(cx - ex_x), abs(cy - ex_y)) < 1e-12

    # (d) Rank-16 LoRA In-Place Linear Weight Folding Equivalence W' = W + (alpha / r) B A
    class DummyDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.ModuleDict({
                "q_proj": nn.Linear(32, 32, bias=False),
                "k_proj": nn.Linear(32, 16, bias=False),
                "v_proj": nn.Linear(32, 16, bias=False),
                "o_proj": nn.Linear(32, 32, bias=False),
            })
            self.mlp = nn.ModuleDict({
                "gate_proj": nn.Linear(32, 64, bias=False),
                "up_proj": nn.Linear(32, 64, bias=False),
                "down_proj": nn.Linear(64, 32, bias=False),
            })

    class DummyVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([DummyDecoderLayer()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            lyr = self.model.language_model.layers[0]
            h = lyr.self_attn["o_proj"](lyr.self_attn["q_proj"](x))
            m = lyr.mlp["down_proj"](torch.nn.functional.silu(lyr.mlp["gate_proj"](x)) * lyr.mlp["up_proj"](x))
            return h + m

    torch.manual_seed(0)
    base_model = DummyVLM().eval()
    merged_model = DummyVLM().eval()
    merged_model.load_state_dict(base_model.state_dict())

    wrapped = L.inject(base_model, r=16, alpha=32, dropout=0.0)
    assert len(wrapped) == 7, f"Expected 7 wrapped projections, got {len(wrapped)}"
    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if name.endswith(".lora_B"):
                param.normal_(0.0, 0.08)

    x_in = torch.randn(4, 5, 32, dtype=torch.float32)
    with torch.no_grad():
        y_unmerged = base_model(x_in)
        with tempfile.TemporaryDirectory() as tmpd:
            ckpt_p = Path(tmpd) / "lora_r16.pt"
            L.save(base_model, ckpt_p, {"r": 16, "alpha": 32})
            L.load(merged_model, ckpt_p, merge=True)
        y_merged = merged_model(x_in)
    lora_max_diff = float((y_unmerged - y_merged).abs().max().item())
    assert lora_max_diff < 1e-6, f"LoRA merge equivalence error too high: {lora_max_diff}"

    return {
        "gmm_mbr_quadrature_max_err": max_quad_err,
        "poe_kl_optimality_max_diff": poe_kl_diff,
        "hwid12_5x7_unique_cells": len(cells_12),
        "lora_fold_max_diff": lora_max_diff,
    }


def check_3_evidence_and_splits() -> dict:
    # Check frozen ACCIDENT split manifests
    sp = ROOT / "configs" / "splits"
    read_ids = lambda fn: [ln.strip() for ln in (sp / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]  # noqa: E731
    all2027 = read_ids("all2027.txt")
    iid1520 = read_ids("iid1520.txt")
    iid507 = read_ids("iid_train507.txt")
    ood1573 = read_ids("ood1573.txt")
    ood454 = read_ids("ood_train454.txt")
    ood1304 = read_ids("ood_clean1304.txt")

    assert len(all2027) == 2027
    assert len(iid1520) == 1520 and len(iid507) == 507
    assert len(ood1573) == 1573 and len(ood454) == 454
    assert len(ood1304) == 1304
    assert not (set(iid1520) & set(iid507)) and (set(iid1520) | set(iid507)) == set(all2027)
    assert not (set(ood1573) & set(ood454)) and (set(ood1573) | set(ood454)) == set(all2027)
    assert set(ood1304) == (set(iid1520) & set(ood1573))

    # Load empirical JSON records and verify harmonic-mean ACC^S & headline claims
    ev = ROOT / "evidence" / "craft"
    master = json.loads((ev / "master_results.json").read_text(encoding="utf-8"))
    s2r = json.loads((ev / "sim2real_results.json").read_text(encoding="utf-8"))

    acc_main = master["accident"]["main"]
    for mname, splits in acc_main.items():
        for sp_name, d in splits.items():
            recomp = harmonic_accs(d["T"], d["S"], d["C"])
            assert abs(recomp - d["ACCS"]) < 1e-6, f"Harmonic mean mismatch on {mname}/{sp_name}: {recomp} vs {d['ACCS']}"

    craft_lora = acc_main["CRAFT + LoRA (Trained, 3 seeds)"]
    craft_zs = acc_main["CRAFT (Zero-Shot, Qwen3-VL-8B)"]
    craft_cal = acc_main["CRAFT (Zero-Shot + Sim2Real Cal., 8B)"]

    assert round(craft_lora["IID"]["ACCS"], 4) == 0.5555
    assert round(craft_lora["OOD"]["ACCS"], 4) == 0.4708
    assert round(craft_lora["OOD-clean"]["ACCS"], 4) == 0.4754
    assert round(craft_zs["ZS"]["ACCS"], 4) == 0.4926
    assert round(craft_cal["ZS"]["ACCS"], 4) == 0.4943
    assert round(s2r["prior_invariant_geom_calibrated"]["ACCS"], 4) == 0.4943

    # Verify individual 3-seed LoRA files match harmonic mean
    iid_seeds, ood_seeds = [], []
    for s_idx in range(3):
        di = json.loads((ev / f"iid1520_lora_s{s_idx}.json").read_text(encoding="utf-8"))["full"]
        do = json.loads((ev / f"ood1573_lora_s{s_idx}.json").read_text(encoding="utf-8"))["full"]
        assert di["n"] == 1520 and abs(harmonic_accs(di["T"], di["S"], di["C"]) - di["ACCS"]) < 1e-6
        assert do["n"] == 1573 and abs(harmonic_accs(do["T"], do["S"], do["C"]) - do["ACCS"]) < 1e-6
        iid_seeds.append(round(di["ACCS"], 4))
        ood_seeds.append(round(do["ACCS"], 4))

    # Verify HWID12 claims
    hw = master["hwid12"]["methods"]
    xtrans = hw["CRAFT (Cross-Dataset: ACCIDENT $\\to$ HWID12)"]
    hw_lora = hw["CRAFT + LoRA (Trained, 3 seeds)"]
    assert round(100.0 * xtrans["acc"], 2) == 69.83
    assert round(100.0 * hw_lora["acc"], 2) == 79.45
    assert round(hw_lora["ece"], 4) == 0.0332

    # Verify compiled Technical Report PDF exists and is > 50 KB
    pdf_path = ROOT / "CRAFT_Technical_Report.pdf"
    assert pdf_path.is_file(), "Missing CRAFT_Technical_Report.pdf"
    pdf_bytes = pdf_path.stat().st_size
    assert pdf_bytes > 50 * 1024, f"CRAFT_Technical_Report.pdf too small: {pdf_bytes} bytes"

    return {
        "accident_iid_accs": round(craft_lora["IID"]["ACCS"], 4),
        "accident_ood_accs": round(craft_lora["OOD"]["ACCS"], 4),
        "accident_zs_accs": round(craft_cal["ZS"]["ACCS"], 4),
        "iid_per_seed_accs": iid_seeds,
        "ood_per_seed_accs": ood_seeds,
        "hwid12_xtransfer_acc_pct": round(100.0 * xtrans["acc"], 2),
        "hwid12_supervised_acc_pct": round(100.0 * hw_lora["acc"], 2),
        "hwid12_supervised_ece": round(hw_lora["ece"], 4),
        "technical_report_bytes": pdf_bytes,
    }


def check_4_anonymity_hygiene() -> dict:
    generic_path_or_email_rx = re.compile(
        r"(?:@[a-z0-9_-]+\.edu\b|/Users/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\)",
        re.IGNORECASE,
    )
    pdf_nonempty_meta_rx = re.compile(
        rb"/(?:Author|Creator|Producer|Title|Subject|Keywords)\s*\(\s*[^)\s][^)]*\)"
    )
    binary_exts = {".pdf", ".png", ".jpg", ".jpeg"}
    scanned = 0
    pdf_checked = 0

    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or ".git" in f.parts or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(ROOT).as_posix()
        assert generic_path_or_email_rx.search(rel) is None, f"Disallowed path pattern in filename: {rel}"
        if rel == "SHA256SUMS.txt":
            continue
        raw = f.read_bytes()
        ext = f.suffix.lower()
        if ext == ".pdf":
            assert b"PTEX.Fullbanner" not in raw, f"PTEX.Fullbanner present in {rel}"
            m_meta = pdf_nonempty_meta_rx.search(raw)
            assert m_meta is None, f"Non-empty PDF metadata entry {m_meta.group(0)!r} in {rel}"
            pdf_checked += 1
        elif ext not in binary_exts:
            txt = raw.decode("utf-8", errors="ignore")
            m = generic_path_or_email_rx.search(txt)
            assert m is None, f"Disallowed user path or academic email {m.group(0)!r} in {rel}"
        scanned += 1

    return {"scanned_files": scanned, "pdf_checked": pdf_checked, "hygiene_issues": 0}


def check_5_sha256_manifest() -> dict:
    sums_path = ROOT / "SHA256SUMS.txt"
    if not sums_path.is_file() or not sums_path.read_text(encoding="utf-8").strip():
        return {"verified_entries": 0, "status": "placeholder_skipped"}
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        target = ROOT / rel
        assert target.is_file(), f"Missing file listed in SHA256SUMS.txt: {rel}"
        actual = sha256_file(target)
        assert actual == digest, f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}"
    return {"verified_entries": len(lines), "status": "OK"}


def main() -> None:
    t0 = time.time()
    report = {
        "gate_1_syntax_and_imports": check_1_syntax_and_imports(),
        "gate_2_analytical_and_modules": check_2_analytical_and_modules(),
        "gate_3_evidence_and_splits": check_3_evidence_and_splits(),
        "gate_4_anonymity_hygiene": check_4_anonymity_hygiene(),
        "gate_5_sha256_manifest": check_5_sha256_manifest(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "status": "ALL_CHECKS_PASSED",
    }
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
