"""Correlation structure of the 13 BSHI context values and the final input decision (pooled training and validation windows only; the test split is never read).

Run as ``python -m hemodynamics.context_correlation --root <workspace>``. Writes the correlation, availability and target tables, the pruning check, ``final_context_decision.json``
and ``configs/selected_features.json`` (version 2).
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from . import bshi_input_eda as E
from . import independence_study as I

BASELINE = ["map_current", "map_mean_60", "map_min_60", "map_std_60", "map_slope_60"]
ENGINEERED = ["e_sdnn_l300", "a_map_slope_l60", "a_dpdt_min_l60", "a_map_sd_l300", "a_map_sd_l60", "a_pp_cv_l300", "a_map_d60_300", "a_map_slope_l300"]
VALUES = BASELINE + ENGINEERED
SIGNAL = {v: "ECG" if v.startswith("e_") else "ART" if v.startswith("a_") else "MAP" for v in VALUES}
HISTORY_S = {v: 300 if v.endswith("300") else 60 for v in VALUES}
LONG_HISTORY = [v for v in ENGINEERED if HISTORY_S[v] == 300]
OUT = Path("results") / "bshi_input_eda"
RULES = {"redundant_abs_rho": 0.90, "flag_agreement": 0.99, "flag_always_available": 0.999, "pooled_margin": -0.002, "transfer_margin": -0.003,
         "domain_tolerance": 0.001, "bootstrap": 200, "seed": 5052}


def load_windows(root, splits=("train", "validation")):
    """Primary core windows of the named pooled splits with the 13 values, the event label and the future MAP drop."""
    assert "test" not in splits, "the test split is never used for input selection"
    root = Path(root)
    cols = ["window_id", "dataset", "case_id", "patient_key", "split_pooled", "t_end_sec", "y_event", "delta_map"] + BASELINE
    idx = pd.read_parquet(root / "data" / "derived" / "bshi" / "window_index_v1.parquet", columns=cols,
                          filters=[("split_pooled", "in", list(splits)), ("primary_eligible", "==", True), ("in_core", "==", True)])
    params = pd.read_parquet(root / "data" / "derived" / "independence" / "window_params_v1.parquet", columns=["window_id"] + ENGINEERED)
    df = idx.merge(params, on="window_id", how="left", validate="one_to_one").dropna(subset=BASELINE)
    df["y"] = df.y_event.astype(np.int8)
    return df.sort_values(["dataset", "case_id", "t_end_sec"], kind="stable").reset_index(drop=True)


def oriented_auc(y, x):
    """Univariate AUROC of ``x`` for the binary ``y``, oriented so 0.5 means no separation and 1.0 perfect separation."""
    ok = x.notna().to_numpy()
    a = roc_auc_score(np.asarray(y)[ok], x.to_numpy()[ok])
    return float(max(a, 1.0 - a))


def describe(train):
    """Spearman matrices, availability, correlation with the future MAP drop, hospital AUROC and flag agreement on every 3rd training window of each case."""
    sub = E.subsample(train)
    groups = {"vitaldb": sub[sub.dataset == "vitaldb"], "mover": sub[sub.dataset == "mover"], "pooled": sub}
    corr = {k: g[VALUES].corr(method="spearman", min_periods=500) for k, g in groups.items()}
    availability = pd.DataFrame({k: g[VALUES].notna().mean() for k, g in groups.items()})
    target = pd.DataFrame({k: g[VALUES].corrwith(g.delta_map, method="spearman") for k, g in groups.items()})
    domain = pd.Series({v: oriented_auc(sub.dataset.eq("mover"), sub[v]) for v in VALUES}, name="hospital_auroc")
    # Two flags carry the same information when their masks agree in nearly every window of both hospitals.
    present = sub[ENGINEERED].notna()
    agree = pd.DataFrame(1.0, index=ENGINEERED, columns=ENGINEERED)
    for a, b in combinations(ENGINEERED, 2):
        agree.loc[a, b] = agree.loc[b, a] = min(float((present.loc[sub.dataset == d, a] == present.loc[sub.dataset == d, b]).mean()) for d in ("vitaldb", "mover"))
    return {"corr": corr, "availability": availability, "target": target, "domain": domain, "flag_agreement": agree, "windows": {k: int(len(g)) for k, g in groups.items()}}


def decide(corr_v, corr_m, availability, domain, target, rules=RULES):
    """Greedy redundancy pruning: for each pair with |rho| >= threshold in BOTH hospitals keep map_current, else the higher coverage, then the lower hospital AUROC, then the stronger
    correlation with the future drop. Returns (kept values, dropped rows)."""
    cover = availability[["vitaldb", "mover"]].min(axis=1).round(3)
    info = target[["vitaldb", "mover"]].abs().mean(axis=1)
    rank = {v: (v == "map_current", cover[v], -round(float(domain[v]), 2), float(info[v])) for v in VALUES}
    pairs = sorted(((min(abs(corr_v.loc[a, b]), abs(corr_m.loc[a, b])), a, b) for a, b in combinations(VALUES, 2)), reverse=True)
    keep, dropped = list(VALUES), []
    for r, a, b in pairs:
        if r < rules["redundant_abs_rho"]:
            break
        if a not in keep or b not in keep:
            continue
        loser, winner = sorted((a, b), key=lambda v: rank[v])
        keep.remove(loser)
        dropped.append({"value": loser, "redundant_with": winner, "abs_rho_vitaldb": round(abs(float(corr_v.loc[a, b])), 3), "abs_rho_mover": round(abs(float(corr_m.loc[a, b])), 3),
                        "coverage_dropped": float(cover[loser]), "coverage_kept": float(cover[winner]), "hospital_auroc_dropped": round(float(domain[loser]), 3),
                        "hospital_auroc_kept": round(float(domain[winner]), 3)})
    return keep, dropped


def flag_groups(kept, availability, agreement, rules=RULES):
    """Availability flags of the kept engineered values: identical masks share one flag; a group available in more than 99.9% of windows of both hospitals needs no flag."""
    members = [v for v in kept if v in ENGINEERED]
    parent = {v: v for v in members}

    def root(v):
        """Representative of the flag group that holds ``v``."""
        while parent[v] != v:
            v = parent[v]
        return v
    for a, b in combinations(members, 2):
        if agreement.loc[a, b] >= rules["flag_agreement"]:
            parent[root(b)] = root(a)
    groups, out = {}, {}
    for v in members:
        groups.setdefault(root(v), []).append(v)
    for g in groups.values():
        lowest = float(availability.loc[g, ["vitaldb", "mover"]].min().min())
        if lowest >= rules["flag_always_available"]:
            continue
        name = "avail_" + "_".join(sorted({f"{SIGNAL[v].lower()}{HISTORY_S[v]}" for v in g}))
        out[name] = g
    return out


def domain_auroc(train, features, seed=RULES["seed"]):
    """Hospital-identification AUROC of a feature set: boosting fitted on 80% of training patients, scored on the other 20% (every 3rd window)."""
    pats = train.groupby("patient_key").dataset.first()
    fit_p, check_p = train_test_split(pats.index.to_numpy(), test_size=0.2, random_state=seed, stratify=pats.to_numpy())
    fit, check = (E.subsample(train[train.patient_key.isin(p)]).assign(y=lambda f: f.dataset.eq("mover").astype(int)) for p in (fit_p, check_p))
    return float(roc_auc_score(check.y, E.fit_predict(fit, check, {"features": features, "strategy": "standard"})))


def pruning_check(train, val, full, pruned, rules=RULES, log=print):
    """Non-inferiority of the pruned value set against all 13 values: paired patient bootstrap on pooled validation and VitalDB-to-MOVER validation, plus hospital identifiability."""
    fit = E.subsample(train)
    mover = val[val.dataset == "mover"]
    preds = {}
    for name, feats in (("full", full), ("pruned", pruned)):
        spec = {"features": feats, "strategy": "standard"}
        preds[("pooled_validation", name)] = E.fit_predict(fit, val, spec)
        preds[("vitaldb_to_mover_validation", name)] = E.fit_predict(fit[fit.dataset == "vitaldb"], mover, spec)
    rows = []
    for setting, frame in (("pooled_validation", val), ("vitaldb_to_mover_validation", mover)):
        boot = I.Boot(frame.patient_key, frame.dataset, rules["bootstrap"], rules["seed"])
        sel = {n: preds[(setting, n)] for n in ("full", "pruned")}
        dist = I.boot_metrics(frame.y.to_numpy(), sel, boot)
        for metric in ("auroc", "auprc"):
            full_v, pruned_v = E.scores(frame, sel["full"])[metric], E.scores(frame, sel["pruned"])[metric]
            lo, hi, _ = I.ci(dist["pruned"][metric] - dist["full"][metric])
            rows.append({"setting": setting, "metric": metric, "full": round(full_v, 4), "pruned": round(pruned_v, 4), "delta": round(pruned_v - full_v, 4), "delta_lo": round(lo, 4),
                         "delta_hi": round(hi, 4), "windows": len(frame), "patients": frame.patient_key.nunique()})
        log(f"{setting}: AUROC full {rows[-2]['full']:.4f} pruned {rows[-2]['pruned']:.4f}")
    dom = {name: domain_auroc(train, feats) for name, feats in (("full", full), ("pruned", pruned))}
    rows.append({"setting": "hospital_identification", "metric": "auroc", "full": round(dom["full"], 4), "pruned": round(dom["pruned"], 4), "delta": round(dom["pruned"] - dom["full"], 4)})
    t = pd.DataFrame(rows)
    d = t.set_index(["setting", "metric"]).delta
    accepted = bool(d[("pooled_validation", "auroc")] >= rules["pooled_margin"] and d[("vitaldb_to_mover_validation", "auroc")] >= rules["transfer_margin"]
                    and d[("hospital_identification", "auroc")] <= rules["domain_tolerance"])
    return t, accepted


def selected_features_v2(old, decision):
    """``configs/selected_features.json`` version 2; the previous fields are kept under ``v1_selected``."""
    from . import bshi as S
    on = [g for g in S.GROUPS if g not in S.VARIANTS["ea_ind"]]
    return {"stage": "Final training inputs", "version": 2,
            "integration_status": "Integrated into the BSHI network as context v2 with the ea_ind image recipe; training runs are performed from notebooks/train_bshi.ipynb.",
            "image": {"tensor_shape": [7, S.N_BEATS, S.PHASE], "recipe": "ea_ind", "groups_on": on, "ablation_recipe": "eap_ind"},
            "context_values": decision["kept_values"], "availability_flags": decision["flags"], "context_names": decision["context_names"], "n_context": len(decision["context_names"]),
            "long_history_values": decision["long_history_values"], "dropped_values": decision["dropped"],
            "primary_waveforms": ["ECG", "ART"], "optional_waveform_ablation": "PPG", "optimizer": old.get("optimizer"),
            "evidence": {"correlation": "results/bshi_input_eda/table_context_correlation_pooled.csv", "decision": "results/bshi_input_eda/final_context_decision.json",
                         "pruning_check": "results/bshi_input_eda/table_context_pruning_check.csv"},
            "v1_selected": {k: v for k, v in old.items() if k not in ("v1_selected", "optimizer")}}


def run(root, repo=None, log=print):
    """The whole analysis: tables, decision, pruning check and the version 2 feature specification."""
    root = Path(root)
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    df = load_windows(root)
    train, val = df[df.split_pooled == "train"], df[df.split_pooled == "validation"]
    assert not set(train.patient_key) & set(val.patient_key)
    t = describe(train)
    # Save the tables first so the figure and report numbers come from files.
    for k, m in t["corr"].items():
        m.round(4).to_csv(out / f"table_context_correlation_{k}.csv")
    avail = t["availability"].assign(signal=[SIGNAL[v] for v in VALUES], history_s=[HISTORY_S[v] for v in VALUES], hospital_auroc=t["domain"])
    avail.round(4).to_csv(out / "table_context_availability.csv", index_label="value")
    t["target"].round(4).to_csv(out / "table_context_target_corr.csv", index_label="value")
    t["flag_agreement"].round(4).to_csv(out / "table_context_flag_agreement.csv")
    kept, proposed = decide(t["corr"]["vitaldb"], t["corr"]["mover"], t["availability"], t["domain"], t["target"])
    log(f"redundancy rule proposes dropping {[d['value'] for d in proposed]}")
    # Restore the least redundant drop first until the pruned set is non-inferior; with nothing left to drop all 13 values stay.
    kept, dropped, checks = list(VALUES), [], []
    for k in range(len(proposed), 0, -1):
        trial = [v for v in VALUES if v not in {d["value"] for d in proposed[:k]}]
        check, ok = pruning_check(train, val, VALUES, trial, log=log)
        checks.append(check.assign(dropped=" ".join(d["value"] for d in proposed[:k]), accepted=ok))
        if ok:
            kept, dropped = trial, proposed[:k]
            break
    if checks:
        pd.concat(checks, ignore_index=True).to_csv(out / "table_context_pruning_check.csv", index=False)
    accepted = bool(dropped)
    flags = flag_groups(kept, t["availability"], t["flag_agreement"])
    names = kept + list(flags)
    decision = {"rules": RULES, "windows_used": t["windows"], "kept_values": kept, "dropped": dropped, "pruning_accepted": accepted,
                "pruning_proposed": proposed, "flags": flags, "context_names": names, "n_context": len(names),
                "long_history_values": [v for v in kept if v in LONG_HISTORY]}
    E.write_json(out / "final_context_decision.json", decision)
    for cfg_root in [root] + ([Path(repo)] if repo else []):
        path = cfg_root / "configs" / "selected_features.json"
        old = json.loads(path.read_text(encoding="utf-8"))
        old = old.get("v1_selected", old) | ({"optimizer": old["optimizer"]} if "optimizer" in old else {})
        E.write_json(path, selected_features_v2(old, decision))
    log(f"final context: {len(kept)} values + {len(flags)} flags = {len(names)} inputs")
    return decision, t, checks


def main():
    """Command line: run the whole analysis for a workspace (and update the repository copy of the specification)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--repo", type=Path, default=None)
    a = ap.parse_args()
    run(a.root, a.repo)


if __name__ == "__main__":
    main()
