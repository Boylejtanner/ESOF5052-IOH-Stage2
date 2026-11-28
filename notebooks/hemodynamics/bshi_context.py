"""Final BSHI context (v2): the kept context values of every window in a dense table indexed by ``window_id``, standardized at load time with the training statistics of the chosen protocol.

Build once with ``python -m hemodynamics.bshi_context --root <workspace>`` (about 1 minute). Files: ``data/derived/bshi/context_v2.npy`` (float32, NaN = missing, all-NaN row = window
outside the core cohort) and ``context_v2_stats.json`` (names, flags, per-protocol medians and scales).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import bshi as S
from . import bshi_data as D
from . import context_correlation as C

SIDECAR = S.OUT_DIR / "context_v2.npy"
STATS = S.OUT_DIR / "context_v2_stats.json"
CLAMP = 6.0


def robust_scale(x):
    """Median and scale max(IQR / 1.349, SD / 2) of every column, ignoring missing values (the rule of ``context_stats_v1``)."""
    med = np.nanmedian(x, axis=0)
    q1, q3 = np.nanpercentile(x, [25, 75], axis=0)
    scale = np.maximum((q3 - q1) / 1.349, np.nanstd(x, axis=0) / 2)
    return med, np.where(scale > 0, scale, 1.0)


def build(root):
    """Write the sidecar table and its statistics from the window index, the engineered parameters and ``final_context_decision.json``."""
    root = Path(root)
    dec = json.loads((root / C.OUT / "final_context_decision.json").read_text(encoding="utf-8"))
    values = dec["kept_values"]
    idx = pd.read_parquet(root / S.OUT_DIR / S.INDEX_NAME, columns=["window_id", "dataset", "split_pooled", "primary_eligible", "in_core", "delta_map", "aut65", "aut65_low_coverage"]
                          + [v for v in values if v in C.BASELINE])
    assert idx.window_id.min() == 0 and idx.window_id.max() + 1 == len(idx), "window_id must index the table directly"
    params = pd.read_parquet(root / "data" / "derived" / "independence" / "window_params_v1.parquet", columns=["window_id"] + [v for v in values if v in C.ENGINEERED])
    core = idx[idx.primary_eligible & idx.in_core].merge(params, on="window_id", how="left", validate="one_to_one")
    table = np.full((len(idx), len(values)), np.nan, dtype=np.float32)
    table[core.window_id.to_numpy()] = core[values].to_numpy(np.float32)
    np.save(root / SIDECAR, table)
    # Statistics come from the training windows of each protocol only, so a transfer run never sees the target hospital: context medians and scales, and the target scales
    # of the loss (the rule of target_stats_v1: SD of the observed MAP drop; mean and SD of log1p(AUT65) where it is positive), with low-coverage windows masked.
    stats = {"context_names": values + list(dec["flags"]), "values": values, "flags": dec["flags"], "long_history": dec["long_history_values"], "clamp": CLAMP,
             "core_windows": int(len(core)), "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "protocols": {}}
    for name, spec in D.TRAIN_PROTOCOLS.items():
        split, ds = spec["train"]
        rows = core[(core.split_pooled == split) & ((core.dataset == ds) if ds else True)]
        med, scale = robust_scale(rows[values].to_numpy(np.float64))
        ok = ~rows.aut65_low_coverage.to_numpy(bool)
        d = rows.delta_map.to_numpy(np.float64)
        a = rows.aut65.to_numpy(np.float64)
        d, a = d[np.isfinite(d) & ok], a[np.isfinite(a) & ok]
        la = np.log1p(a[a > 0])
        target = {"delta_map": {"scale": float(d.std())}, "aut65": {"log1p_mean_given_positive": float(la.mean()), "log1p_std_given_positive": float(la.std()),
                                                                 "p_positive": float((a > 0).mean())}}
        stats["protocols"][name] = {"median": [round(float(v), 6) for v in med], "scale": [round(float(v), 6) for v in scale], "train_windows": int(len(rows)), "target": target}
    (root / STATS).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


class ContextV2:
    """Context on the device: raw values by window_id -> standardized values (protocol training statistics, median imputation, clamp) followed by the availability flags."""

    def __init__(self, root, protocol, device="cuda", history_dropout=0.0, stats=None):
        """Load the sidecar table onto ``device`` with the statistics of ``protocol`` (or the ``stats`` saved in a checkpoint)."""
        root, dev = Path(root), torch.device(device)
        st = stats or json.loads((root / STATS).read_text(encoding="utf-8"))
        p = st["protocols"][protocol] if "protocols" in st else st
        values, flags = st["values"], st["flags"]
        self.names, self.history_dropout, self.clamp = list(st["context_names"]), float(history_dropout), float(st.get("clamp", CLAMP))
        self.table = torch.from_numpy(np.load(root / SIDECAR)).to(dev)
        if self.table.shape[1] != len(values):
            raise ValueError(f"context_v2.npy has {self.table.shape[1]} columns, the statistics name {len(values)}: rebuild with bshi_context.build")
        self.center = torch.tensor(p["median"], dtype=torch.float32, device=dev)
        self.scale = torch.tensor(p["scale"], dtype=torch.float32, device=dev)
        self.flag_cols = [[values.index(v) for v in members] for members in flags.values()]
        self.long_values = torch.tensor([v in st["long_history"] for v in values], device=dev)
        self.long_flags = torch.tensor([all(v in st["long_history"] for v in m) for m in flags.values()], device=dev)
        # Saved with the model so a checkpoint can be scored without the statistics file.
        self.stats = {"protocol": protocol, "median": p["median"], "scale": p["scale"], "values": values, "flags": flags, "long_history": st["long_history"],
                      "context_names": self.names, "clamp": self.clamp}
        self.target = p.get("target")                                 # the protocol's loss target scales (None for a checkpoint saved without them)

    def present(self, window_id):
        """True for windows that have a row (the core cohort)."""
        return torch.isfinite(self.table[torch.as_tensor(window_id, device=self.table.device)]).any(1)

    def __call__(self, window_id, train=False):
        """Context rows (n_values + n_flags) for a batch of window ids; ``train`` enables history dropout."""
        raw = self.table[torch.as_tensor(window_id, device=self.table.device)]
        ok = torch.isfinite(raw)
        z = torch.where(ok, ((raw - self.center) / self.scale).clamp(-self.clamp, self.clamp), torch.zeros_like(raw))
        flags = torch.stack([ok[:, cols].all(1) for cols in self.flag_cols], 1).float()
        # History dropout: some training windows lose their 300 s values, so the network learns the short-history fallback MOVER often needs.
        if train and self.history_dropout > 0:
            drop = torch.rand(len(z), 1, device=z.device) < self.history_dropout
            z = z.masked_fill(drop & self.long_values, 0.0)
            flags = flags.masked_fill(drop & self.long_flags, 0.0)
        return torch.cat([z, flags], 1)


def main():
    """Command line: build the sidecar and print its size and training windows per protocol."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    st = build(ap.parse_args().root)
    print(f"context_v2: {len(st['context_names'])} inputs ({len(st['values'])} values + {len(st['flags'])} flags), {st['core_windows']:,} core windows; "
          + ", ".join(f"{k} {v['train_windows']:,} training windows" for k, v in st["protocols"].items()))


if __name__ == "__main__":
    main()
