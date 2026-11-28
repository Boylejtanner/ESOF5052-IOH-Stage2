"""Self-contained inference for a trained BSHI run: the interface a dashboard or any later evaluation uses.

``export_bundle(run_dir)`` packs the best weights, the network and training configuration, the preprocessing statistics, the frozen alarm threshold and the evaluation summary into
``<run_dir>/bundle.pt``. ``Bundle(path, root).score(store_paths, split)`` returns one row per window: event probability, alarm, predicted MAP drop and AUT65, the observed targets and
the case timeline keys (case_id, t_end_sec), ready to plot.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import bshi_context as CX
from . import bshi_data as D
from . import bshi_store as ST
from . import bshi_train as T
from .bshi_model import BshiNet, ModelConfig


def export_bundle(run_dir):
    """Write ``bundle.pt`` from ``best.pt`` plus threshold.json and evaluation.json when they exist; returns its path."""
    run_dir = Path(run_dir)
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)

    def read(name):
        """A JSON file of the run folder, or None when it is not there yet."""
        p = run_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    thr = read("threshold.json")
    bundle = {"model": best["model"], "model_cfg": best["model_cfg"], "cfg": best["cfg"], "preprocess": best.get("preprocess", {}), "epoch": best["epoch"],
              "validation_auprc": best["metric"], "threshold": None if thr is None else thr["threshold"], "evaluation": read("evaluation.json")}
    torch.save(bundle, run_dir / "bundle.pt")
    return run_dir / "bundle.pt"


class Bundle:
    """A loaded bundle: model in eval mode, preprocessor with the run's own statistics, frozen threshold."""

    def __init__(self, path, root, device="cuda"):
        """Rebuild the network from the bundle and attach the preprocessing it was trained with."""
        b = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg, self.info = T.TrainConfig.from_dict(b["cfg"]), b
        self.model = BshiNet(ModelConfig(**b["model_cfg"])).to(device).eval()
        self.model.load_state_dict(b["model"])
        pp, self.device, self.threshold = b["preprocess"], torch.device(device), b["threshold"]
        ctx = CX.ContextV2(root, pp["context"]["protocol"], device, stats=pp["context"]) if pp.get("context") else None
        stats = {"target": pp["target"]} if ctx is not None else D.load_stats(root)
        self.pre = D.Preprocessor(self.cfg.variant, stats, clamp=pp.get("clamp", self.cfg.clamp), device=device, channels_last=False, context=ctx)

    def score(self, store_paths, split, dataset=None, batch_size=512):
        """Predictions for every window of a store split (optionally one hospital): probability, alarm, predicted drop (mmHg) and AUT65 (mmHg*min), targets and timeline keys."""
        st = ST.Store(store_paths, split)
        pos = np.arange(len(st))
        if dataset is not None:
            code = np.concatenate([s["dataset_code"] for s in st.sc])
            pos = np.flatnonzero((code == 1) == (dataset == "vitaldb"))
        df = T.predict(self.model, self.pre, D.prefetch(st.batches(batch_size, shuffle=False, indices=pos)), self.cfg, self.device)
        df["probability"] = 1.0 / (1.0 + np.exp(-df.logit.to_numpy(np.float64)))
        df["alarm"] = df.probability >= self.threshold if self.threshold is not None else np.nan
        meta = st.meta.iloc[pos][["window_id", "dataset", "case_id", "patient_key", "t_end_sec"]]
        return meta.merge(df, on="window_id", how="right")

    def case_timeline(self, scores, case_id):
        """One case in time order: the risk curve and its targets, for a timeline plot."""
        return scores[scores.case_id == case_id].sort_values("t_end_sec").reset_index(drop=True)
