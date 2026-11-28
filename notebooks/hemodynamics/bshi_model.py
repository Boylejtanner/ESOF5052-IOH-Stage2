"""BSHI network: a GroupNorm ResNet over the (beat x phase) image, an MLP over the context vector, an SQI quality gate, shared fusion layers and three task heads.

Two architectures share the image encoder:
* ``arch='v2'`` (final): context MLP n -> 64 -> 128 -> 64 with LayerNorm, shared layers 320 -> 256 -> 128, and heads with a 64-unit hidden layer (event; delta MAP; AUT65 occurrence and
  magnitude from one two-output head). Output biases start at the training prevalence (``init_output_bias``).
* ``arch='v1'``: the network of the recorded input-recipe trials (context MLP 25 -> 64 -> 64, one fusion layer, linear heads), kept so those checkpoints still load.

Design decisions:
* GroupNorm and LayerNorm only, no BatchNorm: the output for a window does not depend on the other windows in the batch.
* ``ModelConfig.variant`` selects the input recipe (``bshi.VARIANTS``). Groups that are off are multiplied by an all-zero mask BEFORE the first layer (and ``map_only`` skips the image
  trunk altogether), so the network cannot read them even if the data pipeline forgot to zero them.
* SQI gate ("SQI-based fusion weighting"): per beat and per modality (ECG, ART, PPG) a weight ``2*sigmoid(z)`` from the four SQI bands and the three beat masks; it scales the three
  waveform planes before the trunk. The last layer starts at zero, so training starts from weight 1 (no gate effect) and the gate can only learn to down-weight or up-weight.
* Heads: event logit; delta MAP (regression on a train-standardized target); AUT65 in two parts (logit of AUT65 > 0 and a log1p magnitude, trained only where AUT65 > 0).
"""
from __future__ import annotations
# Combine a beat-image encoder with numerical context and quality weighting.

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from . import bshi as S

N_CONTEXT = len(S.CONTEXT_NAMES)


@dataclass
class ModelConfig:
    """Configure the input recipe, residual encoder widths, context inputs and fusion layers. Defaults reproduce the recorded trial network (v1)."""
    variant: str = "eap"
    gate: bool = True
    widths: tuple = (32, 64, 128, 256)
    blocks: tuple = (2, 2, 2, 2)
    groups: int = 8
    ctx_hidden: int = 64
    head_hidden: int = 128
    dropout: float = 0.1
    arch: str = "v1"
    context_names: tuple = ()          # names of the context inputs; empty = the legacy 25-value context
    fusion_dropout: float = 0.2

    @property
    def n_context(self):
        """Width of the context vector: the named final-context inputs, or the legacy 25 values."""
        return len(self.context_names) or N_CONTEXT

    def to_dict(self):
        return asdict(self)


def input_masks(variant, context_names=()):
    """(image mask (1,7,1,200), context mask (n_context,)) of the groups the variant keeps: planes 0-3 whole, planes 4-6 band by band (timing 50 columns, morphology 25, SQI 50).
    With named final-context inputs every input is kept, except that ``map_only`` keeps only the MAP baseline values."""
    # Keep each enabled waveform, band, and context field in the selected input recipe.
    off = S.VARIANTS[variant]
    m = torch.zeros(1, 7, 1, S.PHASE)
    for g, plane in S.PLANE_OF_GROUP.items():
        if g not in off:
            m[:, plane] = 1.0
    for plane, names, width in ((4, S.TIMING_BANDS, 50), (5, S.MORPH_BANDS, 25), (6, S.SQI_BANDS, 50)):
        for k, name in enumerate(names):
            if name not in off:
                m[:, plane, :, k * width:(k + 1) * width] = 1.0
    if context_names:
        return m, torch.tensor([1.0 if variant != "map_only" or n.startswith("map_") else 0.0 for n in context_names])
    cm = torch.ones(N_CONTEXT)
    for name in S.context_off(off):
        cm[S.CONTEXT_NAMES.index(name)] = 0.0
    return m, cm


class SqiGate(nn.Module):
    """Convert per-beat quality bands and validity masks into modality fusion weights."""
    def __init__(self, hidden=16):
        # Start all quality weights at one so training learns any later up- or down-weighting.
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(7, hidden, 3, padding=1), nn.SiLU(), nn.Conv1d(hidden, 3, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, beat_mask):
        sqi = x[:, 6, :, ::50]                                            # (B,60,4): the first column of each SQI band (every column of a band is the same value)
        feats = torch.cat([sqi.transpose(1, 2), beat_mask.to(x.dtype)], dim=1)       # (B,7,60)
        return 2.0 * torch.sigmoid(self.net(feats))                                 # (B,3,60), 1.0 at initialization


class Block(nn.Module):
    """Apply a residual convolutional block with GroupNorm and an optional projection."""
    def __init__(self, cin, cout, stride, groups):
        # Use a projection only when the residual input and output shapes differ.
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(groups, cout)
        self.skip = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(groups, cout))
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.n2(self.c2(self.act(self.n1(self.c1(x)))))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class BshiNet(nn.Module):
    """Fuse beat-image and context encoders to predict an event, pressure drop, and burden."""
    def __init__(self, cfg: ModelConfig | None = None):
        # Build the encoders for the selected recipe, including the context-only MAP baseline.
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg
        mask, ctx_mask = input_masks(c.variant, c.context_names)
        self.register_buffer("image_mask", mask, persistent=False)
        self.register_buffer("context_mask", ctx_mask, persistent=False)
        self.use_trunk = bool(mask.sum() > 0)
        self.gate = SqiGate() if (c.gate and self.use_trunk and (mask[:, :3].sum() > 0)) else None
        if self.use_trunk:
            # Extract local beat/phase patterns before the deeper residual blocks.
            self.stem = nn.Sequential(nn.Conv2d(7, c.widths[0], (3, 7), (1, 2), (1, 3), bias=False), nn.GroupNorm(c.groups, c.widths[0]), nn.SiLU())
            layers, cin = [], c.widths[0]
            for si, (w, nb) in enumerate(zip(c.widths, c.blocks)):
                for bi in range(nb):
                    layers.append(Block(cin, w, 2 if (si > 0 and bi == 0) else 1, c.groups))
                    cin = w
            self.trunk = nn.Sequential(*layers)
            img_dim = c.widths[-1]
        else:
            # The MAP-only recipe skips image features and uses numerical context alone.
            img_dim = 0
        k, h = c.ctx_hidden, c.head_hidden
        if c.arch == "v1":
            self.ctx = nn.Sequential(nn.Linear(c.n_context, k), nn.SiLU(), nn.Dropout(c.dropout), nn.Linear(k, k), nn.SiLU())
            self.fuse = nn.Sequential(nn.Linear(img_dim + k, h), nn.SiLU(), nn.Dropout(c.dropout))
            self.h_event, self.h_delta, self.h_aut_pos, self.h_aut_mag = (nn.Linear(h, 1) for _ in range(4))
        elif c.arch == "v2":
            # Context MLP 64 -> 128 -> 64, two shared layers 256 -> 128, and one hidden layer of 64 units in every head.
            self.ctx = nn.Sequential(nn.Linear(c.n_context, k), nn.LayerNorm(k), nn.SiLU(), nn.Linear(k, 2 * k), nn.LayerNorm(2 * k), nn.SiLU(), nn.Dropout(c.dropout),
                                     nn.Linear(2 * k, k), nn.SiLU())
            self.fuse = nn.Sequential(nn.Linear(img_dim + k, 2 * h), nn.SiLU(), nn.Dropout(c.fusion_dropout), nn.Linear(2 * h, h), nn.SiLU())
            self.h_event, self.h_delta, self.h_aut = (nn.Sequential(nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, n)) for n in (1, 1, 2))
        else:
            raise ValueError(f"arch must be 'v1' or 'v2', not {c.arch!r}")
        self._checked = False

    def _check(self, x, context, beat_mask):
        """Readable errors for the usual wiring mistakes; runs on the first forward call only, so training pays nothing for it."""
        b, dev = x.shape[0], self.image_mask.device
        if x.dim() != 4 or tuple(x.shape[1:]) != (7, S.N_BEATS, S.PHASE):
            raise ValueError(f"image must be (batch, 7, {S.N_BEATS}, {S.PHASE}), got {tuple(x.shape)}")
        if tuple(context.shape) != (b, self.cfg.n_context):
            raise ValueError(f"context must be (batch, {self.cfg.n_context}) for this model, got {tuple(context.shape)}; check the CONTEXT setting")
        if tuple(beat_mask.shape) != (b, 3, S.N_BEATS):
            raise ValueError(f"beat_mask must be (batch, 3, {S.N_BEATS}), got {tuple(beat_mask.shape)}")
        if not (x.is_floating_point() and context.is_floating_point()):
            raise TypeError(f"image and context must be floating point, got {x.dtype} and {context.dtype}")
        for name, t in (("image", x), ("context", context), ("beat_mask", beat_mask)):
            if t.device != dev:
                raise ValueError(f"{name} is on {t.device} but the model is on {dev}")
        self._checked = True

    def forward(self, x, context, beat_mask):
        """x (B,7,60,200), context (B,n_context) standardized, beat_mask (B,3,60) bool -> dict of (B,) tensors: event, delta_map, aut_logit, aut_mag."""
        if not self._checked:
            self._check(x, context, beat_mask)
        # Encode the enabled image and context inputs before combining their predictions.
        feats = []
        if self.use_trunk:
            x = x * self.image_mask.to(x.dtype)
            if self.gate is not None:
                w = self.gate(x, beat_mask)
                x = torch.cat([x[:, :3] * w.unsqueeze(-1), x[:, 3:]], dim=1)
            feats.append(self.trunk(self.stem(x)).mean(dim=(2, 3)))
        # Apply the context mask too, so a disabled feature cannot return through this branch.
        feats.append(self.ctx(context * self.context_mask.to(context.dtype)))
        if self.cfg.arch == "v1":
            h = self.fuse(torch.cat(feats, dim=1))
            return {"event": self.h_event(h).squeeze(1), "delta_map": self.h_delta(h).squeeze(1), "aut_logit": self.h_aut_pos(h).squeeze(1), "aut_mag": self.h_aut_mag(h).squeeze(1)}
        # The small fusion and head layers run in float32: bfloat16 outputs carry about three significant digits, which ties thousands of risks at any alarm threshold.
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = self.fuse(torch.cat([f.float() for f in feats], dim=1))
            aut = self.h_aut(h)
            return {"event": self.h_event(h).squeeze(1), "delta_map": self.h_delta(h).squeeze(1), "aut_logit": aut[:, 0], "aut_mag": aut[:, 1]}

    @torch.no_grad()
    def init_output_bias(self, event_rate, aut_rate):
        """Start the event and AUT65-occurrence logits at the log-odds of their training rates, so the first steps do not have to learn the base rate."""
        def logit(p):
            """Log-odds of a rate, kept away from 0 and 1."""
            p = min(max(float(p), 1e-6), 1 - 1e-6)
            return math.log(p / (1 - p))
        if self.cfg.arch == "v2":
            self.h_event[-1].bias.fill_(logit(event_rate))
            self.h_aut[-1].bias[0] = logit(aut_rate)
        else:
            self.h_event.bias.fill_(logit(event_rate))
            self.h_aut_pos.bias.fill_(logit(aut_rate))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def layer_table(model, batch=2):
    """Output shape and parameter count of every stage, in data-flow order (forward hooks on a synthetic batch on the model's device)."""
    mods = dict(model.named_modules())
    trunk = [f"trunk.{i}" for i in range(len(model.trunk))] if model.use_trunk else []
    names = [n for n in ["gate", "stem", *trunk, "ctx", "fuse", "h_event", "h_delta", "h_aut", "h_aut_pos", "h_aut_mag"] if n in mods]
    rows, hooks = {}, []
    for name in names:
        def hook(m, args, out, name=name):
            """Record the stage's layer types, output shape and parameter count."""
            kind = " > ".join(type(x).__name__ for x in m) if isinstance(m, nn.Sequential) else type(m).__name__
            rows[name] = {"stage": name, "type": kind, "output_shape": tuple(out.shape[1:]), "parameters": sum(p.numel() for p in m.parameters())}
        hooks.append(mods[name].register_forward_hook(hook))
    dev, was = model.image_mask.device, model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(batch, 7, S.N_BEATS, S.PHASE, device=dev), torch.zeros(batch, model.cfg.n_context, device=dev), torch.ones(batch, 3, S.N_BEATS, dtype=torch.bool, device=dev))
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return [rows[n] for n in names if n in rows]
