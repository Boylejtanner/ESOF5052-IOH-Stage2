"""Checks of the final BSHI network, its context, the training protocols and pause / resume (synthetic data only)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hemodynamics import bshi as S
from hemodynamics import bshi_context as CX
from hemodynamics import bshi_data as D
from hemodynamics import bshi_train as T
from hemodynamics.bshi_model import BshiNet, ModelConfig, input_masks, layer_table
from hemodynamics.test_bshi_data import FAKE
from hemodynamics.test_bshi_train import fake_batch, small_trainer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ("map_current", "map_mean_60", "map_min_60", "map_std_60", "map_slope_60", "e_sdnn_l300", "a_map_slope_l60", "a_dpdt_min_l60", "a_map_sd_l300", "a_map_sd_l60",
         "a_pp_cv_l300", "a_map_d60_300", "a_map_slope_l300", "avail_ecg300", "avail_art300")
ROOT = Path(__file__).resolve().parents[2]


def final(variant="ea_ind", **over):
    return BshiNet(ModelConfig(variant=variant, arch="v2", context_names=NAMES, **over))


def inputs(n=6, seed=0, k=len(NAMES)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n, 7, 60, 200), generator=g).to(DEV), torch.randn((n, k), generator=g).to(DEV), (torch.rand((n, 3, 60), generator=g) > 0.1).to(DEV)


class TestFinalNetwork(unittest.TestCase):
    def test_outputs_are_finite_with_the_right_shape(self):
        x, c, bm = inputs()
        for variant in ("ea_ind", "eap_ind", "map_only"):
            out = final(variant).to(DEV).eval()(x, c, bm)
            self.assertEqual(set(out), {"event", "delta_map", "aut_logit", "aut_mag"})
            for k, v in out.items():
                self.assertEqual(tuple(v.shape), (6,), (variant, k))
                self.assertTrue(torch.isfinite(v).all(), (variant, k))

    def test_parameter_budget_and_layer_table(self):
        net = final()
        self.assertLess(net.n_params(), 4_000_000)
        rows = layer_table(net)
        stages = [r["stage"] for r in rows]
        self.assertEqual(stages[:2], ["gate", "stem"])
        self.assertEqual([r["output_shape"] for r in rows if r["stage"] in ("ctx", "fuse", "h_aut")], [(64,), (128,), (2,)])
        self.assertEqual(sum(r["parameters"] for r in rows), net.n_params())

    def test_ea_ind_keeps_ecg_art_and_drops_ppg_and_cross_signal_bands(self):
        m, cm = input_masks("ea_ind", NAMES)
        on = {name: float(m[0, 4 if name in S.TIMING_BANDS else 5 if name in S.MORPH_BANDS else 6, 0, k * w]) for names, w in ((S.TIMING_BANDS, 50), (S.MORPH_BANDS, 25),
              (S.SQI_BANDS, 50)) for k, name in enumerate(names)}
        self.assertEqual({k for k, v in on.items() if v}, {"rr_sec", "pp", "dpdt_max", "sys_time", "art_area", "sqi_ecg", "sqi_art"})
        self.assertEqual([float(m[0, p].sum()) for p in range(4)], [200.0, 200.0, 0.0, 200.0])
        self.assertTrue(bool((cm == 1).all()))
        _, cm = input_masks("map_only", NAMES)
        self.assertEqual([n for n, v in zip(NAMES, cm) if v], [n for n in NAMES if n.startswith("map_")])

    def test_off_groups_cannot_change_the_output(self):
        x, c, bm = inputs()
        for variant in ("ea_ind", "map_only"):
            net = final(variant).to(DEV).eval()
            m, cm = input_masks(variant, NAMES)
            ref = net(x, c, bm)
            out = net(x + torch.randn_like(x) * 5 * (1 - m.to(DEV)), c + torch.randn_like(c) * 5 * (1 - cm.to(DEV)), bm)
            for k in ref:
                self.assertTrue(torch.allclose(ref[k], out[k], atol=1e-5), (variant, k))

    def test_a_window_does_not_depend_on_its_batch(self):
        x, c, bm = inputs(8)
        net = final().to(DEV).eval()
        full = net(x, c, bm)
        for i in (0, 5):
            one = net(x[i:i + 1], c[i:i + 1], bm[i:i + 1])
            for k in full:
                self.assertLess(float((full[k][i] - one[k][0]).abs()), 1e-4, (i, k))

    def test_prior_bias_starts_at_the_training_rates(self):
        x, c, bm = inputs(64)
        net = final().to(DEV).eval()
        net.init_output_bias(0.03, 0.2)
        out = net(x, c, bm)
        self.assertLess(abs(float(torch.sigmoid(out["event"]).mean()) - 0.03), 0.015)
        self.assertLess(abs(float(torch.sigmoid(out["aut_logit"]).mean()) - 0.2), 0.08)

    def test_every_head_gets_finite_gradients(self):
        x, c, bm = inputs()
        net = final().to(DEV)
        out = net(x, c, bm)
        sum(v.sum() for v in out.values()).backward()
        for head in ("h_event", "h_delta", "h_aut", "ctx", "fuse", "stem"):
            g = [p.grad for p in getattr(net, head).parameters()]
            self.assertTrue(all(t is not None and torch.isfinite(t).all() for t in g), head)
            self.assertGreater(sum(float(t.abs().sum()) for t in g), 0.0, head)

    def test_wrong_context_width_gives_a_readable_error(self):
        x, c, bm = inputs(2, k=25)
        with self.assertRaisesRegex(ValueError, "context must be"):
            final().to(DEV)(x, c, bm)

    def test_recorded_trial_network_and_checkpoint_still_load(self):
        self.assertEqual(ModelConfig().arch, "v1")
        self.assertLess(BshiNet(ModelConfig()).n_params(), 3_100_000)
        ck = ROOT / "models" / "dry_run" / "best.pt"
        if not ck.exists():
            self.skipTest("no recorded checkpoint in this checkout")
        state = torch.load(ck, map_location="cpu", weights_only=False)
        BshiNet(ModelConfig(**state["model_cfg"])).load_state_dict(state["model"])

    @unittest.skipUnless(DEV == "cuda", "needs a GPU (128 windows through the full network)")
    def test_one_batch_of_128_windows_is_memorized(self):
        torch.manual_seed(5052)
        pre = D.Preprocessor("eap", FAKE, device="cuda", channels_last=False)
        raw = fake_batch(128, 3)
        raw["y_event"] = (torch.rand(128) < 0.3).float()
        b = pre(raw)
        b["context"] = torch.randn(128, len(NAMES), device="cuda")
        net = final(dropout=0.0, fusion_dropout=0.0).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
        first = None
        for _ in range(300):
            loss, _ = T.multitask_loss({k: v.float() for k, v in net(b["x"], b["context"], b["beat_mask"]).items()}, b, {"event": 1.0, "delta_map": 0.3, "aut65": 0.3})
            first = first if first is not None else float(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(float(loss), 0.1 * first, (first, float(loss)))


class TestFinalContext(unittest.TestCase):
    def test_standardize_impute_flag_and_drop_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / S.OUT_DIR).mkdir(parents=True)
            table = np.array([[80, 7, np.nan], [np.nan] * 3, [200, 5, 40]], dtype=np.float32)
            np.save(root / CX.SIDECAR, table)
            stats = {"context_names": ["map_current", "a_map_sd_l300", "e_sdnn_l300", "avail_art300", "avail_ecg300"], "values": ["map_current", "a_map_sd_l300", "e_sdnn_l300"],
                     "flags": {"avail_art300": ["a_map_sd_l300"], "avail_ecg300": ["e_sdnn_l300"]}, "long_history": ["a_map_sd_l300", "e_sdnn_l300"], "clamp": 6.0,
                     "protocols": {"pooled": {"median": [70, 5, 40], "scale": [10, 2, 20]}}}
            (root / CX.STATS).write_text(json.dumps(stats), encoding="utf-8")
            ctx = CX.ContextV2(root, "pooled", "cpu")
            out = ctx(torch.tensor([0, 2]))
            self.assertTrue(torch.allclose(out, torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0], [6.0, 0.0, 0.0, 1.0, 1.0]])))
            self.assertEqual(ctx.present(torch.tensor([0, 1, 2])).tolist(), [True, False, True])
            dropped = CX.ContextV2(root, "pooled", "cpu", history_dropout=1.0)(torch.tensor([0, 2]), train=True)
            self.assertTrue(torch.allclose(dropped, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0, 0.0]])))
            self.assertTrue(torch.equal(CX.ContextV2(root, "pooled", "cpu", history_dropout=1.0)(torch.tensor([0])), out[:1]))   # no dropout outside training


class FakeStore:
    def __init__(self, codes):
        self.sc = [{"dataset_code": np.asarray(codes, dtype=np.int8)}]

    def __len__(self):
        return len(self.sc[0]["dataset_code"])


class TestProtocols(unittest.TestCase):
    def test_sets_follow_the_protocol_definitions(self):
        stores = {"train": FakeStore([1, 1, 0]), "validation": FakeStore([0, 1]), "test": FakeStore([1, 0, 0])}
        sel = D.protocol_selection(stores, "vitaldb_to_mover")
        self.assertEqual(sel["train"][0][1].tolist(), [0, 1])
        self.assertEqual(sel["val"][0][1].tolist(), [1])
        self.assertEqual([(st is stores[s], pos.tolist()) for (st, pos), s in zip(sel["eval"]["mover_all"], ("train", "validation", "test"))], [(True, [2]), (True, [0]), (True, [1, 2])])
        sel = D.protocol_selection(stores, "pooled")
        self.assertEqual(sel["train"][0][1].tolist(), [0, 1, 2])
        self.assertEqual(sel["eval"]["mover_test"][0][1].tolist(), [1, 2])
        sel = D.protocol_selection(stores, "mover_to_vitaldb")
        self.assertEqual(sel["train"][0][1].tolist(), [2])
        with self.assertRaises(ValueError):
            D.protocol_selection(stores, "within")


class Interrupting:
    """Train loader that raises KeyboardInterrupt after one batch of the given epoch (the notebook's Interrupt button)."""
    def __init__(self, inner, epoch):
        self.inner, self.epoch = inner, epoch

    def __call__(self, epoch):
        for i, b in enumerate(self.inner(epoch)):
            if epoch == self.epoch and i == 1:
                raise KeyboardInterrupt
            yield b


class TestPauseResume(unittest.TestCase):
    def test_interrupt_pauses_and_resume_matches_an_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as ta, tempfile.TemporaryDirectory() as tb, tempfile.TemporaryDirectory() as tc:
            ref = small_trainer(ta, epochs=3).fit(resume=False)["history"]
            for tmp, at in ((tb, 1), (tc, 0)):
                a = small_trainer(tmp, epochs=3)
                a.train_loader = Interrupting(a.train_loader, at)
                r = a.fit(resume=False)
                self.assertTrue(r["paused"])
                self.assertEqual(len(r["history"]), at)
                self.assertEqual(torch.load(Path(tmp) / "last.pt", weights_only=False)["epoch"], at)
                h = small_trainer(tmp, epochs=3).fit(resume=True)["history"]
                self.assertEqual(h.epoch.tolist(), [0, 1, 2])
                for e in (1, 2):
                    self.assertAlmostEqual(float(ref.loc[e, "total"]), float(h.loc[e, "total"]), places=4)
                    self.assertAlmostEqual(float(ref.loc[e, "lr"]), float(h.loc[e, "lr"]), places=12)

    def test_event_only_switches_the_auxiliary_losses_off(self):
        self.assertEqual(T.TrainConfig(tasks="event_only").task_weights(), {"event": 1.0, "delta_map": 0.0, "aut65": 0.0})
        self.assertEqual(T.TrainConfig().task_weights(), {"event": 1.0, "delta_map": 0.3, "aut65": 0.3})
        with self.assertRaises(ValueError):
            T.TrainConfig(tasks="both").task_weights()


if __name__ == "__main__":
    unittest.main()
