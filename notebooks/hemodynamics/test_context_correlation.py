"""Synthetic checks of the context-correlation decision rules (no patient data)."""
import unittest

import numpy as np
import pandas as pd

from hemodynamics import context_correlation as C


def frame(rho_pairs, avail=None):
    """Spearman-like matrix over the 13 values with the given off-diagonal entries; everything else uncorrelated."""
    m = pd.DataFrame(np.eye(len(C.VALUES)), index=C.VALUES, columns=C.VALUES)
    for (a, b), r in rho_pairs.items():
        m.loc[a, b] = m.loc[b, a] = r
    return m


class DecisionRules(unittest.TestCase):
    def setUp(self):
        self.avail = pd.DataFrame({"vitaldb": 1.0, "mover": 1.0, "pooled": 1.0}, index=C.VALUES)
        self.domain = pd.Series(0.6, index=C.VALUES)
        self.target = pd.DataFrame({"vitaldb": 0.1, "mover": 0.1, "pooled": 0.1}, index=C.VALUES)

    def test_map_current_always_kept(self):
        m = frame({("map_current", "map_mean_60"): 0.97})
        kept, dropped = C.decide(m, m, self.avail, self.domain, self.target)
        self.assertIn("map_current", kept)
        self.assertEqual([d["value"] for d in dropped], ["map_mean_60"])

    def test_pair_must_be_redundant_in_both_hospitals(self):
        v, w = frame({("a_map_sd_l60", "map_std_60"): 0.95}), frame({("a_map_sd_l60", "map_std_60"): 0.80})
        kept, dropped = C.decide(v, w, self.avail, self.domain, self.target)
        self.assertEqual(dropped, [])
        self.assertEqual(kept, C.VALUES)

    def test_coverage_then_hospital_auroc_break_ties(self):
        m = frame({("a_map_sd_l60", "map_std_60"): 0.95})
        avail = self.avail.copy()
        avail.loc["a_map_sd_l60", "mover"] = 0.9
        kept, _ = C.decide(m, m, avail, self.domain, self.target)
        self.assertIn("map_std_60", kept)
        domain = self.domain.copy()
        domain["map_std_60"] = 0.8
        kept, _ = C.decide(m, m, self.avail, domain, self.target)
        self.assertIn("a_map_sd_l60", kept)
        self.assertNotIn("map_std_60", kept)

    def test_flags_collapse_and_always_available_flags_drop(self):
        avail = self.avail.copy()
        long = ["a_map_sd_l300", "a_pp_cv_l300", "a_map_d60_300", "a_map_slope_l300"]
        avail.loc[long, "mover"] = 0.83
        avail.loc["e_sdnn_l300", "mover"] = 0.85
        agree = pd.DataFrame(0.9, index=C.ENGINEERED, columns=C.ENGINEERED)
        for a in long:
            for b in long:
                agree.loc[a, b] = 1.0
        flags = C.flag_groups(C.VALUES, avail, agree)
        self.assertEqual(sorted(flags), ["avail_art300", "avail_ecg300"])
        self.assertEqual(sorted(flags["avail_art300"]), sorted(long))


if __name__ == "__main__":
    unittest.main()
