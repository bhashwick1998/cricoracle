import json
import os
import pickle
import sys
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.chase_dp_solver import solve_chase_endgame_dp
from backend.engine.cricpulse_master_engine import compute_22_master_attributes
from backend.engine.model_accuracy_validator import get_historical_model_accuracy_report
from backend.engine.stage3_ground_pitch_model import load_stage3_calibrated_priors
from backend.engine.stage4_calibrator import (
    CALIBRATOR_PATH,
    extract_bowler_quota_state,
    predict_innings1_calibrated,
    predict_test_inplay_calibrated,
)
from backend.ml.gbdt_delivery_hazard import DELIVERY_HAZARD_MODEL_PATH, get_gbdt_hazard_engine


def _assert_no_sklearn_objects(testcase: unittest.TestCase, obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_sklearn_objects(testcase, v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_sklearn_objects(testcase, v, f"{path}[{idx}]")
    else:
        mod = getattr(type(obj), "__module__", "")
        testcase.assertFalse(mod.startswith("sklearn"), f"Found non-portable sklearn object at {path}: {type(obj)} ({mod})")


class TestSotaUpgrades(unittest.TestCase):
    def test_delivery_hazard_real_cricsheet_artifact_portable_no_sklearn(self):
        self.assertTrue(os.path.exists(DELIVERY_HAZARD_MODEL_PATH))
        with open(DELIVERY_HAZARD_MODEL_PATH, "rb") as fh:
            payload = pickle.load(fh)
        _assert_no_sklearn_objects(self, payload, "delivery_hazard")

        hz = get_gbdt_hazard_engine()
        self.assertTrue(hz._is_trained)
        self.assertGreaterEqual(int(hz.metadata.get("n_train", 0)), 100000)

        p_death = hz.predict_delivery_probabilities(
            balls_faced=18, batter_sr=155.0, bowler_econ=8.2, overs_bowled=18.2,
            wickets_lost=4, consecutive_dots=0, pitch_type="flat", is_day_night=1,
            fmt="T20I", rrr_pressure=3.0, innings_num=2,
        )
        p_odi_pp = hz.predict_delivery_probabilities(
            balls_faced=6, batter_sr=88.0, bowler_econ=4.8, overs_bowled=3.0,
            wickets_lost=0, consecutive_dots=1, pitch_type="balanced", is_day_night=0,
            fmt="ODI", rrr_pressure=0.0, innings_num=1,
        )
        self.assertAlmostEqual(sum(p_death.values()), 1.0, delta=0.02)
        self.assertGreater(p_death["six"] + p_death["four"], p_odi_pp["six"] + p_odi_pp["four"])
        self.assertGreater(p_odi_pp["dot"], p_death["dot"])

    def test_franchise_t20_translations_matchups_and_inn2_asymmetry_present(self):
        priors = load_stage3_calibrated_priors()
        t20 = priors.get("T20I", {})
        trans = t20.get("league_translations", {})
        for lg in ("IPL", "BBL", "PSL", "CPL"):
            self.assertIn(lg, trans, f"Missing empirical translation factors for {lg}")
            self.assertTrue(0.80 <= trans[lg]["bat_sr_mult"] <= 1.20)
            self.assertTrue(0.80 <= trans[lg]["bowl_econ_mult"] <= 1.20)

        mu = t20.get("pace_spin_hand_matchups", {})
        for mk in ("pp_pace_right", "pp_pace_left", "mid_spin_right", "death_pace"):
            self.assertIn(mk, mu, f"Missing phase-pace-hand matchup bucket {mk}")
            self.assertGreater(mu[mk]["rpo"], 4.0)

        self.assertTrue(len(t20.get("venue_inn2_rpo_diff", {})) > 20)

    def test_role_and_ball_count_aware_tailender_priors(self):
        tail_bw = compute_22_master_attributes({"name": "Tail Bowler", "role": "bowler", "exp_balls_faced": 12}, "T20I")
        top_bat = compute_22_master_attributes({"name": "Top Batter", "role": "top_order_batter", "exp_balls_faced": 400}, "T20I")
        batting_ar = compute_22_master_attributes(
            {"name": "Allrounder", "role": "all_rounder", "overall_avg": 28.0, "overall_sr": 142.0, "intl_balls_faced": 300},
            "T20I",
        )
        self.assertLess(tail_bw["b_power"], 48.0, f"Pure low-ball-count bowler inflated: {tail_bw['b_power']}")
        self.assertGreater(top_bat["b_power"], tail_bw["b_power"] + 12.0)
        self.assertGreater(batting_ar["b_power"], tail_bw["b_power"] + 12.0)

    def test_bowler_quota_state_tracks_exhausted_bowlers(self):
        bw_uniq = [{"name": "Ace Pacer"}, {"name": "Leaky Fifth"}]
        bw_profs = [(82.0, 82.0, 84.0, 6.2), (45.0, 45.0, 45.0, 9.8)]
        dels_fresh = [{"innings": 2, "bowler": "Ace Pacer", "is_wide": False, "is_noball": False} for _ in range(6)]
        ec_fresh, sp_fresh, _ = extract_bowler_quota_state(
            f="T20I", overs_f=12.0, innings_num=2, deliveries=dels_fresh, bw_uniq=bw_uniq, bw_profs=bw_profs, scheduled_overs=20.0,
        )
        dels_exhausted = [{"innings": 2, "bowler": "Ace Pacer", "is_wide": False, "is_noball": False} for _ in range(24)] + [
            {"innings": 2, "bowler": "Leaky Fifth", "is_wide": False, "is_noball": False} for _ in range(6)
        ]
        ec_exh, sp_exh, _ = extract_bowler_quota_state(
            f="T20I", overs_f=16.0, innings_num=2, deliveries=dels_exhausted, bw_uniq=bw_uniq, bw_profs=bw_profs, scheduled_overs=20.0,
        )
        self.assertGreater(ec_exh, ec_fresh + 0.5)
        self.assertLess(sp_exh, sp_fresh)

    def test_exact_chase_dp_solver_monotonicity_and_terminal_bounds(self):
        self.assertEqual(solve_chase_endgame_dp(fmt="T20I", runs_needed=0, balls_rem=6, wickets_left=2, overs_bowled=19.0), 1.0)
        self.assertEqual(solve_chase_endgame_dp(fmt="T20I", runs_needed=4, balls_rem=0, wickets_left=4, overs_bowled=20.0), 0.0)
        self.assertEqual(solve_chase_endgame_dp(fmt="T20I", runs_needed=4, balls_rem=6, wickets_left=0, overs_bowled=19.0), 0.0)

        t0 = time.perf_counter()
        p_easy = solve_chase_endgame_dp(fmt="T20I", runs_needed=6, balls_rem=12, wickets_left=5, overs_bowled=18.0)
        p_mid = solve_chase_endgame_dp(fmt="T20I", runs_needed=18, balls_rem=12, wickets_left=5, overs_bowled=18.0)
        p_hard_w1 = solve_chase_endgame_dp(fmt="T20I", runs_needed=18, balls_rem=12, wickets_left=1, overs_bowled=18.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 150.0)
        self.assertGreater(p_easy, p_mid)
        self.assertGreater(p_mid, p_hard_w1)

    def test_stage4_bundle_portability_quantiles_and_test_multi_inn(self):
        self.assertTrue(os.path.exists(CALIBRATOR_PATH))
        with open(CALIBRATOR_PATH, "rb") as fh:
            bundle = pickle.load(fh)
        _assert_no_sklearn_objects(self, bundle, "stage4_calibrator")

        self.assertIn("multi_inn", bundle.get("TEST", {}))
        for fmt in ("T20I", "ODI"):
            self.assertIn("stack_lr", bundle[fmt]["chase"])
            self.assertIn("iso_knots", bundle[fmt]["chase"])
            self.assertIn("q15_lgb", bundle[fmt]["mid_late"])
            self.assertIn("q85_lgb", bundle[fmt]["mid_late"])

        cal_i1 = predict_innings1_calibrated(
            fmt="T20I", score=92, wickets=2, overs_f=10.0, p0_bat_dec=0.55,
            bat_team="IND", bowl_team="AUS", venue_name="Wankhede Stadium",
        )
        self.assertIsNotNone(cal_i1)
        self.assertIn("proj_q15", cal_i1)
        self.assertIn("proj_q85", cal_i1)
        self.assertLessEqual(cal_i1["proj_q15"], cal_i1["proj_score"] + 4)
        self.assertGreaterEqual(cal_i1["proj_q85"], cal_i1["proj_score"] - 4)

        t_ahead = predict_test_inplay_calibrated(
            innings_num=3, curr_bat_is_t1=True, score=220, wickets=3, overs_f=55.0,
            inn1_score=380, inn2_score=240, total_match_overs_elapsed=260.0,
            est_overs_remaining=190.0, p0_t1_dec=0.58, p0_draw_prob=0.14,
        )
        t_late_draw = predict_test_inplay_calibrated(
            innings_num=4, curr_bat_is_t1=False, score=110, wickets=2, overs_f=42.0,
            inn1_score=410, inn2_score=390, inn3_score=310, target=331,
            total_match_overs_elapsed=425.0, est_overs_remaining=25.0, p0_t1_dec=0.50, p0_draw_prob=0.18,
        )
        self.assertIsNotNone(t_ahead)
        self.assertIsNotNone(t_late_draw)
        self.assertAlmostEqual(t_ahead["p_t1_win"] + t_ahead["p_t2_win"] + t_ahead["p_draw"], 1.0, delta=0.01)
        self.assertGreater(t_ahead["p_t1_win"], t_ahead["p_t2_win"])
        self.assertGreater(t_late_draw["p_draw"], 0.60)

    def test_honest_oos_accuracy_report_populated_when_eval_exists(self):
        rep = get_historical_model_accuracy_report()
        self.assertIn("summary", rep)
        self.assertIn("test_match_3way_evaluation", rep)
        if rep["summary"].get("evaluation_dataset_size", 0) > 0:
            self.assertIsNotNone(rep["summary"].get("brier_skill_score_live"))
            self.assertIsNotNone(rep["summary"].get("brier_score_outperformance_pct"))
            self.assertIsNotNone(rep["summary"].get("overall_pre_match_accuracy"))
            self.assertIsNotNone(rep["summary"].get("ece_live"))
            self.assertIsNotNone(rep["test_match_3way_evaluation"].get("ranked_probability_score_rps"))
            self.assertGreaterEqual(len(rep.get("stage_progression_accuracy", [])), 5)
            self.assertEqual(len(rep.get("verified_subsystems", [])), 4)
            self.assertIn("stage3_p0", rep["formats"]["T20I"])


if __name__ == "__main__":
    unittest.main()
