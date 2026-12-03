import json
import unittest

from backend.engine.feature_proxies import (
    FORMAT_CONFIG,
    compute_cricsheet_control_proxies,
)
from backend.engine.live_nlp_calibrator import (
    anchor_gear_3a,
    anchor_gear_3t,
    compute_prior_weight,
    extract_nlp_false_shot_rate,
    modulate_gear_3b_hazard,
)
from backend.engine.live_stream_merger import (
    LiveStreamMerger,
    canonicalize_cricsheet_delivery,
)
from backend.engine.replay_manager import REPLAY_JSON_PATH
from backend.engine.stage4_live import calculate_stage4_live


class TestCricsheetLiveShrinkage(unittest.TestCase):
    def test_zero_train_serve_feature_drift_whiteball_replay(self):
        data = json.loads(REPLAY_JSON_PATH.read_text(encoding="utf-8"))
        inn0 = data["innings"][0]
        raw_balls = []
        merger = LiveStreamMerger("T20I")
        legal = 0
        score = 0
        wkts = 0

        for ov in inn0["overs"][:4]:
            ov_num = int(ov["over"])
            b_ov = 0
            for dl in ov["deliveries"]:
                extras = dl.get("extras") or {}
                is_legal = ("wides" not in extras) and ("noballs" not in extras)
                if is_legal:
                    legal += 1
                    b_ov += 1
                score += int(dl["runs"]["total"])
                wkts += len(dl.get("wickets") or [])
                canon_cs = canonicalize_cricsheet_delivery(
                    dl, fmt="T20I", innings=1, over=ov_num, ball_in_over=max(1, b_ov), total_legal_balls=legal
                )
                raw_balls.append(canon_cs)

                # Feed CricAPI fantasyEnabled=True snapshot + duplicate snapshot
                bbb_row = {**canon_cs, "commentary_text": None}
                payload = {
                    "innings": 1,
                    "score": score,
                    "wickets": wkts,
                    "overs": f"{legal // 6}.{legal % 6}",
                    "fantasyEnabled": True,
                    "bbb": [bbb_row],
                }
                added1 = merger.ingest_poll(payload, [{"innings": 1, "over": ov_num, "ball_in_over": max(1, b_ov), "text": "cracked through cover"}])
                added2 = merger.ingest_poll(payload, [{"innings": 1, "over": ov_num, "ball_in_over": max(1, b_ov), "text": "cracked through cover"}])
                self.assertEqual(len(added1), 1)
                self.assertEqual(len(added2), 0)  # Snapshot deduplication

        p_cs = compute_cricsheet_control_proxies(raw_balls, "T20I")
        p_live = compute_cricsheet_control_proxies(merger.deliveries, "T20I")
        self.assertEqual(p_cs, p_live)

    def test_test_80_over_new_ball_reset_and_scorecard_diff_fallback(self):
        # 480 legal balls (old ball) + 3 new-ball deliveries
        cs_stream = []
        merger = LiveStreamMerger("TEST")
        score = 0
        for lb in range(1, 484):
            ov = (lb - 1) // 6
            b_ov = ((lb - 1) % 6) + 1
            rb = 4 if lb == 479 else 0
            ex_t = "legbyes" if lb == 481 else None
            re_x = 1 if lb == 481 else 0
            score += rb + re_x
            cs_stream.append({
                "fmt": "TEST", "innings": 1, "over": ov, "ball_in_over": b_ov,
                "total_legal_balls": lb, "ball_age_mod_80": (lb % 480) // 6,
                "runs_batter": rb, "runs_extras": re_x, "extra_type": ex_t,
                "is_wicket": False, "wicket_kind": None,
                "bowler_name": "J Bumrah", "batter_name": "K Williamson", "commentary_text": None,
            })
            # Feed via scorecard diff fallback (fantasyEnabled=False)
            comm_txt = "well left outside off" if lb == 482 else ("beaten on the outside edge!" if lb == 483 else None)
            merger.ingest_poll(
                {
                    "innings": 1,
                    "score": score,
                    "wickets": 0,
                    "overs": f"{lb // 6}.{lb % 6}",
                    "fantasyEnabled": False,
                    "extra_type": ex_t,
                    "runs_extras": re_x,
                    "bowler_name": "J Bumrah",
                    "batter_name": "K Williamson",
                },
                ([{"innings": 1, "over": ov, "ball_in_over": b_ov, "text": comm_txt}] if comm_txt else []),
            )

        p_cs = compute_cricsheet_control_proxies(cs_stream, "TEST")
        p_live = compute_cricsheet_control_proxies(merger.deliveries, "TEST")
        self.assertEqual(p_cs, p_live)
        # White-ball distress features zeroed in Test
        self.assertEqual(p_live["active_dot_streak"], 0.0)
        self.assertEqual(p_live["boundary_drought"], 0.0)
        self.assertEqual(p_live["rotation_efficiency_w"], 0.0)
        # Window truncated at ball 480 -> only 3 balls (481, 482, 483) in new-ball window
        self.assertEqual(p_live["window_legal_balls"], 3.0)
        self.assertEqual(merger.deliveries[-1]["ball_age_mod_80"], 0)

        # NLP scorer: ball 482 ("well left") = 0.0, ball 483 ("outside edge") = 1.0 -> avg 0.50
        fs_rate = extract_nlp_false_shot_rate(merger.deliveries, "TEST")
        self.assertEqual(fs_rate, 0.5)

    def test_log_odds_3a_3t_and_3b_hazard_modulation(self):
        # Prior shrinkage keeps P_calibrated close to P0 early and lets live take over later
        w_early = compute_prior_weight(12, "T20I", live_nlp_fs_rate=None)
        w_late = compute_prior_weight(108, "T20I", live_nlp_fs_rate=None)
        self.assertGreater(w_early, w_late)
        p_anc = anchor_gear_3a(0.65, 0.35, balls_bowled=12, fmt="T20I")
        self.assertGreater(p_anc, 0.50)

        # 3-way Test simplex preserved
        p3 = anchor_gear_3t([0.50, 0.35, 0.15], [0.30, 0.55, 0.15], balls_bowled=60, fmt="TEST", live_nlp_fs_rate=0.45)
        self.assertAlmostEqual(sum(p3), 1.0, places=6)

        # 8-class hazard renormalization
        p8 = modulate_gear_3b_hazard([0.35, 0.25, 0.08, 0.02, 0.15, 0.07, 0.03, 0.05], live_nlp_fs_rate=0.50, fmt="T20I")
        self.assertAlmostEqual(sum(p8), 1.0, places=6)
        self.assertGreater(p8[7], 0.05)

    def test_stage4_live_exposes_control_proxies_and_nlp_rate(self):
        dels = [
            {
                "innings": 1, "over": 0, "ball": i, "runs": 0, "runs_batter": 0,
                "batter_runs": 0, "extras_runs": 0, "is_wide": False, "is_noball": False,
                "is_wicket": 0, "bowling_style": "RF", "commentary_text": "beaten on the outside edge",
            }
            for i in range(1, 7)
        ]
        res = calculate_stage4_live(
            match_format="T20I", innings=1, score=18, wickets=1, overs=3, balls=0,
            target=None, innings_1_score=None,
            striker={"id": "s1", "name": "Batter", "balls_faced": 12},
            non_striker={"id": "s2", "name": "Partner"},
            bowler={"id": "b1", "name": "Bowler", "bowling_style": "RF"},
            dugout_players=[], bowlers_list=[],
            team_a="NZ", team_b="IND", team_a_batting=True, p0_pre_match=65.0, previous_p_team_a=65.0,
            live_pitch_type="balanced", deliveries=dels,
        )
        self.assertIn("control_proxies", res)
        self.assertEqual(res["live_nlp_fs_rate"], 1.0)
        self.assertEqual(FORMAT_CONFIG["T20I"]["window"], 18)


if __name__ == "__main__":
    unittest.main()
