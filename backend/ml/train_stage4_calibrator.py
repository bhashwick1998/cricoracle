"""
Trains Stage 4 Live Calibrator (stage4_calibrator_v1.pkl) strictly on pre-cutoff
historical Senior Men's Cricsheet matches for:
- Innings 1 (`early` @20% and `mid_late` multi-horizon across T20I, ODI, TEST)
- Innings 2 Chases (`chase` across T20I & ODI with LiveDewDetector, DLS Chase Par, & Render edges)

Usage:
    python -m backend.ml.train_stage4_calibrator --cutoff-date 2025-01-01
"""

import argparse
import json
import math
import os
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xgboost as xgb
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
from scipy.special import expit, logit as sp_logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.cricsheet_pitch_intelligence import (
    canonicalize_pitch_type,
    normalize_team_code,
    resolve_venue_dossier_context,
)
from backend.engine.live_dew_detector import LiveDewDetector
from backend.engine.live_pitch_classifier import LivePitchClassifier
from backend.engine.render_analytics_bridge import _load_players_cache
from backend.engine.stage3_ground_pitch_model import (
    TEAM_NAME_TO_CODE,
    compute_stage3_dual_first_innings_projections,
    load_stage3_calibrated_priors,
    normalize_venue_key,
)
from backend.engine.stage4_calibrator import (
    CALIBRATOR_PATH,
    CHASE_FEAT_NAMES,
    SCORE_COMPACT_IDX,
    SCORE_FEAT_NAMES,
    TEST_MULTI_FEAT_NAMES,
    _horizon_norm,
    compute_inn1_coupled_win_vector,
    extract_innings1_stage4_features,
    extract_innings2_chase_features,
    extract_test_multi_innings_features,
    invalidate_stage4_calibrator_cache,
)
from backend.ml.evaluate_stage3_scores import SENIOR_TEAMS, resolve_cricsheet_zip_dir

CHECKPOINTS_INN1 = [0.10, 0.20, 0.35, 0.55, 0.70, 0.85, 0.92]
CHECKPOINTS_INN2 = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.90, 0.95]
CHECKPOINTS_TEST_MULTI = [0.15, 0.35, 0.55, 0.75, 0.90]


def _extract_training_rows(
    cutoff_date: str,
    min_date: str = "2012-01-01",
    zip_dir: Optional[str] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    zip_root = resolve_cricsheet_zip_dir(zip_dir)
    priors = load_stage3_calibrated_priors()
    lpc = LivePitchClassifier()
    ds_inn1: Dict[str, List[Dict[str, Any]]] = {}
    ds_inn2: Dict[str, List[Dict[str, Any]]] = {"T20I": [], "ODI": []}
    ds_test_multi: List[Dict[str, Any]] = []

    specs = [
        ("T20I", "t20s_male_json.zip", 20.0),
        ("ODI", "odis_male_json.zip", 50.0),
        ("TEST", "tests_male_json.zip", 100.0),
    ]
    for fmt, zname, std_max_ov in specs:
        render_fmt = "TEST" if fmt == "TEST" else ("ODI" if fmt == "ODI" else "T20")
        p_cache = _load_players_cache(render_fmt)
        rows1: List[Dict[str, Any]] = []
        rows2: List[Dict[str, Any]] = []
        cp1_targets = [(fr, int(round(fr * std_max_ov * 6))) for fr in CHECKPOINTS_INN1]
        cp2_targets = [(fr, int(round(fr * std_max_ov * 6))) for fr in CHECKPOINTS_INN2]

        zpath = zip_root / zname
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath, "r") as z:
            for fn in sorted(z.namelist()):
                if not fn.endswith(".json"):
                    continue
                d = json.loads(z.read(fn))
                info = d.get("info", {})
                teams = info.get("teams", [])
                dt = (info.get("dates") or [""])[0]
                if (
                    info.get("gender") != "male"
                    or len(teams) != 2
                    or not all(t in SENIOR_TEAMS for t in teams)
                    or dt < min_date
                    or dt >= cutoff_date
                ):
                    continue
                innings = d.get("innings", [])
                if not innings:
                    continue
                inn0 = innings[0]
                overs_list = inn0.get("overs", [])
                if not overs_list:
                    continue
                outcome = info.get("outcome", {})
                if outcome.get("result") in ("no result", "abandoned"):
                    continue

                tot_runs1, tot_wkts1 = 0, 0
                for ov in overs_list:
                    for dl in ov.get("deliveries", []):
                        tot_runs1 += int(dl.get("runs", {}).get("total", 0))
                        tot_wkts1 += len(dl.get("wickets", []))
                max_ov1 = overs_list[-1].get("over", 0) + 1
                if fmt == "TEST":
                    if len(innings) < 2 and tot_wkts1 < 10 and not inn0.get("declared"):
                        continue
                else:
                    min_full = 45 if fmt == "ODI" else 18
                    if max_ov1 < min_full and tot_wkts1 < 10:
                        continue

                reg = info.get("registry", {}).get("people", {})
                team_a_name = inn0.get("team") or teams[0]
                team_b_name = teams[1] if team_a_name == teams[0] else teams[0]
                code_a = TEAM_NAME_TO_CODE.get(team_a_name, normalize_team_code(team_a_name))
                code_b = TEAM_NAME_TO_CODE.get(team_b_name, normalize_team_code(team_b_name))
                venue_name = info.get("venue", "") or ""
                city_name = info.get("city", "") or ""
                vkey = normalize_venue_key(venue_name)
                toss = info.get("toss", {})
                toss_win_code = TEAM_NAME_TO_CODE.get(toss.get("winner") or team_a_name, normalize_team_code(toss.get("winner") or team_a_name))
                toss_dec = toss.get("decision") or "bat"
                winner_name = outcome.get("winner")
                bat1_won = None if (outcome.get("result") in ("draw", "tie") or not winner_name) else (1 if winner_name == team_a_name else 0)

                def _build_xi(t_name: str, t_code: str) -> List[Dict[str, Any]]:
                    out = []
                    for idx, pn in enumerate(info.get("players", {}).get(t_name, [])[:11]):
                        cid = reg.get(pn, "")
                        r_rec = p_cache.get(cid, {})
                        out.append({
                            "id": cid or pn.lower().replace(" ", "_"),
                            "cricsheet_id": cid,
                            "render_id": cid,
                            "name": pn,
                            "country": t_name,
                            "team_id": t_code,
                            "batting_order": idx + 1,
                            "is_confirmed_xi": 1,
                            "role": str(r_rec.get("player_role") or ("top_order_batter" if idx < 5 else "all_rounder")),
                            "bowling_style": r_rec.get("bowling_style") or "RF",
                            "batting_hand": "left" if "left" in str(r_rec.get("batting_style") or "").lower() else "right",
                        })
                    return out

                xi_a = _build_xi(team_a_name, code_a)
                xi_b = _build_xi(team_b_name, code_b)

                dual = compute_stage3_dual_first_innings_projections(
                    fmt=fmt,
                    team_a_id=code_a,
                    team_b_id=code_b,
                    xi_a=xi_a,
                    xi_b=xi_b,
                    venue_name=venue_name,
                    city=city_name,
                    toss_winner_id=toss_win_code,
                    toss_decision=toss_dec,
                    match_date=dt,
                    priors=priors,
                )
                s3_par_a = float(dual["if_team_a_bats_first"]["projected_score"])
                s3_par_b = float(dual["if_team_b_bats_first"]["projected_score"])
                p0_a = float(dual.get("p0_team_a", 50.0))
                p0_b = float(dual.get("p0_team_b", 50.0))
                p0_dec = max(0.02, min(0.98, p0_a / max(1.0, p0_a + p0_b)))
                v_ctx = resolve_venue_dossier_context(venue_name or vkey, fmt)
                v_meta = priors.get(fmt, {}).get("venues", {}).get(vkey, {})
                hist_par = float(v_meta.get("mean") or priors.get(fmt, {}).get("overall_mean") or s3_par_a)
                is_dn_flag = (fmt != "TEST")
                dew_base = float(v_ctx.get("dew_factor") or 0.25)

                # Replay Innings 1
                score, wkts, legal_balls = 0, 0, 0
                out_players = set()
                delivs_all: List[Dict[str, Any]] = []
                last_striker, last_ns, last_bowler = "", "", ""
                cp_idx = 0
                inn1_wides, inn1_nb, spin1_runs, spin1_balls = 0, 0, 0, 0

                for ov in overs_list:
                    ov_i = int(ov.get("over", 0))
                    lin_ov = 0
                    for dl in ov.get("deliveries", []):
                        et = dl.get("extras", {})
                        r_tot = int(dl.get("runs", {}).get("total", 0))
                        r_bat = int(dl.get("runs", {}).get("batter", 0))
                        is_w = "wides" in et
                        is_nb = "noballs" in et
                        is_legal = (not is_w and not is_nb)
                        score += r_tot
                        if is_w:
                            inn1_wides += 1
                        if is_nb:
                            inn1_nb += 1
                        if is_legal:
                            legal_balls += 1
                            lin_ov += 1
                        for w_obj in dl.get("wickets", []):
                            wkts += 1
                            out_players.add(w_obj.get("player_out") or dl.get("batter", ""))
                        last_striker = dl.get("batter", "")
                        last_ns = dl.get("non_striker", "")
                        last_bowler = dl.get("bowler", "")
                        bstyle = str(p_cache.get(reg.get(last_bowler, ""), {}).get("bowling_style") or "")
                        if any(k in bstyle.lower() for k in ("spin", "orth", "break", "chinaman", "slow")):
                            spin1_runs += r_tot
                            if is_legal:
                                spin1_balls += 1
                        delivs_all.append({
                            "innings": 1,
                            "over": ov_i,
                            "ball": max(1, lin_ov),
                            "runs": r_tot,
                            "runs_batter": r_bat,
                            "batter_runs": r_bat,
                            "extras_runs": int(dl.get("runs", {}).get("extras", 0)),
                            "bowler": last_bowler,
                            "batter": last_striker,
                            "is_wicket": len(dl.get("wickets", [])) > 0,
                            "is_wide": is_w,
                            "is_noball": is_nb,
                            "bowler_style": bstyle,
                            "commentary": "",
                        })
                        while cp_idx < len(cp1_targets) and legal_balls >= cp1_targets[cp_idx][1]:
                            frac, _ = cp1_targets[cp_idx]
                            cp_idx += 1
                            if wkts >= 10:
                                continue
                            overs_f = legal_balls / 6.0
                            lpe = lpc.classify_live_pitch(
                                venue_id=vkey,
                                match_format=fmt,
                                current_overs=int(legal_balls // 6),
                                current_balls=int(legal_balls % 6),
                                current_score=score,
                                current_wickets=wkts,
                                deliveries=delivs_all[-36:],
                                match_day=1 + int(overs_f // 90.0),
                            )
                            live_pitch = canonicalize_pitch_type(lpe.get("classified_pitch_type", "balanced"))
                            p_probs = lpe.get("probabilities", {})

                            st_obj = next((p for p in xi_a if p["name"] == last_striker), {"name": last_striker})
                            ns_obj = next((p for p in xi_a if p["name"] == last_ns), {"name": last_ns})
                            bw_obj = next((p for p in xi_b if p["name"] == last_bowler), {"name": last_bowler})
                            dugout = [p for p in xi_a if p["name"] not in out_players and p["name"] not in (last_striker, last_ns)]
                            bowlers = [p for p in xi_b if "bowl" in str(p.get("role", "")).lower() or "all" in str(p.get("role", "")).lower()][:5] or xi_b[6:]

                            feat_raw = extract_innings1_stage4_features(
                                fmt=fmt,
                                score=score,
                                wickets=wkts,
                                overs_f=overs_f,
                                p0_bat_dec=p0_dec,
                                bat_team=code_a,
                                bowl_team=code_b,
                                venue_name=venue_name,
                                hist_venue_par=hist_par,
                                live_pitch_type=live_pitch,
                                pitch_probs=p_probs,
                                striker=st_obj,
                                non_striker=ns_obj,
                                bowler=bw_obj,
                                dugout_players=dugout,
                                bowlers_list=bowlers,
                                dew_factor=dew_base,
                                is_day_night=is_dn_flag,
                                deliveries=delivs_all,
                                s3_par_bat=s3_par_a,
                                s3_par_opp=s3_par_b,
                                s3_hist_par=hist_par,
                                era_offset=0.0,
                            )
                            rows1.append({
                                "match_id": fn,
                                "date": dt,
                                "date_yr": float(dt[:4]) + (float(dt[5:7]) - 1.0) / 12.0 if len(dt) >= 7 else 2022.0,
                                "cp_frac": frac,
                                "overs_f": overs_f,
                                "bat_team": code_a,
                                "bowl_team": code_b,
                                "venue": venue_name,
                                "pitch": live_pitch,
                                "p0_a": p0_a,
                                "winner_code": TEAM_NAME_TO_CODE.get(winner_name, normalize_team_code(winner_name)) if winner_name else None,
                                "actual_1st_score": float(tot_runs1),
                                "actual_rem_runs": float(tot_runs1 - score),
                                "actual_bat1_won": bat1_won,
                                "feats": feat_raw,
                            })

                # Replay Innings 2 Chases (Limited Overs T20I & ODI)
                if fmt in ("T20I", "ODI") and len(innings) >= 2 and winner_name and outcome.get("result") != "tie":
                    inn1 = innings[1]
                    tgt_obj = inn1.get("target", {})
                    tgt_ov = float(tgt_obj.get("overs") or std_max_ov)
                    if tgt_ov >= 0.85 * std_max_ov:
                        target = float(tgt_obj.get("runs") or (tot_runs1 + 1))
                        team_bat2 = inn1.get("team") or team_b_name
                        code_bat2 = TEAM_NAME_TO_CODE.get(team_bat2, normalize_team_code(team_bat2))
                        xi_chase = xi_b if code_bat2 == code_b else xi_a
                        xi_def = xi_a if code_bat2 == code_b else xi_b
                        code_def = code_a if code_bat2 == code_b else code_b
                        s3_par_chase = s3_par_b if code_bat2 == code_b else s3_par_a
                        p0_chase_dec = (1.0 - p0_dec) if code_bat2 == code_b else p0_dec
                        chaser_won = 1 if winner_name == team_bat2 else 0
                        inn1_sum = {
                            "runs": tot_runs1,
                            "overs": max(1.0, legal_balls / 6.0),
                            "wides": inn1_wides,
                            "no_balls": inn1_nb,
                            "spin_rpo": (spin1_runs / max(1.0, spin1_balls / 6.0)) if spin1_balls >= 6 else (7.4 if fmt == "T20I" else 4.8),
                        }

                        c_sc, c_wk, c_lb = 0, 0, 0
                        c_out = set()
                        cp2_idx = 0
                        c_st, c_ns, c_bw = "", "", ""
                        for ov in inn1.get("overs", []):
                            ov_i = int(ov.get("over", 0))
                            lin_ov = 0
                            for dl in ov.get("deliveries", []):
                                et = dl.get("extras", {})
                                r_tot = int(dl.get("runs", {}).get("total", 0))
                                r_bat = int(dl.get("runs", {}).get("batter", 0))
                                is_w = "wides" in et
                                is_nb = "noballs" in et
                                is_legal = (not is_w and not is_nb)
                                c_sc += r_tot
                                if is_legal:
                                    c_lb += 1
                                    lin_ov += 1
                                for w_obj in dl.get("wickets", []):
                                    c_wk += 1
                                    c_out.add(w_obj.get("player_out") or dl.get("batter", ""))
                                c_st = dl.get("batter", "")
                                c_ns = dl.get("non_striker", "")
                                c_bw = dl.get("bowler", "")
                                bstyle = str(p_cache.get(reg.get(c_bw, ""), {}).get("bowling_style") or "")
                                delivs_all.append({
                                    "innings": 2,
                                    "over": ov_i,
                                    "ball": max(1, lin_ov),
                                    "runs": r_tot,
                                    "runs_batter": r_bat,
                                    "batter_runs": r_bat,
                                    "extras_runs": int(dl.get("runs", {}).get("extras", 0)),
                                    "bowler": c_bw,
                                    "batter": c_st,
                                    "is_wicket": len(dl.get("wickets", [])) > 0,
                                    "is_wide": is_w,
                                    "is_noball": is_nb,
                                    "bowler_style": bstyle,
                                    "commentary": "",
                                })
                                while cp2_idx < len(cp2_targets) and c_lb >= cp2_targets[cp2_idx][1]:
                                    frac2, _ = cp2_targets[cp2_idx]
                                    cp2_idx += 1
                                    if c_wk >= 10 or c_sc >= target:
                                        continue
                                    ov_f2 = c_lb / 6.0
                                    lpe2 = lpc.classify_live_pitch(
                                        venue_id=vkey, match_format=fmt,
                                        current_overs=int(c_lb // 6), current_balls=int(c_lb % 6),
                                        current_score=c_sc, current_wickets=c_wk,
                                        deliveries=delivs_all[-36:], match_day=1,
                                    )
                                    live_p2 = canonicalize_pitch_type(lpe2.get("classified_pitch_type", "balanced"))
                                    pp2 = lpe2.get("probabilities", {})
                                    inn2_dels = [x for x in delivs_all if x["innings"] == 2]
                                    dew_eval = LiveDewDetector.detect_live_dew(
                                        venue_id=venue_name or vkey,
                                        is_day_night=True,
                                        match_format=fmt,
                                        innings=2,
                                        current_overs=ov_f2,
                                        deliveries=inn2_dels,
                                        inn_1_summary=inn1_sum,
                                    )
                                    st_o = next((p for p in xi_chase if p["name"] == c_st), {"name": c_st})
                                    ns_o = next((p for p in xi_chase if p["name"] == c_ns), {"name": c_ns})
                                    bw_o = next((p for p in xi_def if p["name"] == c_bw), {"name": c_bw})
                                    dug = [p for p in xi_chase if p["name"] not in c_out and p["name"] not in (c_st, c_ns)]
                                    bws = [p for p in xi_def if "bowl" in str(p.get("role", "")).lower() or "all" in str(p.get("role", "")).lower()][:5] or xi_def[6:]
                                    ch_feat = extract_innings2_chase_features(
                                        fmt=fmt,
                                        score=c_sc,
                                        wickets=c_wk,
                                        overs_f=ov_f2,
                                        target=target,
                                        inn1_score=tot_runs1,
                                        p0_chase_dec=p0_chase_dec,
                                        chase_team=code_bat2,
                                        defend_team=code_def,
                                        venue_name=venue_name,
                                        live_pitch_type=live_p2,
                                        pitch_probs=pp2,
                                        striker=st_o,
                                        non_striker=ns_o,
                                        bowler=bw_o,
                                        dugout_players=dug,
                                        bowlers_list=bws,
                                        is_day_night=True,
                                        dew_factor=float(dew_eval.get("dew_factor_calibrated") or dew_base),
                                        dew_intelligence=dew_eval,
                                        deliveries=inn2_dels,
                                        scheduled_overs=std_max_ov,
                                        s3_par_chase=s3_par_chase,
                                    )
                                    rows2.append({
                                        "date": dt,
                                        "date_yr": float(dt[:4]) + (float(dt[5:7]) - 1.0) / 12.0 if len(dt) >= 7 else 2022.0,
                                        "cp_frac": frac2,
                                        "chaser_won": chaser_won,
                                        "feats": ch_feat,
                                    })

                # Replay Test Innings 2, 3, 4 checkpoints for calibrated 3-way [Bat1, Bat2, Draw] model
                if fmt == "TEST" and outcome.get("result") not in ("no result", "abandoned", "tie"):
                    if outcome.get("result") == "draw":
                        y_test_cls = 2
                    elif winner_name == team_a_name:
                        y_test_cls = 0
                    elif winner_name == team_b_name:
                        y_test_cls = 1
                    else:
                        y_test_cls = -1
                    if y_test_cls >= 0:
                        cum_legal_balls = legal_balls
                        inn_scores_done = [tot_runs1, 0, 0, 0]
                        p0_draw_0 = float(dual.get("p0_draw", 14.0)) / 100.0
                        date_yr_t = float(dt[:4]) + (float(dt[5:7]) - 1.0) / 12.0 if len(dt) >= 7 else 2022.0
                        for t_idx in range(1, min(4, len(innings))):
                            inn_t = innings[t_idx]
                            ovs_t = inn_t.get("overs", [])
                            if not ovs_t:
                                continue
                            inn_legal_tot = sum(
                                1 for _ov in ovs_t for _dl in _ov.get("deliveries", [])
                                if "wides" not in _dl.get("extras", {}) and "noballs" not in _dl.get("extras", {})
                            )
                            if inn_legal_tot < 24:
                                continue
                            cp_t = [max(12, int(round(fr * inn_legal_tot))) for fr in CHECKPOINTS_TEST_MULTI]
                            t_sc, t_wk, t_lb, cp_ti = 0, 0, 0, 0
                            t_bat_team = inn_t.get("team") or (team_b_name if t_idx == 1 else team_a_name)
                            curr_is_t1 = (t_bat_team == team_a_name)
                            tgt_t = float(inn_t.get("target", {}).get("runs") or 0.0)
                            for _ov in ovs_t:
                                for _dl in _ov.get("deliveries", []):
                                    et_t = _dl.get("extras", {})
                                    t_sc += int(_dl.get("runs", {}).get("total", 0))
                                    if "wides" not in et_t and "noballs" not in et_t:
                                        t_lb += 1
                                        cum_legal_balls += 1
                                    t_wk += len(_dl.get("wickets", []))
                                    while cp_ti < len(cp_t) and t_lb >= cp_t[cp_ti]:
                                        cp_ti += 1
                                        if t_wk >= 10:
                                            continue
                                        tot_ov_m = cum_legal_balls / 6.0
                                        ov_t_f = t_lb / 6.0
                                        est_rem = max(5.0, 450.0 - tot_ov_m)
                                        lpe_t = lpc.classify_live_pitch(
                                            venue_id=vkey, match_format="TEST",
                                            current_overs=int(t_lb // 6), current_balls=int(t_lb % 6),
                                            current_score=t_sc, current_wickets=t_wk,
                                            deliveries=delivs_all[-24:], match_day=min(5, 1 + int(tot_ov_m // 90.0)),
                                        )
                                        t_feat = extract_test_multi_innings_features(
                                            innings_num=t_idx + 1,
                                            curr_bat_is_t1=curr_is_t1,
                                            score=float(t_sc),
                                            wickets=int(t_wk),
                                            overs_f=ov_t_f,
                                            inn1_score=float(inn_scores_done[0]),
                                            inn2_score=float(inn_scores_done[1]),
                                            inn3_score=float(inn_scores_done[2]),
                                            target=tgt_t,
                                            total_match_overs_elapsed=tot_ov_m,
                                            est_overs_remaining=est_rem,
                                            p0_t1_dec=p0_dec,
                                            p0_draw_prob=p0_draw_0,
                                            live_pitch_type=canonicalize_pitch_type(lpe_t.get("classified_pitch_type", "balanced")),
                                            pitch_probs=lpe_t.get("probabilities", {}),
                                        )
                                        ds_test_multi.append({
                                            "date": dt,
                                            "date_yr": date_yr_t,
                                            "innings": t_idx + 1,
                                            "y_class": y_test_cls,
                                            "feats": t_feat,
                                        })
                            inn_scores_done[t_idx] = t_sc

        rows1.sort(key=lambda r: (r["date"], r["cp_frac"]))
        ds_inn1[fmt] = rows1
        if fmt in ds_inn2:
            rows2.sort(key=lambda r: (r["date"], r["cp_frac"]))
            ds_inn2[fmt] = rows2
        print(f"Prepared pre-{cutoff_date} {fmt}: Inn1={len(rows1)}, Inn2={len(rows2)}", flush=True)
    ds_test_multi.sort(key=lambda r: (r["date"], r["innings"]))
    print(f"Prepared pre-{cutoff_date} TEST Innings 2-4 multi-way checkpoints: {len(ds_test_multi)}", flush=True)
    return ds_inn1, ds_inn2, ds_test_multi


def _recency_weights(rows: List[Dict[str, Any]], tau_years: float) -> np.ndarray:
    if tau_years >= 99.0 or not rows:
        return np.ones(len(rows), dtype=float)
    max_yr = max(r["date_yr"] for r in rows)
    return np.array([math.exp(-(max_yr - r["date_yr"]) / tau_years) for r in rows], dtype=float)


def _augment_telem_dropout(rows: List[Dict[str, Any]], fmt: str) -> List[Dict[str, Any]]:
    """Duplicates every 4th row cleanly without ball telemetry so scorecard-only inference stays calibrated."""
    def_dot = 0.38 if fmt == "T20I" else (0.50 if fmt == "ODI" else 0.72)
    def_bdry = 0.16 if fmt == "T20I" else (0.10 if fmt == "ODI" else 0.05)
    out = list(rows)
    for idx, r in enumerate(rows):
        if idx % 4 != 0:
            continue
        fd = dict(r["feats"])
        if "has_ball_telem" in fd:
            fd["has_ball_telem"] = 0.0
            fd["recent_3ov_rpo"] = fd["crr"]
            fd["rec3_minus_crr"] = 0.0
            fd["dot_pct"] = def_dot
            fd["bdry_pct"] = def_bdry
        else:
            fd["recent_3ov_rpo"] = fd["crr"]
            fd["rec3_minus_rrr"] = fd["crr"] - fd["rrr"]
            fd["dot_pct"] = def_dot
            fd["bdry_pct"] = def_bdry
            fd["dew_tele"] = 0.0
            fd["extras_spike"] = 1.0
            fd["spin_rpo_delta"] = 0.0
        out.append({**r, "feats": fd})
    return out


def _export_imputer(imp: Any) -> Dict[str, Any]:
    return {"kind": "imputer", "medians": imp.statistics_.astype(float).tolist()}


def _export_scaler(sc: Any) -> Dict[str, Any]:
    return {"kind": "scaler", "mean": sc.mean_.astype(float).tolist(), "scale": sc.scale_.astype(float).tolist()}


def _export_linear(mdl: Any) -> Dict[str, Any]:
    return {"kind": "linear", "coef": np.asarray(mdl.coef_, dtype=float).tolist(), "intercept": float(mdl.intercept_)}


def _export_logreg(mdl: Any) -> Dict[str, Any]:
    return {"kind": "logreg", "coef": np.asarray(mdl.coef_[0], dtype=float).tolist(), "intercept": float(mdl.intercept_[0])}


def _export_xgb(mdl: Any, kind: str) -> Dict[str, Any]:
    return {"kind": kind, "raw": bytes(mdl.get_booster().save_raw("json"))}


def _export_lgb(mdl: Any, kind: str) -> Dict[str, Any]:
    return {"kind": kind, "model_str": mdl.booster_.model_to_string()}


def _export_mc_logreg(mdl: Any) -> Dict[str, Any]:
    return {
        "kind": "mc_logreg",
        "coef": np.asarray(mdl.coef_, dtype=float).tolist(),
        "intercept": np.asarray(mdl.intercept_, dtype=float).tolist(),
    }


def _fit_stacker_and_iso(
    p_lr_va: np.ndarray,
    p_xgb_va: np.ndarray,
    p_lgb_va: np.ndarray,
    p0_lo_va: np.ndarray,
    y_va: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float], float]:
    """
    Fits an L2-regularized non-negative OOF logistic meta-stacker over [LR, XGB, LGB, P0]
    plus portable monotone Isotonic Calibration knots (x, y) for np.interp runtime evaluation.
    """
    from scipy.optimize import minimize

    Z = np.column_stack([
        sp_logit(np.clip(p_lr_va, 0.01, 0.99)),
        sp_logit(np.clip(p_xgb_va, 0.01, 0.99)),
        sp_logit(np.clip(p_lgb_va, 0.01, 0.99)),
        np.clip(p0_lo_va, -3.5, 3.5),
    ])

    def _obj(theta: np.ndarray) -> float:
        w = theta[:4]
        b = theta[4]
        p = np.clip(expit(Z @ w + b), 1e-5, 1.0 - 1e-5)
        nll = float(-np.mean(y_va * np.log(p) + (1.0 - y_va) * np.log(1.0 - p)))
        reg = 0.015 * float(np.sum((w - np.array([0.35, 0.30, 0.25, 0.10])) ** 2)) + 0.02 * (b ** 2)
        return nll + reg

    opt = minimize(
        _obj,
        x0=np.array([0.35, 0.30, 0.25, 0.10, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.05, 0.70), (0.05, 0.70), (0.05, 0.70), (0.02, 0.45), (-0.45, 0.45)],
    )
    th = opt.x
    p_stack = np.clip(expit(Z @ th[:4] + th[4]), 0.01, 0.99)
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(p_stack, y_va)
    xs = np.asarray(iso.X_thresholds_, dtype=float)
    ys = np.asarray(iso.y_thresholds_, dtype=float)
    if len(xs) > 40:
        pick = np.linspace(0, len(xs) - 1, 40, dtype=int)
        xs, ys = xs[pick], ys[pick]

    p_final = np.clip(0.80 * p_stack + 0.20 * np.interp(p_stack, xs, ys), 0.01, 0.99)
    val_ll = float(log_loss(y_va, p_final))
    stack_mdl = {"kind": "logreg", "coef": [round(float(v), 5) for v in th[:4]], "intercept": round(float(th[4]), 5)}
    iso_mdl = {"kind": "iso_knots", "x": [round(float(v), 5) for v in xs], "y": [round(float(v), 5) for v in ys]}
    w_sum = max(1e-6, float(np.sum(th[:4])))
    w_dict = {
        "lr": round(float(th[0] / w_sum), 4),
        "xgb": round(float(th[1] / w_sum), 4),
        "lgb": round(float(th[2] / w_sum), 4),
        "p0": round(float(th[3] / w_sum), 4),
    }
    return stack_mdl, iso_mdl, w_dict, val_ll


def _fit_inn1_expert(
    fmt: str,
    rows: List[Dict[str, Any]],
    era_offset: float,
    multi_horizon: bool,
) -> Dict[str, Any]:
    rows_adj = []
    for r in rows:
        f_d = dict(r["feats"])
        if era_offset != 0.0:
            f_d["era_par"] = f_d["s3_par_bat"] + era_offset
            used_pct = max(0.06, 1.0 - f_d["dls_rem_pct"])
            f_d["sc_above_dls_used"] = f_d["score"] - f_d["era_par"] * used_pct
        rows_adj.append({**r, "feats": f_d})

    fold_fracs = [(0.60, 0.72), (0.72, 0.84), (0.84, 1.00)]

    def _fit_rem_stats(sub_rows, tau_w: float = 6.0):
        sw_loc = _recency_weights(sub_rows, tau_w)
        if multi_horizon:
            tbl = {}
            for fr in CHECKPOINTS_INN1:
                num = {w: 0.0 for w in range(10)}
                den = {w: 0.0 for w in range(10)}
                tot_num, tot_den = 0.0, 0.0
                for r, wt in zip(sub_rows, sw_loc):
                    if abs(r["cp_frac"] - fr) < 0.03:
                        w = int(max(0, min(9, round(r["feats"]["wickets"]))))
                        rem = r["actual_rem_runs"] / max(50.0, r["feats"]["era_par"])
                        num[w] += wt * rem
                        den[w] += wt
                        tot_num += wt * rem
                        tot_den += wt
                m_all = (tot_num / tot_den) if tot_den > 0 else 0.5
                tbl[fr] = {w: (num[w] + 10.0 * max(0.06, m_all * (1.0 - 0.08 * w))) / (den[w] + 10.0) for w in range(10)}
            return tbl
        num = {w: 0.0 for w in range(10)}
        den = {w: 0.0 for w in range(10)}
        tot_num, tot_den = 0.0, 0.0
        for r, wt in zip(sub_rows, sw_loc):
            w = int(max(0, min(9, round(r["feats"]["wickets"]))))
            rem = r["actual_rem_runs"] / max(50.0, r["feats"]["era_par"])
            num[w] += wt * rem
            den[w] += wt
            tot_num += wt * rem
            tot_den += wt
        m_all = (tot_num / tot_den) if tot_den > 0 else 0.5
        return {w: (num[w] + 10.0 * max(0.08, m_all * (1.0 - 0.08 * w))) / (den[w] + 10.0) for w in range(10)}

    def _apply_anc(rlist, tbl):
        out = []
        for r in rlist:
            w = int(max(0, min(9, round(r["feats"]["wickets"]))))
            frac = tbl[min(CHECKPOINTS_INN1, key=lambda fr: abs(fr - r["cp_frac"]))][w] if multi_horizon else tbl[w]
            out.append(r["feats"]["score"] + r["feats"]["era_par"] * frac)
        return np.array(out, dtype=float)

    n_tot = len(rows_adj)
    fold_cache = []
    for f_s, f_e in fold_fracs:
        i_s, i_e = int(n_tot * f_s), int(n_tot * f_e)
        tr_v = _augment_telem_dropout(rows_adj[:i_s], fmt)
        va_v = rows_adj[i_s:i_e]
        if len(tr_v) < 60 or len(va_v) < 12:
            continue
        X_tv = np.array([[float(r["feats"][n]) for n in SCORE_FEAT_NAMES] for r in tr_v], dtype=float)
        X_vv = np.array([[float(r["feats"][n]) for n in SCORE_FEAT_NAMES] for r in va_v], dtype=float)
        y_tv = np.array([r["actual_1st_score"] for r in tr_v], dtype=float)
        y_vv = np.array([r["actual_1st_score"] for r in va_v], dtype=float)
        sc_vv = np.array([r["feats"]["score"] for r in va_v], dtype=float)
        imp_v = SimpleImputer(strategy="median")
        Xf_tv = imp_v.fit_transform(X_tv)
        Xf_vv = imp_v.transform(X_vv)
        sc_v = StandardScaler()
        Xs_tv = sc_v.fit_transform(Xf_tv[:, SCORE_COMPACT_IDX])
        Xs_vv = sc_v.transform(Xf_vv[:, SCORE_COMPACT_IDX])
        fold_cache.append((tr_v, va_v, Xf_tv, Xf_vv, Xs_tv, Xs_vv, y_tv, y_vv, sc_vv))

    best_cfg, best_mae = (4.0, 140.0), 9999.0
    for tau in (2.5, 4.0, 6.0, 9.0, 15.0):
        for alpha in (50.0, 140.0, 300.0, 600.0):
            fold_maes = []
            for tr_v, va_v, _, _, Xs_tv, Xs_vv, y_tv, y_vv, sc_vv in fold_cache:
                tbl_v = _fit_rem_stats(tr_v, tau)
                anc_tv = _apply_anc(tr_v, tbl_v)
                anc_vv = _apply_anc(va_v, tbl_v)
                sw_v = _recency_weights(tr_v, tau)
                r_v = Ridge(alpha=alpha).fit(Xs_tv, y_tv - anc_tv, sample_weight=sw_v)
                pv = np.maximum(sc_vv, anc_vv + r_v.predict(Xs_vv))
                fold_maes.append(float(np.mean(np.abs(pv - y_vv))))
            mean_mae = float(np.mean(fold_maes)) if fold_maes else 9999.0
            if mean_mae < best_mae:
                best_mae, best_cfg = mean_mae, (tau, alpha)
    b_tau, b_alpha = best_cfg

    candidates = [
        {"huber": 0.35, "ridge": 0.25, "xgb": 0.20, "et": 0.20},
        {"huber": 0.45, "ridge": 0.25, "xgb": 0.15, "et": 0.15},
        {"huber": 0.25, "ridge": 0.20, "xgb": 0.25, "et": 0.30},
        {"huber": 0.55, "ridge": 0.30, "xgb": 0.15, "et": 0.00},
        {"huber": 0.60, "ridge": 0.40, "xgb": 0.00, "et": 0.00},
    ]
    oof_preds: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(candidates))}
    oof_y, oof_norms = [], []
    for tr_v, va_v, Xf_tv, Xf_vv, Xs_tv, Xs_vv, y_tv, y_vv, sc_vv in fold_cache:
        tbl_v = _fit_rem_stats(tr_v, b_tau)
        anc_tv = _apply_anc(tr_v, tbl_v)
        anc_vv = _apply_anc(va_v, tbl_v)
        sw_v = _recency_weights(tr_v, b_tau)
        y_res_v = y_tv - anc_tv

        h_v = HuberRegressor(alpha=b_alpha * 0.12, epsilon=1.45, max_iter=600).fit(Xs_tv, y_res_v, sample_weight=sw_v)
        r_v = Ridge(alpha=b_alpha).fit(Xs_tv, y_res_v, sample_weight=sw_v)
        x_v = xgb.XGBRegressor(
            n_estimators=120, learning_rate=0.025, max_depth=2, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=4.0, reg_lambda=20.0, random_state=42, n_jobs=1
        ).fit(Xf_tv, y_res_v, sample_weight=sw_v)
        if lgb is not None:
            et_v = lgb.LGBMRegressor(
                n_estimators=140, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=max(18, len(tr_v) // 35), subsample=0.8, colsample_bytree=0.75,
                reg_alpha=5.0, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1
            ).fit(Xf_tv, y_res_v, sample_weight=sw_v)
            pv_e = np.maximum(sc_vv, anc_vv + et_v.predict(Xf_vv))
        else:
            et_v = ExtraTreesRegressor(
                n_estimators=150, max_depth=5, min_samples_leaf=max(12, len(tr_v) // 35),
                max_features=0.65, random_state=42, n_jobs=1
            ).fit(Xf_tv, y_res_v, sample_weight=sw_v)
            pv_e = np.maximum(sc_vv, anc_vv + et_v.predict(Xf_vv))

        pv_h = np.maximum(sc_vv, anc_vv + h_v.predict(Xs_vv))
        pv_r = np.maximum(sc_vv, anc_vv + r_v.predict(Xs_vv))
        pv_x = np.maximum(sc_vv, anc_vv + x_v.predict(Xf_vv))
        for ci, w_cand in enumerate(candidates):
            oof_preds[ci].append(w_cand["huber"] * pv_h + w_cand["ridge"] * pv_r + w_cand["xgb"] * pv_x + w_cand["et"] * pv_e)
        oof_y.append(y_vv)
        oof_norms.append(np.array([_horizon_norm(r["feats"]["prog"], r["feats"]["wickets_left"]) for r in va_v], dtype=float))

    oof_y_all = np.concatenate(oof_y)
    oof_norms_all = np.concatenate(oof_norms)
    best_sw, best_bm, best_oof_p = candidates[0], 9999.0, None
    for ci, w_cand in enumerate(candidates):
        p_all = np.concatenate(oof_preds[ci])
        m_c = float(np.mean(np.abs(p_all - oof_y_all)))
        if m_c < best_bm:
            best_bm, best_sw, best_oof_p = m_c, w_cand, p_all

    # Out-of-fold split-conformal calibration targeting >= 90% OOS interval coverage
    scaled_err_v = (oof_y_all - best_oof_p) / oof_norms_all
    q_tail = 0.025 if fmt == "TEST" else 0.032
    conf_q90_norm = (float(np.quantile(scaled_err_v, q_tail)), float(np.quantile(scaled_err_v, 1.0 - q_tail)))

    # Final Score refit on full pre-cutoff train (with dropout copy cleanly included)
    full_aug = _augment_telem_dropout(rows_adj, fmt)
    X_full = np.array([[float(r["feats"][n]) for n in SCORE_FEAT_NAMES] for r in full_aug], dtype=float)
    y_full = np.array([r["actual_1st_score"] for r in full_aug], dtype=float)
    tbl_full = _fit_rem_stats(full_aug, b_tau)
    anc_full = _apply_anc(full_aug, tbl_full)
    y_res_full = y_full - anc_full
    sw_full = _recency_weights(full_aug, b_tau)

    imp_full = SimpleImputer(strategy="median")
    Xf_full = imp_full.fit_transform(X_full)
    sc_compact = StandardScaler()
    Xc_full = sc_compact.fit_transform(Xf_full[:, SCORE_COMPACT_IDX])

    huber_f = HuberRegressor(alpha=b_alpha * 0.12, epsilon=1.45, max_iter=600).fit(Xc_full, y_res_full, sample_weight=sw_full)
    ridge_f = Ridge(alpha=b_alpha).fit(Xc_full, y_res_full, sample_weight=sw_full)
    xgb_reg = xgb.XGBRegressor(
        n_estimators=130, learning_rate=0.025, max_depth=2, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=4.0, reg_lambda=20.0, random_state=42, n_jobs=1
    ).fit(Xf_full, y_res_full, sample_weight=sw_full)
    if lgb is not None:
        et_reg = lgb.LGBMRegressor(
            n_estimators=140, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=max(18, len(full_aug) // 35), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=5.0, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1
        ).fit(Xf_full, y_res_full, sample_weight=sw_full)
        et_portable = _export_lgb(et_reg, "lgb_reg")
        q15_lgb = lgb.LGBMRegressor(
            objective="quantile", alpha=0.15, n_estimators=130, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=max(18, len(full_aug) // 35), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=4.0, reg_lambda=20.0, random_state=42, verbosity=-1, n_jobs=1
        ).fit(Xf_full, y_res_full, sample_weight=sw_full)
        q85_lgb = lgb.LGBMRegressor(
            objective="quantile", alpha=0.85, n_estimators=130, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=max(18, len(full_aug) // 35), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=4.0, reg_lambda=20.0, random_state=42, verbosity=-1, n_jobs=1
        ).fit(Xf_full, y_res_full, sample_weight=sw_full)
        q15_portable = _export_lgb(q15_lgb, "lgb_reg")
        q85_portable = _export_lgb(q85_lgb, "lgb_reg")
    else:
        et_reg = ExtraTreesRegressor(
            n_estimators=160, max_depth=5, min_samples_leaf=max(12, len(full_aug) // 35),
            max_features=0.65, random_state=42, n_jobs=1
        ).fit(Xf_full, y_res_full, sample_weight=sw_full)
        et_portable = et_reg
        q15_lgb, q85_lgb = None, None
        q15_portable, q85_portable = None, None

    # ---------- Win Probability (Distributional Coupled Quantiles + OOF Stacking + Isotonic) ----------
    def _build_win_x(rlist):
        Xd_imp = imp_full.transform(np.array([[float(r["feats"][n]) for n in SCORE_FEAT_NAMES] for r in rlist], dtype=float))
        Xd_sc = sc_compact.transform(Xd_imp[:, SCORE_COMPACT_IDX])
        anc_d = _apply_anc(rlist, tbl_full)
        proj_d = np.maximum(
            [r["feats"]["score"] for r in rlist],
            anc_d + best_sw["huber"] * huber_f.predict(Xd_sc) + best_sw["ridge"] * ridge_f.predict(Xd_sc) + best_sw["xgb"] * xgb_reg.predict(Xd_imp) + best_sw["et"] * et_reg.predict(Xd_imp),
        )
        if q15_lgb is not None and q85_lgb is not None:
            raw_q15 = anc_d + q15_lgb.predict(Xd_imp)
            raw_q85 = anc_d + q85_lgb.predict(Xd_imp)
        else:
            raw_q15 = proj_d - 20.0
            raw_q85 = proj_d + 20.0
        rows_out = []
        for idx, r in enumerate(rlist):
            p_sc = float(proj_d[idx])
            hn = _horizon_norm(float(r["feats"]["prog"]), float(r["feats"]["wickets_left"]))
            q15_i = min(p_sc, max(float(r["feats"]["score"]), 0.65 * float(raw_q15[idx]) + 0.35 * (p_sc + 0.72 * conf_q90_norm[0] * hn)))
            q85_i = max(p_sc, max(q15_i + 8.0, 0.65 * float(raw_q85[idx]) + 0.35 * (p_sc + 0.72 * conf_q90_norm[1] * hn)))
            rows_out.append(compute_inn1_coupled_win_vector(r["feats"], p_sc, q15_i, q85_i, fmt))
        return np.array(rows_out, dtype=float)

    dec_clean = [r for r in rows_adj if r["actual_bat1_won"] is not None]
    n_dec = len(dec_clean)
    win_folds = []
    for f_s, f_e in fold_fracs:
        i_s, i_e = int(n_dec * f_s), int(n_dec * f_e)
        d_tr = _augment_telem_dropout(dec_clean[:i_s], fmt)
        d_va = dec_clean[i_s:i_e]
        if len(d_tr) < 50 or len(d_va) < 10:
            continue
        Xw_tv = _build_win_x(d_tr)
        yw_tv = np.array([r["actual_bat1_won"] for r in d_tr], dtype=int)
        Xw_vv = _build_win_x(d_va)
        yw_vv = np.array([r["actual_bat1_won"] for r in d_va], dtype=int)
        sc_wv = StandardScaler()
        Xwv_tr = np.column_stack([Xw_tv[:, :1], sc_wv.fit_transform(Xw_tv[:, 1:])])
        Xwv_va = np.column_stack([Xw_vv[:, :1], sc_wv.transform(Xw_vv[:, 1:])])
        win_folds.append((d_tr, Xw_tv, Xwv_tr, yw_tv, Xw_vv, Xwv_va, yw_vv))

    best_tau_w, best_wc, best_wll = 9.0, 0.03, 999.0
    for tau_w in (4.0, 6.0, 9.0, 15.0, 100.0):
        for c_val in (0.008, 0.015, 0.03, 0.05):
            f_lls = []
            for d_tr, _, Xwv_tr, yw_tv, _, Xwv_va, yw_vv in win_folds:
                sw_try = _recency_weights(d_tr, tau_w)
                cl = LogisticRegression(C=c_val, max_iter=1000).fit(Xwv_tr, yw_tv, sample_weight=sw_try)
                pv = np.clip(cl.predict_proba(Xwv_va)[:, 1], 0.02, 0.98)
                f_lls.append(float(log_loss(yw_vv, pv)))
            mean_ll = float(np.mean(f_lls)) if f_lls else 999.0
            if mean_ll < best_wll:
                best_wll, best_wc, best_tau_w = mean_ll, c_val, tau_w

    oof_lr, oof_xg, oof_lg, oof_p0, oof_yw = [], [], [], [], []
    for d_tr, Xw_tv, Xwv_tr, yw_tv, Xw_vv, Xwv_va, yw_vv in win_folds:
        sw_wv = _recency_weights(d_tr, best_tau_w)
        cl_v = LogisticRegression(C=best_wc, max_iter=1000).fit(Xwv_tr, yw_tv, sample_weight=sw_wv)
        xgb_v = xgb.XGBClassifier(
            n_estimators=110, learning_rate=0.02, max_depth=2, min_child_weight=15,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=4.5, reg_lambda=20.0,
            eval_metric="logloss", random_state=42, n_jobs=1
        ).fit(Xw_tv, yw_tv, sample_weight=sw_wv)
        oof_lr.append(np.clip(cl_v.predict_proba(Xwv_va)[:, 1], 0.02, 0.98))
        oof_xg.append(np.clip(xgb_v.predict_proba(Xw_vv)[:, 1], 0.02, 0.98))
        if lgb is not None:
            lgb_v = lgb.LGBMClassifier(
                n_estimators=110, learning_rate=0.02, num_leaves=6, max_depth=2,
                min_child_samples=max(20, len(d_tr) // 40), subsample=0.8, colsample_bytree=0.75,
                reg_alpha=4.5, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1
            ).fit(Xw_tv, yw_tv, sample_weight=sw_wv)
            oof_lg.append(np.clip(lgb_v.predict_proba(Xw_vv)[:, 1], 0.02, 0.98))
        else:
            oof_lg.append(oof_xg[-1])
        oof_p0.append(Xw_vv[:, 0])
        oof_yw.append(yw_vv)

    stack_lr, iso_knots, best_ww, best_bll = _fit_stacker_and_iso(
        np.concatenate(oof_lr),
        np.concatenate(oof_xg),
        np.concatenate(oof_lg),
        np.concatenate(oof_p0),
        np.concatenate(oof_yw),
    )

    dec_full = _augment_telem_dropout(dec_clean, fmt)
    Xw_f = _build_win_x(dec_full)
    yw_f = np.array([r["actual_bat1_won"] for r in dec_full], dtype=int)
    sw_wf = _recency_weights(dec_full, best_tau_w)
    sc_win = StandardScaler()
    Xw_lr_full = np.column_stack([Xw_f[:, :1], sc_win.fit_transform(Xw_f[:, 1:])])
    lr_win = LogisticRegression(C=best_wc, max_iter=1000).fit(Xw_lr_full, yw_f, sample_weight=sw_wf)
    xgb_win = xgb.XGBClassifier(
        n_estimators=110, learning_rate=0.02, max_depth=2, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=4.5, reg_lambda=20.0,
        eval_metric="logloss", random_state=42, n_jobs=1
    ).fit(Xw_f, yw_f, sample_weight=sw_wf)
    lgb_win = (
        lgb.LGBMClassifier(
            n_estimators=110, learning_rate=0.02, num_leaves=6, max_depth=2,
            min_child_samples=max(20, len(dec_full) // 40), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=4.5, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1
        ).fit(Xw_f, yw_f, sample_weight=sw_wf)
        if lgb is not None else None
    )

    out: Dict[str, Any] = {
        "imp_full": _export_imputer(imp_full),
        "sc_compact": _export_scaler(sc_compact),
        "huber": _export_linear(huber_f),
        "ridge": _export_linear(ridge_f),
        "xgb_reg": _export_xgb(xgb_reg, "xgb_reg"),
        "et_reg": et_portable,
        "q15_lgb": q15_portable,
        "q85_lgb": q85_portable,
        "score_weights": best_sw,
        "conf_q90_norm": conf_q90_norm,
        "sc_win": _export_scaler(sc_win),
        "lr_win": _export_logreg(lr_win),
        "xgb_win": _export_xgb(xgb_win, "xgb_clf"),
        "win_weights": best_ww,
        "stack_lr": stack_lr,
        "iso_knots": iso_knots,
        "meta": {"tau": b_tau, "tau_win": best_tau_w, "alpha": b_alpha, "win_c": best_wc, "val_mae": round(best_bm, 2), "val_ll": round(best_bll, 4)},
    }
    if lgb_win is not None:
        out["lgb_win"] = _export_lgb(lgb_win, "lgb_clf")
    if multi_horizon:
        out["rem_tbl"] = tbl_full
    else:
        out["rem_w"] = tbl_full
    return out


def _fit_inn2_chase(fmt: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    fold_fracs = [(0.60, 0.72), (0.72, 0.84), (0.84, 1.00)]
    n_tot = len(rows)
    chase_folds = []
    for f_s, f_e in fold_fracs:
        i_s, i_e = int(n_tot * f_s), int(n_tot * f_e)
        tr_v = _augment_telem_dropout(rows[:i_s], fmt)
        va_v = rows[i_s:i_e]
        if len(tr_v) < 50 or len(va_v) < 10:
            continue
        X_tv = np.array([[float(r["feats"][n]) for n in CHASE_FEAT_NAMES] for r in tr_v], dtype=float)
        y_tv = np.array([r["chaser_won"] for r in tr_v], dtype=int)
        X_vv = np.array([[float(r["feats"][n]) for n in CHASE_FEAT_NAMES] for r in va_v], dtype=float)
        y_vv = np.array([r["chaser_won"] for r in va_v], dtype=int)
        imp_v = SimpleImputer(strategy="median")
        X_tvi = imp_v.fit_transform(X_tv)
        X_vvi = imp_v.transform(X_vv)
        sc_v = StandardScaler()
        X_tvs = np.column_stack([X_tvi[:, :1], sc_v.fit_transform(X_tvi[:, 1:])])
        X_vvs = np.column_stack([X_vvi[:, :1], sc_v.transform(X_vvi[:, 1:])])
        chase_folds.append((tr_v, X_tvi, X_tvs, y_tv, X_vvi, X_vvs, y_vv))

    best_tau, best_c, best_ll = 6.0, 0.03, 999.0
    for tau_c in (3.0, 5.0, 8.0, 12.0):
        for cv in (0.008, 0.015, 0.03, 0.05):
            f_lls = []
            for tr_v, _, X_tvs, y_tv, _, X_vvs, y_vv in chase_folds:
                sw_v = _recency_weights(tr_v, tau_c)
                cl = LogisticRegression(C=cv, max_iter=1000).fit(X_tvs, y_tv, sample_weight=sw_v)
                pv = np.clip(cl.predict_proba(X_vvs)[:, 1], 0.01, 0.99)
                f_lls.append(float(log_loss(y_vv, pv)))
            m_ll = float(np.mean(f_lls)) if f_lls else 999.0
            if m_ll < best_ll:
                best_ll, best_c, best_tau = m_ll, cv, tau_c

    oof_lr, oof_xg, oof_lg, oof_p0, oof_yc = [], [], [], [], []
    for tr_v, X_tvi, X_tvs, y_tv, X_vvi, X_vvs, y_vv in chase_folds:
        sw_v = _recency_weights(tr_v, best_tau)
        cl_v = LogisticRegression(C=best_c, max_iter=1000).fit(X_tvs, y_tv, sample_weight=sw_v)
        xgb_v = xgb.XGBClassifier(
            n_estimators=150, learning_rate=0.025, max_depth=3, min_child_weight=12,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=3.5, reg_lambda=20.0,
            eval_metric="logloss", random_state=42, n_jobs=1
        ).fit(X_tvi, y_tv, sample_weight=sw_v)
        oof_lr.append(np.clip(cl_v.predict_proba(X_vvs)[:, 1], 0.01, 0.99))
        oof_xg.append(np.clip(xgb_v.predict_proba(X_vvi)[:, 1], 0.01, 0.99))
        if lgb is not None:
            lgb_v = lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.025, num_leaves=10, max_depth=3,
                min_child_samples=max(20, len(tr_v) // 40), subsample=0.8, colsample_bytree=0.75,
                reg_alpha=3.5, reg_lambda=22.0, random_state=42, verbosity=-1, n_jobs=1
            ).fit(X_tvi, y_tv, sample_weight=sw_v)
            oof_lg.append(np.clip(lgb_v.predict_proba(X_vvi)[:, 1], 0.01, 0.99))
        else:
            oof_lg.append(oof_xg[-1])
        oof_p0.append(X_vvi[:, 0])
        oof_yc.append(y_vv)

    stack_lr, iso_knots, best_wc, best_bll = _fit_stacker_and_iso(
        np.concatenate(oof_lr),
        np.concatenate(oof_xg),
        np.concatenate(oof_lg),
        np.concatenate(oof_p0),
        np.concatenate(oof_yc),
    )

    full_aug = _augment_telem_dropout(rows, fmt)
    X_f = np.array([[float(r["feats"][n]) for n in CHASE_FEAT_NAMES] for r in full_aug], dtype=float)
    y_f = np.array([r["chaser_won"] for r in full_aug], dtype=int)
    sw_f = _recency_weights(full_aug, best_tau)
    imp = SimpleImputer(strategy="median")
    X_fi = imp.fit_transform(X_f)
    sc = StandardScaler()
    X_fs = np.column_stack([X_fi[:, :1], sc.fit_transform(X_fi[:, 1:])])

    lr_win = LogisticRegression(C=best_c, max_iter=1000).fit(X_fs, y_f, sample_weight=sw_f)
    xgb_win = xgb.XGBClassifier(
        n_estimators=150, learning_rate=0.025, max_depth=3, min_child_weight=12,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=3.5, reg_lambda=20.0,
        eval_metric="logloss", random_state=42, n_jobs=1
    ).fit(X_fi, y_f, sample_weight=sw_f)
    lgb_win = (
        lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.025, num_leaves=10, max_depth=3,
            min_child_samples=max(20, len(full_aug) // 40), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=3.5, reg_lambda=22.0, random_state=42, verbosity=-1, n_jobs=1
        ).fit(X_fi, y_f, sample_weight=sw_f)
        if lgb is not None else None
    )

    out = {
        "imp": _export_imputer(imp),
        "sc": _export_scaler(sc),
        "lr_win": _export_logreg(lr_win),
        "xgb_win": _export_xgb(xgb_win, "xgb_clf"),
        "win_weights": best_wc,
        "stack_lr": stack_lr,
        "iso_knots": iso_knots,
        "meta": {"tau": best_tau, "c": best_c, "val_ll": round(best_bll, 4)},
    }
    if lgb_win is not None:
        out["lgb_win"] = _export_lgb(lgb_win, "lgb_clf")
    return out


def _fit_test_multi_innings(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fits calibrated 3-way [Bat1, Bat2, Draw] Test Match ensemble over Innings 2, 3, and 4."""
    fold_fracs = [(0.60, 0.72), (0.72, 0.84), (0.84, 1.00)]
    n_tot = len(rows)
    oof_lr, oof_xg, oof_lg, oof_y = [], [], [], []
    for f_s, f_e in fold_fracs:
        i_s, i_e = int(n_tot * f_s), int(n_tot * f_e)
        tr_v, va_v = rows[:i_s], rows[i_s:i_e]
        if len(tr_v) < 80 or len(va_v) < 20:
            continue
        X_t = np.array([[float(r["feats"][n]) for n in TEST_MULTI_FEAT_NAMES] for r in tr_v], dtype=float)
        y_t = np.array([int(r["y_class"]) for r in tr_v], dtype=int)
        X_v = np.array([[float(r["feats"][n]) for n in TEST_MULTI_FEAT_NAMES] for r in va_v], dtype=float)
        y_v = np.array([int(r["y_class"]) for r in va_v], dtype=int)
        sw_v = _recency_weights(tr_v, 8.0)

        imp_v = SimpleImputer(strategy="median")
        X_ti, X_vi = imp_v.fit_transform(X_t), imp_v.transform(X_v)
        sc_v = StandardScaler()
        X_ts, X_vs = sc_v.fit_transform(X_ti), sc_v.transform(X_vi)

        mc_lr_v = LogisticRegression(C=0.05, max_iter=1000).fit(X_ts, y_t, sample_weight=sw_v)
        mc_xg_v = xgb.XGBClassifier(
            objective="multi:softprob", num_class=3, n_estimators=150, learning_rate=0.025, max_depth=3,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.5, reg_lambda=20.0,
            eval_metric="mlogloss", random_state=42, n_jobs=1,
        ).fit(X_ti, y_t, sample_weight=sw_v)
        oof_lr.append(np.clip(mc_lr_v.predict_proba(X_vs), 1e-4, 1.0))
        oof_xg.append(np.clip(mc_xg_v.predict_proba(X_vi), 1e-4, 1.0))
        if lgb is not None:
            mc_lg_v = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=150, learning_rate=0.025, num_leaves=10,
                max_depth=3, min_child_samples=max(25, len(tr_v) // 40), subsample=0.8, colsample_bytree=0.75,
                reg_alpha=3.5, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1,
            ).fit(X_ti, y_t, sample_weight=sw_v)
            oof_lg.append(np.clip(mc_lg_v.predict_proba(X_vi), 1e-4, 1.0))
        else:
            oof_lg.append(oof_xg[-1])
        oof_y.append(y_v)

    p_lr_a = np.vstack(oof_lr)
    p_xg_a = np.vstack(oof_xg)
    p_lg_a = np.vstack(oof_lg)
    y_all = np.concatenate(oof_y)
    cands = [
        {"lr": 0.25, "xgb": 0.35, "lgb": 0.40},
        {"lr": 0.35, "xgb": 0.30, "lgb": 0.35},
        {"lr": 0.20, "xgb": 0.40, "lgb": 0.40},
        {"lr": 0.40, "xgb": 0.30, "lgb": 0.30},
    ]
    best_w, best_mll = cands[0], 999.0
    for wc in cands:
        lm = wc["lr"] * np.log(p_lr_a) + wc["xgb"] * np.log(p_xg_a) + wc["lgb"] * np.log(p_lg_a)
        pm = np.exp(lm - np.max(lm, axis=1, keepdims=True))
        pm /= np.sum(pm, axis=1, keepdims=True)
        mll = float(-np.mean(np.log(np.clip(pm[np.arange(len(y_all)), y_all], 1e-5, 1.0))))
        if mll < best_mll:
            best_mll, best_w = mll, wc

    X_f = np.array([[float(r["feats"][n]) for n in TEST_MULTI_FEAT_NAMES] for r in rows], dtype=float)
    y_f = np.array([int(r["y_class"]) for r in rows], dtype=int)
    sw_f = _recency_weights(rows, 8.0)
    imp = SimpleImputer(strategy="median")
    X_fi = imp.fit_transform(X_f)
    sc = StandardScaler()
    X_fs = sc.fit_transform(X_fi)

    mc_lr = LogisticRegression(C=0.05, max_iter=1000).fit(X_fs, y_f, sample_weight=sw_f)
    mc_xg = xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, n_estimators=150, learning_rate=0.025, max_depth=3,
        min_child_weight=15, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.5, reg_lambda=20.0,
        eval_metric="mlogloss", random_state=42, n_jobs=1,
    ).fit(X_fi, y_f, sample_weight=sw_f)
    mc_lg = (
        lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=150, learning_rate=0.025, num_leaves=10,
            max_depth=3, min_child_samples=max(25, len(rows) // 40), subsample=0.8, colsample_bytree=0.75,
            reg_alpha=3.5, reg_lambda=25.0, random_state=42, verbosity=-1, n_jobs=1,
        ).fit(X_fi, y_f, sample_weight=sw_f)
        if lgb is not None else None
    )

    out = {
        "imp": _export_imputer(imp),
        "sc": _export_scaler(sc),
        "mc_lr": _export_mc_logreg(mc_lr),
        "mc_xgb": _export_xgb(mc_xg, "xgb_mc"),
        "weights": best_w,
        "meta": {"n": len(rows), "val_mlogloss": round(best_mll, 4)},
    }
    if mc_lg is not None:
        out["mc_lgb"] = _export_lgb(mc_lg, "lgb_mc")
    return out


def train_and_save(
    cutoff_date: str = "2025-01-01",
    min_date: str = "2012-01-01",
    zip_dir: Optional[str] = None,
) -> None:
    ds_inn1, ds_inn2, ds_test_multi = _extract_training_rows(cutoff_date, min_date=min_date, zip_dir=zip_dir)
    bundle: Dict[str, Any] = {"min_date": min_date, "cutoff_date": cutoff_date}

    from backend.engine.piml_engine import CricketPIMLEngine
    piml_eng = CricketPIMLEngine()

    for fmt, tail_n in [("T20I", 40), ("ODI", 40), ("TEST", 25)]:
        all_rows = ds_inn1[fmt]
        early_rows = [r for r in all_rows if abs(r["cp_frac"] - 0.20) < 0.03]
        tail_res = [r["actual_1st_score"] - r["feats"]["s3_par_bat"] for r in early_rows[-tail_n:]]
        era_offset = (float(np.mean(tail_res)) * 0.55 if len(tail_res) >= 10 else 0.0) if fmt == "T20I" else 0.0

        early_exp = _fit_inn1_expert(fmt, early_rows, era_offset=era_offset, multi_horizon=False)
        mid_exp = _fit_inn1_expert(fmt, all_rows, era_offset=era_offset, multi_horizon=True)

        piml_matches = [
            {
                "overs_at_20pct": r["overs_f"],
                "score_at_20pct": r["feats"]["score"],
                "wickets_at_20pct": r["feats"]["wickets"],
                "actual_1st_score": r["actual_1st_score"],
                "team_a": r["bat_team"],
                "team_b": r["bowl_team"],
                "pitch_archetype": r["pitch"],
                "venue": r["venue"],
                "p0_a": r["p0_a"],
                "actual_winner": r["winner_code"],
            }
            for r in early_rows
        ]
        piml_eng.fit_on_historical_matches(fmt, piml_matches, save_to_disk=True)

        n_unique_inn1 = len({r["match_id"] for r in all_rows if r.get("match_id")})
        fmt_d: Dict[str, Any] = {
            "era_offset": round(era_offset, 2),
            "early": early_exp,
            "mid_late": mid_exp,
            "n_matches_inn1": n_unique_inn1,
        }
        chase_str = ""
        if fmt in ds_inn2 and ds_inn2[fmt]:
            ch_exp = _fit_inn2_chase(fmt, ds_inn2[fmt])
            fmt_d["chase"] = ch_exp
            chase_str = f" | chase(n={len(ds_inn2[fmt])}) val_ll={ch_exp['meta']['val_ll']}"
        if fmt == "TEST" and ds_test_multi:
            tm_exp = _fit_test_multi_innings(ds_test_multi)
            fmt_d["multi_inn"] = tm_exp
            chase_str += f" | test_multi(n={len(ds_test_multi)}) val_mll={tm_exp['meta']['val_mlogloss']}"

        bundle[fmt] = fmt_d
        print(
            f"Trained {fmt}: era_offset={era_offset:+.2f} | "
            f"early(n={len(early_rows)}) val_mae={early_exp['meta']['val_mae']}, val_ll={early_exp['meta']['val_ll']} | "
            f"mid_late(n={len(all_rows)}) val_mae={mid_exp['meta']['val_mae']}, val_ll={mid_exp['meta']['val_ll']}"
            f"{chase_str}",
            flush=True,
        )

    os.makedirs(os.path.dirname(CALIBRATOR_PATH), exist_ok=True)
    with open(CALIBRATOR_PATH, "wb") as f:
        pickle.dump(bundle, f)
    invalidate_stage4_calibrator_cache()
    print(f"Saved calibrated Stage 4 Inn-1 + Inn-2 artifact to {CALIBRATOR_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 4 Innings-1 & Innings-2 Calibrator")
    parser.add_argument("--cutoff-date", type=str, default="2025-01-01")
    parser.add_argument("--min-date", type=str, default="2012-01-01")
    parser.add_argument("--zip-dir", type=str, default=None)
    args = parser.parse_args()
    train_and_save(cutoff_date=args.cutoff_date, min_date=args.min_date, zip_dir=args.zip_dir)


if __name__ == "__main__":
    main()
