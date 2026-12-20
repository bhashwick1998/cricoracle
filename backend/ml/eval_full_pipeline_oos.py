"""
Honest Out-of-Sample Calibration & Accuracy Evaluation Suite (2025+ Cricsheet Holdout)
======================================================================================
Evaluates strictly unseen `>= 2025-01-01` Senior Men's Cricsheet Internationals:
- Innings 1 (`T20I`, `ODI`, `TEST`): Score MAE, MAPE%, 90% CI coverage, Win Accuracy, ROC-AUC,
  Log-Loss, Brier Score, Brier Skill Score (BSS), Expected Calibration Error (ECE), Deciles
- Innings 2 Chases (`T20I`, `ODI`): Stage 4 Calibrated + Late Endgame Discrete DP (`0.90` / 12 balls rem)
- TEST Innings 2, 3 & 4 (3-Way [Bat1, Bat2, Draw]): Ordinal Ranked Probability Score (RPS),
  Multi-class Log-Loss, Multi-class Brier, 3-way Accuracy, Draw Calibration (rate, Brier, ECE)
- `replay_nz_ind_1539432.json` live ball-by-ball smoothness audit

Saves honest metrics report to `backend/data/oos_validation_metrics.json`.

Usage:
    python -m backend.ml.eval_full_pipeline_oos
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.chase_dp_solver import solve_chase_endgame_dp
from backend.engine.cricsheet_pitch_intelligence import (
    canonicalize_pitch_type,
    normalize_team_code,
    resolve_venue_dossier_context,
)
from backend.engine.live_pitch_classifier import LivePitchClassifier
from backend.engine.render_analytics_bridge import _load_players_cache
from backend.engine.replay_manager import REPLAY_JSON_PATH, _flatten_cricsheet_deliveries, build_replay_context
from backend.engine.stage3_ground_pitch_model import (
    TEAM_NAME_TO_CODE,
    compute_stage3_dual_first_innings_projections,
    invalidate_stage3_priors_cache,
    load_stage3_calibrated_priors,
    normalize_venue_key,
)
from backend.engine.stage4_calibrator import (
    invalidate_stage4_calibrator_cache,
    predict_innings1_calibrated,
    predict_innings2_chase_calibrated,
    predict_test_inplay_calibrated,
)
from backend.engine.stage4_live import calculate_stage4_live
from backend.ml.evaluate_stage3_scores import SENIOR_TEAMS, resolve_cricsheet_zip_dir
from backend.ml.gbdt_delivery_hazard import get_gbdt_hazard_engine, invalidate_gbdt_hazard_cache

OOS_METRICS_PATH = Path(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "oos_validation_metrics.json"))
)


def compute_binary_calibration_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> Dict[str, Any]:
    """Computes strictly proper scoring rules (Brier, BSS, Log-Loss), AUC, Accuracy, and 10-bin ECE."""
    n = int(len(y_true))
    if n == 0:
        return {}
    p_c = np.clip(p_pred.astype(float), 1e-4, 1.0 - 1e-4)
    y_i = y_true.astype(int)
    p_bar = float(np.mean(y_i))
    brier = float(brier_score_loss(y_i, p_c))
    brier_clim = max(1e-6, p_bar * (1.0 - p_bar))
    bss = 1.0 - (brier / brier_clim)
    ll = float(log_loss(y_i, p_c, labels=[0, 1]))
    acc = float(accuracy_score(y_i, (p_c >= 0.5).astype(int)) * 100.0)
    auc = round(float(roc_auc_score(y_i, p_c)), 3) if len(set(y_i.tolist())) > 1 else None

    deciles: List[Dict[str, Any]] = []
    ece = 0.0
    for b_idx in range(10):
        lo = b_idx * 0.1
        hi = (b_idx + 1) * 0.1
        mask = (p_c >= lo) & (p_c < hi if b_idx < 9 else p_c <= 1.0)
        cnt = int(np.sum(mask))
        if cnt > 0:
            p_avg = float(np.mean(p_c[mask]))
            y_avg = float(np.mean(y_i[mask]))
            ece += (cnt / n) * abs(y_avg - p_avg)
            deciles.append({
                "predicted_bin": f"{lo:.2f} - {hi:.2f}",
                "predicted_avg": round(p_avg, 4),
                "observed_win_rate": round(y_avg, 4),
                "sample_count": cnt,
            })
        else:
            deciles.append({
                "predicted_bin": f"{lo:.2f} - {hi:.2f}",
                "predicted_avg": round((lo + hi) * 0.5, 4),
                "observed_win_rate": None,
                "sample_count": 0,
            })

    hi_mask = np.abs(p_c - 0.5) >= 0.20
    return {
        "n": n,
        "win_acc": round(acc, 1),
        "win_auc": auc,
        "win_ll": round(ll, 4),
        "brier": round(brier, 4),
        "bss": round(bss, 4),
        "ece": round(ece, 4),
        "hi20_n": int(np.sum(hi_mask)),
        "hi20_acc": round(float(accuracy_score(y_i[hi_mask], (p_c[hi_mask] >= 0.5).astype(int)) * 100.0), 1) if np.sum(hi_mask) > 0 else None,
        "deciles": deciles,
    }


def compute_test_3way_metrics(y_cls: np.ndarray, p_mat: np.ndarray) -> Dict[str, Any]:
    """Computes Test 3-way [0=Bat1, 1=Bat2, 2=Draw] LogLoss, Multi-Brier, Ordinal RPS, and Draw ECE."""
    n = int(len(y_cls))
    if n == 0:
        return {}
    p_m = np.clip(p_mat.astype(float), 1e-4, 1.0)
    p_m /= np.sum(p_m, axis=1, keepdims=True)
    y_i = y_cls.astype(int)
    y_oh = np.eye(3, dtype=float)[y_i]

    mll = float(-np.mean(np.log(p_m[np.arange(n), y_i])))
    mbrier = float(np.mean(np.sum((p_m - y_oh) ** 2, axis=1)))
    acc = float(np.mean(np.argmax(p_m, axis=1) == y_i) * 100.0)

    # Ordinal RPS on order [Bat1(0), Draw(2), Bat2(1)]
    # Term 1: P(Bat1) vs Y(Bat1); Term 2: P(Bat1 or Draw) vs Y(Bat1 or Draw)
    c1_p = p_m[:, 0]
    c1_y = y_oh[:, 0]
    c2_p = p_m[:, 0] + p_m[:, 2]
    c2_y = y_oh[:, 0] + y_oh[:, 2]
    rps = float(np.mean(0.5 * ((c1_p - c1_y) ** 2 + (c2_p - c2_y) ** 2)))

    draw_y = (y_i == 2).astype(int)
    draw_cal = compute_binary_calibration_metrics(draw_y, p_m[:, 2])
    return {
        "n": n,
        "acc_3way": round(acc, 1),
        "multi_logloss": round(mll, 4),
        "multi_brier": round(mbrier, 4),
        "rps": round(rps, 4),
        "draw_rate_actual": round(float(np.mean(draw_y)), 4),
        "draw_rate_pred": round(float(np.mean(p_m[:, 2])), 4),
        "draw_brier": draw_cal.get("brier"),
        "draw_ece": draw_cal.get("ece"),
    }


def audit_replay_smoothness() -> Dict[str, Any]:
    """Replays `replay_nz_ind_1539432.json` through full `calculate_stage4_live` measuring swing stability."""
    if not REPLAY_JSON_PATH.exists():
        return {"available": False}
    data = json.loads(REPLAY_JSON_PATH.read_text(encoding="utf-8"))
    steps = _flatten_cricsheet_deliveries(data)
    ctx = build_replay_context(data)
    xis = ctx["xis"]

    prev_pa: Optional[float] = round(float(ctx["p0_pre_match"]), 1)
    prev_st: Optional[Tuple[int, int, int, int, int]] = None
    max_non_wkt_jump = 0.0
    max_non_wkt_desc = ""
    landmarks: Dict[str, Any] = {}
    inns_dels: Dict[int, List[Dict[str, Any]]] = {1: [], 2: []}
    out_set: Dict[int, set] = {1: set(), 2: set()}

    for st in steps:
        inn = int(st["innings"])
        bat_c, bowl_c = st["bat_team"], st["bowl_team"]
        bat_xi = xis[bat_c]
        bowl_xi = xis[bowl_c]
        inns_dels[inn].append({
            "innings": inn,
            "over": max(0, int(st["over"]) - (1 if int(st["ball"]) == 0 else 0)),
            "ball": int(st["ball"]) if int(st["ball"]) > 0 else 6,
            "runs": int(st["runs_total"]),
            "runs_batter": int(st["runs_batter"]),
            "batter_runs": int(st["runs_batter"]),
            "extras_runs": int(st["extras"]),
            "bowler": st["bowler_name"],
            "batter": st["striker_name"],
            "is_wide": bool(st["is_wide"]),
            "is_noball": bool(st["is_noball"]),
            "is_wicket": bool(st["is_wicket"]),
        })
        for po in st["players_out"]:
            out_set[inn].add(po)

        dug = []
        for p in bat_xi:
            pc = dict(p)
            if pc["name"] in out_set[inn]:
                pc["is_out"] = 1
            dug.append(pc)

        st_p = next((p for p in bat_xi if p["name"] == st["striker_name"]), {"name": st["striker_name"]})
        ns_p = next((p for p in bat_xi if p["name"] == st["non_striker_name"]), {"name": st["non_striker_name"]})
        bw_p = next((p for p in bowl_xi if p["name"] == st["bowler_name"]), {"name": st["bowler_name"]})
        bw_sub = [p for p in bowl_xi if p["role"] in ("bowler", "all_rounder")][:5] or bowl_xi[6:]

        prev_inn_v = prev_st[0] if prev_st else None
        is_inn_reset = (prev_inn_v is not None and prev_inn_v != inn)
        res = calculate_stage4_live(
            innings=inn,
            score=int(st["score_after"]),
            wickets=int(st["wickets_after"]),
            overs=int(st["over"]),
            balls=int(st["ball"]),
            target=int(st["target_runs"]) if st["target_runs"] else 0,
            striker=st_p,
            non_striker=ns_p,
            bowler=bw_p,
            team_a_batting=(bat_c == "NZ"),
            p0_pre_match=float(ctx["p0_pre_match"]),
            previous_p_team_a=prev_pa,
            dugout_players=dug,
            bowlers_list=bw_sub,
            team_a="NZ",
            team_b="IND",
            match_format="T20I",
            venue_name=str(data.get("info", {}).get("venue") or "Hagley Oval"),
            historical_venue_par=float(ctx["hist_venue_par"]),
            innings_1_score=int(st["inn1_score"]) if st["inn1_score"] else None,
            is_day_night=True,
            deliveries=inns_dels[inn],
            prev_innings=prev_inn_v,
            prev_score=prev_st[1] if prev_st else 0,
            prev_wickets=prev_st[2] if prev_st else 0,
            prev_overs=prev_st[3] if prev_st else 0,
            prev_balls=prev_st[4] if prev_st else 0,
            is_progress_step=True,
        )
        cur_pa = float(res["p_team_a"])
        cur_pb = float(res["p_team_b"])
        if prev_pa is not None and not is_inn_reset and st["is_wicket"] == 0:
            jump = abs(cur_pa - prev_pa)
            if jump > max_non_wkt_jump:
                max_non_wkt_jump = jump
                max_non_wkt_desc = f"Inn{inn} {st['over']}.{st['ball']} {st['score_after']}/{st['wickets_after']}: {prev_pa}->{cur_pa}"
        tag = f"inn{inn}_{st['over']}.{st['ball']}"
        if tag in ("inn2_3.1", "inn2_4.1", "inn2_12.3", "inn2_16.0", "inn2_18.0"):
            landmarks[tag] = {
                "score": f"{st['score_after']}/{st['wickets_after']}",
                "p_ind": round(cur_pb, 1),
                "p_nz": round(cur_pa, 1),
                "wpa": res["wpa"],
            }
        prev_pa = cur_pa
        prev_st = (inn, int(st["score_after"]), int(st["wickets_after"]), int(st["over"]), int(st["ball"]))

    return {
        "available": True,
        "n_balls": len(steps),
        "p0_nz": round(float(ctx["p0_pre_match"]), 1),
        "max_non_wkt_jump_pct": round(max_non_wkt_jump, 2),
        "max_non_wkt_step": max_non_wkt_desc,
        "landmarks": landmarks,
    }


def run_full_oos_evaluation(
    split_date: str = "2025-01-01",
    save_json: bool = True,
    zip_dir: Optional[str] = None,
) -> Dict[str, Any]:
    zip_root = resolve_cricsheet_zip_dir(zip_dir)
    invalidate_stage3_priors_cache()
    invalidate_stage4_calibrator_cache()
    invalidate_gbdt_hazard_cache()
    priors = load_stage3_calibrated_priors()
    lpc = LivePitchClassifier()

    report: Dict[str, Any] = {
        "split_date": split_date,
        "formats": {},
        "test_multi_innings": {},
        "delivery_hazard": getattr(get_gbdt_hazard_engine(), "metadata", {}),
    }

    for fmt, zn, std_ov, cps1, cps2 in [
        ("T20I", "t20s_male_json.zip", 20.0, [0.20, 0.50, 0.80, 0.90], [0.20, 0.50, 0.80, 0.90]),
        ("ODI", "odis_male_json.zip", 50.0, [0.20, 0.50, 0.80, 0.90], [0.20, 0.50, 0.80, 0.90]),
        ("TEST", "tests_male_json.zip", 100.0, [0.20, 0.50, 0.80], []),
    ]:
        zp = zip_root / zn
        if not zp.exists():
            continue
        rfmt = "TEST" if fmt == "TEST" else ("ODI" if fmt == "ODI" else "T20")
        p_cache = _load_players_cache(rfmt)
        s3_metrics: Dict[str, List[Any]] = {"y_w": [], "p_w": [], "y_s": [], "p_s": [], "lo": [], "hi": []}
        metrics1 = {cp: {"y_w": [], "p_w": [], "y_s": [], "p_s": [], "lo": [], "hi": []} for cp in cps1}
        metrics2 = {cp: {"y_w": [], "p_w": [], "p_dp": []} for cp in cps2}
        t_multi_y: List[int] = []
        t_multi_p: List[List[float]] = []
        t_multi_by_inn: Dict[int, Tuple[List[int], List[List[float]]]] = {2: ([], []), 3: ([], []), 4: ([], [])}
        n_matches = 0

        with zipfile.ZipFile(zp, "r") as z:
            for fn in sorted(z.namelist()):
                if not fn.endswith(".json"):
                    continue
                d = json.loads(z.read(fn))
                info = d.get("info", {})
                teams = info.get("teams", [])
                dt = (info.get("dates") or [""])[0]
                if info.get("gender") != "male" or len(teams) != 2 or not all(t in SENIOR_TEAMS for t in teams) or dt < split_date:
                    continue
                innings = d.get("innings", [])
                outcome = info.get("outcome", {})
                if not innings or outcome.get("result") in ("no result", "abandoned"):
                    continue
                inn0 = innings[0]
                overs0 = inn0.get("overs", [])
                if not overs0:
                    continue
                tot1 = sum(int(dl.get("runs", {}).get("total", 0)) for ov in overs0 for dl in ov.get("deliveries", []))
                wk1 = sum(len(dl.get("wickets", [])) for ov in overs0 for dl in ov.get("deliveries", []))
                mo1 = overs0[-1].get("over", 0) + 1
                if fmt == "TEST":
                    if len(innings) < 2 and wk1 < 10 and not inn0.get("declared"):
                        continue
                elif mo1 < (45 if fmt == "ODI" else 18) and wk1 < 10:
                    continue
                n_matches += 1

                reg = info.get("registry", {}).get("people", {})
                ta = inn0.get("team") or teams[0]
                tb = teams[1] if ta == teams[0] else teams[0]
                ca = TEAM_NAME_TO_CODE.get(ta, normalize_team_code(ta))
                cb = TEAM_NAME_TO_CODE.get(tb, normalize_team_code(tb))
                ven = info.get("venue", "") or ""
                cty = info.get("city", "") or ""
                vkey = normalize_venue_key(ven)
                toss = info.get("toss", {})
                tw = TEAM_NAME_TO_CODE.get(toss.get("winner") or ta, ca)
                td = toss.get("decision") or "bat"
                wname = outcome.get("winner")
                bat1_won = None if (outcome.get("result") in ("draw", "tie") or not wname) else (1 if wname == ta else 0)

                def _xi(tn, tc):
                    return [{
                        "id": reg.get(pn, "") or pn.lower().replace(" ", "_"),
                        "cricsheet_id": reg.get(pn, ""), "render_id": reg.get(pn, ""),
                        "name": pn, "country": tn, "team_id": tc, "batting_order": i + 1, "is_confirmed_xi": 1,
                        "role": str(p_cache.get(reg.get(pn, ""), {}).get("player_role") or ("batter" if i < 5 else "all_rounder")),
                        "bowling_style": p_cache.get(reg.get(pn, ""), {}).get("bowling_style") or "RF",
                        "batting_hand": "left" if "left" in str(p_cache.get(reg.get(pn, ""), {}).get("batting_style") or "").lower() else "right",
                    } for i, pn in enumerate(info.get("players", {}).get(tn, [])[:11])]

                xi_a, xi_b = _xi(ta, ca), _xi(tb, cb)
                dual = compute_stage3_dual_first_innings_projections(
                    fmt=fmt, team_a_id=ca, team_b_id=cb, xi_a=xi_a, xi_b=xi_b,
                    venue_name=ven, city=cty, toss_winner_id=tw, toss_decision=td, match_date=dt, priors=priors,
                    is_day_night=(fmt != "TEST"),
                )
                p0_a = float(dual.get("p0_team_a", 50.0))
                p0_b = float(dual.get("p0_team_b", 50.0))
                p0_dec = max(0.02, min(0.98, p0_a / max(1.0, p0_a + p0_b)))
                s3_a = dual.get("if_team_a_bats_first") or {}
                if s3_a.get("projected_score") is not None:
                    s3_metrics["y_s"].append(float(tot1))
                    s3_metrics["p_s"].append(float(s3_a["projected_score"]))
                    s3_metrics["lo"].append(float(s3_a.get("min_score", s3_a["projected_score"])))
                    s3_metrics["hi"].append(float(s3_a.get("max_score", s3_a["projected_score"])))
                if bat1_won is not None:
                    s3_metrics["y_w"].append(int(bat1_won))
                    s3_metrics["p_w"].append(float(p0_dec))
                v_ctx = resolve_venue_dossier_context(ven or vkey, fmt)
                v_meta = priors.get(fmt, {}).get("venues", {}).get(vkey, {})
                hist_par = float(v_meta.get("mean") or priors.get(fmt, {}).get("overall_mean") or dual["if_team_a_bats_first"]["projected_score"])
                is_dn = fmt != "TEST"
                dew_b = float(v_ctx.get("dew_factor") or 0.25)

                # Innings 1 checkpoints
                sc, wk, lb = 0, 0, 0
                outp, dels = set(), []
                lst = lns = lbw = ""
                tgt_map = {cp: int(round(cp * std_ov * 6)) for cp in cps1}
                done_cp = set()
                for ov in overs0:
                    ovi = int(ov.get("over", 0))
                    lov = 0
                    for dl in ov.get("deliveries", []):
                        et = dl.get("extras", {})
                        rt = int(dl.get("runs", {}).get("total", 0))
                        rb = int(dl.get("runs", {}).get("batter", 0))
                        iw, inb = "wides" in et, "noballs" in et
                        sc += rt
                        if not iw and not inb:
                            lb += 1
                            lov += 1
                        for wo in dl.get("wickets", []):
                            wk += 1
                            outp.add(wo.get("player_out") or dl.get("batter", ""))
                        lst, lns, lbw = dl.get("batter", ""), dl.get("non_striker", ""), dl.get("bowler", "")
                        bs = str(p_cache.get(reg.get(lbw, ""), {}).get("bowling_style") or "")
                        dels.append({"innings": 1, "over": ovi, "ball": max(1, lov), "runs": rt, "runs_batter": rb, "batter_runs": rb, "extras_runs": int(dl.get("runs", {}).get("extras", 0)), "bowler": lbw, "batter": lst, "is_wide": iw, "is_noball": inb, "is_wicket": 1 if dl.get("wickets") else 0, "bowling_style": bs})
                        for cp, tb_n in tgt_map.items():
                            if cp not in done_cp and lb >= tb_n and wk < 10:
                                done_cp.add(cp)
                                ovf = lb / 6.0
                                lpe = lpc.classify_live_pitch(venue_id=vkey, match_format=fmt, current_overs=int(lb // 6), current_balls=int(lb % 6), current_score=sc, current_wickets=wk, deliveries=dels[-36:], match_day=1 + int(ovf // 90.0))
                                lp = canonicalize_pitch_type(lpe.get("classified_pitch_type", "balanced"))
                                dug = [p for p in xi_a if p["name"] not in outp and p["name"] not in (lst, lns)]
                                bwl = [p for p in xi_b if "bowl" in p["role"] or "all" in p["role"]][:5] or xi_b[6:]
                                cal = predict_innings1_calibrated(fmt=fmt, score=sc, wickets=wk, overs_f=ovf, p0_bat_dec=p0_dec, bat_team=ca, bowl_team=cb, venue_name=ven, hist_venue_par=hist_par, live_pitch_type=lp, striker=next((p for p in xi_a if p["name"] == lst), {"name": lst}), non_striker=next((p for p in xi_a if p["name"] == lns), {"name": lns}), bowler=next((p for p in xi_b if p["name"] == lbw), {"name": lbw}), dugout_players=dug, bowlers_list=bwl, dew_factor=dew_b, is_day_night=is_dn, deliveries=dels, match_date=dt)
                                if cal:
                                    from backend.engine.live_nlp_calibrator import anchor_gear_3a
                                    metrics1[cp]["y_s"].append(float(tot1))
                                    metrics1[cp]["p_s"].append(float(cal["proj_score"]))
                                    metrics1[cp]["lo"].append(float(cal["proj_low"]))
                                    metrics1[cp]["hi"].append(float(cal["proj_high"]))
                                    if bat1_won is not None:
                                        metrics1[cp]["y_w"].append(bat1_won)
                                        metrics1[cp]["p_w"].append(anchor_gear_3a(p0_dec, float(cal["p_bat_win"]), int(lb), fmt))

                # Innings 2 Chases (ODI / T20I) + Endgame DP check at 0.90
                if cps2 and len(innings) >= 2 and bat1_won is not None:
                    inn1 = innings[1]
                    tb2_name = inn1.get("team") or tb
                    tgt_ov = float((inn1.get("target") or {}).get("overs") or std_ov)
                    if tgt_ov >= 0.85 * std_ov:
                        chaser_won = 1 if wname == tb2_name else 0
                        c_ca, c_cb = (cb, ca) if tb2_name == tb else (ca, cb)
                        c_xia, c_xib = (xi_b, xi_a) if tb2_name == tb else (xi_a, xi_b)
                        p0_chase = (1.0 - p0_dec) if tb2_name == tb else p0_dec
                        tgt = float((inn1.get("target") or {}).get("runs") or (tot1 + 1))
                        sc2, wk2, lb2 = 0, 0, 0
                        out2, dels2 = set(), []
                        tgt2 = {cp: int(round(cp * std_ov * 6)) for cp in cps2}
                        done2 = set()
                        for ov in inn1.get("overs", []):
                            ovi = int(ov.get("over", 0))
                            lov = 0
                            for dl in ov.get("deliveries", []):
                                et = dl.get("extras", {})
                                rt = int(dl.get("runs", {}).get("total", 0))
                                rb = int(dl.get("runs", {}).get("batter", 0))
                                iw, inb = "wides" in et, "noballs" in et
                                sc2 += rt
                                if not iw and not inb:
                                    lb2 += 1
                                    lov += 1
                                for wo in dl.get("wickets", []):
                                    wk2 += 1
                                    out2.add(wo.get("player_out") or dl.get("batter", ""))
                                lst, lns, lbw = dl.get("batter", ""), dl.get("non_striker", ""), dl.get("bowler", "")
                                bs = str(p_cache.get(reg.get(lbw, ""), {}).get("bowling_style") or "")
                                dels2.append({"innings": 2, "over": ovi, "ball": max(1, lov), "runs": rt, "runs_batter": rb, "batter_runs": rb, "extras_runs": int(dl.get("runs", {}).get("extras", 0)), "bowler": lbw, "batter": lst, "is_wide": iw, "is_noball": inb, "is_wicket": 1 if dl.get("wickets") else 0, "bowling_style": bs})
                                for cp, tb_n in tgt2.items():
                                    if cp not in done2 and lb2 >= tb_n and wk2 < 10 and sc2 < tgt:
                                        done2.add(cp)
                                        ovf = lb2 / 6.0
                                        lpe = lpc.classify_live_pitch(venue_id=vkey, match_format=fmt, current_overs=int(lb2 // 6), current_balls=int(lb2 % 6), current_score=sc2, current_wickets=wk2, deliveries=dels2[-36:], match_day=1)
                                        lp = canonicalize_pitch_type(lpe.get("classified_pitch_type", "balanced"))
                                        dug = [p for p in c_xia if p["name"] not in out2 and p["name"] not in (lst, lns)]
                                        bwl = [p for p in c_xib if "bowl" in p["role"] or "all" in p["role"]][:5] or c_xib[6:]
                                        st_p = next((p for p in c_xia if p["name"] == lst), {"name": lst})
                                        bw_p = next((p for p in c_xib if p["name"] == lbw), {"name": lbw})
                                        cal2 = predict_innings2_chase_calibrated(fmt=fmt, score=sc2, wickets=wk2, overs_f=ovf, target=tgt, inn1_score=float(tot1), p0_chase_dec=p0_chase, chase_team=c_ca, defend_team=c_cb, venue_name=ven, live_pitch_type=lp, striker=st_p, non_striker=next((p for p in c_xia if p["name"] == lns), {"name": lns}), bowler=bw_p, dugout_players=dug, bowlers_list=bwl, is_day_night=is_dn, dew_factor=dew_b, deliveries=dels2, match_date=dt)
                                        if cal2:
                                            metrics2[cp]["y_w"].append(chaser_won)
                                            metrics2[cp]["p_w"].append(float(cal2["p_chase_win"]))
                                            b_rem = int(round((std_ov - ovf) * 6.0))
                                            if 1 <= b_rem <= 24:
                                                p_dp = solve_chase_endgame_dp(fmt=fmt, runs_needed=max(1, int(round(tgt - sc2))), balls_rem=b_rem, wickets_left=max(1, 10 - wk2), overs_bowled=ovf, pitch_type=lp, is_day_night=is_dn, dew_factor=dew_b, striker=st_p, bowler=bw_p, bowlers_list=bwl, scheduled_overs=std_ov)
                                                w_dp = 0.14 + 0.84 * ((24.0 - b_rem) / 23.0)
                                                metrics2[cp]["p_dp"].append((1.0 - w_dp) * float(cal2["p_chase_win"]) + w_dp * p_dp)
                                            else:
                                                metrics2[cp]["p_dp"].append(float(cal2["p_chase_win"]))

                # TEST Innings 2, 3 & 4 3-Way evaluation
                if fmt == "TEST" and outcome.get("result") not in ("no result", "abandoned", "tie"):
                    y_tcls = 2 if outcome.get("result") == "draw" else (0 if wname == ta else (1 if wname == tb else -1))
                    if y_tcls >= 0:
                        cum_lb = lb
                        inn_done = [tot1, 0, 0, 0]
                        p0_d0 = float(dual.get("p0_draw", 14.0)) / 100.0
                        for t_i in range(1, min(4, len(innings))):
                            in_t = innings[t_i]
                            ovs_t = in_t.get("overs", [])
                            tot_it_lb = sum(1 for _o in ovs_t for _dl in _o.get("deliveries", []) if "wides" not in _dl.get("extras", {}) and "noballs" not in _dl.get("extras", {}))
                            if tot_it_lb < 24:
                                continue
                            cps_t = [max(12, int(round(fr * tot_it_lb))) for fr in (0.20, 0.50, 0.80)]
                            t_sc, t_wk, t_lb, cpi = 0, 0, 0, 0
                            tb_n = in_t.get("team") or (tb if t_i == 1 else ta)
                            is_t1 = (tb_n == ta)
                            tgt_t = float((in_t.get("target") or {}).get("runs") or 0.0)
                            for _o in ovs_t:
                                for _dl in _o.get("deliveries", []):
                                    et_t = _dl.get("extras", {})
                                    t_sc += int(_dl.get("runs", {}).get("total", 0))
                                    if "wides" not in et_t and "noballs" not in et_t:
                                        t_lb += 1
                                        cum_lb += 1
                                    t_wk += len(_dl.get("wickets", []))
                                    while cpi < len(cps_t) and t_lb >= cps_t[cpi]:
                                        cpi += 1
                                        if t_wk >= 10:
                                            continue
                                        tot_ov_m = cum_lb / 6.0
                                        t_cal = predict_test_inplay_calibrated(
                                            innings_num=t_i + 1, curr_bat_is_t1=is_t1, score=float(t_sc), wickets=int(t_wk),
                                            overs_f=t_lb / 6.0, inn1_score=float(inn_done[0]), inn2_score=float(inn_done[1]),
                                            inn3_score=float(inn_done[2]), target=tgt_t, total_match_overs_elapsed=tot_ov_m,
                                            est_overs_remaining=max(5.0, 450.0 - tot_ov_m), p0_t1_dec=p0_dec, p0_draw_prob=p0_d0,
                                        )
                                        if t_cal:
                                            pv = [t_cal["p_t1_win"], t_cal["p_t2_win"], t_cal["p_draw"]]
                                            t_multi_y.append(y_tcls)
                                            t_multi_p.append(pv)
                                            t_multi_by_inn[t_i + 1][0].append(y_tcls)
                                            t_multi_by_inn[t_i + 1][1].append(pv)
                            inn_done[t_i] = t_sc

        s3_ys, s3_ps, s3_lo, s3_hi = np.array(s3_metrics["y_s"]), np.array(s3_metrics["p_s"]), np.array(s3_metrics["lo"]), np.array(s3_metrics["hi"])
        s3_out = compute_binary_calibration_metrics(np.array(s3_metrics["y_w"]), np.array(s3_metrics["p_w"]))
        s3_out.update({
            "n_sc": int(len(s3_ys)),
            "sc_mae": round(float(np.mean(np.abs(s3_ys - s3_ps))), 2) if len(s3_ys) else None,
            "sc_mape_acc": round(max(0.0, (1.0 - float(np.mean(np.abs(s3_ys - s3_ps) / np.maximum(1.0, s3_ys)))) * 100.0), 1) if len(s3_ys) else None,
            "ci_cov": round(float(np.mean((s3_ys >= s3_lo) & (s3_ys <= s3_hi)) * 100.0), 1) if len(s3_ys) else None,
        })
        fmt_out: Dict[str, Any] = {"n_matches": n_matches, "stage3_p0": s3_out, "inn1": {}, "inn2_chase": {}}
        for cp, m in metrics1.items():
            ys, ps, lo, hi = np.array(m["y_s"]), np.array(m["p_s"]), np.array(m["lo"]), np.array(m["hi"])
            wm = compute_binary_calibration_metrics(np.array(m["y_w"]), np.array(m["p_w"]))
            wm.update({
                "n_sc": int(len(ys)),
                "sc_mae": round(float(np.mean(np.abs(ys - ps))), 2) if len(ys) else None,
                "sc_mape_acc": round(max(0.0, (1.0 - float(np.mean(np.abs(ys - ps) / np.maximum(1.0, ys)))) * 100.0), 1) if len(ys) else None,
                "ci_cov": round(float(np.mean((ys >= lo) & (ys <= hi)) * 100.0), 1) if len(ys) else None,
            })
            fmt_out["inn1"][str(cp)] = wm
        for cp, m in metrics2.items():
            if not m["y_w"]:
                continue
            yw_a = np.array(m["y_w"])
            wm2 = compute_binary_calibration_metrics(yw_a, np.array(m["p_w"]))
            if m["p_dp"] and any(abs(a - b) > 1e-4 for a, b in zip(m["p_w"], m["p_dp"])):
                wm2["with_dp_endgame"] = compute_binary_calibration_metrics(yw_a, np.array(m["p_dp"]))
            fmt_out["inn2_chase"][str(cp)] = wm2
        report["formats"][fmt] = fmt_out

        if fmt == "TEST" and t_multi_y:
            tm_all = compute_test_3way_metrics(np.array(t_multi_y), np.array(t_multi_p))
            tm_by = {
                f"inn{k}": compute_test_3way_metrics(np.array(v[0]), np.array(v[1]))
                for k, v in t_multi_by_inn.items() if v[0]
            }
            report["test_multi_innings"] = {"overall": tm_all, "by_innings": tm_by}

    report["replay_nz_ind_2026_t20_1"] = audit_replay_smoothness()

    if save_json:
        OOS_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(OOS_METRICS_PATH, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full out-of-sample evaluation across CricOracle models")
    parser.add_argument("--split-date", default="2025-01-01")
    parser.add_argument("--zip-dir", default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    out = run_full_oos_evaluation(
        split_date=args.split_date,
        save_json=not args.no_save,
        zip_dir=args.zip_dir,
    )
    print(json.dumps(out, indent=2))
