"""
Trains Real Cricsheet Multinomial GBDT Delivery Hazard Model (`delivery_hazard_lgb.pkl`)
strictly on pre-cutoff Cricsheet deliveries (`< 2025-01-01`) across T20I, ODI, TEST, and IPL.

Outputs a 100% scikit-learn-free portable `lgb.Booster` model string artifact for Render production.

Usage:
    python -m backend.ml.train_delivery_hazard --cutoff-date 2025-01-01
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.render_analytics_bridge import _load_players_cache
from backend.engine.stage3_ground_pitch_model import load_stage3_calibrated_priors
from backend.ml.evaluate_stage3_scores import classify_match_pitch_telemetry, resolve_cricsheet_zip_dir

DELIVERY_HAZARD_MODEL_PATH = Path(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "piml_models", "delivery_hazard_lgb.pkl"))
)

HAZARD_OUTCOMES = ["dot", "one", "two", "three", "four", "six", "extra", "wicket"]
HAZARD_FEAT_NAMES = [
    "balls_faced",
    "batter_sr",
    "bowler_econ",
    "overs_bowled",
    "prog",
    "wickets_lost",
    "consecutive_dots",
    "pitch_code",
    "is_day_night",
    "fmt_code",
    "innings_num",
    "rrr_pressure",
    "is_spin",
    "bat_hand_left",
]

PITCH_MAP = {"flat": 0, "balanced": 1, "bouncy": 2, "green": 3, "dusty": 4}
FMT_CODE_MAP = {"T20": 0, "T20I": 0, "ODI": 1, "TEST": 2}


def _extract_deliveries_from_zip(
    zip_path: Path,
    fmt: str,
    cutoff_date: str,
    min_date: str,
    max_rows_per_fmt: int,
    priors: Dict[str, Any],
    p_cache: Dict[str, Any],
    rng: np.random.Generator,
    is_franchise: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    render_fmt = "TEST" if fmt == "TEST" else ("ODI" if fmt == "ODI" else "T20")
    fmt_priors_key = "T20I" if fmt in ("T20", "T20I") else fmt
    s3_bat = priors.get(fmt_priors_key, {}).get("player_bat_adapt", {})
    s3_bowl = priors.get(fmt_priors_key, {}).get("player_bowl_adapt", {})

    std_ov = 20.0 if fmt in ("T20", "T20I") else (50.0 if fmt == "ODI" else 110.0)
    def_sr = 131.0 if fmt in ("T20", "T20I") else (88.0 if fmt == "ODI" else 54.0)
    def_econ = 7.9 if fmt in ("T20", "T20I") else (5.4 if fmt == "ODI" else 3.25)
    fmt_code = float(FMT_CODE_MAP[fmt])
    par_rpo = def_econ

    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    dates_out: List[str] = []

    keep_prob = 0.40 if (not is_franchise and fmt != "TEST") else (0.14 if is_franchise else 0.16)
    with zipfile.ZipFile(zip_path, "r") as z:
        files = sorted(fn for fn in z.namelist() if fn.endswith(".json"))
        for fn in files:
            d = json.loads(z.read(fn))
            info = d.get("info", {})
            if info.get("gender") != "male":
                continue
            dt = (info.get("dates") or [""])[0]
            if not dt or dt < min_date or dt >= cutoff_date:
                continue
            outcome = info.get("outcome", {})
            if outcome.get("result") in ("no result", "abandoned"):
                continue

            pitch_str = classify_match_pitch_telemetry(d, fmt_priors_key, p_cache)
            p_code = float(PITCH_MAP.get(pitch_str, 1))
            reg = info.get("registry", {}).get("people", {})
            innings = d.get("innings", [])
            is_dn = 1.0 if (fmt in ("T20", "T20I", "ODI") and (is_franchise or "T20" in fmt)) else 0.0

            inn1_total = 0
            for inn_idx, inn in enumerate(innings):
                inn_num = inn_idx + 1
                score, wkts, legal_balls = 0, 0, 0
                consec_dots = 0
                batter_bf: Dict[str, int] = defaultdict(int)
                if inn_idx == 1:
                    target = inn1_total + 1
                else:
                    target = None

                for ov in inn.get("overs", []):
                    for dl in ov.get("deliveries", []):
                        bn = dl.get("batter", "")
                        bwn = dl.get("bowler", "")
                        et = dl.get("extras", {})
                        r_tot = int(dl.get("runs", {}).get("total", 0))
                        r_bat = int(dl.get("runs", {}).get("batter", 0))
                        is_w = "wides" in et
                        is_nb = "noballs" in et
                        is_legal = (not is_w and not is_nb)

                        wk_list = dl.get("wickets", [])
                        if wk_list:
                            lbl = 7
                        elif is_w or is_nb:
                            lbl = 6
                        elif r_bat == 6:
                            lbl = 5
                        elif r_bat == 4:
                            lbl = 4
                        elif r_tot == 0:
                            lbl = 0
                        elif r_tot == 1:
                            lbl = 1
                        elif r_tot == 2:
                            lbl = 2
                        else:
                            lbl = 3

                        cur_bf = batter_bf[bn]
                        overs_f = legal_balls / 6.0
                        prog = min(1.0, overs_f / std_ov)
                        if fmt in ("T20", "T20I", "ODI") and inn_num == 2 and target is not None:
                            balls_rem = max(1, int(std_ov * 6) - legal_balls)
                            rrr = max(0.0, target - score) / (balls_rem / 6.0)
                            rrr_p = max(-5.0, min(14.0, rrr - par_rpo))
                        else:
                            rrr_p = 0.0

                        if rng.random() < keep_prob:
                            pid_b = reg.get(bn, "")
                            pid_bw = reg.get(bwn, "")
                            fb_b = s3_bat.get(pid_b, {})
                            fb_bw = s3_bowl.get(pid_bw, {})
                            r_b = p_cache.get(pid_b, {})
                            r_bw = p_cache.get(pid_bw, {})

                            if fb_b and float(fb_b.get("balls") or 0.0) >= 15.0 and fb_b.get("sr"):
                                wb = float(fb_b["balls"]) / (float(fb_b["balls"]) + 80.0)
                                b_sr = wb * float(fb_b["sr"]) + (1.0 - wb) * def_sr
                            else:
                                b_sr = def_sr
                            if fb_bw and float(fb_bw.get("balls") or 0.0) >= 18.0 and fb_bw.get("econ"):
                                wb_w = float(fb_bw["balls"]) / (float(fb_bw["balls"]) + 90.0)
                                bw_econ = wb_w * float(fb_bw["econ"]) + (1.0 - wb_w) * def_econ
                            else:
                                bw_econ = def_econ

                            bw_style = str(r_bw.get("bowling_style") or "").lower()
                            is_spin = 1.0 if any(k in bw_style for k in ("spin", "offbreak", "legbreak", "orthodox", "chinaman", "wrist", "slow")) else 0.0
                            bat_style = str(r_b.get("batting_style") or "").lower()
                            is_lhb = 1.0 if "left" in bat_style else 0.0

                            X_rows.append([
                                float(cur_bf),
                                float(b_sr),
                                float(bw_econ),
                                float(overs_f),
                                float(prog),
                                float(min(9, wkts)),
                                float(min(6, consec_dots)),
                                p_code,
                                is_dn,
                                fmt_code,
                                float(min(4, inn_num)),
                                float(rrr_p),
                                is_spin,
                                is_lhb,
                            ])
                            y_rows.append(lbl)
                            dates_out.append(dt)

                        score += r_tot
                        if not is_w:
                            batter_bf[bn] += 1
                        if is_legal:
                            legal_balls += 1
                            if r_tot == 0 and not wk_list:
                                consec_dots += 1
                            else:
                                consec_dots = 0
                        wkts += len(wk_list)
                if inn_idx == 0:
                    inn1_total = score

    if not X_rows:
        return np.zeros((0, len(HAZARD_FEAT_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.int32), []
    X_arr = np.asarray(X_rows, dtype=np.float32)
    y_arr = np.asarray(y_rows, dtype=np.int32)
    if len(X_arr) > max_rows_per_fmt:
        idx = rng.choice(len(X_arr), size=max_rows_per_fmt, replace=False)
        X_arr = X_arr[idx]
        y_arr = y_arr[idx]
        dates_out = [dates_out[i] for i in idx]
    return X_arr, y_arr, dates_out


def train_delivery_hazard_model(
    cutoff_date: str = "2025-01-01",
    min_date: str = "2014-01-01",
    zip_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Trains portable 8-class LightGBM delivery hazard model strictly on Cricsheet `< cutoff_date`."""
    rng = np.random.default_rng(42)
    zip_root = resolve_cricsheet_zip_dir(zip_dir)
    priors = load_stage3_calibrated_priors()
    X_parts, y_parts, dt_parts = [], [], []

    sources = [
        ("T20I", "t20s_male_json.zip", "T20", 170000, False),
        ("T20", "ipl_male_json.zip", "T20", 90000, True),
        ("ODI", "odis_male_json.zip", "ODI", 130000, False),
        ("TEST", "tests_male_json.zip", "TEST", 90000, False),
    ]
    for fmt, zname, r_fmt, cap, is_fr in sources:
        zp = zip_root / zname
        if not zp.exists():
            continue
        p_cache = _load_players_cache(r_fmt)
        Xf, yf, dtf = _extract_deliveries_from_zip(
            zp, fmt, cutoff_date=cutoff_date, min_date=min_date,
            max_rows_per_fmt=cap, priors=priors, p_cache=p_cache, rng=rng, is_franchise=is_fr,
        )
        print(f"Loaded {len(Xf)} deliveries from {zname} ({fmt})")
        if len(Xf) > 0:
            X_parts.append(Xf)
            y_parts.append(yf)
            dt_parts.extend(dtf)

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)
    dt_arr = np.array(dt_parts)

    # Strict chronological split inside pre-cutoff window: final 365 days before cutoff for early stopping
    val_start = (datetime.fromisoformat(cutoff_date) - timedelta(days=366)).strftime("%Y-%m-%d")
    val_mask = dt_arr >= val_start
    if int(np.sum(val_mask)) < 500 or int(np.sum(~val_mask)) < 500:
        split_idx = max(1, int(len(dt_arr) * 0.85))
        order = np.argsort(dt_arr)
        val_mask = np.zeros(len(dt_arr), dtype=bool)
        val_mask[order[split_idx:]] = True
    tr_mask = ~val_mask
    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    X_va, y_va = X_all[val_mask], y_all[val_mask]

    d_train = lgb.Dataset(X_tr, label=y_tr, feature_name=HAZARD_FEAT_NAMES)
    d_val = lgb.Dataset(X_va, label=y_va, reference=d_train)
    params = {
        "objective": "multiclass",
        "num_class": 8,
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 120,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 5.0,
        "n_jobs": 4,
        "seed": 42,
        "verbose": -1,
    }
    bst = lgb.train(
        params,
        d_train,
        num_boost_round=220,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )

    val_probs = bst.predict(X_va)
    val_ll = float(-np.mean(np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-6, 1.0))))
    emp_priors = np.bincount(y_tr, minlength=8).astype(float) / max(1, len(y_tr))
    base_ll = float(-np.mean(np.log(np.clip(emp_priors[y_va], 1e-6, 1.0))))

    # Evaluate on strict OOS Cricsheet T20I & ODI >= cutoff_date
    oos_metrics: Dict[str, Any] = {}
    for fmt, zname, r_fmt in [("T20I", "t20s_male_json.zip", "T20"), ("ODI", "odis_male_json.zip", "ODI")]:
        zp = zip_root / zname
        if not zp.exists():
            continue
        p_cache = _load_players_cache(r_fmt)
        X_oos, y_oos, _ = _extract_deliveries_from_zip(
            zp, fmt, cutoff_date="2099-01-01", min_date=cutoff_date,
            max_rows_per_fmt=60000, priors=priors, p_cache=p_cache, rng=np.random.default_rng(7), is_franchise=False,
        )
        if len(X_oos) > 0:
            p_oos = bst.predict(X_oos)
            ll_oos = float(-np.mean(np.log(np.clip(p_oos[np.arange(len(y_oos)), y_oos], 1e-6, 1.0))))
            brier_wkt = float(np.mean((p_oos[:, 7] - (y_oos == 7).astype(float)) ** 2))
            oos_metrics[fmt] = {
                "n_deliveries": int(len(y_oos)),
                "multi_logloss": round(ll_oos, 4),
                "wicket_rate_actual": round(float(np.mean(y_oos == 7)), 4),
                "wicket_rate_pred": round(float(np.mean(p_oos[:, 7])), 4),
                "wicket_brier": round(brier_wkt, 5),
                "exp_runs_actual": round(float(np.mean(np.choose(y_oos, [0, 1, 2, 3, 4, 6, 1, 0]))), 4),
                "exp_runs_pred": round(float(np.mean(p_oos @ np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 1.15, 0.0]))), 4),
            }

    payload = {
        "kind": "lgb_multiclass",
        "version": "cricsheet_2014_2024_v1",
        "cutoff_date": cutoff_date,
        "feature_names": HAZARD_FEAT_NAMES,
        "outcomes": HAZARD_OUTCOMES,
        "n_train": int(len(X_tr)),
        "n_val_2024": int(len(X_va)),
        "best_iteration": int(bst.best_iteration or 180),
        "val_2024_logloss": round(val_ll, 4),
        "clim_2024_logloss": round(base_ll, 4),
        "oos_metrics": oos_metrics,
        "model_str": bst.model_to_string(),
    }
    DELIVERY_HAZARD_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DELIVERY_HAZARD_MODEL_PATH, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    return {k: v for k, v in payload.items() if k != "model_str"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff-date", default="2025-01-01")
    parser.add_argument("--min-date", default="2014-01-01")
    parser.add_argument("--zip-dir", default=None)
    args = parser.parse_args()
    summary = train_delivery_hazard_model(
        cutoff_date=args.cutoff_date,
        min_date=args.min_date,
        zip_dir=args.zip_dir,
    )
    print(json.dumps(summary, indent=2))
