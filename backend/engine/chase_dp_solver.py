"""
Exact Discrete Dynamic Programming (DP) Endgame Chase Solver
==========================================================
Computes exact integer-state P(chasing team wins | balls_rem, wkts_left, runs_needed)
for limited-overs endgames (`balls_rem <= 24`, i.e. final <= 4 overs in T20I/ODI)
using Cricsheet-calibrated GBDT delivery hazard probabilities, remaining bowler
quotas (alternating over assignments), batting tail attenuation by wicket index,
and geometric extra-delivery (wide/no-ball) self-loops.

Zero Monte Carlo seed variance, zero sklearn runtime dependency, ~1-2ms latency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.engine.cricsheet_pitch_intelligence import canonicalize_pitch_type
from backend.ml.gbdt_delivery_hazard import (
    FMT_CODE_MAP,
    PITCH_CODE_MAP,
    get_gbdt_hazard_engine,
)


def _assign_remaining_over_bowlers(
    *,
    fmt: str,
    overs_bowled: float,
    balls_rem: int,
    cur_bowler: Optional[Dict[str, Any]],
    bowlers_list: Optional[List[Dict[str, Any]]],
    scheduled_overs: float,
) -> List[Tuple[float, float]]:
    """
    Assigns likely `(bowler_econ, is_spin)` for each remaining legal ball block from the end
    backwards (or returned in forward legal ball order: slot 0 = next ball .. slot B-1 = final ball).
    Respects max quota (`4` T20I, `10` ODI scaled for shortened matches) & no consecutive overs.
    """
    f = "ODI" if "ODI" in str(fmt).upper() else "T20I"
    def_econ = 5.4 if f == "ODI" else 7.9
    max_quota = (
        max(1.0, float(scheduled_overs) / 5.0)
        if scheduled_overs and scheduled_overs > 0
        else (10.0 if f == "ODI" else 4.0)
    )

    def _info(b: Dict[str, Any]) -> Tuple[str, float, float, float]:
        name = str(b.get("id") or b.get("name") or f"b_{id(b)}")
        econ = float(b.get("t20_economy") or b.get("bowling_economy") or b.get("economy") or def_econ)
        st = str(b.get("bowling_style") or "").lower()
        is_sp = 1.0 if any(k in st for k in ("spin", "offbreak", "legbreak", "orthodox", "chinaman", "wrist", "slow")) else 0.0
        if "quota_remaining" in b and b["quota_remaining"] is not None:
            q_rem = max(0.0, float(b["quota_remaining"]))
        elif "overs_bowled" in b and b["overs_bowled"] is not None:
            q_rem = max(0.0, max_quota - float(b["overs_bowled"]))
        else:
            q_rem = max(1.0, max_quota - overs_bowled * 0.2)
        return name, max(3.5, min(14.0, econ)), is_sp, q_rem

    cur_name, cur_econ, cur_spin, cur_q = _info(cur_bowler or {})
    pool: Dict[str, List[Any]] = {}
    if cur_bowler:
        pool[cur_name] = [cur_econ, cur_spin, max(cur_q, 0.2)]
    for b in (bowlers_list or []):
        if isinstance(b, dict) and (b.get("name") or b.get("id")):
            nm, ec, sp, qr = _info(b)
            if nm not in pool:
                pool[nm] = [ec, sp, qr]
    if not pool:
        pool["default"] = [def_econ, 0.0, max_quota]

    balls_into_over = int(round(overs_bowled * 6.0)) % 6
    balls_left_cur_over = min(balls_rem, (6 - balls_into_over) if balls_into_over > 0 else 6)
    per_ball: List[Tuple[float, float]] = []

    # Complete current over with current bowler
    for _ in range(balls_left_cur_over):
        per_ball.append((cur_econ, cur_spin))
    if cur_name in pool:
        pool[cur_name][2] = max(0.0, pool[cur_name][2] - (balls_left_cur_over / 6.0))

    prev_nm = cur_name
    rem_b = balls_rem - balls_left_cur_over
    while rem_b > 0:
        n_b = min(6, rem_b)
        cands = [
            (nm, dat) for nm, dat in pool.items()
            if dat[2] >= 0.8 and (nm != prev_nm or len(pool) == 1)
        ]
        if not cands:
            cands = [(nm, dat) for nm, dat in pool.items() if nm != prev_nm or len(pool) == 1] or list(pool.items())
        # Prefer best economy bowlers with remaining death quota first
        cands.sort(key=lambda x: x[1][0])
        chosen_nm, chosen_dat = cands[0]
        for _ in range(n_b):
            per_ball.append((float(chosen_dat[0]), float(chosen_dat[1])))
        chosen_dat[2] = max(0.0, chosen_dat[2] - 1.0)
        prev_nm = chosen_nm
        rem_b -= n_b
    return per_ball


def solve_chase_endgame_dp(
    *,
    fmt: str,
    runs_needed: int,
    balls_rem: int,
    wickets_left: int,
    overs_bowled: float,
    pitch_type: str = "balanced",
    is_day_night: bool = False,
    dew_factor: float = 0.0,
    striker: Optional[Dict[str, Any]] = None,
    bowler: Optional[Dict[str, Any]] = None,
    bowlers_list: Optional[List[Dict[str, Any]]] = None,
    scheduled_overs: Optional[float] = None,
    bat_strength_mult: float = 1.0,
) -> float:
    """
    Exact backwards DP probability P(chase reaches target | runs_needed, balls_rem, wickets_left).
    Returns scalar float in [0.0, 1.0].
    """
    r_need = int(runs_needed)
    b_rem = int(balls_rem)
    w_left = int(wickets_left)
    if r_need <= 0:
        return 1.0
    if b_rem <= 0 or w_left <= 0:
        return 0.0
    if r_need > 7 * b_rem + 12:
        return 0.001

    f = "ODI" if "ODI" in str(fmt).upper() else "T20I"
    std_ov = float(scheduled_overs) if (scheduled_overs and float(scheduled_overs) > 0) else (50.0 if f == "ODI" else 20.0)
    canon_p = canonicalize_pitch_type(pitch_type)
    p_code = float(PITCH_CODE_MAP.get(canon_p, 1.0))
    f_code = float(FMT_CODE_MAP.get(f, 0))
    def_sr = 88.0 if f == "ODI" else 132.0
    def_econ = 5.4 if f == "ODI" else 7.9
    st_sr = float((striker or {}).get("overall_sr") or (striker or {}).get("t20_batting_sr") or def_sr)
    st_bf = int((striker or {}).get("balls_faced") or 12)
    st_hand_left = 1.0 if "left" in str((striker or {}).get("batting_hand") or "").lower() else 0.0
    rrr = (r_need / (b_rem / 6.0))
    rrr_p = max(-5.0, min(14.0, rrr - def_econ))

    ball_bowlers = _assign_remaining_over_bowlers(
        fmt=f,
        overs_bowled=overs_bowled,
        balls_rem=b_rem,
        cur_bowler=bowler,
        bowlers_list=bowlers_list,
        scheduled_overs=std_ov,
    )

    # Batch-predict GBDT delivery outcome vectors at unique over/bowler states (fast ~0.5ms!)
    hz = get_gbdt_hazard_engine()
    unique_keys: List[Tuple[int, float, float]] = []
    seen_k: Dict[Tuple[int, float, float], int] = {}
    ball_to_ukey: List[int] = []
    for step_idx, (ec, sp) in enumerate(ball_bowlers):
        ov_k = int(round((overs_bowled * 6.0 + step_idx) // 6))
        uk = (ov_k, round(ec, 1), sp)
        if uk not in seen_k:
            seen_k[uk] = len(unique_keys)
            unique_keys.append(uk)
        ball_to_ukey.append(seen_k[uk])

    X_q = np.zeros((len(unique_keys), 14), dtype=np.float32)
    wkts_lost_init = max(0, min(9, 10 - w_left))
    for i, (ov_k, ec, sp) in enumerate(unique_keys):
        ov_f = min(std_ov, float(ov_k) + 0.5)
        X_q[i] = [
            float(st_bf + 4),
            st_sr,
            ec,
            ov_f,
            min(1.0, ov_f / std_ov),
            float(wkts_lost_init),
            0.0,
            p_code,
            1.0 if is_day_night else 0.0,
            f_code,
            2.0,
            rrr_p,
            sp,
            st_hand_left,
        ]
    base_probs = hz.predict_probs_batch(X_q)  # shape (U, 8): [dot, one, two, three, four, six, extra, wicket]

    # Subtle dew + team batter strength modulation
    eff_dew = float(dew_factor) if is_day_night else 0.0
    dew_hit = 1.0 + max(0.0, eff_dew - 0.25) * 0.16
    dew_wkt = 1.0 - max(0.0, eff_dew - 0.25) * 0.14
    bat_m = max(0.84, min(1.18, float(bat_strength_mult)))

    # Vectorized DP state table over w = 1..10 wickets remaining (index 0..9 -> w_idx+1 wickets), r = 0..r_need
    # Row 0..w_left-1 correspond to 1..w_left wickets left
    R = min(r_need, 180)
    V = np.zeros((w_left + 1, R + 1), dtype=np.float64)
    V[1:, 0] = 1.0  # 0 runs left with >= 1 wicket -> win = 1.0

    # Wicket-index scaling across w = 1..w_left (tailenders <= 3 wickets have higher wicket risk & lower boundary hitting)
    w_arr = np.arange(1, w_left + 1, dtype=np.float64)
    tail_hit = np.where(w_arr <= 3, 0.72 + 0.08 * w_arr, 1.0) * bat_m
    tail_wkt = np.where(w_arr <= 3, 1.45 - 0.12 * w_arr, np.where(w_arr <= 5, 1.10, 0.96))

    # Pre-build padded shifts helper for fast vectorized transition: V_prev[:, max(0, r - k)]
    ones_col = np.ones((w_left, 1), dtype=np.float64)

    # Iterate backward from final ball index (b_rem - 1) down to ball index 0
    for step_idx in range(b_rem - 1, -1, -1):
        p = base_probs[ball_to_ukey[step_idx]]
        # Shape (w_left, 8) customized smoothly per remaining wickets tier
        p_mat = np.broadcast_to(p, (w_left, 8)).copy()
        p_mat[:, 4] *= tail_hit * dew_hit
        p_mat[:, 5] *= tail_hit * dew_hit
        p_mat[:, 7] *= tail_wkt * dew_wkt
        p_mat[:, 6] *= (1.0 + max(0.0, eff_dew - 0.25) * 0.25)
        p_mat /= np.maximum(1e-9, p_mat.sum(axis=1, keepdims=True))

        cur_same_w = V[1:, :]      # shape (w_left, R+1)
        cur_drop_w = V[:-1, :]     # shape (w_left, R+1), w -> w-1

        def _shift(mat: np.ndarray, k: int) -> np.ndarray:
            if k <= 0:
                return mat
            if k >= R + 1:
                return np.ones_like(mat)
            return np.concatenate([np.broadcast_to(mat[:, :1], (w_left, k)), mat[:, :-k]], axis=1)

        rhs = (
            p_mat[:, 0:1] * cur_same_w
            + p_mat[:, 1:2] * _shift(cur_same_w, 1)
            + p_mat[:, 2:3] * _shift(cur_same_w, 2)
            + p_mat[:, 3:4] * _shift(cur_same_w, 3)
            + p_mat[:, 4:5] * _shift(cur_same_w, 4)
            + p_mat[:, 5:6] * _shift(cur_same_w, 6)
            + p_mat[:, 7:8] * cur_drop_w
        )
        # Resolve exact geometric extra (wide/no-ball -> -1 run, SAME legal ball!) with 3 fixed-point passes (<1e-5 error)
        p_ex = p_mat[:, 6:7]
        V_next = rhs.copy()
        V_next[:, 0] = 1.0
        for _ in range(3):
            sh_ex = np.concatenate([ones_col, V_next[:, :-1]], axis=1)
            V_next = rhs + p_ex * sh_ex
            V_next[:, 0] = 1.0

        V[1:, :] = np.clip(V_next, 0.0, 1.0)
        V[0, :] = 0.0

    prob = float(V[w_left, R])
    return float(max(0.001, min(0.999, prob)))
