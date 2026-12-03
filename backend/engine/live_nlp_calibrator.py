"""
Layer 2: Scraped Commentary NLP & Format-Specific Prior Shrinkage
================================================================
Uses scraped live commentary ONLY post-hoc at inference time (never inside
Cricsheet-trained models) to modulate prior shrinkage weights and 8-class
delivery hazard multipliers.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .feature_proxies import (
    FORMAT_CONFIG,
    normalize_format_key,
    slice_window_with_new_ball_reset,
)

FALSE_SHOT_REGEX = re.compile(
    r"\b(edg(ed|es|ing)|beaten|beats the bat|missed|play(s|ed) and miss|"
    r"leading edge|inside edge|outside edge|thick edge|top edge|nick(ed|s)?|"
    r"spliced|jammed|in the air|dropped|half[- ]chance|swing and a miss)\b",
    re.IGNORECASE,
)

CLEAN_CONTROL_REGEX = re.compile(
    r"\b(middled|timed|cracked|punched|caressed|driven|pierces|gap|"
    r"out of the middle|left alone|well left|shoulders arms)\b",
    re.IGNORECASE,
)


def extract_nlp_false_shot_rate(
    ball_history: Iterable[Mapping[str, Any]],
    fmt: str,
) -> Optional[float]:
    """
    Scores scraped commentary_text over the format rolling window W (truncated at
    80-over new-ball boundaries in Tests). Returns None when no commentary exists.
    """
    fmt_key = normalize_format_key(fmt)
    window_balls = slice_window_with_new_ball_reset(ball_history, fmt_key)
    scores: List[float] = []

    for b in window_balls:
        txt = b.get("commentary_text") or b.get("commentary")
        if txt is None or not str(txt).strip():
            continue
        txt_s = str(txt)
        is_wkt = bool(b.get("is_wicket"))
        wkt_kind = str(b.get("wicket_kind") or "").lower()
        runs_bat = int(b.get("runs_batter") or b.get("batter_runs") or 0)
        has_fs = bool(FALSE_SHOT_REGEX.search(txt_s))

        if is_wkt and "run out" not in wkt_kind:
            scores.append(1.0)
        elif has_fs:
            scores.append(1.0)
        elif runs_bat in (4, 6) and not has_fs:
            scores.append(0.0)
        elif CLEAN_CONTROL_REGEX.search(txt_s):
            scores.append(0.0)
        else:
            scores.append(0.35)

    if not scores:
        return None
    return round(float(sum(scores) / len(scores)), 4)


def compute_prior_weight(
    balls_bowled: int,
    fmt: str,
    live_nlp_fs_rate: Optional[float] = None,
) -> float:
    """Computes dynamic Stage 3 prior weight w_prior in [0.05, 0.95] (or exp(-k*f))."""
    fmt_key = normalize_format_key(fmt)
    cfg = FORMAT_CONFIG[fmt_key]
    f = min(1.5, max(0.0, float(balls_bowled) / float(cfg["ref_balls"])))
    base_w = math.exp(-float(cfg["decay_k"]) * f)
    if live_nlp_fs_rate is not None:
        hazard_excess = max(0.0, float(live_nlp_fs_rate) - float(cfg["base_fs"]))
        trust_boost = min(0.25, hazard_excess * 1.5)
        return float(max(0.05, min(0.95, base_w - trust_boost)))
    return float(max(0.0, min(1.0, base_w)))


def _logit(p: float) -> float:
    p_c = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(z: float) -> float:
    z_c = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z_c))


def anchor_gear_3a(
    p0: float,
    p_raw_3a: float,
    balls_bowled: int,
    fmt: str,
    live_nlp_fs_rate: Optional[float] = None,
) -> float:
    """Binary log-odds shrinkage anchoring early Gear 3A to Stage 3 P_0."""
    w_prior = compute_prior_weight(balls_bowled, fmt, live_nlp_fs_rate=live_nlp_fs_rate)
    z_blended = w_prior * _logit(p0) + (1.0 - w_prior) * _logit(p_raw_3a)
    return float(max(0.005, min(0.995, _sigmoid(z_blended))))


def anchor_gear_3t(
    p0_vec: Sequence[float],
    p_raw_3t: Sequence[float],
    balls_bowled: int,
    fmt: str = "TEST",
    live_nlp_fs_rate: Optional[float] = None,
) -> List[float]:
    """
    Test 3-way softmax log-ratio shrinkage [P(Bat1), P(Bat2), P(Draw)] preserving
    the simplex (sum == 1.0) during Test Innings 1.
    """
    w_prior = compute_prior_weight(balls_bowled, fmt, live_nlp_fs_rate=live_nlp_fs_rate)
    p0_arr = np.clip(np.asarray(p0_vec, dtype=float), 1e-6, 1.0)
    p0_arr /= np.sum(p0_arr)
    pr_arr = np.clip(np.asarray(p_raw_3t, dtype=float), 1e-6, 1.0)
    pr_arr /= np.sum(pr_arr)
    log_p = w_prior * np.log(p0_arr) + (1.0 - w_prior) * np.log(pr_arr)
    log_p -= np.max(log_p)
    probs = np.exp(log_p)
    probs /= np.sum(probs)
    return [float(x) for x in probs]


def modulate_gear_3b_hazard(
    probs_8class: Sequence[float],
    live_nlp_fs_rate: Optional[float],
    fmt: str,
    wicket_indices: Sequence[int] = (7,),
) -> List[float]:
    """
    Scales Gear 3B 8-class wicket hazard probability by live false-shot excess
    and re-normalizes the 8-class outcome distribution cleanly.
    """
    arr = np.clip(np.asarray(probs_8class, dtype=float), 1e-9, 1.0)
    arr /= np.sum(arr)
    if live_nlp_fs_rate is None:
        return [float(x) for x in arr]
    fmt_key = normalize_format_key(fmt)
    base_fs = float(FORMAT_CONFIG[fmt_key]["base_fs"])
    mult = max(0.85, min(1.30, 1.0 + 0.6 * (float(live_nlp_fs_rate) - base_fs)))
    for idx in wicket_indices:
        if 0 <= int(idx) < len(arr):
            arr[int(idx)] *= mult
    arr /= np.sum(arr)
    return [float(x) for x in arr]
