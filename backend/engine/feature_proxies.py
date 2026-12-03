"""
Layer 1: Format-Universal Cricsheet Control & False-Shot Proxies
================================================================
Shared, deterministic feature builder used identically in offline Cricsheet
training and live Stage 4 inference over the format-specific rolling window W.

Zero train-serve covariate shift: uses ONLY Cricsheet-available ball fields
(`runs_batter`, `runs_extras`, `extra_type`, `is_wicket`, `wicket_kind`,
`bowler_archetype`, `total_legal_balls`). Never reads commentary text.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

FORMAT_CONFIG: Dict[str, Dict[str, Any]] = {
    "T20":  {"ref_balls": 120, "window": 18, "decay_k": 3.2, "base_fs": 0.24, "is_test": False},
    "T20I": {"ref_balls": 120, "window": 18, "decay_k": 3.2, "base_fs": 0.24, "is_test": False},
    "ODI":  {"ref_balls": 300, "window": 24, "decay_k": 3.5, "base_fs": 0.22, "is_test": False},
    "TEST": {"ref_balls": 540, "window": 48, "decay_k": 2.5, "base_fs": 0.30, "is_test": True},
}

# Format-calibrated Empirical Bayes baseline RPO by bowler archetype
ARCHETYPE_BASE_RPO: Dict[str, Dict[str, float]] = {
    "T20":  {"pace": 8.45, "finger_spin": 7.65, "wrist_spin": 7.85},
    "T20I": {"pace": 8.20, "finger_spin": 7.35, "wrist_spin": 7.55},
    "ODI":  {"pace": 5.65, "finger_spin": 4.95, "wrist_spin": 5.25},
    "TEST": {"pace": 3.35, "finger_spin": 3.05, "wrist_spin": 3.30},
}


def normalize_format_key(fmt: Optional[str]) -> str:
    up = str(fmt or "T20I").strip().upper()
    if "TEST" in up:
        return "TEST"
    if "ODI" in up:
        return "ODI"
    if up == "T20":
        return "T20"
    return "T20I"


def infer_bowler_archetype(bowling_style: Optional[str]) -> str:
    s = str(bowling_style or "").strip().lower()
    if any(tok in s for tok in ("wrist", "legbreak", "chinaman", "lbg", "lb", "googly", "lc")):
        return "wrist_spin"
    if any(tok in s for tok in ("spin", "offbreak", "orthodox", "sla", "ob", "slow", "rm_spin")):
        return "finger_spin"
    return "pace"


def _is_legal_delivery(ball: Mapping[str, Any]) -> bool:
    extra_type = str(ball.get("extra_type") or "").strip().lower()
    if extra_type in ("wides", "wide", "noballs", "noball", "no_ball"):
        return False
    if ball.get("is_wide") or ball.get("is_noball"):
        return False
    return True


def _extract_runs_batter(ball: Mapping[str, Any]) -> int:
    val = ball.get("runs_batter")
    if val is None:
        val = ball.get("batter_runs")
    if val is None and isinstance(ball.get("runs"), Mapping):
        val = ball["runs"].get("batter")
    if val is None:
        val = ball.get("runs", 0)
    return int(val or 0)


def _extract_extra_type(ball: Mapping[str, Any]) -> Optional[str]:
    et = ball.get("extra_type")
    if et:
        low = str(et).strip().lower()
        if low in ("wide", "wides"):
            return "wides"
        if low in ("noball", "noballs", "no_ball"):
            return "noballs"
        if low in ("legbye", "legbyes", "leg_bye"):
            return "legbyes"
        if low in ("bye", "byes"):
            return "byes"
        return low
    extras_dict = ball.get("extras")
    if isinstance(extras_dict, Mapping):
        for k in ("wides", "noballs", "legbyes", "byes"):
            if k in extras_dict:
                return k
    return None


def slice_window_with_new_ball_reset(
    ball_history: Iterable[Mapping[str, Any]],
    fmt: str,
) -> List[Mapping[str, Any]]:
    """
    Returns up to the last W legal deliveries (plus interleaved extras),
    truncating at the 80-over (480 legal balls) new-ball boundary in TEST cricket.
    """
    fmt_key = normalize_format_key(fmt)
    cfg = FORMAT_CONFIG[fmt_key]
    w_legal = int(cfg["window"])
    is_test = bool(cfg["is_test"])

    balls = list(ball_history or [])
    if not balls:
        return []

    if is_test:
        # Find the most recent new-ball boundary (total_legal_balls multiple of 480)
        legal_seen = 0
        boundary_idx = 0
        for idx, b in enumerate(balls):
            tlb = b.get("total_legal_balls")
            if _is_legal_delivery(b):
                legal_seen += 1
                cur_lb = int(tlb) if tlb is not None else legal_seen
                if cur_lb > 0 and cur_lb % 480 == 0 and idx < len(balls) - 1:
                    boundary_idx = idx + 1
        balls = balls[boundary_idx:]

    # Walk backwards until W legal deliveries are collected
    selected_rev: List[Mapping[str, Any]] = []
    legal_count = 0
    for b in reversed(balls):
        selected_rev.append(b)
        if _is_legal_delivery(b):
            legal_count += 1
            if legal_count >= w_legal:
                break
    selected_rev.reverse()
    return selected_rev


def compute_cricsheet_control_proxies(
    ball_history: Iterable[Mapping[str, Any]],
    fmt: str,
    bowler_archetype_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, float]:
    """
    Computes Layer 1 Cricsheet-parity control & false-shot proxies identically
    for offline Cricsheet logs and live canonical delivery streams.
    """
    fmt_key = normalize_format_key(fmt)
    cfg = FORMAT_CONFIG[fmt_key]
    is_test = bool(cfg["is_test"])
    arch_map = bowler_archetype_map or {}
    base_rpo_tbl = ARCHETYPE_BASE_RPO[fmt_key]

    balls_all = list(ball_history or [])
    if not balls_all:
        return {
            "pad_beat_rate_w": 0.0,
            "archetype_rpo_residual_w": 0.0,
            "active_dot_streak": 0.0,
            "boundary_drought": 0.0,
            "rotation_efficiency_w": 0.0,
            "window_legal_balls": 0.0,
        }

    window_balls = slice_window_with_new_ball_reset(balls_all, fmt_key)
    n_tot = len(window_balls)
    legal_balls = [b for b in window_balls if _is_legal_delivery(b)]
    n_legal = len(legal_balls)

    # 1. Universal: pad_beat_rate_w (legbyes or byes fraction over window)
    pad_beats = sum(
        1 for b in window_balls if _extract_extra_type(b) in ("legbyes", "byes")
    )
    pad_beat_rate_w = round(pad_beats / max(1, n_tot), 4)

    # 2. Universal: archetype_rpo_residual_w (actual RPO - EB expected RPO by bowler archetype)
    total_runs_w = 0
    exp_runs_w = 0.0
    for b in window_balls:
        rb = _extract_runs_batter(b)
        re_x = int(b.get("runs_extras") or b.get("extras_runs") or 0)
        if b.get("runs_batter") is None and b.get("runs_extras") is None and isinstance(b.get("runs"), Mapping):
            re_x = int(b["runs"].get("extras", 0) or 0)
        total_runs_w += rb + re_x
        if _is_legal_delivery(b):
            bname = str(b.get("bowler_name") or b.get("bowler") or "")
            arch = arch_map.get(bname) or infer_bowler_archetype(b.get("bowling_style"))
            exp_rpo = float(base_rpo_tbl.get(arch, base_rpo_tbl["pace"]))
            exp_runs_w += exp_rpo / 6.0

    overs_w = max(1.0 / 6.0, n_legal / 6.0)
    actual_rpo_w = total_runs_w / overs_w
    expected_rpo_w = exp_runs_w / overs_w
    # Empirical Bayes shrinkage toward 0 when fewer than W legal balls observed
    eb_weight = n_legal / (n_legal + max(6.0, float(cfg["window"]) * 0.5))
    archetype_rpo_residual_w = round(eb_weight * (actual_rpo_w - expected_rpo_w), 4)

    # 3-5. White-Ball Only (zeroed in Test because leaving balls for 0 runs is positive control)
    if is_test:
        active_dot_streak = 0.0
        boundary_drought = 0.0
        rotation_efficiency_w = 0.0
    else:
        # Respect 80-over truncation? Not applicable for white-ball; walk backwards over all innings balls
        dot_streak = 0
        for b in reversed(balls_all):
            if not _is_legal_delivery(b):
                continue
            if _extract_runs_batter(b) == 0:
                dot_streak += 1
            else:
                break

        drought = 0
        for b in reversed(balls_all):
            if not _is_legal_delivery(b):
                continue
            if _extract_runs_batter(b) in (4, 6):
                break
            drought += 1

        non_boundary_legal = [b for b in legal_balls if _extract_runs_batter(b) not in (4, 6)]
        rotated = sum(1 for b in non_boundary_legal if _extract_runs_batter(b) in (1, 2, 3))
        rotation_efficiency_w = round(rotated / max(1, len(non_boundary_legal)), 4)
        active_dot_streak = float(dot_streak)
        boundary_drought = float(drought)

    return {
        "pad_beat_rate_w": pad_beat_rate_w,
        "archetype_rpo_residual_w": archetype_rpo_residual_w,
        "active_dot_streak": active_dot_streak,
        "boundary_drought": boundary_drought,
        "rotation_efficiency_w": rotation_efficiency_w,
        "window_legal_balls": float(n_legal),
    }
