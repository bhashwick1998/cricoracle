"""
Analytics Venue Intelligence Client (https://analytics.cricoracle.site/api/)
===========================================================================
Fetches, caches (6-hour TTL), and extracts upgraded seasonal venue telemetry:
1. Quarter-specific Captain's Call & recency-weighted toss prior (`captains_call`)
2. Recency-weighted Ease of Batting Index (`ebi`) & over-by-over smoothed trajectories
3. Quarterly innings score bounds (`scores`: avg_inn1, avg_inn2, high_inn1_defended, high_inn2_chased)
4. Historical Open-Meteo ERA5 weather & dew formation telemetry (`dew` + `by_condition`)
5. Venue volatility (`volatility`) for confidence interval calibration

Gracefully falls back to all-year `format_breakdowns` when a quarter is off-season
or has < 3 matches, and never blocks live requests if the upstream API is unreachable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger("analytics_venue_intelligence")

ANALYTICS_API_BASE = os.environ.get(
    "CRICORACLE_ANALYTICS_API_BASE",
    "https://analytics.cricoracle.site/api",
).rstrip("/")

CACHE_TTL_SECONDS = 6 * 3600  # 6 hours
NEGATIVE_TTL_SECONDS = 30 * 60  # 30 minutes for 404 misses
INDEX_TTL_SECONDS = 24 * 3600  # 24 hours for 353-venue directory index

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VENUES_CACHE_PATH = DATA_DIR / "analytics_venues_cache.json"
COUNTRY_ADAPT_CACHE_PATH = DATA_DIR / "analytics_country_adapt_cache.json"

_CACHE_LOCK = threading.Lock()
_VENUE_MEM_CACHE: Dict[str, Tuple[float, Optional[Dict[str, Any]]]] = {}
_VENUE_INDEX_CACHE: Tuple[float, List[Dict[str, Any]]] = (0.0, [])
_COUNTRY_ADAPT_MEM_CACHE: Dict[str, Tuple[float, Dict[str, Dict[str, Any]]]] = {}
_DISK_LOADED = False
_COUNTRY_DISK_LOADED = False

QUARTER_LABELS = {
    1: "Q1 (Jan-Mar)",
    2: "Q2 (Apr-Jun)",
    3: "Q3 (Jul-Sep)",
    4: "Q4 (Oct-Dec)",
}


def canonical_analytics_venue_id(venue_name: str) -> str:
    """
    Normalizes any live venue name to the upstream canonical `venue_id` slug:
    `'v_' + alnum_underscores[:28]` so the upstream 154-alias resolver maps
    legacy/renamed grounds automatically (e.g. Sardar Patel Stadium, Motera ->
    Narendra Modi Stadium, Ahmedabad).
    """
    raw = str(venue_name or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("v_") and re.fullmatch(r"v_[a-z0-9_]{1,28}", raw):
        return raw
    slug_body = re.sub(r"[^a-z0-9]", "_", raw)[:28]
    return f"v_{slug_body}"


def get_quarter_label(dt_or_str: Optional[Any] = None) -> str:
    """Returns the calendar quarter label matching upstream `seasonal_pitch_profiles`."""
    month: Optional[int] = None
    if isinstance(dt_or_str, datetime):
        month = dt_or_str.month
    elif isinstance(dt_or_str, str) and dt_or_str.strip():
        s = dt_or_str.strip()
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
        if m:
            try:
                month = int(m.group(2))
            except ValueError:
                month = None
        if month is None:
            try:
                month = datetime.fromisoformat(s.replace("Z", "+00:00")).month
            except Exception:
                month = None
    if month is None or not (1 <= month <= 12):
        month = datetime.now(timezone.utc).month
    q_num = ((month - 1) // 3) + 1
    return QUARTER_LABELS[q_num]


def _normalize_format_key(match_format: str) -> str:
    f = str(match_format or "ODI").strip().upper()
    if "TEST" in f:
        return "TEST"
    if "T20" in f:
        return "T20"
    return "ODI"


def _load_disk_cache_once() -> None:
    global _DISK_LOADED
    if _DISK_LOADED:
        return
    _DISK_LOADED = True
    if not VENUES_CACHE_PATH.exists():
        return
    try:
        raw = json.loads(VENUES_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            now = time.time()
            for k, entry in raw.items():
                if isinstance(entry, dict) and "venue" in entry:
                    ts = float(entry.get("ts") or now)
                    _VENUE_MEM_CACHE[str(k)] = (ts, entry.get("venue"))
    except Exception as exc:
        logger.debug(f"Could not read analytics venues disk cache: {exc}")


def _save_disk_cache() -> None:
    try:
        VENUES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            k: {"ts": ts, "venue": v}
            for k, (ts, v) in _VENUE_MEM_CACHE.items()
            if v is not None
        }
        tmp_path = VENUES_CACHE_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, VENUES_CACHE_PATH)
    except Exception as exc:
        logger.debug(f"Could not persist analytics venues disk cache: {exc}")


def _fetch_venue_index(timeout: float = 4.0) -> List[Dict[str, Any]]:
    global _VENUE_INDEX_CACHE
    now = time.time()
    with _CACHE_LOCK:
        ts, items = _VENUE_INDEX_CACHE
        if items and (now - ts) < INDEX_TTL_SECONDS:
            return items
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            r = client.get(f"{ANALYTICS_API_BASE}/venues?format=ALL")
            if r.status_code == 200:
                data = r.json()
                venues = data.get("venues") if isinstance(data, dict) else data
                if isinstance(venues, list) and venues:
                    with _CACHE_LOCK:
                        _VENUE_INDEX_CACHE = (time.time(), venues)
                    return venues
    except Exception as exc:
        logger.debug(f"Analytics venue index fetch failed: {exc}")
    return _VENUE_INDEX_CACHE[1]


def _resolve_venue_id_from_index(venue_name: str, city: Optional[str] = None, allow_network: bool = True) -> Optional[str]:
    """Resolves short DB venue names/IDs (e.g. 'wankhede', 'adelaide', 'mcg') via the 353-venue index."""
    q = re.sub(r"[^a-z0-9\s]", " ", str(venue_name or "").lower()).strip()
    c_q = re.sub(r"[^a-z0-9\s]", " ", str(city or "").lower()).strip()
    if not q and not c_q:
        return None
    short_aliases = {
        "mcg": "melbourne cricket ground",
        "scg": "sydney cricket ground",
        "gabba": "brisbane cricket ground",
        "waca": "western australia cricket association",
        "adelaide": "adelaide oval",
        "wankhede": "wankhede stadium",
        "ahmedabad": "narendra modi stadium",
        "eden gardens": "eden gardens",
        "chinnaswamy": "chinnaswamy",
        "chepauk": "chidambaram",
        "lords": "lord s",
        "the oval": "kennington oval",
        "newlands": "newlands",
        "wanderers": "wanderers",
        "centurion": "supersport park",
        "premadasa": "premadasa",
        "pallekele": "pallekele",
        "galle": "galle international",
    }
    q_exp = short_aliases.get(q, q)

    with _CACHE_LOCK:
        ts, items = _VENUE_INDEX_CACHE
    if not items and allow_network:
        items = _fetch_venue_index(timeout=3.5)
    if not items:
        return None

    best_id: Optional[str] = None
    best_score = 0
    q_tokens = set(t for t in q_exp.split() if len(t) >= 3)
    for v in items:
        vid = str(v.get("id") or "")
        vname = re.sub(r"[^a-z0-9\s]", " ", str(v.get("name") or "").lower()).strip()
        vcity = re.sub(r"[^a-z0-9\s]", " ", str(v.get("city") or "").lower()).strip()
        if not vid:
            continue
        score = 0
        if q_exp and q_exp in vname:
            score += 100 + int(v.get("total_matches") or 0)
        elif q_tokens:
            overlap = len(q_tokens & set(vname.split()))
            if overlap >= max(1, min(2, len(q_tokens))):
                score += overlap * 35 + min(30, int(v.get("total_matches") or 0))
        if c_q and c_q in vcity:
            score += 40
        if score > best_score:
            best_score = score
            best_id = vid
    return best_id if best_score >= 40 else None


def fetch_analytics_venue(
    venue_name_or_id: str,
    city: Optional[str] = None,
    allow_network: bool = True,
    timeout: float = 4.0,
) -> Optional[Dict[str, Any]]:
    """
    Fetches and caches (6h TTL) the deep venue intelligence payload from
    `GET https://analytics.cricoracle.site/api/venues/{venue_id}`.
    """
    if not venue_name_or_id or not str(venue_name_or_id).strip():
        return None

    _load_disk_cache_once()
    primary_slug = canonical_analytics_venue_id(venue_name_or_id)
    alt_slug = (
        canonical_analytics_venue_id(f"{venue_name_or_id}, {city}")
        if city and str(city).strip() and str(city).strip().lower() not in str(venue_name_or_id).lower()
        else ""
    )

    candidate_slugs = [s for s in (alt_slug, primary_slug) if s]
    now = time.time()

    with _CACHE_LOCK:
        for slug in candidate_slugs:
            if slug in _VENUE_MEM_CACHE:
                ts, cached_v = _VENUE_MEM_CACHE[slug]
                ttl = CACHE_TTL_SECONDS if cached_v is not None else NEGATIVE_TTL_SECONDS
                if (now - ts) < ttl:
                    if cached_v is not None:
                        return cached_v
                elif not allow_network and cached_v is not None:
                    # Stale-while-offline fallback
                    return cached_v

    if not allow_network:
        # Check if any cached entry matches by substring on venue name/city
        q_low = str(venue_name_or_id).strip().lower()
        with _CACHE_LOCK:
            for _k, (_ts, cv) in _VENUE_MEM_CACHE.items():
                if cv and q_low in str(cv.get("name") or "").lower():
                    return cv
        return None

    # Try direct canonical slug lookup first (handles all 332 exact IDs + 154 upstream aliases)
    resolved_venue: Optional[Dict[str, Any]] = None
    used_slug = primary_slug
    for slug in candidate_slugs:
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(f"{ANALYTICS_API_BASE}/venues/{slug}")
                if resp.status_code == 200:
                    payload = resp.json()
                    v_obj = payload.get("venue") if isinstance(payload, dict) else None
                    if isinstance(v_obj, dict) and v_obj.get("id"):
                        resolved_venue = v_obj
                        used_slug = slug
                        break
        except Exception as exc:
            logger.debug(f"Analytics venue fetch error for {slug}: {exc}")

    # Fallback: resolve short/local venue slug via 353-venue directory index
    if resolved_venue is None:
        idx_vid = _resolve_venue_id_from_index(venue_name_or_id, city=city, allow_network=allow_network)
        if idx_vid and idx_vid not in candidate_slugs:
            with _CACHE_LOCK:
                if idx_vid in _VENUE_MEM_CACHE:
                    ts, cv = _VENUE_MEM_CACHE[idx_vid]
                    if cv is not None and (now - ts) < CACHE_TTL_SECONDS:
                        resolved_venue = cv
            if resolved_venue is None:
                try:
                    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                        resp = client.get(f"{ANALYTICS_API_BASE}/venues/{idx_vid}")
                        if resp.status_code == 200:
                            payload = resp.json()
                            v_obj = payload.get("venue") if isinstance(payload, dict) else None
                            if isinstance(v_obj, dict) and v_obj.get("id"):
                                resolved_venue = v_obj
                                used_slug = idx_vid
                except Exception as exc:
                    logger.debug(f"Analytics index venue fetch error for {idx_vid}: {exc}")

    with _CACHE_LOCK:
        ts_now = time.time()
        if resolved_venue is not None:
            for slug in set(candidate_slugs + [used_slug, str(resolved_venue.get("id") or "")]):
                if slug:
                    _VENUE_MEM_CACHE[slug] = (ts_now, resolved_venue)
            _save_disk_cache()
        else:
            for slug in candidate_slugs:
                _VENUE_MEM_CACHE[slug] = (ts_now, None)

    return resolved_venue


def _parse_dew_onset(cond_block: Dict[str, Any]) -> Tuple[Optional[int], Optional[float]]:
    """Parses `inning` (e.g. '2nd Innings', '1st Innings') and `over_est` (e.g. '~Over 17')."""
    if not isinstance(cond_block, dict):
        return None, None
    inn_raw = str(cond_block.get("inning") or "").lower()
    ov_raw = str(cond_block.get("over_est") or "").lower()
    if "minimal" in inn_raw or not ov_raw or ov_raw in ("—", "-", "none", "n/a"):
        return None, None

    onset_inning: Optional[int] = None
    if "1st" in inn_raw or "first" in inn_raw:
        onset_inning = 1
    elif "2nd" in inn_raw or "second" in inn_raw:
        onset_inning = 2
    elif "session 3" in inn_raw or "night" in inn_raw:
        onset_inning = 1  # Pink-ball Test night session applies in any active innings

    onset_over: Optional[float] = None
    m = re.search(r"(\d+(?:\.\d+)?)", ov_raw)
    if m:
        try:
            onset_over = float(m.group(1))
        except ValueError:
            onset_over = None
    return onset_inning, onset_over


def extract_seasonal_venue_context(
    venue_payload: Optional[Dict[str, Any]],
    match_format: str = "ODI",
    match_date: Optional[Any] = None,
    is_day_night: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Extracts normalized seasonal toss priors, EBI trajectories, score bounds,
    ERA5 dew telemetry, and volatility for `(format, quarter)`.
    Falls back cleanly to all-year `format_breakdowns` if the quarter is off-season
    or has `< 3` matches.
    """
    if not isinstance(venue_payload, dict) or not venue_payload:
        return None

    fmt_key = _normalize_format_key(match_format)
    quarter = get_quarter_label(match_date)

    spp = venue_payload.get("seasonal_pitch_profiles") or {}
    fmt_quarters = spp.get(fmt_key) if isinstance(spp, dict) else {}
    q_data = fmt_quarters.get(quarter) if isinstance(fmt_quarters, dict) else None
    q_matches = int((q_data or {}).get("total_matches") or 0) if isinstance(q_data, dict) else 0
    use_seasonal = isinstance(q_data, dict) and q_matches >= 3

    fb = venue_payload.get("format_breakdowns") or {}
    if fmt_key == "ODI":
        cond_key = "ODI_DN" if is_day_night else "ODI_DAY"
    elif fmt_key == "T20":
        cond_key = "T20"
    else:
        cond_key = "TEST_NIGHT" if is_day_night else "TEST_DAY"

    fb_block = (
        fb.get(cond_key)
        or fb.get(f"{fmt_key}_NIGHT" if (fmt_key == "T20" and is_day_night) else fmt_key)
        or fb.get(fmt_key)
        or fb.get("ALL")
        or {}
    )
    if not isinstance(fb_block, dict):
        fb_block = {}

    source_mode = "seasonal" if use_seasonal else "format_breakdown"
    active_q = q_data if use_seasonal else (q_data if isinstance(q_data, dict) else {})

    # 1. Captain's Call & Recency-Weighted Toss Prior (shrunk toward 50% when decided < 5)
    cc_raw = (active_q.get("captains_call") or {}) if use_seasonal else {}
    decided = int(cc_raw.get("decided_matches") or fb_block.get("decided_matches") or 0)
    raw_bat1_pct = cc_raw.get("weighted_bat1st_win_pct")
    if raw_bat1_pct is None:
        raw_bat1_pct = cc_raw.get("bat1st_win_pct")
    if raw_bat1_pct is None:
        raw_bat1_pct = fb_block.get("bat1st_win_pct")
    raw_bat1_pct_f = float(raw_bat1_pct) if raw_bat1_pct is not None else 50.0
    shrink_w = min(1.0, max(0.0, decided / 5.0)) if decided > 0 else 0.0
    shrunk_bat1_pct = round(50.0 + (raw_bat1_pct_f - 50.0) * shrink_w, 2)

    if shrunk_bat1_pct >= 54.0:
        cc_code = str(cc_raw.get("code") or "BAT_FIRST")
    elif shrunk_bat1_pct <= 46.0:
        cc_code = str(cc_raw.get("code") or "FIELD_FIRST")
    else:
        cc_code = str(cc_raw.get("code") or "BALANCED")

    captains_call = {
        "code": cc_code,
        "verdict": str(cc_raw.get("verdict") or ("Win Toss & Bat First" if cc_code == "BAT_FIRST" else ("Win Toss & Field First" if cc_code == "FIELD_FIRST" else "Balanced Toss"))),
        "bat1st_win_pct": round(float(cc_raw.get("bat1st_win_pct") if cc_raw.get("bat1st_win_pct") is not None else raw_bat1_pct_f), 1),
        "weighted_bat1st_win_pct": round(raw_bat1_pct_f, 1),
        "shrunk_bat1st_win_pct": shrunk_bat1_pct,
        "bat1st_wins": int(cc_raw.get("bat1st_wins") if cc_raw.get("bat1st_wins") is not None else (fb_block.get("bat1st_wins") or 0)),
        "chase_wins": int(cc_raw.get("chase_wins") if cc_raw.get("chase_wins") is not None else (fb_block.get("chase_wins") or 0)),
        "decided_matches": decided,
    }

    # 2. Ease of Batting Index (EBI)
    ebi_raw = (active_q.get("ebi") or {}) if use_seasonal else {}
    max_overs = float(ebi_raw.get("max_overs") or (50.0 if fmt_key == "ODI" else (20.0 if fmt_key == "T20" else 90.0)))
    ebi = {
        "inn1_weighted": float(ebi_raw["inn1_weighted"]) if ebi_raw.get("inn1_weighted") is not None else None,
        "inn2_weighted": float(ebi_raw["inn2_weighted"]) if ebi_raw.get("inn2_weighted") is not None else None,
        "delta": float(ebi_raw["delta"]) if ebi_raw.get("delta") is not None else 0.0,
        "inn1_label": str(ebi_raw.get("inn1_label") or "Par"),
        "inn2_label": str(ebi_raw.get("inn2_label") or "Par"),
        "max_overs": max_overs,
        "curve_inn1": ebi_raw.get("curve_inn1") if isinstance(ebi_raw.get("curve_inn1"), list) else [],
        "curve_inn2": ebi_raw.get("curve_inn2") if isinstance(ebi_raw.get("curve_inn2"), list) else [],
    }

    # 3. Quarterly Innings Score Bounds
    scores_raw = (active_q.get("scores") or {}) if use_seasonal else {}
    fb_avg1 = fb_block.get("avg_1st_innings")
    scores = {
        "avg_inn1": float(scores_raw["avg_inn1"]) if scores_raw.get("avg_inn1") is not None else (float(fb_avg1) if fb_avg1 is not None else None),
        "high_inn1": float(scores_raw["high_inn1"]) if scores_raw.get("high_inn1") is not None else None,
        "high_inn1_defended": float(scores_raw["high_inn1_defended"]) if scores_raw.get("high_inn1_defended") is not None else None,
        "low_inn1": float(scores_raw["low_inn1"]) if scores_raw.get("low_inn1") is not None else None,
        "avg_inn2": float(scores_raw["avg_inn2"]) if scores_raw.get("avg_inn2") is not None else None,
        "high_inn2": float(scores_raw["high_inn2"]) if scores_raw.get("high_inn2") is not None else None,
        "high_inn2_chased": float(scores_raw["high_inn2_chased"]) if scores_raw.get("high_inn2_chased") is not None else None,
    }

    # 4. Historical ERA5 Weather & Dew Telemetry (city/quarter climate applies even if format sample < 3)
    dew_raw = active_q.get("dew") if isinstance(active_q.get("dew"), dict) else None
    if not dew_raw and isinstance(spp, dict):
        # Borrow same-quarter ERA5 climate from another format at the exact same venue
        for alt_fmt in ("ODI", "T20", "TEST"):
            alt_q = (spp.get(alt_fmt) or {}).get(quarter) if isinstance(spp.get(alt_fmt), dict) else None
            if isinstance(alt_q, dict) and isinstance(alt_q.get("dew"), dict):
                dew_raw = alt_q["dew"]
                break
    dew_raw = dew_raw or {}
    by_cond = dew_raw.get("by_condition") if isinstance(dew_raw.get("by_condition"), dict) else {}
    cond_dew = by_cond.get(cond_key) if isinstance(by_cond.get(cond_key), dict) else {}
    onset_inning, onset_over = _parse_dew_onset(cond_dew)

    dew = {
        "dew_severity": str(dew_raw.get("dew_severity") or "MINIMAL").upper(),
        "dew_prob_pct": float(dew_raw.get("dew_prob_pct") or 0.0),
        "eve_temp_c": dew_raw.get("eve_temp_c"),
        "eve_dew_point_c": dew_raw.get("eve_dew_point_c"),
        "eve_rh_pct": dew_raw.get("eve_rh_pct"),
        "eve_min_spread_c": dew_raw.get("eve_min_spread_c"),
        "avg_sunset_local": dew_raw.get("avg_sunset_local"),
        "condition_key": cond_key,
        "onset_time": cond_dew.get("onset_time") or dew_raw.get("avg_onset_local") or "—",
        "inning": cond_dew.get("inning") or "Minimal",
        "over_est": cond_dew.get("over_est") or "—",
        "summary": cond_dew.get("summary") or "",
        "onset_inning": onset_inning,
        "onset_over": onset_over,
    }

    volatility = float(venue_payload.get("volatility") if venue_payload.get("volatility") is not None else 50.0)
    # Map volatility 0..100 -> CI width multiplier 0.85..1.18 (centered at 50 -> 1.0)
    volatility_scale = round(max(0.85, min(1.18, 1.0 + (volatility - 50.0) / 280.0)), 3)

    return {
        "venue_id": str(venue_payload.get("id") or ""),
        "venue_name": str(venue_payload.get("name") or ""),
        "city": str(venue_payload.get("city") or ""),
        "country": str(venue_payload.get("country") or ""),
        "format": fmt_key,
        "quarter": quarter,
        "source": source_mode,
        "total_matches": q_matches if use_seasonal else int(fb_block.get("matches") or 0),
        "dominant_pitch": str(active_q.get("dominant_pitch") or fb_block.get("pitch_type") or "").lower(),
        "spin_wkt_share": active_q.get("spin_wkt_share") if use_seasonal else fb_block.get("spin_pct"),
        "pace_wkt_share": active_q.get("pace_wkt_share") if use_seasonal else fb_block.get("pace_pct"),
        "volatility": round(volatility, 1),
        "volatility_scale": volatility_scale,
        "captains_call": captains_call,
        "ebi": ebi,
        "scores": scores,
        "dew": dew,
    }


def get_seasonal_venue_context(
    venue_name_or_id: str,
    match_format: str = "ODI",
    match_date: Optional[Any] = None,
    is_day_night: bool = False,
    city: Optional[str] = None,
    allow_network: bool = True,
) -> Optional[Dict[str, Any]]:
    """Convenience wrapper: fetches cached venue payload and extracts seasonal context."""
    payload = fetch_analytics_venue(
        venue_name_or_id,
        city=city,
        allow_network=allow_network,
    )
    if not payload:
        return None
    return extract_seasonal_venue_context(
        payload,
        match_format=match_format,
        match_date=match_date,
        is_day_night=is_day_night,
    )


def interpolate_ebi_at_over(curve: List[List[float]], over: float) -> Optional[float]:
    """Linearly interpolates the smoothed EBI trajectory `[[over, ebi], ...]` at `over`."""
    if not curve or len(curve) < 2:
        return None
    pts = sorted(
        [(float(pt[0]), float(pt[1])) for pt in curve if isinstance(pt, (list, tuple)) and len(pt) >= 2],
        key=lambda x: x[0],
    )
    if len(pts) < 2:
        return None
    ov = float(over)
    if ov <= pts[0][0]:
        return pts[0][1]
    if ov >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= ov <= x1:
            if x1 <= x0:
                return y0
            t = (ov - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def interpolate_ebi_remaining_metrics(
    curve: List[List[float]],
    current_over: float,
    max_overs: float,
) -> Dict[str, Optional[float]]:
    """
    Integrates the smoothed EBI curve from `current_over` to `max_overs` to produce
    bounded remaining-overs run-rate and wicket-hazard multipliers instead of assuming
    flat scoring rates across the innings.
    """
    if not curve or len(curve) < 2 or max_overs <= 0:
        return {
            "current_over_ebi": None,
            "rem_ebi_avg": None,
            "full_ebi_avg": None,
            "rem_run_rate_mult": 1.0,
            "rem_wicket_hazard_mult": 1.0,
        }

    cur_ov = max(0.0, min(float(max_overs), float(current_over)))
    cur_ebi = interpolate_ebi_at_over(curve, cur_ov)

    # Integrate full innings and remaining overs at 1-over grid resolution
    n_full = max(2, int(round(max_overs)))
    full_vals = [
        v for ov_i in range(0, n_full + 1)
        if (v := interpolate_ebi_at_over(curve, float(ov_i))) is not None
    ]
    full_avg = sum(full_vals) / len(full_vals) if full_vals else 50.0

    rem_overs = max(0.0, float(max_overs) - cur_ov)
    if rem_overs <= 0.1:
        rem_avg = cur_ebi if cur_ebi is not None else full_avg
    else:
        steps = max(2, int(round(rem_overs)))
        rem_vals = [
            v for k in range(steps + 1)
            if (v := interpolate_ebi_at_over(curve, cur_ov + (rem_overs * k / steps))) is not None
        ]
        rem_avg = sum(rem_vals) / len(rem_vals) if rem_vals else full_avg

    # Relative remaining batting ease vs full-innings average + absolute vs format par (50.0)
    # Bounded conservatively so noisy sparse curves never create wild swings
    rel_diff = (rem_avg - full_avg) / 50.0  # typically -0.35 to +0.35
    abs_diff = (rem_avg - 50.0) / 50.0
    rr_mult = max(0.92, min(1.08, 1.0 + 0.12 * rel_diff + 0.05 * abs_diff))
    wkt_mult = max(0.92, min(1.08, 1.0 - 0.10 * rel_diff - 0.04 * abs_diff))

    return {
        "current_over_ebi": round(cur_ebi, 1) if cur_ebi is not None else None,
        "rem_ebi_avg": round(rem_avg, 1),
        "full_ebi_avg": round(full_avg, 1),
        "rem_run_rate_mult": round(rr_mult, 4),
        "rem_wicket_hazard_mult": round(wkt_mult, 4),
    }


def evaluate_era5_dew_state(
    ctx: Optional[Dict[str, Any]],
    current_innings: int,
    current_over: float,
    live_dew_confirmed: bool = False,
) -> Dict[str, Any]:
    """
    Determines whether ERA5 evening dew is active for night/day-night fixtures
    (ODI_DN, T20, TEST_NIGHT) once play crosses `(onset_inning, onset_over)`.
    """
    default_out = {
        "is_active": False,
        "severity": "MINIMAL",
        "dew_prob_pct": 0.0,
        "batting_ease_boost": 0.0,
        "spin_wicket_threat_mult": 1.0,
        "chase_log_odds_boost": 0.0,
    }
    if not isinstance(ctx, dict):
        return default_out
    dew = ctx.get("dew")
    if not isinstance(dew, dict):
        return default_out

    cond_key = str(dew.get("condition_key") or "")
    severity = str(dew.get("dew_severity") or "MINIMAL").upper()
    dew_prob = float(dew.get("dew_prob_pct") or 0.0)
    onset_inn = dew.get("onset_inning")
    onset_ov = dew.get("onset_over")

    is_night_cond = cond_key in ("ODI_DN", "T20", "TEST_NIGHT")
    sev_qualifies = severity in ("MODERATE", "HEAVY") or bool(live_dew_confirmed)
    crossed_window = False
    if onset_inn is not None and onset_ov is not None:
        if int(current_innings) > int(onset_inn):
            crossed_window = True
        elif int(current_innings) == int(onset_inn) and float(current_over) >= float(onset_ov):
            crossed_window = True
    elif live_dew_confirmed and int(current_innings) >= 2:
        crossed_window = True

    is_active = bool(is_night_cond and sev_qualifies and crossed_window)
    if not is_active:
        return {
            **default_out,
            "severity": severity,
            "dew_prob_pct": round(dew_prob, 1),
        }

    # Intensity scaled smoothly by severity & ERA5 probability
    if severity == "HEAVY":
        intensity = 1.0
    elif severity == "MODERATE":
        intensity = 0.65
    else:
        intensity = 0.45  # live_dew_confirmed override on LIGHT/MINIMAL

    prob_scale = 0.65 + 0.35 * min(1.0, max(0.0, dew_prob / 100.0))
    eff = intensity * prob_scale

    return {
        "is_active": True,
        "severity": severity,
        "dew_prob_pct": round(dew_prob, 1),
        "batting_ease_boost": round(0.06 * eff, 4),          # +3% to +6% batting ease
        "spin_wicket_threat_mult": round(1.0 - 0.16 * eff, 4),  # 10-16% reduction in spin wicket threat
        "chase_log_odds_boost": round(0.10 * eff, 4),        # modest chase win-prob boost in wet-ball overs
    }


def compute_tail_chase_penalty_log_odds(
    ctx: Optional[Dict[str, Any]],
    target: int,
    current_innings: int = 2,
) -> float:
    """
    Calibrates tail chase win probability when target exceeds the quarter's
    `high_inn2_chased`, tempered by positive `ebi.delta` (easier 2nd-innings batting).
    Returns a negative log-odds adjustment (<= 0.0).
    """
    if current_innings != 2 or target <= 0 or not isinstance(ctx, dict):
        return 0.0
    cc = ctx.get("captains_call") or {}
    scores = ctx.get("scores") or {}
    ebi = ctx.get("ebi") or {}
    decided = int(cc.get("decided_matches") or 0)
    high_chased = scores.get("high_inn2_chased")
    if decided < 3 or high_chased is None or float(high_chased) <= 0:
        return 0.0

    excess = float(target) - float(high_chased)
    if excess <= 0.0:
        return 0.0

    fmt = str(ctx.get("format") or "ODI").upper()
    scale_runs = 45.0 if fmt == "ODI" else 28.0
    sample_w = min(1.0, decided / 8.0)
    raw_pen = min(0.32, (excess / scale_runs) * 0.14 * sample_w)

    # Temper penalty when EBI delta indicates chasing is genuinely easier recently
    ebi_delta = float(ebi.get("delta") or 0.0)
    if ebi_delta > 0.0:
        temper = max(0.35, 1.0 - (ebi_delta / 25.0))
        raw_pen *= temper
    return -round(raw_pen, 4)


def build_ui_venue_telemetry(
    ctx: Optional[Dict[str, Any]],
    current_innings: int = 1,
    current_over: float = 0.0,
    live_dew_confirmed: bool = False,
) -> Optional[Dict[str, Any]]:
    """Builds the explainable UI payload surfaced on live match pages."""
    if not isinstance(ctx, dict):
        return None
    ebi = ctx.get("ebi") or {}
    scores = ctx.get("scores") or {}
    cc = ctx.get("captains_call") or {}
    dew = ctx.get("dew") or {}

    active_curve = ebi.get("curve_inn2") if int(current_innings) == 2 else ebi.get("curve_inn1")
    cur_over_ebi = interpolate_ebi_at_over(active_curve or [], float(current_over))
    dew_state = evaluate_era5_dew_state(
        ctx,
        current_innings=current_innings,
        current_over=current_over,
        live_dew_confirmed=live_dew_confirmed,
    )

    return {
        "venue_id": ctx.get("venue_id"),
        "venue_name": ctx.get("venue_name"),
        "quarter": ctx.get("quarter"),
        "source": ctx.get("source"),
        "total_matches": ctx.get("total_matches", 0),
        "volatility": ctx.get("volatility", 50.0),
        "captains_call": {
            "code": cc.get("code"),
            "verdict": cc.get("verdict"),
            "weighted_bat1st_win_pct": cc.get("weighted_bat1st_win_pct"),
            "shrunk_bat1st_win_pct": cc.get("shrunk_bat1st_win_pct"),
            "decided_matches": cc.get("decided_matches", 0),
        },
        "ebi": {
            "inn1_weighted": ebi.get("inn1_weighted"),
            "inn2_weighted": ebi.get("inn2_weighted"),
            "delta": ebi.get("delta"),
            "inn1_label": ebi.get("inn1_label"),
            "inn2_label": ebi.get("inn2_label"),
            "current_over_ebi": round(cur_over_ebi, 1) if cur_over_ebi is not None else None,
        },
        "seasonal_par": {
            "avg_inn1": scores.get("avg_inn1"),
            "avg_inn2": scores.get("avg_inn2"),
            "high_inn1_defended": scores.get("high_inn1_defended"),
            "high_inn2_chased": scores.get("high_inn2_chased"),
        },
        "dew": {
            "dew_severity": dew.get("dew_severity"),
            "dew_prob_pct": dew.get("dew_prob_pct"),
            "onset_time": dew.get("onset_time"),
            "inning": dew.get("inning"),
            "over_est": dew.get("over_est"),
            "summary": dew.get("summary"),
            "condition_key": dew.get("condition_key"),
            "is_active_now": dew_state["is_active"],
            "eve_temp_c": dew.get("eve_temp_c"),
            "eve_rh_pct": dew.get("eve_rh_pct"),
        },
    }


def _load_country_adapt_disk_once() -> None:
    global _COUNTRY_DISK_LOADED
    if _COUNTRY_DISK_LOADED:
        return
    _COUNTRY_DISK_LOADED = True
    if not COUNTRY_ADAPT_CACHE_PATH.exists():
        return
    try:
        raw = json.loads(COUNTRY_ADAPT_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            now = time.time()
            for fmt_k, entry in raw.items():
                if isinstance(entry, dict) and isinstance(entry.get("countries"), dict):
                    _COUNTRY_ADAPT_MEM_CACHE[str(fmt_k)] = (float(entry.get("ts") or now), entry["countries"])
    except Exception as exc:
        logger.debug(f"Could not load country adaptability disk cache: {exc}")


def _save_country_adapt_disk() -> None:
    try:
        COUNTRY_ADAPT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: {"ts": ts, "countries": mp} for k, (ts, mp) in _COUNTRY_ADAPT_MEM_CACHE.items() if mp}
        tmp = COUNTRY_ADAPT_CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, COUNTRY_ADAPT_CACHE_PATH)
    except Exception as exc:
        logger.debug(f"Could not save country adaptability disk cache: {exc}")


def fetch_analytics_country_adaptability(
    match_format: str = "ODI",
    allow_network: bool = True,
    timeout: float = 8.0,
) -> Dict[str, Dict[str, Any]]:
    """Fetches and caches (6h TTL) country adaptability profiles by format from analytics.cricoracle.site."""
    _load_country_adapt_disk_once()
    fmt_key = _normalize_format_key(match_format)
    now = time.time()
    with _CACHE_LOCK:
        if fmt_key in _COUNTRY_ADAPT_MEM_CACHE:
            ts, mp = _COUNTRY_ADAPT_MEM_CACHE[fmt_key]
            if mp and ((now - ts) < CACHE_TTL_SECONDS or not allow_network):
                return mp
    if not allow_network:
        return {}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(f"{ANALYTICS_API_BASE}/adaptability/countries?format={fmt_key}&gender=MALE")
            if resp.status_code == 200:
                data = resp.json()
                c_list = data.get("countries") if isinstance(data, dict) else data
                if isinstance(c_list, list) and c_list:
                    by_code = {}
                    for item in c_list:
                        cid = str(item.get("country_id") or "").strip().upper()
                        if cid:
                            by_code[cid] = item
                    if by_code:
                        with _CACHE_LOCK:
                            _COUNTRY_ADAPT_MEM_CACHE[fmt_key] = (time.time(), by_code)
                            _save_country_adapt_disk()
                        return by_code
    except Exception as exc:
        logger.debug(f"Analytics country adaptability fetch failed for {fmt_key}: {exc}")
    return _COUNTRY_ADAPT_MEM_CACHE.get(fmt_key, (0.0, {}))[1]


def get_analytics_country_adapt_score(
    team_code: str,
    match_format: str = "ODI",
    pitch_type: str = "balanced",
    allow_network: bool = False,
) -> Optional[float]:
    """Returns a 0-100 country adaptability score combining overall score + surface-specific avg/sr."""
    mp = fetch_analytics_country_adaptability(match_format=match_format, allow_network=allow_network)
    if not mp:
        return None
    _code_map = {"SA": "RSA", "NZ": "NZL", "WI": "WIN", "SL": "SRI"}
    tc = str(team_code or "").strip().upper()
    rec = mp.get(tc) or mp.get(_code_map.get(tc, ""))
    if not isinstance(rec, dict):
        return None
    base_score = float(rec.get("score") or 50.0)
    pt = str(pitch_type or "balanced").strip().lower()
    if pt not in ("flat", "bouncy", "balanced", "green", "dusty"):
        pt = "balanced"
    surf_avg = rec.get(f"{pt}_avg")
    surf_balls = int(rec.get(f"{pt}_balls") or 0)
    if surf_avg is not None and surf_balls >= 180:
        fmt_key = _normalize_format_key(match_format)
        ref_avg = 32.0 if fmt_key == "ODI" else (24.0 if fmt_key == "T20" else 34.0)
        surf_score = max(25.0, min(85.0, 50.0 + (float(surf_avg) - ref_avg) * 1.1))
        w_s = min(0.45, surf_balls / 2500.0)
        return round((1.0 - w_s) * base_score + w_s * surf_score, 2)
    return round(base_score, 2)
