"""
Automated Facebook Page Publisher via Meta Graph API (v21.0)
============================================================
Publishes CricOracle 1080x1080 graphics + summary text directly to a Facebook Page:
1. Automatically on Stage 3 Pre-Play Lock (XI_AND_TOSS_LOCKED)
2. Automatically on Live Match Milestones (Powerplay, 10/15/25/40 overs, Innings Break, Major WPA swings, Match End)
3. Manually in 1-click from the Admin Studio (POST /api/admin/facebook/publish)

Required environment variables:
  FB_PAGE_ID            - Numeric Facebook Page ID
  FB_PAGE_ACCESS_TOKEN  - Long-lived Facebook Page Access Token (pages_manage_posts, pages_read_engagement)
Optional:
  FB_AUTO_PUBLISH_ENABLED - "true" (default when credentials exist) or "false"
  FB_GRAPH_API_VERSION    - default "v21.0"
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("cricoracle.facebook_publisher")

_fb_scheduler_task: Optional[asyncio.Task] = None
_fb_poll_lock = asyncio.Lock()
_fb_claim_lock = asyncio.Lock()

GRAPH_API_VERSION = os.getenv("FB_GRAPH_API_VERSION", "v21.0").strip() or "v21.0"
POLL_INTERVAL_SECONDS = int(os.getenv("FB_AUTO_PUBLISH_POLL_SECONDS", "60"))
MAX_FB_PUBLISH_ATTEMPTS = int(os.getenv("FB_MAX_PUBLISH_ATTEMPTS", "3"))
FB_RETRY_BACKOFF_SECONDS = int(os.getenv("FB_RETRY_BACKOFF_SECONDS", "900"))


def get_facebook_config() -> Dict[str, Any]:
    page_id = os.getenv("FB_PAGE_ID", "").strip()
    token = os.getenv("FB_PAGE_ACCESS_TOKEN", "").strip()
    configured = bool(page_id and token)
    raw_enabled = os.getenv("FB_AUTO_PUBLISH_ENABLED", "true").strip().lower()
    auto_enabled = configured and raw_enabled in ("1", "true", "yes", "on")
    return {
        "configured": configured,
        "auto_publish_enabled": auto_enabled,
        "page_id_masked": f"...{page_id[-4:]}" if len(page_id) > 4 else ("set" if page_id else ""),
        "graph_api_version": GRAPH_API_VERSION,
    }


async def ensure_facebook_log_table(conn: Any) -> None:
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS facebook_publish_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL,
            event_key TEXT NOT NULL,
            card_type TEXT NOT NULL,
            fb_post_id TEXT,
            status TEXT NOT NULL,
            error_message TEXT,
            caption TEXT,
            attempts INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            UNIQUE(match_id, event_key)
        )
        """
    )
    async with conn.execute("PRAGMA table_info(facebook_publish_log)") as cur:
        cols = [r[1] for r in await cur.fetchall()]
    if "attempts" not in cols:
        await conn.execute("ALTER TABLE facebook_publish_log ADD COLUMN attempts INTEGER DEFAULT 0")
    await conn.commit()


async def publish_photo_to_facebook_page(
    png_bytes: bytes,
    caption: str,
    filename: str = "cricoracle-card.png",
) -> Dict[str, Any]:
    """Uploads a PNG + caption directly to the configured Facebook Page via Meta Graph API."""
    page_id = os.getenv("FB_PAGE_ID", "").strip()
    token = os.getenv("FB_PAGE_ACCESS_TOKEN", "").strip()
    if not page_id or not token:
        raise RuntimeError("FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be set to publish to Facebook.")

    endpoint = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{page_id}/photos"
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            endpoint,
            data={
                "caption": caption,
                "access_token": token,
                "published": "true",
            },
            files={
                "source": (filename, png_bytes, "image/png"),
            },
        )
    try:
        payload = resp.json()
    except Exception:
        payload = {"raw": resp.text}

    if resp.status_code >= 400 or "error" in payload:
        err_msg = (
            payload.get("error", {}).get("message")
            if isinstance(payload.get("error"), dict)
            else str(payload)
        )
        raise RuntimeError(f"Facebook Graph API error ({resp.status_code}): {err_msg}")

    return {
        "ok": True,
        "photo_id": payload.get("id"),
        "post_id": payload.get("post_id") or payload.get("id"),
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> str:
    if max_w <= 0:
        return text
    s = str(text or "")
    while len(s) > 3 and draw.textlength(s, font=font) > max_w:
        s = s[:-4] + "..."
    return s


def _draw_flag(draw: ImageDraw.ImageDraw, code: str, x: int, y: int, w: int = 40, h: int = 26) -> None:
    c = (code or "").upper().strip()
    if c == "IND":
        draw.rectangle([x, y, x + w, y + h // 3], fill="#FF9933")
        draw.rectangle([x, y + h // 3, x + w, y + (2 * h) // 3], fill="#FFFFFF")
        draw.rectangle([x, y + (2 * h) // 3, x + w, y + h], fill="#138808")
        cx, cy, r = x + w // 2, y + h // 2, max(2, h // 7)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#000080", width=1)
    elif c in ("NZ", "AUS"):
        draw.rectangle([x, y, x + w, y + h], fill="#012169")
        draw.rectangle([x, y + int(h * 0.2), x + int(w * 0.45), y + int(h * 0.32)], fill="#FFFFFF")
        draw.rectangle([x + int(w * 0.18), y, x + int(w * 0.27), y + int(h * 0.5)], fill="#FFFFFF")
        draw.rectangle([x, y + int(h * 0.23), x + int(w * 0.45), y + int(h * 0.29)], fill="#C8102E")
        draw.rectangle([x + int(w * 0.2), y, x + int(w * 0.25), y + int(h * 0.5)], fill="#C8102E")
        star_col = "#C8102E" if c == "NZ" else "#FFFFFF"
        for rx, ry in ((0.75, 0.28), (0.86, 0.48), (0.64, 0.5), (0.75, 0.75)):
            sx, sy = x + int(w * rx), y + int(h * ry)
            draw.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=star_col)
    elif c == "ENG":
        draw.rectangle([x, y, x + w, y + h], fill="#FFFFFF")
        draw.rectangle([x + int(w * 0.42), y, x + int(w * 0.58), y + h], fill="#CE1124")
        draw.rectangle([x, y + int(h * 0.38), x + w, y + int(h * 0.62)], fill="#CE1124")
    elif c == "PAK":
        draw.rectangle([x, y, x + int(w * 0.26), y + h], fill="#FFFFFF")
        draw.rectangle([x + int(w * 0.26), y, x + w, y + h], fill="#01411C")
    elif c == "SA":
        draw.rectangle([x, y, x + w, y + int(h * 0.42)], fill="#E03C31")
        draw.rectangle([x, y + int(h * 0.58), x + w, y + h], fill="#001489")
        draw.rectangle([x, y + int(h * 0.36), x + w, y + int(h * 0.64)], fill="#007749")
    elif c == "BAN":
        draw.rectangle([x, y, x + w, y + h], fill="#006A4E")
        cx, cy, r = x + int(w * 0.45), y + h // 2, max(3, int(h * 0.28))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#F42A41")
    elif c == "AFG":
        draw.rectangle([x, y, x + w // 3, y + h], fill="#000000")
        draw.rectangle([x + w // 3, y, x + (2 * w) // 3, y + h], fill="#D32011")
        draw.rectangle([x + (2 * w) // 3, y, x + w, y + h], fill="#007A36")
    elif c == "WI":
        draw.rectangle([x, y, x + w, y + h], fill="#7B0041")
        cx, cy, r = x + w // 2, y + h // 2, max(3, int(h * 0.24))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="#FCD116")
    else:
        draw.rectangle([x, y, x + w, y + h], fill="#1E293B")
    draw.rectangle([x, y, x + w, y + h], outline="#94A3B8", width=1)


def _extract_match_ctx(match: Dict[str, Any], venue: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    team_a_short = str(match.get("team_a_short") or match.get("team_a_id") or "TMA").upper()
    team_b_short = str(match.get("team_b_short") or match.get("team_b_id") or "TMB").upper()
    team_a_name = str(match.get("team_a_name") or team_a_short)
    team_b_name = str(match.get("team_b_name") or team_b_short)
    fmt = str(match.get("format") or "T20I").upper()
    p_a = float(match["p_team_a"]) if match.get("p_team_a") is not None else 50.0
    p_b = float(match["p_team_b"]) if match.get("p_team_b") is not None else round(100.0 - p_a, 1)
    p0_a = float(match["p0_pre_match"]) if match.get("p0_pre_match") is not None else p_a

    ssp = match.get("scenario_score_projections")
    if isinstance(ssp, str):
        try:
            ssp = json.loads(ssp)
        except Exception:
            ssp = {}
    ssp = ssp if isinstance(ssp, dict) else {}
    fsp = ssp.get("four_stage_progression") or {}
    s3 = fsp.get("stage_3_xi_toss") or ssp.get("stage_3_dual_first_innings") or {}
    s4 = fsp.get("stage_4_live") or {}

    frozen_raw = match.get("stage3_frozen_json")
    if isinstance(frozen_raw, str):
        try:
            frozen_obj = json.loads(frozen_raw)
        except Exception:
            frozen_obj = {}
    else:
        frozen_obj = frozen_raw if isinstance(frozen_raw, dict) else {}

    p0_draw = (
        float(frozen_obj["p0_draw"])
        if (fmt == "TEST" and frozen_obj.get("p0_draw") is not None)
        else (float(match["p_draw"]) if (fmt == "TEST" and match.get("p_draw") is not None) else 0.0)
    )
    if fmt == "TEST" and p0_a + p0_draw > 100.0:
        p0_draw = max(0.0, round(100.0 - p0_a, 1))
    p0_b = round(max(0.0, 100.0 - p0_draw - p0_a), 1)

    raw_s3_a = s3.get("team_a_par") if s3.get("team_a_par") is not None else frozen_obj.get("team_a_par")
    raw_s3_b = s3.get("team_b_par") if s3.get("team_b_par") is not None else frozen_obj.get("team_b_par")
    s3_a = int(round(float(raw_s3_a if raw_s3_a is not None else (match.get("par_score_projected") or 165))))
    s3_b = int(round(float(raw_s3_b if raw_s3_b is not None else (match.get("par_score_projected") or 170))))

    team_a_id = str(match.get("team_a_id") or "")
    team_b_id = str(match.get("team_b_id") or "")
    inn1_team_id = match.get("innings_1_team_id")
    if not inn1_team_id:
        tw = match.get("toss_winner_id")
        td = str(match.get("toss_decision") or "").strip().lower()
        if tw and td in ("bat", "batting", "field", "fielding", "bowl", "bowling"):
            tw_bats = td in ("bat", "batting")
            inn1_team_id = (team_a_id if tw_bats else team_b_id) if tw == team_a_id else (team_b_id if tw_bats else team_a_id)
        else:
            inn1_team_id = team_a_id
    inn1_is_b = str(inn1_team_id) == team_b_id
    first_bat_par = s3_b if inn1_is_b else s3_a
    inn1_short = team_b_short if inn1_is_b else team_a_short
    inn1_name = team_b_name if inn1_is_b else team_a_name

    cur_inn = int(match.get("current_innings") or 1)
    live_first_bat_proj = (
        int(round(float(s4.get("active_team_projected_final") or match.get("par_score_projected") or first_bat_par)))
        if cur_inn == 1
        else first_bat_par
    )

    bat_team_id = match.get("batting_team_id")
    if bat_team_id:
        bat_is_b = str(bat_team_id) == team_b_id
    else:
        bat_is_b = (not inn1_is_b) if cur_inn == 2 else inn1_is_b
    bat_short = team_b_short if bat_is_b else team_a_short
    bat_name = team_b_name if bat_is_b else team_a_name
    bowl_name = team_a_name if bat_is_b else team_b_name

    cur_score = int(match.get("current_score") or 0)
    cur_wkts = int(match.get("current_wickets") or 0)
    cur_ov = int(match.get("current_overs") or 0)
    cur_balls = int(match.get("current_balls") or 0)
    ov_float = cur_ov + cur_balls / 6.0
    crr = f"{(cur_score / ov_float):.2f}" if ov_float > 0 else "0.00"
    max_balls = 540 if fmt == "TEST" else 300 if fmt == "ODI" else 120
    balls_rem = max(0, max_balls - (cur_ov * 6 + cur_balls))
    target_runs = match.get("target_runs")
    need_runs = max(0, int(target_runs) - cur_score) if target_runs else None

    v_hist = venue if isinstance(venue, dict) and venue else (match.get("venue_historical_profile") or {})
    raw_pitch = match.get("active_pitch_type") or match.get("ground_pitch_archetype") or match.get("pitch_type")
    pitch_type = str(raw_pitch or "flat")
    pitch_desc = str(match.get("pitch_display_name") or f"{pitch_type.title()} Deck")

    pqi = match.get("pitch_quality_index") if isinstance(match.get("pitch_quality_index"), dict) else {}
    raw_spin_ratio = v_hist.get("spin_wicket_ratio")
    if raw_spin_ratio is None:
        raw_spin_ratio = match.get("spin_wicket_ratio")
    if raw_spin_ratio is None and pqi.get("spin_wicket_share_pct") is not None:
        raw_spin_ratio = float(pqi["spin_wicket_share_pct"]) / 100.0
    spin_pct = int(round(float(raw_spin_ratio if raw_spin_ratio is not None else 0.45) * 100))
    pace_pct = 100 - spin_pct

    toss_factors = match.get("cricsheet_toss_factors") if isinstance(match.get("cricsheet_toss_factors"), dict) else {}
    raw_bat1 = toss_factors.get("bat_first_win_pct")
    if raw_bat1 is None:
        raw_bat1 = v_hist.get("bat_first_win_pct")
    if raw_bat1 is None:
        raw_chase = v_hist.get("chase_win_pct") if v_hist.get("chase_win_pct") is not None else match.get("chase_win_pct")
        if raw_chase is not None:
            raw_bat1 = 1.0 - float(raw_chase)
    bat1_bias = int(round(float(raw_bat1 if raw_bat1 is not None else 0.42) * 100))
    chase_bias = 100 - bat1_bias

    adapt_a = float(match.get("team_a_country_pitch_adaptability") or 75.0)
    adapt_b = float(match.get("team_b_country_pitch_adaptability") or 75.0)
    adapt_a_det = match.get("team_a_country_pitch_adaptability_details") if isinstance(match.get("team_a_country_pitch_adaptability_details"), dict) else {}
    adapt_b_det = match.get("team_b_country_pitch_adaptability_details") if isinstance(match.get("team_b_country_pitch_adaptability_details"), dict) else {}
    adapt_a_12m = int(round(float(adapt_a_det.get("recent_1yr_score") or adapt_a)))
    adapt_b_12m = int(round(float(adapt_b_det.get("recent_1yr_score") or adapt_b)))

    dew_intel = match.get("dew_intelligence") if isinstance(match.get("dew_intelligence"), dict) else {}
    raw_dew = dew_intel.get("dew_factor_calibrated")
    if raw_dew is None:
        raw_dew = match.get("dew_factor")
    if raw_dew is None:
        raw_dew = v_hist.get("dew_factor")
    dew_mult = float(raw_dew if raw_dew is not None else 0.35)

    inn1_score = match.get("innings_1_score")
    inn1_wkts = match.get("innings_1_wickets") or 0
    if cur_inn == 2 and inn1_score is not None:
        score_summary = f"{inn1_short} {inn1_score}/{inn1_wkts} • {bat_short} {cur_score}/{cur_wkts} ({cur_ov}.{cur_balls} ov)"
    else:
        score_summary = f"{bat_short} {cur_score}/{cur_wkts} ({cur_ov}.{cur_balls} ov)"

    return {
        "team_a_short": team_a_short,
        "team_b_short": team_b_short,
        "team_a_name": team_a_name,
        "team_b_name": team_b_name,
        "fmt": fmt,
        "series_name": str(match.get("series_name") or "International Series"),
        "venue_city": str(match.get("venue_city") or v_hist.get("city") or match.get("venue_name") or v_hist.get("name") or ""),
        "p_a": p_a,
        "p_b": p_b,
        "p0_a": p0_a,
        "p0_b": p0_b,
        "s3_a": s3_a,
        "s3_b": s3_b,
        "has_stage3_dual_pars": bool(raw_s3_a is not None and raw_s3_b is not None),
        "has_p0_determined": bool(match.get("p0_pre_match") is not None),
        "has_pitch_determined": bool(raw_pitch),
        "inn1_short": inn1_short,
        "inn1_name": inn1_name,
        "live_first_bat_proj": live_first_bat_proj,
        "bat_short": bat_short,
        "bat_name": bat_name,
        "bowl_name": bowl_name,
        "cur_inn": cur_inn,
        "cur_score": cur_score,
        "cur_wkts": cur_wkts,
        "cur_ov": cur_ov,
        "cur_balls": cur_balls,
        "crr": crr,
        "balls_rem": balls_rem,
        "target_runs": target_runs,
        "need_runs": need_runs,
        "inn1_score": inn1_score,
        "inn1_wkts": inn1_wkts,
        "score_summary": score_summary,
        "pitch_type": pitch_type,
        "pitch_desc": pitch_desc,
        "spin_pct": spin_pct,
        "pace_pct": pace_pct,
        "bat1_bias": bat1_bias,
        "chase_bias": chase_bias,
        "adapt_a": adapt_a,
        "adapt_b": adapt_b,
        "adapt_a_12m": adapt_a_12m,
        "adapt_b_12m": adapt_b_12m,
        "dew_mult": dew_mult,
        "last_wpa": float(match.get("last_wpa_swing") or 0.0),
        "toss_shift": float(match.get("delta_toss_shift") or 0.0),
    }


def build_captions(c: Dict[str, Any], delivery_count: int = 0) -> Dict[str, str]:
    need_str = f" • Need {c['need_runs']} off {c['balls_rem']} balls (CRR {c['crr']})" if c["need_runs"] is not None else f" • CRR {c['crr']}"
    live_proj_str = f" • 🔮 {c['inn1_short']} 1st Bat Live Proj: ~{c['live_first_bat_proj']} runs" if c["cur_inn"] == 1 else ""
    worm_proj_str = f" • {c['inn1_short']} 1st Bat Live Proj: ~{c['live_first_bat_proj']} runs" if c["cur_inn"] == 1 else ""
    loc_line = f"📍 {c['venue_city']} • " if c["venue_city"] else ""
    s3_loc_line = f" • 📍 {c['venue_city']}" if c["venue_city"] else ""

    live = (
        f"🏏 CricOracle Win Predictor | {c['series_name']} ({c['fmt']})\n"
        f"{loc_line}⚡ Pitch: {c['pitch_type'].upper()} ({c['spin_pct']}% Spin / {c['pace_pct']}% Pace)\n"
        f"📊 Live Win Prob: {c['team_a_name']} {c['p_a']}% vs {c['team_b_name']} {c['p_b']}%{live_proj_str}\n"
        f"🎯 {c['score_summary']}{need_str}\n"
        f"🔮 Stage 3 Prior P₀: {c['team_a_short']} {c['p0_a']}% / {c['team_b_short']} {c['p0_b']}%\n"
        f"🌐 https://cricoracle.site\n"
        f"#Cricket #{c['team_a_short']}vs{c['team_b_short']} #CricOracle"
    )
    stage3 = (
        f"🔮 CricOracle Win Predictor | Pre Match Win Probability ({c['fmt']})\n"
        f"🏏 {c['series_name']}{s3_loc_line}\n"
        f"📊 Stage 3 Pre-Play P₀: {c['team_a_name']} {c['p0_a']}% vs {c['team_b_name']} {c['p0_b']}%\n"
        f"⚡ Pitch(Historical): {c['pitch_desc']} • Stage 3 1st Inn Par: {c['team_a_short']} ~{c['s3_a']} | {c['team_b_short']} ~{c['s3_b']}\n"
        f"🌍 Country Adaptability to Pitch Type: {c['team_a_short']} {c['adapt_a']}% vs {c['team_b_short']} {c['adapt_b']}%\n"
        f"🎲 Toss Bias: Bat 1st {c['bat1_bias']}% | Chase {c['chase_bias']}% | Dew Mult: {c['dew_mult']:.2f}\n"
        f"🌐 https://cricoracle.site\n"
        f"#Cricket #PreMatch #{c['team_a_short']}vs{c['team_b_short']} #CricOracle"
    )
    worm = (
        f"📈 CricOracle Live Probability Worm | {c['team_a_short']} vs {c['team_b_short']} ({c['fmt']})\n"
        f"🔴 {c['team_a_name']}: {c['p_a']}%  |  🟡 {c['team_b_name']}: {c['p_b']}%\n"
        f"🏏 {c['score_summary']}{worm_proj_str}\n"
        f"⚡ Pitch: {c['pitch_type'].upper()} • Tracked across {delivery_count} deliveries (Prior P₀: {c['team_a_short']} {c['p0_a']}%)\n"
        f"🌐 https://cricoracle.site\n"
        f"#WinProbability #{c['team_a_short']}vs{c['team_b_short']} #CricOracle"
    )
    return {"live": live, "stage3": stage3, "worm": worm}


def render_stage3_card_png(match: Dict[str, Any], venue: Optional[Dict[str, Any]] = None) -> bytes:
    c = _extract_match_ctx(match, venue)
    w, h = 1080, 1080
    img = Image.new("RGB", (w, h), "#071824")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([24, 24, w - 24, h - 24], radius=32, fill="#0B172A", outline="#10B981", width=3)
    d.rounded_rectangle([48, 28, w - 48, 36], radius=4, fill="#34D399")

    f_sm = _load_font(21, bold=True)
    f_md = _load_font(25, bold=True)
    f_lg = _load_font(32, bold=True)
    f_xl = _load_font(42, bold=True)

    d.text((56, 58), "CRICORACLE WIN PREDICTOR", fill="#67E8F9", font=f_sm)
    d.rounded_rectangle([w - 340, 50, w - 56, 90], radius=10, fill="#064E3B", outline="#34D399", width=2)
    d.text((w - 198, 70), "PRE MATCH PREDICTION", fill="#A7F3D0", font=_load_font(19, True), anchor="mm")

    d.text((56, 110), _fit_text(d, f"Pre Match Win Probability ({c['fmt']})", f_lg, w - 112), fill="#FFFFFF", font=f_lg)

    d.rounded_rectangle([56, 166, w - 56, 236], radius=18, fill="#0F293A", outline="#34D399", width=2)
    p0_txt = _fit_text(d, f"Stage 3 Pre-Play P0: {c['team_a_short']} {c['p0_a']}% vs {c['team_b_short']} {c['p0_b']}%", f_md, w - 148)
    d.text((w // 2, 201), p0_txt, fill="#A7F3D0", font=f_md, anchor="mm")

    d.rounded_rectangle([56, 258, w - 56, 388], radius=22, fill="#0F172A", outline="#F59E0B", width=2)
    d.text((84, 280), _fit_text(d, f"PITCH (HISTORICAL): {c['pitch_type'].upper()}", f_md, 430), fill="#FCD34D", font=f_md)
    d.text((84, 326), _fit_text(d, c["pitch_desc"], f_sm, 450), fill="#E2E8F0", font=f_sm)
    d.text((w - 84, 280), "Stage 3 1st Inn Par", fill="#67E8F9", font=f_sm, anchor="ra")
    d.text((w - 84, 324), _fit_text(d, f"{c['team_a_short']} ~{c['s3_a']} • {c['team_b_short']} ~{c['s3_b']}", f_md, 410), fill="#6EE7B7", font=f_md, anchor="ra")

    d.rounded_rectangle([56, 412, w - 56, 650], radius=24, fill="#111C3A", outline="#22D3EE", width=2)
    d.text((84, 440), _fit_text(d, "COUNTRY ADAPTABILITY TO PITCH TYPE", f_md, 600), fill="#67E8F9", font=f_md)
    d.text((w - 84, 442), "65% 1-Yr Weight", fill="#CBD5E1", font=f_sm, anchor="ra")

    _draw_flag(d, c["team_a_short"], 84, 504, 48, 32)
    d.text((144, 498), _fit_text(d, f"{c['team_a_short']} {c['adapt_a']}%", f_xl, 340), fill="#67E8F9", font=f_xl)
    d.text((w // 2, 520), "vs", fill="#94A3B8", font=f_md, anchor="mm")
    b_adapt = _fit_text(d, f"{c['team_b_short']} {c['adapt_b']}%", f_xl, 340)
    d.text((w - 84, 498), b_adapt, fill="#FCD34D", font=f_xl, anchor="ra")
    _draw_flag(d, c["team_b_short"], max(w // 2 + 30, w - 84 - int(d.textlength(b_adapt, font=f_xl)) - 60), 504, 48, 32)
    d.text((84, 588), _fit_text(d, f"Rolling 12m ({c['adapt_a_12m']}% vs {c['adapt_b_12m']}%) + Prior", f_sm, w - 168), fill="#CBD5E1", font=f_sm)

    d.rounded_rectangle([56, 676, w - 56, 936], radius=24, fill="#020617", outline="#F59E0B", width=2)
    d.text((84, 704), "CRICSHEET HISTORICAL TOSS BIAS", fill="#FCD34D", font=f_md)
    tile_w = (w - 168 - 32) // 3
    for idx, (lbl, val, bg, br, vc) in enumerate([
        ("Bat 1st", f"{c['bat1_bias']}%", "#1E1B4B", "#818CF8", "#FFFFFF"),
        ("Chase", f"{c['chase_bias']}%", "#064E3B", "#34D399", "#6EE7B7"),
        ("Dew Mult", f"{c['dew_mult']:.2f}", "#083344", "#22D3EE", "#67E8F9"),
    ]):
        tx = 84 + idx * (tile_w + 16)
        d.rounded_rectangle([tx, 756, tx + tile_w, 900], radius=18, fill=bg, outline=br, width=2)
        d.text((tx + tile_w // 2, 796), lbl, fill="#CBD5E1", font=f_sm, anchor="mm")
        d.text((tx + tile_w // 2, 852), val, fill=vc, font=f_lg, anchor="mm")

    d.text((56, 985), "CricOracle Win Predictor • cricoracle.site", fill="#94A3B8", font=f_sm)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_live_card_png(match: Dict[str, Any], venue: Optional[Dict[str, Any]] = None) -> bytes:
    c = _extract_match_ctx(match, venue)
    w, h = 1080, 1080
    img = Image.new("RGB", (w, h), "#0B132B")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([24, 24, w - 24, h - 24], radius=32, fill="#111C3A", outline="#38BDF8", width=3)
    d.rounded_rectangle([48, 28, w - 48, 36], radius=4, fill="#F43F5E")

    f_sm = _load_font(20, bold=True)
    f_md = _load_font(24, bold=True)
    f_lg = _load_font(30, bold=True)

    d.text((56, 58), "CRICORACLE WIN PREDICTOR", fill="#22D3EE", font=f_md)
    top_right_loc = " • ".join(p for p in (c["fmt"], c["venue_city"]) if p)
    d.text((w - 56, 60), _fit_text(d, top_right_loc, f_sm, 440), fill="#CBD5E1", font=f_sm, anchor="ra")
    d.text((56, 112), _fit_text(d, f"LIVE IN-PLAY • PITCH: {c['pitch_type'].upper()} • {c['series_name']}", f_sm, w - 112), fill="#FDA4AF", font=f_sm)

    d.rounded_rectangle([56, 166, w - 56, 480], radius=24, fill="#0F172A", outline="#818CF8", width=2)
    _draw_flag(d, c["team_a_short"], 84, 198, 42, 28)
    d.text((136, 194), _fit_text(d, f"{c['team_a_name']}  {c['p_a']}%", f_lg, 360), fill="#67E8F9", font=f_lg)
    d.text((w // 2, 210), "VS", fill="#94A3B8", font=f_sm, anchor="mm")
    b_lbl = _fit_text(d, f"{c['team_b_name']}  {c['p_b']}%", f_lg, 360)
    d.text((w - 84, 194), b_lbl, fill="#FCD34D", font=f_lg, anchor="ra")
    _draw_flag(d, c["team_b_short"], max(w // 2 + 34, w - 84 - int(d.textlength(b_lbl, font=f_lg)) - 52), 198, 42, 28)

    half_w = (w - 168 - 20) // 2
    d.rounded_rectangle([84, 260, 84 + half_w, 392], radius=18, fill="#064E3B", outline="#10B981", width=2)
    d.text((104, 282), "Stage 3 • Prior P0", fill="#6EE7B7", font=f_sm)
    d.text((104, 320), _fit_text(d, f"{c['team_a_short']} {c['p0_a']}% | {c['team_b_short']} {c['p0_b']}%", f_sm, half_w - 40), fill="#FFFFFF", font=f_sm)
    d.text((104, 354), f"Toss Shift: {c['toss_shift']}%", fill="#CBD5E1", font=f_sm)

    rx = 84 + half_w + 20
    d.rounded_rectangle([rx, 260, rx + half_w, 392], radius=18, fill="#4C0519", outline="#F43F5E", width=2)
    d.text((rx + 20, 282), "Stage 4 • Live (In-Play)", fill="#FDA4AF", font=f_sm)
    d.text((rx + 20, 320), _fit_text(d, f"{c['team_a_short']} {c['p_a']}% | {c['team_b_short']} {c['p_b']}%", f_md, half_w - 40), fill="#FFFFFF", font=f_md)
    if c["cur_inn"] == 1:
        d.text((rx + 20, 354), _fit_text(d, f"{c['inn1_short']} 1st Bat Proj: ~{c['live_first_bat_proj']}", f_sm, half_w - 40), fill="#FDE047", font=f_sm)

    d.text((84, 424), _fit_text(d, f"{c['team_a_short']} Adapt: {c['adapt_a']}%", f_sm, 260), fill="#CFFAFE", font=f_sm)
    d.text((w // 2, 434), _fit_text(d, f"Deck: {c['pitch_type']} (65% 1-Yr)", f_sm, 330), fill="#FCD34D", font=f_sm, anchor="mm")
    d.text((w - 84, 424), _fit_text(d, f"{c['team_b_short']} Adapt: {c['adapt_b']}%", f_sm, 260), fill="#CFFAFE", font=f_sm, anchor="ra")

    d.rounded_rectangle([56, 506, w - 56, 996], radius=24, fill="#020617", outline="#06B6D4", width=2)
    raw_status = str(match.get("match_status_text") or "").strip()
    dup_score = (
        not raw_status
        or raw_status.lower() == c["score_summary"].strip().lower()
        or (c["need_runs"] is None and f"{c['cur_score']}/{c['cur_wkts']}" in raw_status)
    )
    if dup_score:
        status_line = f"{c['bat_name']} need {c['need_runs']} runs in {c['balls_rem']} balls" if c["need_runs"] is not None else f"{c['bat_name']} Batting • Innings {c['cur_inn']}"
    else:
        status_line = raw_status
    d.text((84, 536), _fit_text(d, status_line, f_md, w - 168), fill="#FDA4AF", font=f_md)
    d.text((84, 594), _fit_text(d, c["score_summary"], f_lg, w - 168), fill="#FFFFFF", font=f_lg)

    mid_stat = f"Target: {c['target_runs']} • Need {c['need_runs']} ({c['balls_rem']}b) • CRR: {c['crr']}" if c["target_runs"] else f"CRR: {c['crr']}"
    d.text((84, 654), _fit_text(d, f"{c['bowl_name']} Bowling", f_sm, 210), fill="#CBD5E1", font=f_sm)
    d.text((w // 2, 664), _fit_text(d, mid_stat, f_sm, 500), fill="#CBD5E1", font=f_sm, anchor="mm")
    d.text((w - 84, 654), f"WPA: {c['last_wpa']:+.1f}%", fill="#FCD34D", font=f_sm, anchor="ra")

    bar_x, bar_y, bar_w, bar_h = 84, 738, w - 168, 26
    d.text((bar_x, bar_y - 30), f"{c['team_a_short']} {c['p_a']}%", fill="#FCA5A5", font=f_sm)
    d.text((bar_x + bar_w, bar_y - 30), f"{c['team_b_short']} {c['p_b']}%", fill="#FDE047", font=f_sm, anchor="ra")
    split_w = max(0, min(bar_w, int((c["p_a"] / 100.0) * bar_w)))
    d.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=13, fill="#FACC15")
    if split_w > 0:
        d.rounded_rectangle([bar_x, bar_y, bar_x + split_w, bar_y + bar_h], radius=13, fill="#EF4444")

    d.text((84, 818), _fit_text(d, f"Venue Pitch Split: {c['pitch_desc']} • {c['spin_pct']}% Spin / {c['pace_pct']}% Pace", f_sm, w - 168), fill="#67E8F9", font=f_sm)
    d.text((84, 924), "CricOracle Win Predictor • cricoracle.site", fill="#94A3B8", font=f_sm)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_worm_card_png(match: Dict[str, Any], deliveries: List[Dict[str, Any]], venue: Optional[Dict[str, Any]] = None) -> bytes:
    c = _extract_match_ctx(match, venue)
    w, h = 1080, 1080
    img = Image.new("RGB", (w, h), "#111233")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([24, 24, w - 24, h - 24], radius=32, fill="#0B152C", outline="#F59E0B", width=3)
    d.rounded_rectangle([48, 28, w - 48, 36], radius=4, fill="#EF4444")

    f_sm = _load_font(20, bold=True)
    f_md = _load_font(24, bold=True)

    d.text((56, 58), "CRICORACLE WIN PREDICTOR", fill="#67E8F9", font=f_md)
    worm_top_right = " • ".join(p for p in (c["fmt"], c["venue_city"]) if p)
    d.text((w - 56, 60), _fit_text(d, worm_top_right, f_sm, 440), fill="#CBD5E1", font=f_sm, anchor="ra")

    d.rounded_rectangle([56, 106, 326, 154], radius=12, fill="#450A0A", outline="#F87171", width=2)
    _draw_flag(d, c["team_a_short"], 72, 118, 36, 24)
    d.text((118, 118), _fit_text(d, f"{c['team_a_short']} {c['p_a']}%", f_md, 192), fill="#FCA5A5", font=f_md)

    d.text((w // 2, 130), _fit_text(d, f"{c['bat_short']} {c['cur_score']}/{c['cur_wkts']} ({c['cur_ov']}.{c['cur_balls']})", f_md, 380), fill="#FFFFFF", font=f_md, anchor="mm")

    d.rounded_rectangle([w - 326, 106, w - 56, 154], radius=12, fill="#422006", outline="#FACC15", width=2)
    _draw_flag(d, c["team_b_short"], w - 310, 118, 36, 24)
    d.text((w - 72, 118), _fit_text(d, f"{c['team_b_short']} {c['p_b']}%", f_md, 192), fill="#FDE047", font=f_md, anchor="ra")

    if c["cur_inn"] == 1:
        d.text((w // 2, 186), _fit_text(d, f"{c['inn1_short']} 1st Bat Live Proj: ~{c['live_first_bat_proj']} runs", f_md, w - 112), fill="#6EE7B7", font=f_md, anchor="mm")
    elif c["need_runs"] is not None:
        d.text((w // 2, 186), _fit_text(d, f"Target: {c['target_runs']} • Need {c['need_runs']} off {c['balls_rem']} balls • CRR: {c['crr']}", f_md, w - 112), fill="#67E8F9", font=f_md, anchor="mm")

    gx, gy, gw, gh = 96, 230, w - 160, 650
    for pct in (0, 25, 50, 75, 100):
        yy = gy + gh - int((pct / 100.0) * gh)
        d.line([(gx, yy), (gx + gw, yy)], fill="#475569" if pct == 50 else "#1E293B", width=2)
        d.text((36, yy - 10), f"{pct}%", fill="#94A3B8", font=f_sm)

    series: List[Tuple[float, float, str]] = [(c["p0_a"], c["p0_b"], "0.0")]
    for dlv in deliveries:
        pa = dlv.get("p_team_a_after")
        if pa is not None:
            pa_f = float(pa)
            pb_f = float(dlv["p_team_b_after"]) if dlv.get("p_team_b_after") is not None else round(100.0 - pa_f, 2)
            ov_v = dlv.get("over_number") if dlv.get("over_number") is not None else dlv.get("over", 0)
            bl_v = dlv.get("ball_number") if dlv.get("ball_number") is not None else dlv.get("ball", 0)
            series.append((pa_f, pb_f, f"{ov_v}.{bl_v}"))
    if len(series) == 1:
        series.append((c["p_a"], c["p_b"], f"{c['cur_ov']}.{c['cur_balls']}"))

    pts_a = []
    pts_b = []
    n = max(1, len(series) - 1)
    for idx, (pa, pb, _lbl) in enumerate(series):
        px = gx + int((idx / n) * gw)
        pts_a.append((px, gy + gh - int((max(0.0, min(100.0, pa)) / 100.0) * gh)))
        pts_b.append((px, gy + gh - int((max(0.0, min(100.0, pb)) / 100.0) * gh)))
    if len(pts_a) >= 2:
        d.line(pts_a, fill="#EF4444", width=6)
        d.line(pts_b, fill="#FACC15", width=6)

    for tick_i, anchor in ((0, "la"), (len(series) // 2, "ma"), (len(series) - 1, "ra")):
        tx = gx + int((tick_i / n) * gw)
        d.text((tx, gy + gh + 16), series[tick_i][2], fill="#94A3B8", font=f_sm, anchor=anchor)

    d.line([(56, 956), (w - 56, 956)], fill="#1E293B", width=2)
    d.text((56, 980), _fit_text(d, f"Prior P0: {c['team_a_short']} {c['p0_a']}%", f_sm, 250), fill="#94A3B8", font=f_sm)
    d.text((w // 2, 990), _fit_text(d, f"{len(deliveries)} Deliveries • cricoracle.site", f_sm, 420), fill="#94A3B8", font=f_sm, anchor="mm")
    d.text((w - 56, 980), _fit_text(d, f"Pitch: {c['pitch_type']}", f_sm, 230), fill="#94A3B8", font=f_sm, anchor="ra")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _already_logged(conn: Any, match_id: str, event_key: str) -> bool:
    async with conn.execute(
        "SELECT status, COALESCE(attempts, 0), created_at FROM facebook_publish_log WHERE match_id = ? AND event_key = ?",
        (match_id, event_key),
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    status_val, attempts_val, created_at_str = row[0], int(row[1] or 0), row[2]
    if status_val in ("published", "pending"):
        return True
    if status_val == "failed":
        if attempts_val >= MAX_FB_PUBLISH_ATTEMPTS:
            return True
        if created_at_str:
            try:
                last_dt = datetime.fromisoformat(str(created_at_str).replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                elapsed_s = (datetime.now(timezone.utc) - last_dt).total_seconds()
                backoff_s = FB_RETRY_BACKOFF_SECONDS * max(1, attempts_val)
                if elapsed_s < backoff_s:
                    return True
            except Exception:
                pass
    return False


async def _try_claim_event(conn: Any, match_id: str, event_key: str, card_type: str, caption: str) -> bool:
    """Atomically reserves (match_id, event_key) as pending so concurrent triggers never double-post."""
    async with _fb_claim_lock:
        if await _already_logged(conn, match_id, event_key):
            return False
        await conn.execute(
            """
            INSERT INTO facebook_publish_log (match_id, event_key, card_type, fb_post_id, status, error_message, caption, attempts)
            VALUES (?, ?, ?, NULL, 'pending', NULL, ?, 1)
            ON CONFLICT(match_id, event_key) DO UPDATE SET
                status = 'pending',
                error_message = NULL,
                caption = excluded.caption,
                attempts = COALESCE(facebook_publish_log.attempts, 0) + 1,
                created_at = datetime('now')
            WHERE facebook_publish_log.status NOT IN ('published', 'pending')
            """,
            (match_id, event_key, card_type, caption),
        )
        await conn.commit()
        async with conn.execute(
            "SELECT status FROM facebook_publish_log WHERE match_id = ? AND event_key = ?",
            (match_id, event_key),
        ) as cur:
            row = await cur.fetchone()
        return bool(row and row[0] == "pending")


async def _record_log(
    conn: Any,
    match_id: str,
    event_key: str,
    card_type: str,
    status: str,
    caption: str,
    fb_post_id: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    await conn.execute(
        """
        INSERT INTO facebook_publish_log (match_id, event_key, card_type, fb_post_id, status, error_message, caption, attempts)
        VALUES (?, ?, ?, ?, ?, ?, ?, 1)
        ON CONFLICT(match_id, event_key) DO UPDATE SET
            fb_post_id = excluded.fb_post_id,
            status = excluded.status,
            error_message = excluded.error_message,
            caption = excluded.caption,
            attempts = CASE WHEN excluded.status = 'failed' THEN MAX(1, COALESCE(facebook_publish_log.attempts, 1)) ELSE COALESCE(facebook_publish_log.attempts, 1) END,
            created_at = datetime('now')
        """,
        (match_id, event_key, card_type, fb_post_id, status, error_message, caption),
    )
    await conn.commit()


async def _load_match_bundle_for_fb(conn: Any, match_id: str) -> Optional[Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[Dict[str, Any]]]]:
    try:
        from ..main import get_match_detail
        detail = await get_match_detail(match_id, view="full")
        if isinstance(detail, dict) and detail.get("match"):
            match_dict = dict(detail["match"])
            if detail.get("score_projections"):
                match_dict["scenario_score_projections"] = detail["score_projections"]
            raw_venue = detail.get("venue_historical_profile") or detail.get("venue") or match_dict.get("venue_historical_profile")
            venue_dict = dict(raw_venue) if isinstance(raw_venue, dict) else None
            deliveries = list(detail.get("deliveries") or [])
            return match_dict, venue_dict, deliveries
    except Exception as exc:
        logger.debug(f"get_match_detail fallback to SQLite for {match_id}: {exc}")

    async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as cur:
        row = await cur.fetchone()
        if not row:
            return None
        match_dict = dict(row)

    venue_dict = None
    if match_dict.get("venue_id"):
        async with conn.execute("SELECT * FROM venues WHERE id = ?", (match_dict["venue_id"],)) as vcur:
            vrow = await vcur.fetchone()
            if vrow:
                venue_dict = dict(vrow)

    async with conn.execute(
        "SELECT over AS over_number, ball AS ball_number, p_team_a_after FROM match_deliveries WHERE match_id = ? ORDER BY id ASC",
        (match_id,),
    ) as dcur:
        deliveries = []
        for r in await dcur.fetchall():
            row_d = dict(r)
            pa = float(row_d["p_team_a_after"]) if row_d.get("p_team_a_after") is not None else 50.0
            row_d["p_team_b_after"] = round(100.0 - pa, 2)
            deliveries.append(row_d)

    return match_dict, venue_dict, deliveries


async def check_and_auto_publish_match(conn: Any, match_id: str) -> List[Dict[str, Any]]:
    """Checks Stage 3 lock and live milestones for one match and publishes any pending cards."""
    if str(match_id or "").startswith("m_replay_"):
        return []
    cfg = get_facebook_config()
    if not cfg["auto_publish_enabled"]:
        return []

    await ensure_facebook_log_table(conn)
    bundle = await _load_match_bundle_for_fb(conn, match_id)
    if not bundle:
        return []
    match, venue, deliveries = bundle
    state = str(match.get("state") or "")
    c = _extract_match_ctx(match, venue)
    captions = build_captions(c, len(deliveries))

    # Guard against historical spam flood on restart: only auto-publish recently scheduled COMPLETED matches
    if state == "COMPLETED":
        sched_raw = match.get("scheduled_start")
        if sched_raw:
            try:
                sched_dt = datetime.fromisoformat(str(sched_raw).replace("Z", "+00:00"))
                if sched_dt.tzinfo is None:
                    sched_dt = sched_dt.replace(tzinfo=timezone.utc)
                age_hours = (datetime.now(timezone.utc) - sched_dt).total_seconds() / 3600.0
                max_age_hours = 168.0 if c["fmt"] == "TEST" else 36.0
                if age_hours > max_age_hours:
                    return []
            except Exception:
                return []
        else:
            return []

    events_to_publish: List[Tuple[str, str, Callable[[], bytes], str]] = []

    stage3_unlocked = (
        state in ("XI_AND_TOSS_LOCKED", "LIVE_BALL_BY_BALL")
        or bool(match.get("stage3_ready"))
        or bool(match.get("stage3_frozen_json"))
    )
    stage3_fully_determined = (
        stage3_unlocked
        and c["has_p0_determined"]
        and c["has_stage3_dual_pars"]
        and c["has_pitch_determined"]
    )
    if stage3_fully_determined and state != "COMPLETED":
        events_to_publish.append((
            "stage3_locked",
            "stage3",
            lambda: render_stage3_card_png(match, venue),
            captions["stage3"],
        ))

    if state == "LIVE_BALL_BY_BALL":
        fmt = c["fmt"]
        inn = c["cur_inn"]
        ov = c["cur_ov"]
        if fmt in ("T20", "T20I"):
            if 6 <= ov <= 7:
                events_to_publish.append((f"inn{inn}_pp_end", "live", lambda: render_live_card_png(match, venue), captions["live"]))
            if 10 <= ov <= 11:
                events_to_publish.append((f"inn{inn}_ov10", "worm", lambda: render_worm_card_png(match, deliveries, venue), captions["worm"]))
            if 15 <= ov <= 16:
                events_to_publish.append((f"inn{inn}_ov15", "live", lambda: render_live_card_png(match, venue), captions["live"]))
        elif fmt == "ODI":
            if 10 <= ov <= 11:
                events_to_publish.append((f"inn{inn}_pp_end", "live", lambda: render_live_card_png(match, venue), captions["live"]))
            if 25 <= ov <= 26:
                events_to_publish.append((f"inn{inn}_ov25", "worm", lambda: render_worm_card_png(match, deliveries, venue), captions["worm"]))
            if 40 <= ov <= 41:
                events_to_publish.append((f"inn{inn}_ov40", "live", lambda: render_live_card_png(match, venue), captions["live"]))

        if inn == 2 and c["inn1_score"] is not None and ov <= 2:
            events_to_publish.append(("innings_break_live", "live", lambda: render_live_card_png(match, venue), captions["live"]))
            events_to_publish.append(("innings_break_worm", "worm", lambda: render_worm_card_png(match, deliveries, venue), captions["worm"]))

        if abs(c["last_wpa"]) >= 8.0 and len(deliveries) >= 6:
            bucket = (ov // 3) * 3
            events_to_publish.append((f"inn{inn}_wpa_b{bucket}", "worm", lambda: render_worm_card_png(match, deliveries, venue), captions["worm"]))

    if state == "COMPLETED":
        events_to_publish.append(("match_completed_live", "live", lambda: render_live_card_png(match, venue), captions["live"]))
        events_to_publish.append(("match_completed_worm", "worm", lambda: render_worm_card_png(match, deliveries, venue), captions["worm"]))

    results: List[Dict[str, Any]] = []
    for event_key, card_type, render_fn, caption in events_to_publish:
        if not await _try_claim_event(conn, match_id, event_key, card_type, caption):
            continue
        try:
            png_bytes = render_fn()
            res = await publish_photo_to_facebook_page(
                png_bytes=png_bytes,
                caption=caption,
                filename=f"cricoracle-{card_type}-{match_id}-{event_key}.png",
            )
            await _record_log(conn, match_id, event_key, card_type, "published", caption, fb_post_id=res.get("post_id"))
            logger.info(f"Auto-published FB {card_type} card for {match_id} ({event_key}) -> post {res.get('post_id')}")
            results.append({"event_key": event_key, "card_type": card_type, "status": "published", "post_id": res.get("post_id")})
        except Exception as err:
            logger.warning(f"Failed auto-publishing FB {card_type} for {match_id} ({event_key}): {err}")
            await _record_log(conn, match_id, event_key, card_type, "failed", caption, error_message=str(err))
            results.append({"event_key": event_key, "card_type": card_type, "status": "failed", "error": str(err)})

    return results


async def _fb_auto_publish_loop(get_db_fn: Callable[[], Any]) -> None:
    await asyncio.sleep(15)
    while True:
        try:
            cfg = get_facebook_config()
            if cfg["auto_publish_enabled"] and not _fb_poll_lock.locked():
                async with _fb_poll_lock:
                    conn = await get_db_fn()
                    try:
                        await ensure_facebook_log_table(conn)
                        async with conn.execute(
                            "SELECT id FROM matches "
                            "WHERE id NOT LIKE 'm_replay_%' "
                            "AND (state IN ('XI_AND_TOSS_LOCKED', 'LIVE_BALL_BY_BALL') "
                            "     OR (state = 'COMPLETED' AND scheduled_start >= datetime('now', '-7 days')) "
                            "     OR (state = 'SQUAD_ANNOUNCED' AND stage3_frozen_json IS NOT NULL))"
                        ) as cur:
                            rows = await cur.fetchall()
                        for r in rows:
                            try:
                                await check_and_auto_publish_match(conn, r[0])
                            except Exception as m_exc:
                                logger.warning(f"FB auto-publish skipped for {r[0]}: {m_exc}")
                    finally:
                        await conn.close()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning(f"FB auto-publish loop error: {exc}")
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


def start_facebook_auto_publisher(get_db_fn: Callable[[], Any]) -> None:
    global _fb_scheduler_task
    if _fb_scheduler_task is None or _fb_scheduler_task.done():
        _fb_scheduler_task = asyncio.create_task(_fb_auto_publish_loop(get_db_fn))
        logger.info("Facebook Graph API auto-publisher scheduler started.")


async def stop_facebook_auto_publisher() -> None:
    global _fb_scheduler_task
    if _fb_scheduler_task is not None and not _fb_scheduler_task.done():
        _fb_scheduler_task.cancel()
        try:
            await _fb_scheduler_task
        except asyncio.CancelledError:
            pass
    _fb_scheduler_task = None
