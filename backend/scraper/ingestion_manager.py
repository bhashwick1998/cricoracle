"""
Ingestion Manager for CricOracle
Coordinates multi-source data extraction (JSON feeds, HTML scraper, Replay Simulator),
automates polling cadences, resolves player entities, extracts available squads from external sources,
and triggers state transition recalculations.
"""

import asyncio
import re
import time
import logging
import aiosqlite
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from ..database.db import purge_expired_completed_matches

from .providers.cric_json_provider import CricJsonProvider
from .providers.html_scraper import HtmlScraper
from .providers.replay_simulator import ReplaySimulator
from .providers.cricbuzz_score_api import CricbuzzScoreApi
from .providers.failover_scraper import top_scraper, DeliveryDeduplicator
from .entity_resolver import EntityResolver
from ..engine.stage1_macro import calculate_stage1_macro
from ..engine.stage2_squad import calculate_stage2_squad
from ..engine.stage3_xi_locked import calculate_stage3_xi_locked
from ..engine.stage4_live import calculate_stage4_live
from ..engine.pitch_history_model import get_historical_venue_profile
from ..engine.player_strengths import calculate_player_venue_affinity
from ..engine.winwiz_engine import is_official_international_match

logger = logging.getLogger("ingestion_manager")

class IngestionManager:
    def __init__(self, db_conn_factory, broadcast_func=None):
        self.db_factory = db_conn_factory
        self.broadcast_func = broadcast_func
        self.json_provider = CricJsonProvider()
        self.html_scraper = HtmlScraper()
        self.entity_resolver = EntityResolver()
        self.cricbuzz_api = CricbuzzScoreApi()
        self.replay_sim = ReplaySimulator(broadcast_callback=self.broadcast_func)
        job_defaults = {
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": 60,
        }
        self.scheduler = AsyncIOScheduler(job_defaults=job_defaults)
        self.is_active = True
        self.active_cricbuzz_bindings = {
            "m_nz_ind_2026_test_1": "161285",
            "m_nz_ind_2026_test_2": "161296",
            "m_aus_eng_2026_t20_1": "151338",
            "m_zim_afg_2026_test_2": "172731",
        }

    async def start(self):
        """Starts background scheduled polling."""
        # Cadence 1: Sync upcoming fixtures
        self.scheduler.add_job(self.sync_upcoming_fixtures, "interval", hours=6, id="sync_fixtures", misfire_grace_time=300, coalesce=True)
        # Cadence 2: Check squads for matches in 72h
        self.scheduler.add_job(self.poll_squads_cadence, "interval", hours=1, id="poll_squads", misfire_grace_time=120, coalesce=True)
        # Cadence 3: Poll toss & Playing XI (every 3 minutes)
        self.scheduler.add_job(self.poll_toss_and_xi_cadence, "interval", minutes=3, id="poll_toss_xi", misfire_grace_time=60, coalesce=True)
        # Cadence 4: Live In-Play Ball-by-Ball Auto Stream (every 20 seconds for LIVE_BALL_BY_BALL matches)
        self.scheduler.add_job(self.poll_live_matches_cadence, "interval", seconds=20, id="poll_live_matches", max_instances=1, misfire_grace_time=60, coalesce=True)
        # Cadence 5: Dynamic Auto-Discovery of Live Matches across Top Feeds (every 60 seconds)
        self.scheduler.add_job(self.auto_discover_and_sync_live_matches, "interval", seconds=60, id="auto_discover_live", max_instances=1, misfire_grace_time=60, coalesce=True)
        # Cadence 6: Periodic Cricsheet match ingestion & parameter recalibration (every 24 hours)
        from ..engine.cricsheet_auto_updater import trigger_cricsheet_parameter_recalibration
        self.scheduler.add_job(trigger_cricsheet_parameter_recalibration, "interval", hours=24, id="cricsheet_recalibration", misfire_grace_time=3600, coalesce=True)
        self.scheduler.start()
        logger.info("IngestionManager background scheduler started with live in-play worker, auto-discovery, and Cricsheet parameter optimizer.")

    async def stop(self):
        if self.scheduler.running:
            self.scheduler.shutdown()

    async def sync_upcoming_fixtures(self) -> List[Dict[str, Any]]:
        """
        Fetches fixtures and synchronizes official senior international fixtures with database,
        purging obsolete or phantom matches and maintaining 15-player squad vs confirmed XI integrity.
        """
        fixtures = await self.json_provider.fetch_upcoming_matches()
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            # 1. Purge obsolete phantom seed fixtures only if not active/Stage-3 locked
            await conn.execute(
                "DELETE FROM matches WHERE id IN ('m_ind_sa_2026_t20_3', 'm_nep_uae_2026_t20i_1') "
                "AND state NOT IN ('LIVE_BALL_BY_BALL', 'XI_AND_TOSS_LOCKED')"
            )
            await conn.execute(
                "DELETE FROM match_squads WHERE match_id IN ('m_ind_sa_2026_t20_3', 'm_nep_uae_2026_t20i_1') "
                "AND match_id NOT IN (SELECT id FROM matches)"
            )
            await conn.execute(
                "DELETE FROM match_deliveries WHERE match_id IN ('m_ind_sa_2026_t20_3', 'm_nep_uae_2026_t20i_1') "
                "AND match_id NOT IN (SELECT id FROM matches)"
            )

            # 2. Upsert verified international fixtures
            for f in fixtures:
                m_id = f.get("external_id")
                if not m_id:
                    continue
                team_a = f.get("team_a")
                team_b = f.get("team_b")
                fmt = f.get("format", "ODI")
                from .providers import cricapi_provider as _cap_mod
                if str(fmt).upper() == "TEST" and not _cap_mod.ENABLE_TEST_MATCH_PREDICTIONS:
                    continue
                series_name = f.get("series_name", f"{team_a} vs {team_b} {fmt}")
                v_name_raw = str(f.get("venue_name") or "").strip()
                v_id = f.get("venue_id") or cricapi_provider.resolve_venue_from_text(v_name_raw)
                host_cc = cricapi_provider.infer_host_country_from_series(series_name)
                if not v_id and v_name_raw:
                    slug_v = re.sub(r"[^a-z0-9]+", "_", v_name_raw.lower().split(",")[0]).strip("_")
                    if slug_v and slug_v not in ("tba", "tbd", "unknown"):
                        v_id = slug_v
                if not v_id:
                    v_id = (
                        cricapi_provider.resolve_venue_from_text(series_name)
                        or cricapi_provider.resolve_host_home_venue(host_cc)
                        or cricapi_provider.resolve_host_home_venue(team_a)
                        or "wellington"
                    )
                await cricapi_provider.ensure_venue_row(conn, v_id, venue_name=v_name_raw or None, host_country=host_cc)

                scheduled = f.get("scheduled_start")
                is_dn = f.get("is_day_night", 0)

                async with conn.execute("SELECT id, state FROM matches WHERE id = ?", (m_id,)) as c:
                    existing = await c.fetchone()

                if existing:
                    # Update format, venue, and series if not already live or completed
                    if existing["state"] not in ("LIVE_BALL_BY_BALL", "COMPLETED"):
                        await conn.execute("""
                            UPDATE matches SET
                                series_name = ?,
                                format = ?,
                                venue_id = ?,
                                scheduled_start = ?,
                                is_day_night = ?
                            WHERE id = ?
                        """, (series_name, fmt, v_id, scheduled, is_dn, m_id))
                else:
                    v_profile = get_historical_venue_profile(v_id, fmt)
                    if fmt == "TEST":
                        par_proj = v_profile.get("avg_first_innings_score_test", 355)
                    elif fmt == "ODI":
                        par_proj = v_profile.get("avg_first_innings_score_odi", 270)
                    else:
                        par_proj = v_profile.get("avg_first_innings_score_t20", 168)

                    team_a_dict = {"id": team_a, "short_name": team_a, "name": team_a}
                    team_b_dict = {"id": team_b, "short_name": team_b, "name": team_b}
                    async with conn.execute("SELECT * FROM teams WHERE id IN (?, ?)", (team_a, team_b)) as tcur:
                        for trow in await tcur.fetchall():
                            td = dict(trow)
                            if td.get("id") == team_a:
                                team_a_dict = td
                            elif td.get("id") == team_b:
                                team_b_dict = td
                    v_dict = dict(v_profile) if isinstance(v_profile, dict) else {"id": v_id}
                    v_dict.setdefault("id", v_id)
                    macro_res = calculate_stage1_macro(team_a_dict, team_b_dict, v_dict, match_format=fmt, is_day_night=bool(is_dn))
                    p_a = macro_res.get("p_team_a", 50.0)
                    p_b = macro_res.get("p_team_b", 50.0)

                    await conn.execute("""
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, is_day_night, state, p_team_a, p_team_b,
                            p1_macro, p2_squad, p0_pre_match, par_score_projected,
                            par_score_min, par_score_max, delta_squad_shift, delta_toss_shift,
                            biggest_matchup_adv, last_wpa_swing, last_event_description
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, 'SQUAD_ANNOUNCED', ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, 0.0, 0.0,
                            ?, 0.0, '15-Player Squads Declared • Official Playing XI announced at Toss'
                        )
                    """, (
                        m_id, series_name, fmt, team_a, team_b, v_id,
                        scheduled, is_dn, p_a, p_b,
                        p_a, p_a, p_a, par_proj,
                        par_proj - 25, par_proj + 25,
                        f"Venue archetype: {v_profile.get('pitch_type', 'balanced')}"
                    ))

            # 3. Rule Enforcement: For upcoming fixtures without 22 confirmed XI players, keep is_confirmed_xi = 0
            await conn.execute("""
                UPDATE match_squads SET is_confirmed_xi = 0
                WHERE match_id IN (
                    SELECT m.id FROM matches m
                    WHERE m.state IN ('UPCOMING_NO_SQUAD', 'SQUAD_ANNOUNCED')
                      AND (
                        SELECT count(*) FROM match_squads ms
                        WHERE ms.match_id = m.id AND ms.is_confirmed_xi = 1
                      ) < 22
                )
            """)
            await conn.commit()
            logger.info(f"Ingested & synchronized {len(fixtures)} international fixtures.")
        except Exception as e:
            logger.error(f"Error in sync_upcoming_fixtures: {e}")
        finally:
            await conn.close()
        return fixtures

    async def sync_cricapi_schedule_xi_and_venue(
        self,
        cricapi_match_id: Optional[str] = None,
        force: bool = False,
    ) -> List[str]:
        """
        Discovers/syncs CricAPI schedule + venue + confirmed Playing 11 into SQLite,
        computing dual Stage 3 1st-innings projections (Team A bats 1st vs Team B bats 1st)
        immediately once schedule, 11v11 players, and venue are available.
        """
        from .providers.cricapi_provider import cricapi_provider
        from ..engine.cricsheet_pitch_intelligence import normalize_team_code

        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        updated_ids: List[str] = []
        try:
            fixtures = await asyncio.to_thread(cricapi_provider.sync_senior_international_fixtures, force=force)
            if cricapi_match_id:
                fixtures = [
                    f for f in fixtures
                    if str(f.get("cricapi_id")) == str(cricapi_match_id)
                ] or [{"cricapi_id": cricapi_match_id}]

            for fx in fixtures:
                cid = str(fx.get("cricapi_id") or "").strip()
                if not cid:
                    continue
                st_fx = str(fx.get("status_text") or "").lower()
                if any(k in st_fx for k in ("won by", "win by", "drawn", "tied", "abandoned", "no result", "concluded")):
                    continue
                from .providers import cricapi_provider as _cap_mod
                fx_fmt_src = f"{fx.get('format') or ''} {fx.get('series_name') or ''} {st_fx}".lower()
                if not _cap_mod.ENABLE_TEST_MATCH_PREDICTIONS and (
                    "test" in fx_fmt_src or "day 1" in fx_fmt_src or "day 2" in fx_fmt_src
                ):
                    continue
                near_start = force or cricapi_provider.is_match_about_to_start(str(fx.get("scheduled_start") or ""), window_minutes=1440)
                toss_info = (
                    await asyncio.to_thread(cricapi_provider.fetch_match_toss_and_venue, cid, force=force)
                    if near_start else {}
                )
                xi_res = await asyncio.to_thread(
                    cricapi_provider.fetch_playing_xi_for_match,
                    cid,
                    fx.get("scheduled_start"),
                    force_call=force,
                )

                teams_raw = toss_info.get("teams") or [fx.get("team_a_name"), fx.get("team_b_name")]
                c1 = normalize_team_code(fx.get("team_a_code") or (teams_raw[0] if len(teams_raw) > 0 else ""))
                c2 = normalize_team_code(fx.get("team_b_code") or (teams_raw[1] if len(teams_raw) > 1 else ""))
                if not c1 or not c2 or c1 == c2:
                    continue

                mi_fmt_src = f"{toss_info.get('match_type') or ''} {toss_info.get('match_name') or ''} {fx.get('series_name') or ''} {fx.get('status_text') or ''}".lower()
                if "test" in mi_fmt_src or "day 1" in mi_fmt_src or "day 2" in mi_fmt_src:
                    fmt = "TEST"
                elif "odi" in mi_fmt_src or "one-day" in mi_fmt_src:
                    fmt = "ODI"
                elif "t20" in mi_fmt_src:
                    fmt = "T20I"
                else:
                    fmt = fx.get("format") or "T20I"
                if fmt == "TEST" and not _cap_mod.ENABLE_TEST_MATCH_PREDICTIONS:
                    continue
                raw_cid = re.sub(r"[^a-zA-Z0-9_-]", "", cid)
                local_mid = f"m_cricapi_{c1.lower()}_{c2.lower()}_{raw_cid[:16]}"
                ser_nm = fx.get("series_name") or f"{c1} vs {c2} {fmt}"
                host_cc = cricapi_provider.infer_host_country_from_series(
                    f"{toss_info.get('match_name') or ''} {ser_nm}"
                )
                v_name = str(toss_info.get("venue_name") or "").strip()
                authentic_v_id = toss_info.get("venue_id") or (
                    cricapi_provider.resolve_venue_from_text(v_name) if v_name else None
                )
                if not authentic_v_id and v_name:
                    slug_v = re.sub(r"[^a-z0-9]+", "_", v_name.lower().split(",")[0]).strip("_")
                    if slug_v and slug_v not in ("tba", "tbd", "unknown"):
                        authentic_v_id = slug_v
                fallback_v_id = (
                    cricapi_provider.resolve_venue_from_text(ser_nm)
                    or cricapi_provider.resolve_host_home_venue(host_cc)
                    or cricapi_provider.resolve_host_home_venue(c1)
                    or "wellington"
                )
                v_id = authentic_v_id or fallback_v_id

                # Ensure teams and venue rows exist before upserting match + XI
                for code, tname in ((c1, teams_raw[0] if len(teams_raw) > 0 else c1), (c2, teams_raw[1] if len(teams_raw) > 1 else c2)):
                    clean_tn = re.sub(r"\s*\[.*?\]\s*", "", str(tname or code)).strip() or code
                    await conn.execute(
                        "INSERT OR IGNORE INTO teams (id, name, short_name, color) VALUES (?, ?, ?, '#3B82F6')",
                        (code, clean_tn, code),
                    )
                if v_id:
                    await cricapi_provider.ensure_venue_row(
                        conn,
                        v_id,
                        venue_name=v_name or None,
                        host_country=host_cc,
                    )

                async with conn.execute("""
                    SELECT id, state FROM matches
                    WHERE ((team_a_id = ? AND team_b_id = ?) OR (team_a_id = ? AND team_b_id = ?))
                      AND UPPER(format) = ? AND state != 'COMPLETED'
                    ORDER BY CASE WHEN id NOT LIKE 'm_cricapi_%' THEN 0 ELSE 1 END,
                             CASE WHEN state = 'LIVE_BALL_BY_BALL' THEN 0 ELSE 1 END,
                             scheduled_start ASC
                    LIMIT 1
                """, (c1, c2, c2, c1, fmt.upper())) as cur:
                    existing = await cur.fetchone()
                if not existing:
                    async with conn.execute("SELECT id, state FROM matches WHERE id = ?", (local_mid,)) as cur:
                        existing = await cur.fetchone()

                target_mid = existing["id"] if existing else local_mid
                if not existing:
                    sched = fx.get("scheduled_start") or "2026-11-27T14:00:00Z"
                    from ..engine.cricsheet_pitch_intelligence import get_country_pitch_adaptability, get_ground_pitch_archetype
                    init_arch = get_ground_pitch_archetype(v_id or "", fmt)
                    ad_a = get_country_pitch_adaptability(c1, fmt, init_arch)
                    ad_b = get_country_pitch_adaptability(c2, fmt, init_arch)
                    init_diff = (ad_a - ad_b) * 0.45
                    if fmt == "TEST":
                        init_draw = 14.0
                        dec_pool = 100.0 - init_draw
                        init_pa = round(max(12.0, min(dec_pool - 12.0, dec_pool * (0.5 + init_diff / 100.0))), 1)
                        init_pb = round(dec_pool - init_pa, 1)
                    else:
                        init_draw = 0.0
                        init_pa = round(max(15.0, min(85.0, 50.0 + init_diff)), 1)
                        init_pb = round(100.0 - init_pa, 1)
                    await conn.execute("""
                        INSERT OR IGNORE INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, is_day_night, state, p_team_a, p_team_b, p_draw,
                            p1_macro, p2_squad, p0_pre_match, par_score_projected, last_event_description
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'SQUAD_ANNOUNCED', ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (target_mid, ser_nm, fmt, c1, c2, v_id, sched, init_pa, init_pb, init_draw, init_pa, init_pa, init_pa, 330 if fmt == "TEST" else (275 if fmt == "ODI" else 170), f"Scheduled {fmt} via CricAPI"))
                elif existing["state"] != "COMPLETED" and authentic_v_id:
                    # Only update an existing match's venue when CricAPI provides an authentic venue_id
                    # (never overwrite a real ground with a fallback).
                    await conn.execute("UPDATE matches SET venue_id = ? WHERE id = ?", (authentic_v_id, target_mid))
                await conn.commit()

                if xi_res.get("status") == "success" and xi_res.get("teams"):
                    xi_teams = xi_res["teams"]
                    if len(xi_teams) >= 2 and all(len(t.get("playing_xi") or []) >= 11 for t in xi_teams[:2]):
                        merged_payload = {
                            **xi_res,
                            "toss_winner": toss_info.get("toss_winner"),
                            "toss_choice": toss_info.get("toss_choice"),
                            "venue_id": authentic_v_id or v_id,
                            "venue_name": v_name,
                        }
                        await self.apply_cricapi_playing_xi(target_mid, merged_payload)
                        updated_ids.append(target_mid)
        except Exception as e:
            logger.error(f"Error in sync_cricapi_schedule_xi_and_venue: {e}")
        finally:
            await conn.close()
        return updated_ids

    async def poll_squads_cadence(self):
        """Polls squad releases for upcoming matches from external sources."""
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT id FROM matches WHERE state IN ('UPCOMING_NO_SQUAD', 'SQUAD_ANNOUNCED')") as c:
                rows = await c.fetchall()
            for r in rows:
                m_id = r[0]
                await self.sync_squads_for_match(m_id)
        except Exception as e:
            logger.error(f"Error in poll_squads_cadence: {e}")
        finally:
            await conn.close()

    async def poll_toss_and_xi_cadence(self):
        """
        Polls match center for confirmed toss, venue and Playing XI before first ball
        using CricAPI and official match feeds, respecting strict credit quotas.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            from .providers.cricapi_provider import cricapi_provider
            async with conn.execute("SELECT id, scheduled_start, team_a_id, team_b_id FROM matches WHERE state IN ('UPCOMING_NO_SQUAD', 'SQUAD_ANNOUNCED')") as c:
                upcoming = [dict(r) for r in await c.fetchall()]

            for m in upcoming:
                if cricapi_provider.is_match_about_to_start(m.get("scheduled_start")):
                    bound_id = str(self.active_cricbuzz_bindings.get(m["id"]) or "")
                    # Never pass numeric Cricbuzz IDs to CricAPI (only UUIDs are valid CricAPI IDs)
                    if bound_id and "-" in bound_id and len(bound_id) >= 32:
                        logger.info(f"Checking toss & Playing XI for match {m['id']} (CricAPI ID: {bound_id})")
                        res = await asyncio.to_thread(
                            cricapi_provider.fetch_playing_xi_for_match,
                            bound_id,
                            m.get("scheduled_start"),
                        )
                        if res.get("status") == "success":
                            await self.apply_cricapi_playing_xi(m["id"], res)
            await self.sync_cricapi_schedule_xi_and_venue(force=False)
        except Exception as e:
            logger.error(f"Error in poll_toss_and_xi_cadence: {e}")
        finally:
            await conn.close()

    async def apply_cricapi_playing_xi(self, match_id: str, cricapi_res: Dict[str, Any]):
        """
        Applies CricAPI Playing XI (11 players per team), venue, and pre-match toss (when available),
        inserts unknown CricAPI players cleanly, computes Stage 3 dual-scenario projections
        (if Team A bats 1st vs if Team B bats 1st), and promotes match state to XI_AND_TOSS_LOCKED.
        """
        from ..engine.cricsheet_pitch_intelligence import normalize_team_code
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                m_row = await c.fetchone()
                if not m_row:
                    return
                m = dict(m_row)

            ta = normalize_team_code(m.get("team_a_id") or "")
            tb = normalize_team_code(m.get("team_b_id") or "")
            teams = cricapi_res.get("teams", [])

            def _map_role(raw_r: str, b_style: str) -> str:
                rl = str(raw_r or "").lower()
                if "wk" in rl or "keeper" in rl:
                    return "wicket_keeper"
                if "all" in rl:
                    return "all_rounder"
                if "bowl" in rl:
                    return "frontline_spinner" if any(k in str(b_style or "").lower() for k in ("spin", "off", "leg", "ortho", "slow")) else "frontline_pacer"
                return "top_order_batter"

            def _map_bstyle(raw_b: str) -> str:
                bl = str(raw_b or "").lower()
                if not bl or bl == "none":
                    return "NONE"
                if "left" in bl and ("ortho" in bl or "arm" in bl and "spin" in bl):
                    return "SLA"
                if "off" in bl:
                    return "OB"
                if "leg" in bl or "chinaman" in bl:
                    return "LBG"
                if "left" in bl and ("fast" in bl or "medium" in bl):
                    return "LF"
                return "RF"

            for t_idx, t in enumerate(teams):
                t_code_guess = normalize_team_code(t.get("team_name") or "")
                team_id_target = ta if t_code_guess == ta else (tb if t_code_guess == tb else (ta if t_idx == 0 else tb))
                playing_xi = (t.get("playing_xi") or [])[:11]
                for idx_p, p in enumerate(playing_xi, start=1):
                    p_name = str(p.get("name") or "").strip()
                    if not p_name:
                        continue
                    order_val = int(p.get("order") or idx_p)
                    async with conn.execute(
                        "SELECT id FROM players WHERE (LOWER(name) = LOWER(?) OR name LIKE ?) AND team_id = ? LIMIT 1",
                        (p_name, f"%{p_name}%", team_id_target),
                    ) as cur_p:
                        prow = await cur_p.fetchone()
                    if not prow:
                        async with conn.execute(
                            "SELECT id FROM players WHERE LOWER(name) = LOWER(?) LIMIT 1", (p_name,)
                        ) as cur_p2:
                            prow = await cur_p2.fetchone()
                    if prow:
                        pid = prow["id"]
                    else:
                        slug = re.sub(r"[^a-z0-9]+", "_", p_name.lower()).strip("_")
                        pid = f"cricapi_{team_id_target.lower()}_{slug}"
                        r_norm = _map_role(p.get("role", ""), p.get("bowling_style", ""))
                        bs_norm = _map_bstyle(p.get("bowling_style", ""))
                        bat_h = "left" if "left" in str(p.get("batting_style") or "").lower() else "right"
                        await conn.execute(
                            "INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style) VALUES (?, ?, ?, ?, ?, ?)",
                            (pid, p_name, team_id_target, r_norm, bat_h, bs_norm),
                        )

                    async with conn.execute(
                        "SELECT id FROM match_squads WHERE match_id = ? AND player_id = ?", (match_id, pid)
                    ) as cur_ms:
                        ms_row = await cur_ms.fetchone()
                    if ms_row:
                        await conn.execute(
                            "UPDATE match_squads SET is_confirmed_xi = 1, is_probable_xi = 1, batting_order = ? WHERE id = ?",
                            (order_val, ms_row["id"]),
                        )
                    else:
                        await conn.execute(
                            "INSERT INTO match_squads (match_id, team_id, player_id, is_in_squad, is_probable_xi, is_confirmed_xi, batting_order) "
                            "VALUES (?, ?, ?, 1, 1, 1, ?)",
                            (match_id, team_id_target, pid, order_val),
                        )

            from .providers.cricapi_provider import cricapi_provider
            cricapi_match_id = m.get("cricapi_id") or cricapi_res.get("match_id")
            toss_info = cricapi_provider.fetch_match_toss_and_venue(cricapi_match_id) if (
                cricapi_match_id and not cricapi_res.get("venue_name") and not cricapi_res.get("toss_winner")
            ) else {}

            t_winner_raw = str(cricapi_res.get("toss_winner") or toss_info.get("toss_winner") or "").strip()
            t_choice_raw = str(cricapi_res.get("toss_choice") or toss_info.get("toss_choice") or "").strip().lower()
            tw_code = normalize_team_code(t_winner_raw) if t_winner_raw else ""

            toss_win_id = m.get("team_b_id") if (tw_code and tw_code == tb) else (
                m.get("team_a_id") if (tw_code and tw_code == ta) else m.get("toss_winner_id")
            )
            toss_dec = ("bat" if "bat" in t_choice_raw else ("field" if ("bowl" in t_choice_raw or "field" in t_choice_raw) else None)) or m.get("toss_decision")
            toss_confirmed = bool(toss_win_id and toss_dec)

            if toss_confirmed:
                first_bat_id = toss_win_id if toss_dec == "bat" else (m.get("team_b_id") if toss_win_id == m.get("team_a_id") else m.get("team_a_id"))
            else:
                first_bat_id = m.get("innings_1_team_id")

            v_name_raw = str(cricapi_res.get("venue_name") or toss_info.get("venue_name") or "").strip()
            resolved_venue = cricapi_res.get("venue_id") or toss_info.get("venue_id") or (
                cricapi_provider.resolve_venue_from_text(v_name_raw) if v_name_raw else None
            ) or m.get("venue_id")
            if v_name_raw and resolved_venue:
                city_part = v_name_raw.split(",", 1)[1].strip() if "," in v_name_raw else "International"
                await conn.execute(
                    "INSERT OR IGNORE INTO venues (id, name, city, country, region_cluster, pitch_type) "
                    "VALUES (?, ?, ?, 'International', 'other', 'balanced')",
                    (resolved_venue, v_name_raw, city_part),
                )

            status_msg = (
                f"{toss_win_id} won the toss and elected to {toss_dec}"
                if toss_confirmed
                else "Playing XI & Venue Locked • Dual Stage 3 Projections Active"
            )

            async with conn.execute("PRAGMA table_info(matches)") as cur_cols:
                match_cols = {r[1] for r in await cur_cols.fetchall()}

            set_clauses = [
                "toss_winner_id = COALESCE(?, toss_winner_id)",
                "toss_decision = COALESCE(?, toss_decision)",
                "venue_id = COALESCE(?, venue_id)",
            ]
            params: List[Any] = [toss_win_id, toss_dec, resolved_venue]
            if m.get("state") not in ("LIVE_BALL_BY_BALL", "COMPLETED"):
                set_clauses.append("state = 'XI_AND_TOSS_LOCKED'")
                set_clauses.append("last_event_description = ?")
                params.append(status_msg)
            if "innings_1_team_id" in match_cols:
                set_clauses.append("innings_1_team_id = COALESCE(?, innings_1_team_id)")
                params.append(first_bat_id)
            if "match_status_text" in match_cols and m.get("state") not in ("LIVE_BALL_BY_BALL", "COMPLETED"):
                set_clauses.append("match_status_text = ?")
                params.append(status_msg)
            params.append(match_id)

            await conn.execute(f"UPDATE matches SET {', '.join(set_clauses)} WHERE id = ?", params)
            await conn.commit()

            # Compute and store calibrated Stage 3 projections immediately in matches row (frozen before play begins)
            async with conn.execute(
                "SELECT ms.*, p.* "
                "FROM match_squads ms JOIN players p ON ms.player_id = p.id WHERE ms.match_id = ? AND ms.is_confirmed_xi = 1 ORDER BY ms.batting_order ASC",
                (match_id,),
            ) as cur_s:
                xi_all = [dict(r) for r in await cur_s.fetchall()]
            xi_a_db = [x for x in xi_all if x.get("team_id") == m.get("team_a_id")][:11]
            xi_b_db = [x for x in xi_all if x.get("team_id") == m.get("team_b_id")][:11]
            async with conn.execute("SELECT * FROM venues WHERE id = ?", (resolved_venue,)) as cur_v:
                v_row = await cur_v.fetchone()
            v_dict = dict(v_row) if v_row else {"id": resolved_venue, "name": v_name_raw or resolved_venue}
            if len(xi_a_db) >= 11 and len(xi_b_db) >= 11:
                import json
                from ..engine.player_projections import build_frozen_stage3_snapshot, parse_frozen_stage3_snapshot
                from ..engine.cricsheet_pitch_intelligence import compute_player_5way_pitch_adaptability

                for p_row in xi_a_db + xi_b_db:
                    adapt_d = compute_player_5way_pitch_adaptability(p_row)
                    p_row["pitch_adaptability"] = adapt_d["pitch_adaptability"]
                    p_row["recent_1yr_adaptability"] = adapt_d["recent_1yr_adaptability"]

                m_snapshot = {
                    **m,
                    "venue_id": resolved_venue or m.get("venue_id"),
                    "toss_winner_id": toss_win_id or m.get("toss_winner_id"),
                    "toss_decision": toss_dec or m.get("toss_decision"),
                    "historic_ground_archetype": v_dict.get("pitch_type") or m.get("ground_pitch_archetype") or "balanced",
                }
                existing_frozen = parse_frozen_stage3_snapshot(m.get("stage3_frozen_json"))
                match_started = (
                    m.get("state") in ("LIVE_BALL_BY_BALL", "COMPLETED")
                    or float(m.get("current_overs") or 0.0) > 0.0
                    or int(m.get("current_score") or 0) > 0
                )
                frozen_s3 = build_frozen_stage3_snapshot(m_snapshot, xi_a_db, xi_b_db, v_dict)
                can_upgrade_frozen = (
                    existing_frozen is None
                    or (
                        not match_started
                        and (
                            (not existing_frozen.get("xi_confirmed") and bool(frozen_s3 and frozen_s3.get("xi_confirmed")))
                            or (not existing_frozen.get("toss_confirmed") and bool(frozen_s3 and frozen_s3.get("toss_confirmed")))
                        )
                    )
                )
                frozen_json_val = json.dumps(frozen_s3) if (frozen_s3 and can_upgrade_frozen) else m.get("stage3_frozen_json")

                if not match_started and can_upgrade_frozen:
                    s3_out = calculate_stage3_xi_locked(
                        confirmed_xi_a=xi_a_db,
                        confirmed_xi_b=xi_b_db,
                        toss_winner_id=toss_win_id or "",
                        toss_decision=toss_dec or "",
                        venue=v_dict,
                        team_a_id=m.get("team_a_id"),
                        team_b_id=m.get("team_b_id"),
                        p2_squad_prob_a=float(m["p_team_a"]) if m.get("p_team_a") is not None else 50.0,
                        match_format=m.get("format", "T20I"),
                        pitch_report=m.get("pitch_report"),
                        match_date=m.get("scheduled_start"),
                    )
                    await conn.execute("""
                        UPDATE matches SET
                            p_team_a = ?, p_team_b = ?, p_draw = ?, p0_pre_match = ?,
                            par_score_projected = ?, par_score_min = ?, par_score_max = ?,
                            ground_pitch_archetype = ?, active_pitch_type = ?,
                            stage3_frozen_json = COALESCE(?, stage3_frozen_json)
                        WHERE id = ?
                    """, (
                        s3_out["p_team_a"], s3_out["p_team_b"], s3_out["p_draw"], s3_out["p0_pre_match"],
                        s3_out["par_score_projected"], s3_out["par_score_min"], s3_out["par_score_max"],
                        s3_out["ground_pitch_archetype"], s3_out["ground_pitch_archetype"],
                        frozen_json_val,
                        match_id,
                    ))
                elif frozen_json_val and "stage3_frozen_json" in match_cols:
                    await conn.execute(
                        "UPDATE matches SET stage3_frozen_json = ? WHERE id = ? AND stage3_frozen_json IS NULL",
                        (frozen_json_val, match_id),
                    )
                await conn.commit()
                try:
                    from ..main import invalidate_match_response_cache
                    invalidate_match_response_cache(match_id)
                except Exception:
                    pass
                try:
                    from ..engine.facebook_publisher import check_and_auto_publish_match
                    await check_and_auto_publish_match(conn, match_id)
                except Exception as fb_err:
                    logger.warning(f"Immediate Stage 3 FB auto-publish check skipped for {match_id}: {fb_err}")

            logger.info(f"Applied CricAPI Playing XI, venue ({resolved_venue}), toss ({toss_win_id}:{toss_dec}) & Stage 3 projections for {match_id}")
        except Exception as e:
            logger.error(f"Error applying CricAPI Playing XI for {match_id}: {e}")
        finally:
            await conn.close()

    async def poll_live_matches_cadence(self):
        """
        Polls live Senior Men's International Matches between Top 20 ICC teams.
        Cascades across top cricket scrapers (Cricbuzz -> CREX -> ESPNcricinfo -> ICC -> CricAPI fallback).
        Enforces delivery deduplication, anti-score-regression, rain/weather detection,
        and broadcasts real-time ball-by-ball telemetry updates via WebSockets.

        API Hit Conservation:
        - Stumps: throttled to once every 5 minutes (existing behaviour).
        - Lunch/Tea/Drinks/Innings Break: detected from match_status_text; Cricbuzz
          scrapes also throttled to 5-minute cadence, saving ~8-12 hits per break.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            # 1. Fetch active live matches from database (excluding TEST matches when disabled to save API quota)
            from .providers import cricapi_provider as _cap_mod
            _live_sql = "SELECT id, is_stumps, match_status_text FROM matches WHERE state IN ('LIVE_BALL_BY_BALL', 'IN_PLAY')"
            if not _cap_mod.ENABLE_TEST_MATCH_PREDICTIONS:
                _live_sql += " AND UPPER(COALESCE(format, '')) != 'TEST'"
            async with conn.execute(_live_sql) as c:
                live_rows = await c.fetchall()
                active_ids = []
                for r in live_rows:
                    # If match is at Day Stumps (Close of Play), throttle checks to once every 5 minutes
                    if bool(r["is_stumps"]):
                        last_stumps_poll = getattr(self, f"_last_stumps_poll_{r['id']}", 0.0)
                        if time.time() - last_stumps_poll < 300.0:
                            continue
                        setattr(self, f"_last_stumps_poll_{r['id']}", time.time())
                        active_ids.append(r["id"])
                        continue

                    # Throttle during scheduled match breaks (Lunch/Tea/Drinks/Innings Break)
                    from .providers.cricapi_provider import cricapi_provider as _cap
                    status_txt = r["match_status_text"] or ""
                    if _cap.is_match_in_break(status_txt):
                        break_key = f"_last_break_poll_{r['id']}"
                        last_break_poll = getattr(self, break_key, 0.0)
                        if time.time() - last_break_poll < 300.0:
                            logger.debug(
                                f"Match {r['id']} in break ({status_txt[:30]}). "
                                "Throttling Cricbuzz scrape to 5-min cadence (API hit saving)."
                            )
                            continue
                        setattr(self, break_key, time.time())

                    active_ids.append(r["id"])

            # 2. Ingest live ball-by-ball updates for active matches concurrently via cascading Top Scraper
            async def sync_single_match(mid: str):
                cb_id = self.active_cricbuzz_bindings.get(mid)
                try:
                    await asyncio.wait_for(self.scrape_and_apply_cricbuzz(mid, cb_id), timeout=25.0)
                except asyncio.TimeoutError:
                    logger.warning(f"Live scrape cycle timed out after 25s for {mid} (cb_id={cb_id})")
                except Exception as m_err:
                    logger.warning(f"Error updating live match {mid} via Top Scraper: {m_err}")

            if active_ids:
                await asyncio.gather(*(sync_single_match(mid) for mid in active_ids), return_exceptions=True)

            # 3. Synchronize with CricAPI senior matches (35-second cadence using 2,000 hits/day tier)
            now_ts = time.time()
            last_cricapi_sync = getattr(self, "_last_cricapi_live_sync", 0.0)
            if (now_ts - last_cricapi_sync) >= 35.0:
                self._last_cricapi_live_sync = now_ts
                from .providers.cricapi_provider import cricapi_provider
                updated_ids = await cricapi_provider.sync_live_senior_mens_matches(conn)
                if updated_ids and self.broadcast_func:
                    for mid in updated_ids:
                        async with conn.execute("SELECT * FROM matches WHERE id = ?", (mid,)) as c:
                            row = await c.fetchone()
                            if row:
                                await self.broadcast_func(mid, {"type": "LIVE_TELEMETRY_SYNCED", "match": dict(row)})
        except Exception as e:
            logger.error(f"Error in poll_live_matches_cadence (Top Scraper): {e}")
        finally:
            await conn.close()

    async def auto_discover_and_sync_live_matches(self) -> List[str]:
        """
        Automated Live Match Detection & Lifecycle Management Engine:
        1. Identifies completed matches in DB and transitions them to COMPLETED.
        2. Scrapes Cricbuzz and ESPNcricinfo feeds to dynamically discover all active Senior Men's
           International matches between Top 20 ICC teams.
        3. Reconciles discovered matches with DB: promotes active upcoming matches (e.g. SQUAD_ANNOUNCED)
           to LIVE_BALL_BY_BALL, inserts unrecorded live fixtures, and triggers live ball updates.
        """
        import httpx
        from bs4 import BeautifulSoup

        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        updated_match_ids = []
        try:
            # Step 0: Prune COMPLETED matches only after the 6-hour post-match retention window expires
            purged_expired = await purge_expired_completed_matches(conn)
            if purged_expired:
                await conn.commit()
                logger.info(f"Pruned {len(purged_expired)} expired completed match(es) past 6h retention: {purged_expired}")

            # Step 1: Clean up completed matches in DB whose status text or score indicates match has concluded
            async with conn.execute("""
                SELECT m.*, ta.name AS team_a_name, tb.name AS team_b_name
                FROM matches m
                LEFT JOIN teams ta ON m.team_a_id = ta.id
                LEFT JOIN teams tb ON m.team_b_id = tb.id
                WHERE m.state IN ('LIVE_BALL_BY_BALL', 'IN_PLAY')
                  AND m.id NOT LIKE 'm_replay_%'
            """) as c:
                live_in_db = [dict(r) for r in await c.fetchall()]

            for m in live_in_db:
                from ..engine.cricket_rules import evaluate_match_completion
                comp_eval = evaluate_match_completion(m)
                is_finished = bool(comp_eval.get("is_completed")) or "concluded" in f"{m.get('match_status_text') or ''} {m.get('last_event_description') or ''}".lower()
                if is_finished:
                    logger.info(f"Auto-transitioning completed match {m['id']} to COMPLETED (status: {m.get('match_status_text')})")
                    res_text = comp_eval.get("result_description") or m.get("match_status_text") or m.get("last_event_description")
                    completed_iso = datetime.now(timezone.utc).isoformat()
                    await conn.execute("""
                        UPDATE matches SET
                            state = 'COMPLETED',
                            completed_at = COALESCE(completed_at, ?),
                            is_stumps = 0,
                            stumps_label = NULL,
                            match_status_text = COALESCE(?, match_status_text)
                        WHERE id = ?
                    """, (completed_iso, res_text, m['id']))
                    try:
                        from ..engine.cricsheet_pitch_intelligence import record_completed_match_result_async
                        from ..engine.self_learning_engine import process_completed_match_learning
                        await record_completed_match_result_async(
                            conn=conn,
                            match_id=m['id'],
                            match_format=m.get('format') or 'T20I',
                            team_a_id=m.get('team_a_id') or '',
                            team_b_id=m.get('team_b_id') or '',
                            winning_team_id=comp_eval.get('winning_team_id'),
                            result_description=res_text,
                            match_date=str(m.get('scheduled_start') or '')[:10] or None,
                            source='auto_discover',
                        )
                        await process_completed_match_learning(
                            m['id'], conn, winning_team_id=comp_eval.get('winning_team_id')
                        )
                    except Exception:
                        pass
                    await conn.commit()
                    updated_match_ids.append(m['id'])
                    if self.broadcast_func:
                        await self.broadcast_func(m['id'], {"type": "STATE_CHANGE", "state": "COMPLETED"})

            # Step 2: Strictly synchronize live matches from CricAPI only
            # (Do not promote finished/stale Cricbuzz or RSS matches into LIVE_BALL_BY_BALL)
            from .providers.cricapi_provider import cricapi_provider
            from ..engine.cricsheet_pitch_intelligence import normalize_team_code
            cricapi_updated = await cricapi_provider.sync_live_senior_mens_matches(conn)
            for mid in cricapi_updated:
                if mid not in updated_match_ids:
                    updated_match_ids.append(mid)

            # Step 3: Ensure any active live CricAPI match has confirmed 11v11 Playing XI + Stage 3 priors even with zero visitors
            live_cricapi_scores = getattr(cricapi_provider, "_cached_live_scores", []) or []
            for cs in live_cricapi_scores:
                raw_cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(cs.get("cricapi_id") or ""))
                if not re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-", raw_cid, re.I):
                    continue
                c1_xi = normalize_team_code(cs.get("team_a_code") or "")
                c2_xi = normalize_team_code(cs.get("team_b_code") or "")
                if not c1_xi or not c2_xi:
                    continue
                async with conn.execute(
                    "SELECT id FROM matches WHERE ((team_a_id = ? AND team_b_id = ?) OR (team_a_id = ? AND team_b_id = ?)) AND state = 'LIVE_BALL_BY_BALL' LIMIT 1",
                    (c1_xi, c2_xi, c2_xi, c1_xi),
                ) as mcur:
                    mrow = await mcur.fetchone()
                if not mrow:
                    continue
                live_mid = mrow["id"]
                async with conn.execute(
                    "SELECT team_id, COUNT(*) AS cnt FROM match_squads WHERE match_id = ? AND is_confirmed_xi = 1 GROUP BY team_id",
                    (live_mid,),
                ) as sqc:
                    xi_cnts = {r["team_id"]: int(r["cnt"] or 0) for r in await sqc.fetchall()}
                if xi_cnts.get(c1_xi, 0) < 11 or xi_cnts.get(c2_xi, 0) < 11:
                    try_key = f"_auto_xi_try_{raw_cid}"
                    last_try = getattr(self, try_key, 0.0)
                    if (time.time() - last_try) >= 300.0:
                        setattr(self, try_key, time.time())
                        xi_res = await asyncio.to_thread(
                            cricapi_provider.fetch_playing_xi_for_match,
                            raw_cid,
                            cs.get("date_time_gmt"),
                            force_call=True,
                        )
                        if xi_res.get("status") == "success" and len(xi_res.get("teams") or []) >= 2:
                            await self.apply_cricapi_playing_xi(live_mid, xi_res)
                            if live_mid not in updated_match_ids:
                                updated_match_ids.append(live_mid)

            for mid in updated_match_ids:
                if self.broadcast_func:
                    async with conn.execute("SELECT * FROM matches WHERE id = ?", (mid,)) as c:
                        row = await c.fetchone()
                        if row:
                            await self.broadcast_func(mid, {"type": "LIVE_TELEMETRY_SYNCED", "match": dict(row)})
        except Exception as e:
            logger.error(f"Error in auto_discover_and_sync_live_matches: {e}")
        finally:
            await conn.close()
        return updated_match_ids

    async def sync_squads_for_match(self, match_id: str) -> Dict[str, Any]:
        """
        Always extracts the official available squad from external sources and verified international feeds,
        resolves each player via EntityResolver & Debutant Priors, populates match_squads,
        and triggers Stage 2 / Stage 3 ML recalculation.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                row = await c.fetchone()
                if not row:
                    return {"status": "error", "message": f"Match {match_id} not found"}
                match = dict(row)

            team_a = match.get("team_a_id", "IND")
            team_b = match.get("team_b_id", "NZ")
            match_format = match.get("format", "ODI")
            venue_id = match.get("venue_id", "")

            # Extract squads from external sources
            squad_data = await self.json_provider.fetch_squads(match_id, team_a, team_b, match_format)
            squad_a_raw = squad_data.get("team_a_squad", [])
            squad_b_raw = squad_data.get("team_b_squad", [])

            if not squad_a_raw and not squad_b_raw:
                return {"status": "noop", "message": "No external squad updates found"}

            async with conn.execute("SELECT * FROM players") as c:
                all_players = [dict(r) for r in await c.fetchall()]

            self.entity_resolver.db = conn
            venue_profile = get_historical_venue_profile(venue_id)

            inserted_squad = []

            # Process Team A squad
            for idx, p in enumerate(squad_a_raw):
                resolved = await self.entity_resolver.resolve_player(
                    p["name"], team_a, p.get("role"), p.get("bowling_style"), all_players=all_players
                )
                await conn.execute("""
                    INSERT OR IGNORE INTO players (
                        id, name, team_id, role, batting_hand, bowling_style,
                        intl_balls_faced, intl_balls_bowled, t20_batting_sr, t20_batting_avg,
                        t20_economy, t20_bowling_sr, powerplay_batting_rating, middle_batting_rating,
                        death_batting_rating, powerplay_bowling_rating, middle_bowling_rating, death_bowling_rating,
                        foreign_condition_ratio_subcontinent, foreign_condition_ratio_sena,
                        recent_selection_weight, is_debutant, league_experience_tier
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    resolved["id"], resolved["name"], resolved["team_id"], resolved.get("role", "batter"),
                    resolved.get("batting_hand", "right"), resolved.get("bowling_style", "NONE"),
                    resolved.get("intl_balls_faced", 100), resolved.get("intl_balls_bowled", 0),
                    resolved.get("t20_batting_sr", 130.0), resolved.get("t20_batting_avg", 30.0),
                    resolved.get("t20_economy", 7.8), resolved.get("t20_bowling_sr", 18.0),
                    resolved.get("powerplay_batting_rating", 50.0), resolved.get("middle_batting_rating", 50.0),
                    resolved.get("death_batting_rating", 50.0), resolved.get("powerplay_bowling_rating", 50.0),
                    resolved.get("middle_bowling_rating", 50.0), resolved.get("death_bowling_rating", 50.0),
                    resolved.get("foreign_condition_ratio_subcontinent", 1.0),
                    resolved.get("foreign_condition_ratio_sena", 1.0),
                    resolved.get("recent_selection_weight", 0.8),
                    resolved.get("is_debutant", 0),
                    resolved.get("league_experience_tier", "tier_1_ipl")
                ))
                aff_mult, _ = calculate_player_venue_affinity(resolved, venue_profile)
                is_xi_state = match.get("state") in ("XI_AND_TOSS_LOCKED", "LIVE_BALL_BY_BALL", "COMPLETED")
                is_conf = 1 if (is_xi_state and idx < 11) else 0
                is_prob = 1 if (is_xi_state and idx < 11) else 0
                bat_ord = (idx + 1) if (is_xi_state and idx < 11) else 99
                inserted_squad.append((
                    match_id, team_a, resolved["id"], 1, is_prob, is_conf, bat_ord, round(aff_mult * 100, 1)
                ))

            # Process Team B squad
            for idx, p in enumerate(squad_b_raw):
                resolved = await self.entity_resolver.resolve_player(
                    p["name"], team_b, p.get("role"), p.get("bowling_style"), all_players=all_players
                )
                await conn.execute("""
                    INSERT OR IGNORE INTO players (
                        id, name, team_id, role, batting_hand, bowling_style,
                        intl_balls_faced, intl_balls_bowled, t20_batting_sr, t20_batting_avg,
                        t20_economy, t20_bowling_sr, powerplay_batting_rating, middle_batting_rating,
                        death_batting_rating, powerplay_bowling_rating, middle_bowling_rating, death_bowling_rating,
                        foreign_condition_ratio_subcontinent, foreign_condition_ratio_sena,
                        recent_selection_weight, is_debutant, league_experience_tier
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    resolved["id"], resolved["name"], resolved["team_id"], resolved.get("role", "batter"),
                    resolved.get("batting_hand", "right"), resolved.get("bowling_style", "NONE"),
                    resolved.get("intl_balls_faced", 100), resolved.get("intl_balls_bowled", 0),
                    resolved.get("t20_batting_sr", 130.0), resolved.get("t20_batting_avg", 30.0),
                    resolved.get("t20_economy", 7.8), resolved.get("t20_bowling_sr", 18.0),
                    resolved.get("powerplay_batting_rating", 50.0), resolved.get("middle_batting_rating", 50.0),
                    resolved.get("death_batting_rating", 50.0), resolved.get("powerplay_bowling_rating", 50.0),
                    resolved.get("middle_bowling_rating", 50.0), resolved.get("death_bowling_rating", 50.0),
                    resolved.get("foreign_condition_ratio_subcontinent", 1.0),
                    resolved.get("foreign_condition_ratio_sena", 1.0),
                    resolved.get("recent_selection_weight", 0.8),
                    resolved.get("is_debutant", 0),
                    resolved.get("league_experience_tier", "tier_1_ipl")
                ))
                aff_mult, _ = calculate_player_venue_affinity(resolved, venue_profile)
                is_xi_state_b = match.get("state") in ("XI_AND_TOSS_LOCKED", "LIVE_BALL_BY_BALL", "COMPLETED")
                is_conf_b = 1 if (is_xi_state_b and idx < 11) else 0
                is_prob_b = 1 if (is_xi_state_b and idx < 11) else 0
                bat_ord_b = (idx + 1) if (is_xi_state_b and idx < 11) else 99
                inserted_squad.append((
                    match_id, team_b, resolved["id"], 1, is_prob_b, is_conf_b, bat_ord_b, round(aff_mult * 100, 1)
                ))

            # Atomic refresh of match squads
            await conn.execute("DELETE FROM match_squads WHERE match_id = ?", (match_id,))
            await conn.executemany("""
                INSERT INTO match_squads (match_id, team_id, player_id, is_in_squad, is_probable_xi, is_confirmed_xi, batting_order, pitch_fit_rating)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, inserted_squad)

            # Recalculate Stage 2
            async with conn.execute("SELECT p.* FROM match_squads ms JOIN players p ON ms.player_id = p.id WHERE ms.match_id = ? AND ms.team_id = ?", (match_id, team_a)) as c:
                team_a_squad = [dict(r) for r in await c.fetchall()]
            async with conn.execute("SELECT p.* FROM match_squads ms JOIN players p ON ms.player_id = p.id WHERE ms.match_id = ? AND ms.team_id = ?", (match_id, team_b)) as c:
                team_b_squad = [dict(r) for r in await c.fetchall()]

            p1 = match.get("p1_macro", 50.0)
            stage2_res = calculate_stage2_squad(team_a_squad, team_b_squad, venue_profile, p1, match_format=match.get("format", "T20I"))

            # Update match record
            new_state = "SQUAD_ANNOUNCED" if match["state"] == "UPCOMING_NO_SQUAD" else match["state"]
            if squad_data.get("pitch_report"):
                await conn.execute("UPDATE matches SET pitch_report = ? WHERE id = ?", (squad_data["pitch_report"], match_id))

            await conn.execute("""
                UPDATE matches SET
                    state = ?,
                    p2_squad = ?,
                    p_team_a = ?,
                    p_team_b = ?,
                    delta_squad_shift = ?,
                    last_event_description = ?
                WHERE id = ?
            """, (
                new_state,
                stage2_res["p_team_a"],
                stage2_res["p_team_a"] if new_state == "SQUAD_ANNOUNCED" else match["p_team_a"],
                stage2_res["p_team_b"] if new_state == "SQUAD_ANNOUNCED" else match["p_team_b"],
                stage2_res["delta_squad_shift"],
                f"Squad synced from external sources ({len(team_a_squad)}v{len(team_b_squad)})",
                match_id
            ))
            await conn.commit()

            # Broadcast update
            if self.broadcast_func:
                async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                    updated_match = dict(await c.fetchone())
                await self.broadcast_func(match_id, {"type": "STATE_CHANGE", "match": updated_match})

            # Automatically propagate series squad to all future matches in this tour series
            try:
                from ..engine.series_squad_propagator import propagate_series_squads_async
                await propagate_series_squads_async(conn)
            except Exception as prop_err:
                logger.error(f"Error propagating series squad for {match_id}: {prop_err}")

            return {
                "status": "ok",
                "team_a_count": len(team_a_squad),
                "team_b_count": len(team_b_squad),
                "delta_squad_shift": stage2_res["delta_squad_shift"]
            }
        finally:
            self.entity_resolver.db = None
            await conn.close()

    async def ingest_declared_squad_text(self, match_id: str, team_id: str, raw_text: str) -> Dict[str, Any]:
        """
        Parses raw declared squad text (e.g. from Cricbuzz with BATTERS, ALL ROUNDERS, etc.),
        resolves/creates players, assigns them to match_squads for the specified team with is_confirmed_xi = 0,
        recalculates Stage 2 predictions, and propagates the squad across the tour.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                row = await c.fetchone()
                if not row:
                    return {"status": "error", "message": f"Match {match_id} not found"}
                match = dict(row)

            parsed_players = self.cricbuzz_api.parse_declared_squad_text(raw_text)
            if not parsed_players:
                return {"status": "error", "message": "No players could be parsed from the provided text."}

            async with conn.execute("SELECT * FROM players") as c:
                all_players = [dict(r) for r in await c.fetchall()]

            self.entity_resolver.db = conn
            venue_id = match.get("venue_id", "")
            venue_profile = get_historical_venue_profile(venue_id)

            # Delete old squad entries for this team in this match
            await conn.execute("DELETE FROM match_squads WHERE match_id = ? AND team_id = ?", (match_id, team_id))

            inserted_squad = []
            for idx, p in enumerate(parsed_players):
                resolved = await self.entity_resolver.resolve_player(
                    p["name"], team_id, p.get("role"), None, all_players=all_players
                )
                await conn.execute("""
                    INSERT OR IGNORE INTO players (
                        id, name, team_id, role, batting_hand, bowling_style,
                        intl_balls_faced, intl_balls_bowled, t20_batting_sr, t20_batting_avg,
                        t20_economy, t20_bowling_sr, powerplay_batting_rating, middle_batting_rating,
                        death_batting_rating, powerplay_bowling_rating, middle_bowling_rating, death_bowling_rating,
                        foreign_condition_ratio_subcontinent, foreign_condition_ratio_sena,
                        recent_selection_weight, is_debutant, league_experience_tier
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    resolved["id"], resolved["name"], resolved["team_id"], resolved.get("role", "batter"),
                    resolved.get("batting_hand", "right"), resolved.get("bowling_style", "NONE"),
                    resolved.get("intl_balls_faced", 100), resolved.get("intl_balls_bowled", 0),
                    resolved.get("t20_batting_sr", 130.0), resolved.get("t20_batting_avg", 30.0),
                    resolved.get("t20_economy", 7.8), resolved.get("t20_bowling_sr", 18.0),
                    resolved.get("powerplay_batting_rating", 50.0), resolved.get("middle_batting_rating", 50.0),
                    resolved.get("death_batting_rating", 50.0), resolved.get("powerplay_bowling_rating", 50.0),
                    resolved.get("middle_bowling_rating", 50.0), resolved.get("death_bowling_rating", 50.0),
                    resolved.get("foreign_condition_ratio_subcontinent", 1.0),
                    resolved.get("foreign_condition_ratio_sena", 1.0),
                    resolved.get("recent_selection_weight", 0.9),
                    resolved.get("is_debutant", 0),
                    resolved.get("league_experience_tier", "tier_1_ipl")
                ))

                aff_mult, _ = calculate_player_venue_affinity(resolved, venue_profile)
                inserted_squad.append((
                    match_id, team_id, resolved["id"], 1, 0, 0, 99, round(aff_mult * 80.0, 1)
                ))

            await conn.executemany("""
                INSERT INTO match_squads (match_id, team_id, player_id, is_in_squad, is_probable_xi, is_confirmed_xi, batting_order, pitch_fit_rating)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, inserted_squad)

            # Recalculate Stage 2
            team_a = match.get("team_a_id")
            team_b = match.get("team_b_id")
            async with conn.execute("SELECT p.* FROM match_squads ms JOIN players p ON ms.player_id = p.id WHERE ms.match_id = ? AND ms.team_id = ?", (match_id, team_a)) as c:
                team_a_squad = [dict(r) for r in await c.fetchall()]
            async with conn.execute("SELECT p.* FROM match_squads ms JOIN players p ON ms.player_id = p.id WHERE ms.match_id = ? AND ms.team_id = ?", (match_id, team_b)) as c:
                team_b_squad = [dict(r) for r in await c.fetchall()]

            p1 = match.get("p1_macro", 50.0)
            stage2_res = calculate_stage2_squad(team_a_squad, team_b_squad, venue_profile, p1, match_format=match.get("format", "ODI"))

            new_state = "SQUAD_ANNOUNCED" if match["state"] == "UPCOMING_NO_SQUAD" else match["state"]
            await conn.execute("""
                UPDATE matches SET
                    state = ?,
                    p2_squad = ?,
                    p_team_a = ?,
                    p_team_b = ?,
                    delta_squad_shift = ?,
                    last_event_description = ?
                WHERE id = ?
            """, (
                new_state,
                stage2_res["p_team_a"],
                stage2_res["p_team_a"] if new_state == "SQUAD_ANNOUNCED" else match["p_team_a"],
                stage2_res["p_team_b"] if new_state == "SQUAD_ANNOUNCED" else match["p_team_b"],
                stage2_res["delta_squad_shift"],
                f"Official declared squad ingested for {team_id} ({len(inserted_squad)} players)",
                match_id
            ))
            await conn.commit()

            # Propagate to remaining tour matches
            from ..engine.series_squad_propagator import propagate_series_squads_async
            propagated = await propagate_series_squads_async(conn)

            return {
                "status": "ok",
                "team_id": team_id,
                "parsed_count": len(inserted_squad),
                "players": [p["name"] for p in parsed_players],
                "propagated_matches_count": len(propagated)
            }
        finally:
            await conn.close()

    async def ingest_url(self, url: str) -> Dict[str, Any]:
        """
        Manually ingests an ESPNcricinfo or Cricbuzz match URL, extracts metadata,
        and transitions state or creates match.
        """
        extracted = await self.html_scraper.scrape_match_url(url)
        return extracted

    async def transition_match_state(self, match_id: str, target_state: str) -> Dict[str, Any]:
        """
        Advances a match to target_state using the Replay Simulator.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            res = await self.replay_sim.advance_match_state(match_id, target_state, conn)
            return res
        finally:
            await conn.close()

    async def reset_match_to_ball_one(self, match_id: str) -> Dict[str, Any]:
        """
        Rewinds match to Ball 1 of 1st innings so the user can stream delivery-by-delivery from the very start.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                row = await c.fetchone()
                if not row:
                    raise ValueError(f"Match {match_id} not found")
                match = dict(row)

            # Unbind from background scraping so streaming replay is not overwritten
            self.active_cricbuzz_bindings.pop(match_id, None)

            team_a_id = match["team_a_id"]
            team_b_id = match["team_b_id"]
            toss_winner = match.get("toss_winner_id") or team_a_id
            toss_decision = match.get("toss_decision") or "bat"
            team_1st_bat = toss_winner if toss_decision == "bat" else (team_b_id if toss_winner == team_a_id else team_a_id)
            team_1st_bowl = team_b_id if team_1st_bat == team_a_id else team_a_id

            async with conn.execute("""
                SELECT p.id, p.name, ms.batting_order
                FROM match_squads ms
                JOIN players p ON ms.player_id = p.id
                WHERE ms.match_id = ? AND ms.team_id = ?
                ORDER BY ms.batting_order ASC
            """, (match_id, team_1st_bat)) as b_cur:
                bat_players = [dict(r) for r in await b_cur.fetchall()]

            async with conn.execute("""
                SELECT p.id, p.name, ms.batting_order
                FROM match_squads ms
                JOIN players p ON ms.player_id = p.id
                WHERE ms.match_id = ? AND ms.team_id = ?
                ORDER BY ms.batting_order DESC
            """, (match_id, team_1st_bowl)) as bw_cur:
                bowl_players = [dict(r) for r in await bw_cur.fetchall()]

            striker_id = bat_players[0]["id"] if len(bat_players) > 0 else ("t_banton_eng" if team_1st_bat == "ENG" else "t_head_aus")
            non_striker_id = bat_players[1]["id"] if len(bat_players) > 1 else ("b_duckett_eng" if team_1st_bat == "ENG" else "m_marsh_aus")
            bowler_id = bowl_players[0]["id"] if len(bowl_players) > 0 else ("x_bartlett_aus" if team_1st_bowl == "AUS" else "j_archer_eng")

            # Check if match has a queued opening delivery
            async with conn.execute("""
                SELECT striker_id, non_striker_id, bowler_id
                FROM match_replay_queue
                WHERE match_id = ?
                ORDER BY seq ASC LIMIT 1
            """, (match_id,)) as q_cur:
                q_row = await q_cur.fetchone()
                if q_row:
                    striker_id = q_row[0]
                    non_striker_id = q_row[1]
                    bowler_id = q_row[2]

            p0 = float(match["p0_pre_match"]) if match.get("p0_pre_match") is not None else (float(match["p_team_a"]) if match.get("p_team_a") is not None else 50.0)
            p_b = round(100.0 - p0, 1)

            # Purge previous delivery replay logs
            await conn.execute("DELETE FROM match_deliveries WHERE match_id = ?", (match_id,))
            await conn.execute("UPDATE match_replay_queue SET is_played = 0 WHERE match_id = ?", (match_id,))

            status_text = f"{team_1st_bat} won toss and elected to bat • 1st Innings starting"
            desc = f"Match starting • Over 0.0 • {striker_id.replace('_', ' ').title()} facing {bowler_id.replace('_', ' ').title()}"

            await conn.execute("""
                UPDATE matches SET
                    state = 'LIVE_BALL_BY_BALL',
                    current_innings = 1,
                    current_score = 0,
                    current_wickets = 0,
                    current_overs = 0,
                    current_balls = 0,
                    target_runs = NULL,
                    innings_1_score = NULL,
                    innings_1_wickets = NULL,
                    innings_1_overs = NULL,
                    innings_2_score = NULL,
                    innings_2_wickets = NULL,
                    innings_2_overs = NULL,
                    current_striker_id = ?,
                    current_non_striker_id = ?,
                    current_bowler_id = ?,
                    p_team_a = ?,
                    p_team_b = ?,
                    p_draw = 0.0,
                    last_wpa_swing = 0.0,
                    last_event_description = ?,
                    match_status_text = ?,
                    batting_tank_pct = 100.0,
                    bowling_tank_pct = 100.0,
                    is_stumps = 0
                WHERE id = ?
            """, (
                striker_id, non_striker_id, bowler_id,
                p0, p_b,
                desc, status_text,
                match_id
            ))
            await conn.commit()

            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                updated = dict(await c.fetchone())

            if self.broadcast_func:
                await self.broadcast_func(match_id, {"type": "MATCH_RESET", "match": updated})
            return {"status": "ok", "match": updated}
        finally:
            await conn.close()

    async def trigger_next_delivery(self, match_id: str) -> Dict[str, Any]:
        """
        Simulates and logs arrival of a live delivery.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            res = await self.replay_sim.step_single_ball(match_id, conn)
            return res
        finally:
            await conn.close()

    async def sync_live_match(self, match_id: str) -> Dict[str, Any]:
        """
        Extracts real-time live score, wickets, overs, striker, bowler from external live feeds,
        updates the matches table, re-evaluates Stage 4 Live inference, and broadcasts via WebSocket.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                row = await c.fetchone()
                if not row:
                    raise ValueError(f"Match {match_id} not found")
                match = dict(row)

            cb_id = self.active_cricbuzz_bindings.get(match_id)
            if not cb_id:
                if ("pak_sl_2026_test" in match_id or match_id == "170703") and "t20" not in match_id:
                    cb_id = "170703"
            if cb_id:
                await conn.close()
                return await self.scrape_and_apply_cricbuzz(match_id, cb_id)

            live_data = await self.json_provider.fetch_live_telemetry(match_id, match["team_a_id"], match["team_b_id"])

            m_fmt = match.get("format", "TEST")
            v_id = match.get("venue_id", "rawalpindi")
            st_id = live_data.get("current_striker_id")
            nst_id = live_data.get("current_non_striker_id")
            bw_id = live_data.get("current_bowler_id")

            from ..engine.player_strengths import get_player_dossier
            st_dossier = dict(get_player_dossier(st_id, "batter")) if st_id else {}
            st_dossier.update({"id": st_id, "batting_hand": "right", "balls_faced": 19, "name": st_dossier.get("name", "Striker")})

            nst_dossier = dict(get_player_dossier(nst_id, "batter")) if nst_id else {}
            nst_dossier.update({"id": nst_id, "batting_hand": "right", "balls_faced": 8, "name": nst_dossier.get("name", "Non-Striker")})

            bw_dossier = dict(get_player_dossier(bw_id, "bowler")) if bw_id else {}
            bw_dossier.update({"id": bw_id, "bowling_style": "RF", "name": bw_dossier.get("name", "Bowler")})

            import json as _json
            from ..engine.live_pitch_classifier import LivePitchClassifier
            pitch_classifier = LivePitchClassifier()
            pitch_eval = pitch_classifier.classify_live_pitch(
                venue_id=v_id,
                match_format=m_fmt,
                current_overs=live_data["current_overs"],
                current_balls=live_data["current_balls"],
                current_score=live_data["current_score"],
                current_wickets=live_data["current_wickets"],
                deliveries=[],
                commentary_strings=[live_data.get("last_event_description", ""), match.get("pitch_report", "")],
                pitch_report=match.get("pitch_report"),
                previous_pitch_state=match.get("live_pitch_state_json"),
            )
            live_pitch_archetype = pitch_eval["classified_pitch_type"]
            live_pitch_state_str = _json.dumps(pitch_eval.get("pitch_state")) if pitch_eval.get("pitch_state") else None

            from ..engine.cricsheet_pitch_intelligence import get_country_pitch_adaptability, resolve_venue_dossier_context
            t_a = match.get("team_a_id", "IND")
            t_b = match.get("team_b_id", "NZ")
            t_a_adapt = get_country_pitch_adaptability(t_a, m_fmt, live_pitch_archetype)
            t_b_adapt = get_country_pitch_adaptability(t_b, m_fmt, live_pitch_archetype)
            v_name_hint = match.get("venue") or v_id or match.get("series_name")
            v_ctx = resolve_venue_dossier_context(v_name_hint, m_fmt)
            hist_venue_par = v_ctx.get("venue_par")

            from ..engine.live_dew_detector import LiveDewDetector
            from ..engine.live_weather_service import get_venue_live_weather_bundle
            cur_ov_calc = live_data["current_overs"] + live_data["current_balls"] / 6.0
            live_weather_ca = get_venue_live_weather_bundle(v_name_hint, m_fmt)
            ca_dels: List[Dict[str, Any]] = []
            try:
                async with conn.execute(
                    "SELECT innings, over, ball, runs_batter, extras, is_wicket, extra_type, commentary "
                    "FROM match_deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC LIMIT 300",
                    (match_id,),
                ) as dcur_ca:
                    for dr in await dcur_ca.fetchall():
                        ex_t = str(dr[6] or "").lower()
                        ca_dels.append({
                            "innings": dr[0], "over": dr[1], "ball": dr[2],
                            "runs_batter": dr[3], "extras": dr[4],
                            "is_wicket": bool(dr[5]), "is_wide": ("wide" in ex_t),
                            "is_noball": ("noball" in ex_t or "no-ball" in ex_t), "extra_type": dr[6],
                            "commentary": dr[7] or "",
                        })
            except Exception:
                ca_dels = []
            dew_eval = LiveDewDetector.detect_live_dew(
                venue_id=match.get("venue_id") or match.get("venue") or "wankhede",
                is_day_night=bool(match.get("is_day_night", 0)),
                match_format=m_fmt,
                innings=live_data["current_innings"],
                current_overs=cur_ov_calc,
                commentary_feed=[live_data.get("last_event_description", ""), live_data.get("pitch_report", "")],
                weather_data=live_weather_ca,
                deliveries=ca_dels or None,
                inn_1_summary={"runs": int(match["innings_1_score"])} if match.get("innings_1_score") else None,
            )
            calibrated_dew_factor = dew_eval.get("dew_factor_calibrated", float(match.get("dew_factor") or 0.30))

            prev_tuple_ca = (
                int(match.get("current_innings") or 1),
                int(match.get("current_score") or 0),
                int(match.get("current_wickets") or 0),
                int(match.get("current_overs") or 0),
                int(match.get("current_balls") or 0),
            )
            curr_tuple_ca = (
                int(live_data["current_innings"] or 1),
                int(live_data["current_score"] or 0),
                int(live_data["current_wickets"] or 0),
                int(live_data["current_overs"] or 0),
                int(live_data["current_balls"] or 0),
            )
            ca_progressed = (curr_tuple_ca != prev_tuple_ca)
            from ..engine.stage4_live import calculate_stage4_live
            res = calculate_stage4_live(
                innings=live_data["current_innings"],
                score=live_data["current_score"],
                wickets=live_data["current_wickets"],
                overs=live_data["current_overs"],
                balls=live_data["current_balls"],
                target=match.get("target_runs"),
                striker=st_dossier,
                non_striker=nst_dossier,
                bowler=bw_dossier,
                team_a_batting=((live_data.get("batting_team_id") == match["team_a_id"]) if live_data.get("batting_team_id") else (match.get("current_innings", 1) == 1 if (match.get("innings_1_team_id") or match["team_a_id"]) == match["team_a_id"] else match.get("current_innings", 1) != 1)),
                p0_pre_match=float(match["p0_pre_match"]) if match.get("p0_pre_match") is not None else 51.5,
                previous_p_team_a=float(match["p_team_a"]) if match.get("p_team_a") is not None else 54.2,
                dugout_players=[{"t20_batting_avg": 28.0}] * max(0, 10 - live_data["current_wickets"]),
                bowlers_list=[{"t20_economy": 7.5}] * 4,
                team_a=t_a,
                team_b=t_b,
                pitch_spin_ratio=float(match["spin_wicket_ratio"]) if match.get("spin_wicket_ratio") is not None else 0.62,
                match_format=m_fmt,
                live_pitch_type=live_pitch_archetype,
                team_a_pitch_adapt=t_a_adapt,
                team_b_pitch_adapt=t_b_adapt,
                innings_1_score=match.get("innings_1_score"),
                innings_2_score=match.get("innings_2_score"),
                match_day=match.get("stumps_day"),
                is_stumps=bool(match.get("is_stumps")),
                previous_p_draw=(float(match.get("p_draw")) if match.get("p_draw") is not None else 18.2) if m_fmt == "TEST" else None,
                pitch_detection_source=pitch_eval.get("detection_source", "LIVE_TELEMETRY"),
                pitch_override_reason=pitch_eval.get("override_reason"),
                is_day_night=bool(match.get("is_day_night", 0)),
                dew_factor=calibrated_dew_factor,
                dew_intelligence=dew_eval,
                commentary=live_data.get("last_event_description"),
                venue_name=v_name_hint,
                historical_venue_par=hist_venue_par,
                prev_score=match.get("current_score"),
                prev_wickets=match.get("current_wickets"),
                prev_overs=match.get("current_overs"),
                prev_balls=match.get("current_balls"),
                prev_innings=match.get("current_innings"),
                is_progress_step=ca_progressed,
                deliveries=ca_dels or None,
                weather_report=live_weather_ca,
            )

            prev_pa_ca = float(match["p_team_a"]) if match.get("p_team_a") is not None else 50.0
            if not ca_progressed or bool(match.get("is_stumps")):
                from ..engine.stage4_live import resolve_break_frozen_probs
                p_a, p_b, p_draw = resolve_break_frozen_probs(match, res, m_fmt)
                wpa = 0.0 if bool(match.get("is_stumps")) else float(match.get("last_wpa_swing") or 0.0)
            else:
                p_a = res["p_team_a"]
                p_b = res["p_team_b"]
                p_draw = res.get("p_draw", 0.0) if match.get("format") == "TEST" else 0.0
                wpa = res["wpa"]

            from ..engine.cricket_rules import evaluate_match_completion
            match_for_eval = dict(match)
            match_for_eval.update({
                "format": match.get("format", "TEST"),
                "current_score": live_data["current_score"],
                "current_wickets": live_data["current_wickets"],
                "current_overs": live_data["current_overs"],
                "target_runs": match.get("target_runs"),
                "last_event_description": live_data["last_event_description"],
                "state": "LIVE_BALL_BY_BALL"
            })
            completion = evaluate_match_completion(match_for_eval)
            new_state = "COMPLETED" if completion["is_completed"] else "LIVE_BALL_BY_BALL"
            ev_desc = completion["result_description"] if completion["is_completed"] else live_data["last_event_description"]
            if completion["is_completed"]:
                if completion["winning_team_id"] == match.get("team_a_id"):
                    p_a, p_b = 100.0, 0.0
                elif completion["winning_team_id"] == match.get("team_b_id"):
                    p_a, p_b = 0.0, 100.0
                if ca_progressed:
                    wpa = round(p_a - prev_pa_ca, 1)

            if live_data.get("pitch_report"):
                await conn.execute("UPDATE matches SET pitch_report = ? WHERE id = ?", (live_data["pitch_report"], match_id))

            completed_iso_ca = datetime.now(timezone.utc).isoformat() if new_state == "COMPLETED" else None
            await conn.execute("""
                UPDATE matches SET
                    state = ?,
                    completed_at = CASE WHEN ? = 'COMPLETED' THEN COALESCE(completed_at, ?) ELSE completed_at END,
                    current_innings = ?,
                    current_score = ?,
                    current_wickets = ?,
                    current_overs = ?,
                    current_balls = ?,
                    current_striker_id = ?,
                    current_non_striker_id = ?,
                    current_bowler_id = ?,
                    p_team_a = ?,
                    p_team_b = ?,
                    p_draw = ?,
                    last_wpa_swing = ?,
                    last_event_description = ?,
                    active_pitch_type = ?,
                    ground_pitch_archetype = ?,
                    pitch_type = ?,
                    biggest_matchup_adv = ?,
                    par_score_projected = ?,
                    par_score_min = ?,
                    par_score_max = ?,
                    batting_tank_pct = ?,
                    bowling_tank_pct = ?,
                    live_pitch_state_json = COALESCE(?, live_pitch_state_json)
                WHERE id = ?
            """, (
                new_state,
                new_state,
                completed_iso_ca,
                live_data["current_innings"],
                live_data["current_score"],
                live_data["current_wickets"],
                live_data["current_overs"],
                live_data["current_balls"],
                live_data["current_striker_id"],
                live_data["current_non_striker_id"],
                live_data["current_bowler_id"],
                p_a, p_b, p_draw, wpa,
                ev_desc,
                live_pitch_archetype,
                live_pitch_archetype,
                live_pitch_archetype,
                res.get("biggest_matchup_adv"),
                res.get("par_score_projected"),
                res.get("par_score_min"),
                res.get("par_score_max"),
                res.get("batting_tank_pct"),
                res.get("bowling_tank_pct"),
                live_pitch_state_str,
                match_id
            ))
            await conn.commit()
            try:
                from ..main import invalidate_match_response_cache
                invalidate_match_response_cache(match_id)
            except Exception:
                pass

            if new_state == "COMPLETED":
                try:
                    from ..engine.self_learning_engine import process_completed_match_learning
                    await process_completed_match_learning(match_id, conn)
                except Exception as l_err:
                    logger.warning(f"Self-learning execution encountered error for {match_id}: {l_err}")

            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                updated = dict(await c.fetchone())

            if updated.get("format") == "TEST" and (updated.get("is_stumps") or "stumps" in str(updated.get("match_status_text", "")).lower()):
                st_day = int(updated.get("stumps_day") or 4)
                days_left = max(0, 5 - st_day)
                min_match_ov = float(days_left * 90.0)
                updated["min_overs_remaining"] = min_match_ov
                updated["overs_left_today"] = 0.0
                updated["total_match_overs_remaining"] = min_match_ov

            if self.broadcast_func:
                await self.broadcast_func(match_id, {"type": "LIVE_TELEMETRY_SYNCED", "match": updated})

            return {
                "status": "ok",
                "live_score": f"{live_data['current_score']}/{live_data['current_wickets']}",
                "overs": f"{live_data['current_overs']}.{live_data['current_balls']}",
                "match": updated
            }
        finally:
            await conn.close()

    async def scrape_and_apply_cricbuzz(self, match_id: str, cricbuzz_query: Optional[str] = None) -> Dict[str, Any]:
        """
        Cascading Top Scraper: Scrapes live match telemetry across Cricbuzz -> CREX -> ESPNcricinfo -> ICC -> CricAPI,
        resolves active batsmen, bowler, weather/rain restrictions, deduplicates deliveries,
        enforces anti-score-regression, updates the database, re-evaluates Stage 4 Live, and broadcasts via WebSockets.
        """
        conn = await self.db_factory()
        conn.row_factory = aiosqlite.Row
        try:
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                row = await c.fetchone()
                if not row:
                    raise ValueError(f"Match {match_id} not found")
                match = dict(row)

            # Cascade across top scrapers (Cricbuzz -> CREX -> ESPN -> ICC -> CricAPI fallback)
            scraped = await top_scraper.get_live_telemetry_with_cascade(match_id, match_meta=match, cricbuzz_query=cricbuzz_query)
            if not scraped or scraped.get("status") == "failover_exhausted" or not scraped.get("score"):
                logger.info(f"Top Scraper failover exhausted or no active score for {match_id}.")
                return match

            # Auto-bind discovered Cricbuzz match ID so subsequent 20s polls hit the match page directly
            discovered_cb_id = scraped.get("cricbuzz_match_id")
            if discovered_cb_id and not cricbuzz_query:
                cricbuzz_query = str(discovered_cb_id)
                self.active_cricbuzz_bindings[match_id] = cricbuzz_query
                logger.info(f"Auto-bound Cricbuzz match ID {cricbuzz_query} for live match {match_id}")

            tree_text = self.cricbuzz_api.format_tree_view(scraped)
            parsed = self.cricbuzz_api.parse_score_components(scraped.get("score", ""))

            # Score In Progress / Unresolved Scrape Guard:
            if (
                scraped.get("score") == "Score In Progress"
                or (parsed.get("runs", 0) == 0 and parsed.get("overs", 0) == 0 and (match.get("current_overs", 0) > 0 or match.get("current_score", 0) > 0))
            ):
                logger.warning(f"Rejecting unpopulated or placeholder scrape for {match_id}: score='{scraped.get('score')}'. Existing match data preserved.")
                return match

            # CRITICAL: Identify correct match format BEFORE running live prediction!
            # Strictly protect authentic format so TEST and ODI matches are never overwritten as T20I
            detected_format = scraped.get("format") or self.cricbuzz_api.detect_match_format(
                title=scraped.get("title", ""),
                score=scraped.get("score", ""),
                commentary=scraped.get("commentary", ""),
                match_id=match_id,
                current_format=match.get("format")
            ) or match.get("format", "ODI")

            mid_low = match_id.lower()
            series_low = str(match.get("series_name") or "").lower()
            title_low = str(scraped.get("title") or "").lower()
            status_low = str(scraped.get("match_status") or "").lower()

            # Format detection hierarchy: Limited overs (T20I, ODI) strictly prioritized and protected.
            # Never allow a T20I or ODI fixture to be mutated into TEST under any circumstances.
            if match.get("format") == "T20I" or "_t20_" in mid_low or "_t20i_" in mid_low or "t20" in series_low or "t20" in title_low or bool(re.search(r"\bt20i?\b", title_low)):
                detected_format = "T20I"
            elif match.get("format") == "ODI" or "_odi_" in mid_low or "odi" in series_low or "one day" in series_low or "odi" in title_low or bool(re.search(r"\bodi\b", title_low)):
                detected_format = "ODI"
            elif (
                match.get("format") == "TEST"
                or bool(re.search(r"\btest\b", mid_low))
                or bool(re.search(r"\btest\b", series_low))
                or bool(re.search(r"\btest\b", title_low))
                or any(k in status_low for k in ["trail by", "lead by", "follow-on", "day 1", "day 2", "day 3", "day 4", "day 5"])
            ):
                detected_format = "TEST"
            else:
                detected_format = match.get("format", "ODI")

            if detected_format and detected_format != match.get("format"):
                logger.info(f"Identified format {detected_format} for {match_id} (was {match.get('format')}). Updating format prior to prediction.")
                await conn.execute("UPDATE matches SET format = ? WHERE id = ?", (detected_format, match_id))
                match["format"] = detected_format

            match_format = detected_format

            # Multi-innings extraction and dynamic team alignment
            all_innings = scraped.get("all_innings", [])
            raw_st_val = scraped.get("match_status")
            if raw_st_val is None or isinstance(raw_st_val, (int, float)) or str(raw_st_val).strip().isdigit():
                st_text = str(match.get("match_status_text") or "")
            else:
                st_text = str(raw_st_val).strip() or str(match.get("match_status_text") or "")
            st_low = st_text.lower()

            inn_1_team_id = match.get("innings_1_team_id")
            inn_1_score = match.get("innings_1_score")
            inn_1_wickets = match.get("innings_1_wickets")
            inn_1_overs = match.get("innings_1_overs")

            inn_2_team_id = match.get("innings_2_team_id")
            inn_2_score = match.get("innings_2_score")
            inn_2_wickets = match.get("innings_2_wickets")
            inn_2_overs = match.get("innings_2_overs")

            inn_3_team_id = match.get("innings_3_team_id")
            inn_3_score = match.get("innings_3_score")
            inn_3_wickets = match.get("innings_3_wickets")
            inn_3_overs = match.get("innings_3_overs")

            def resolve_team_abbr(abbr: str) -> Optional[str]:
                if not abbr:
                    return None
                u = str(abbr).strip().upper()
                alias_map = {
                    "RSA": "SA", "SAF": "SA", "SOUTH AFRICA": "SA",
                    "BDESH": "BAN", "BGD": "BAN", "BANGLADESH": "BAN",
                    "NZL": "NZ", "NEW ZEALAND": "NZ",
                    "WIN": "WI", "WINDIES": "WI", "WEST INDIES": "WI",
                    "SRI": "SL", "SRL": "SL", "SRI LANKA": "SL",
                    "NET": "NED", "NLD": "NED", "NETHERLANDS": "NED",
                    "IR": "IRE", "IRL": "IRE", "IRELAND": "IRE",
                    "OMN": "OMA", "OMAN": "OMA",
                    "ZWE": "ZIM", "ZIMBABWE": "ZIM",
                    "INDIA": "IND", "AUSTRALIA": "AUS", "ENGLAND": "ENG",
                    "PAKISTAN": "PAK", "AFGHANISTAN": "AFG", "SCOTLAND": "SCO",
                    "NAMIBIA": "NAM", "NEPAL": "NEP", "CANADA": "CAN",
                    "UNITED STATES": "USA", "UNITED ARAB EMIRATES": "UAE",
                }
                u = alias_map.get(u, u)
                ta = alias_map.get((match["team_a_id"] or "").upper(), (match["team_a_id"] or "").upper())
                tb = alias_map.get((match["team_b_id"] or "").upper(), (match["team_b_id"] or "").upper())
                if u == ta or (ta and len(u) >= 2 and (u in ta or ta in u)):
                    return match["team_a_id"]
                if u == tb or (tb and len(u) >= 2 and (u in tb or tb in u)):
                    return match["team_b_id"]
                return None

            # Strict Match Integrity Guard: Verify that parsed teams belong to this match
            if all_innings:
                matched_teams = [resolve_team_abbr(inn.get("team")) for inn in all_innings if resolve_team_abbr(inn.get("team"))]
                if not matched_teams:
                    logger.warning(f"Parsed innings {all_innings} do not match teams for {match_id} ({match.get('team_a_id')} vs {match.get('team_b_id')}). Rejecting.")
                    return {"status": "rejected", "message": "Scraped teams do not match"}
            elif parsed.get("team") and not resolve_team_abbr(parsed.get("team")):
                logger.warning(f"Parsed team {parsed.get('team')} does not match teams for {match_id} ({match.get('team_a_id')} vs {match.get('team_b_id')}). Rejecting.")
                return {"status": "rejected", "message": "Scraped team does not match"}

            inn_4_team_id = match.get("innings_4_team_id")
            inn_4_score = match.get("innings_4_score")
            inn_4_wickets = match.get("innings_4_wickets")
            inn_4_overs = match.get("innings_4_overs")

            if len(all_innings) >= 4:
                inn_1 = all_innings[0]
                inn_2 = all_innings[1]
                inn_3 = all_innings[2]
                inn_4 = all_innings[3]

                t1 = resolve_team_abbr(inn_1.get("team"))
                t2 = resolve_team_abbr(inn_2.get("team"))
                t3 = resolve_team_abbr(inn_3.get("team")) or t1
                t4 = resolve_team_abbr(inn_4.get("team")) or t2

                if not t1 and t2:
                    t1 = match["team_a_id"] if t2 == match["team_b_id"] else match["team_b_id"]
                if not t2 and t1:
                    t2 = match["team_a_id"] if t1 == match["team_b_id"] else match["team_b_id"]

                inn_1_team_id = t1
                inn_1_score = inn_1["runs"]
                inn_1_wickets = inn_1["wickets"]
                inn_1_overs = inn_1["overs"] if (inn_1.get("overs") is not None and float(inn_1["overs"]) > 0) else match.get("innings_1_overs")

                inn_2_team_id = t2
                inn_2_score = inn_2["runs"]
                inn_2_wickets = inn_2["wickets"]
                inn_2_overs = inn_2["overs"] if (inn_2.get("overs") is not None and float(inn_2["overs"]) > 0) else match.get("innings_2_overs")

                inn_3_team_id = t3
                inn_3_score = inn_3["runs"]
                inn_3_wickets = inn_3["wickets"]
                inn_3_overs = inn_3["overs"]

                inn_4_team_id = t4
                inn_4_score = inn_4["runs"]
                inn_4_wickets = inn_4["wickets"]
                inn_4_overs = inn_4["overs"]

                inn_val = 4
                batting_team_id = t4
                bowling_team_id = t3 if t4 == t2 else t2
                runs = inn_4["runs"]
                wickets = inn_4["wickets"]
                overs_raw = inn_4["overs"] if inn_4["overs"] is not None else 0.0
                balls = int(round((overs_raw - int(overs_raw)) * 10))
                overs = int(overs_raw)

                # 4th innings target in Test matches: Lead from innings 1 & 3 minus innings 2
                inn4_target_val = max(1, (inn_1_score + inn_3_score) - inn_2_score + 1)
                target_val = inn4_target_val
            elif len(all_innings) == 3:
                inn_1 = all_innings[0]
                inn_2 = all_innings[1]
                inn_3 = all_innings[2]

                t1 = resolve_team_abbr(inn_1.get("team"))
                t2 = resolve_team_abbr(inn_2.get("team"))
                t3 = resolve_team_abbr(inn_3.get("team"))
                if not t1 and t2:
                    t1 = match["team_a_id"] if t2 == match["team_b_id"] else match["team_b_id"]
                if not t2 and t1:
                    t2 = match["team_a_id"] if t1 == match["team_b_id"] else match["team_b_id"]
                if not t3:
                    t3 = t1

                # Core Cricket Innings Identification Methodology:
                # Distinguish compound display ordering [Opponent, Team1, Team1] from a genuine follow-on [Team1, Team2, Team2].
                _fo_explicit = bool(inn_3.get("is_follow_on")) or any(
                    k in st_low for k in ("follow-on", "following on", "follow on", "f/o")
                )
                _db_i1_tid = match.get("innings_1_team_id")
                if t2 == t3 and t1 != t2 and not _fo_explicit and _db_i1_tid != t1:
                    if _db_i1_tid == t2 or ((int(inn_1.get("runs") or 0) - int(inn_2.get("runs") or 0)) < 200):
                        inn_1, inn_2 = inn_2, inn_1
                        t1, t2 = t2, t1
                elif match_id == "m_nz_ind_2026_test_1" and (t1 != "NZ" or t2 != "IND"):
                    if t1 == "IND" and t2 == "NZ":
                        inn_1, inn_2 = inn_2, inn_1
                        t1, t2 = "NZ", "IND"

                inn_1_team_id = t1
                inn_1_score = inn_1["runs"]
                inn_1_wickets = inn_1["wickets"]
                inn_1_overs = inn_1["overs"] if (inn_1.get("overs") is not None and float(inn_1["overs"]) > 0) else match.get("innings_1_overs")

                inn_2_team_id = t2
                inn_2_score = inn_2["runs"]
                inn_2_wickets = inn_2["wickets"]
                inn_2_overs = inn_2["overs"] if (inn_2.get("overs") is not None and float(inn_2["overs"]) > 0) else match.get("innings_2_overs")

                inn_3_team_id = t3
                inn_3_score = inn_3["runs"]
                inn_3_wickets = inn_3["wickets"]
                inn_3_overs = inn_3["overs"]

                inn_4_team_id = t2
                inn_4_score = None

                inn_val = 3
                batting_team_id = t3
                bowling_team_id = t2 if t3 == t1 else t1
                runs = inn_3["runs"]
                wickets = inn_3["wickets"]
                overs_raw = inn_3["overs"] if inn_3["overs"] is not None else 0.0
                balls = int(round((overs_raw - int(overs_raw)) * 10))
                overs = int(overs_raw)

                # Synthesize accurate Test lead/trail status if not already present
                is_follow_on = (t3 == t2)
                if is_follow_on:
                    deficit = (inn_1_score or 0) - ((inn_2_score or 0) + (inn_3_score or 0))
                    lead_txt = f"{t1} lead by {deficit} runs ({t2} trail by {deficit} runs)" if deficit > 0 else f"{t2} lead by {abs(deficit)} runs"
                else:
                    lead_val = ((inn_1_score or 0) + (inn_3_score or 0)) - (inn_2_score or 0)
                    lead_txt = f"{t1} lead by {lead_val} runs" if lead_val >= 0 else f"{t2} lead by {abs(lead_val)} runs ({t1} trail by {abs(lead_val)} runs)"
                if not st_text or st_text == "In Progress" or not any(
                    k in st_low for k in (
                        "lead", "trail", "stumps", "won", "win", "drawn", "draw",
                        "tied", "tie", "abandoned", "no result", "called off",
                        "concluded", "innings break", "lunch", "tea", "rain", "bad light"
                    )
                ):
                    st_text = lead_txt
            elif len(all_innings) == 2:
                inn_1 = all_innings[0]
                inn_2 = all_innings[1]
                t1 = resolve_team_abbr(inn_1.get("team"))
                t2 = resolve_team_abbr(inn_2.get("team"))
                if not t1 and t2:
                    t1 = match["team_a_id"] if t2 == match["team_b_id"] else match["team_b_id"]
                elif not t2 and t1:
                    t2 = match["team_a_id"] if t1 == match["team_b_id"] else match["team_b_id"]
                elif not t1 and not t2:
                    t1 = match["team_a_id"]
                    t2 = match["team_b_id"]

                inn_1_team_id = t1
                inn_1_score = inn_1["runs"]
                inn_1_wickets = inn_1["wickets"]
                inn_1_overs = inn_1["overs"] if (inn_1.get("overs") is not None and float(inn_1["overs"]) > 0) else float(match.get("innings_1_overs") or 0.0)

                # If Innings 1 is completed and Innings 2 is underway, Innings 1 with omitted wickets (0/None) is ALL OUT (10)
                if (inn_1_wickets == 0 or inn_1_wickets is None) and int(inn_1_score or 0) > 0:
                    max_fmt_ov = 20.0 if match_format in ("T20", "T20I") else (50.0 if match_format == "ODI" else 999.0)
                    if match_format == "TEST":
                        if not any(k in st_low for k in ["dec", "declared", " d"]):
                            inn_1_wickets = 10
                            logger.info(f"Auto-corrected 1st innings wickets to 10 (all out) for {match_id} in Test match.")
                    elif (inn_1_overs > 0.0 and float(inn_1_overs) < max_fmt_ov) or "all out" in st_low:
                        inn_1_wickets = 10
                        logger.info(f"Auto-corrected 1st innings wickets to 10 (all out) for {match_id} ({match_format}).")

                inn_2_team_id = t2
                inn_2_score = inn_2["runs"]
                inn_2_wickets = inn_2["wickets"]
                _prev_i2_ov = float(match.get("innings_2_overs") or (match.get("current_overs") if int(match.get("current_innings") or 1) == 2 else 0.0) or 0.0)
                inn_2_overs = inn_2["overs"] if (inn_2.get("overs") is not None and float(inn_2["overs"]) > 0) else _prev_i2_ov

                inn_val = 2
                batting_team_id = t2
                bowling_team_id = t1
                runs = inn_2["runs"]
                wickets = inn_2["wickets"]
                overs_raw = inn_2["overs"] if (inn_2.get("overs") is not None and float(inn_2["overs"]) > 0) else _prev_i2_ov
                balls = int(round((overs_raw - int(overs_raw)) * 10))
                overs = int(overs_raw)
            elif len(all_innings) == 1:
                inn_1 = all_innings[0]
                t1 = resolve_team_abbr(inn_1.get("team")) or match["team_a_id"]
                inn_1_team_id = t1
                inn_1_score = inn_1["runs"]
                inn_1_wickets = inn_1["wickets"]
                inn_1_overs = inn_1["overs"] if (inn_1.get("overs") is not None and float(inn_1["overs"]) > 0) else float(match.get("innings_1_overs") or 0.0)

                # In Test matches with declaration, if Innings 1 is declared or team_a finished, advance to Innings 2
                is_declared_check = bool(re.search(r"\bdec\b|\bd\b|\bdeclared\b", st_low))
                has_valid_completed_i1 = bool(match.get("innings_1_team_id") and match.get("innings_1_team_id") != t1 and int(match.get("innings_1_score") or 0) > 0)
                if match_format == "TEST" and (is_declared_check or match.get("is_declared") or (match.get("current_innings") == 2 and has_valid_completed_i1)):
                    inn_val = 2
                    batting_team_id = match["team_b_id"] if t1 == match["team_a_id"] else match["team_a_id"]
                    bowling_team_id = t1
                    runs = match.get("current_score") or 0
                    wickets = match.get("current_wickets") or 0
                    overs_raw = match.get("current_overs") or 0.0
                    balls = int(match.get("current_balls") or 0)
                    overs = int(overs_raw)
                else:
                    inn_val = 1
                    batting_team_id = t1
                    bowling_team_id = match["team_a_id"] if t1 == match["team_b_id"] else match["team_b_id"]
                    runs = inn_1["runs"]
                    wickets = inn_1["wickets"]
                    overs_raw = inn_1["overs"] if inn_1["overs"] is not None else 0.0
                    balls = int(round((overs_raw - int(overs_raw)) * 10))
                    overs = int(overs_raw)
            else:
                inn_val = int(match.get("current_innings") or 1)
                parsed_team = (parsed.get("team") or "").upper()
                batting_team_id = resolve_team_abbr(parsed_team)

                # INNINGS BATTING TEAM INTEGRITY LOCK:
                # If innings_1_team_id is locked from toss or prior confirmation:
                # - In Innings 1, batting team is GUARANTEED to be innings_1_team_id
                # - In Innings 2 (unless follow-on Test), batting team is GUARANTEED to be the opposing team
                inn_1_locked = match.get("innings_1_team_id")
                if inn_val == 1 and inn_1_locked:
                    batting_team_id = inn_1_locked
                elif inn_val == 2 and inn_1_locked:
                    batting_team_id = match["team_b_id"] if inn_1_locked == match["team_a_id"] else match["team_a_id"]
                elif match.get("is_stumps") or "stumps" in st_low:
                    # In Test matches at Stumps, strictly preserve active batting team
                    if inn_val == 2 and match.get("innings_2_team_id"):
                        batting_team_id = match["innings_2_team_id"]
                    elif inn_val == 1 and match.get("innings_1_team_id"):
                        batting_team_id = match["innings_1_team_id"]
                    else:
                        batting_team_id = match.get("batting_team_id") or match["team_a_id"]
                elif not batting_team_id:
                    if inn_val == 2:
                        batting_team_id = match["team_b_id"] if (inn_1_team_id or match["team_a_id"]) == match["team_a_id"] else match["team_a_id"]
                    elif match["team_a_id"].lower() in st_low:
                        batting_team_id = match["team_a_id"]
                    elif match["team_b_id"].lower() in st_low:
                        batting_team_id = match["team_b_id"]
                    else:
                        batting_team_id = match["team_b_id"] if match.get("current_innings") == 2 else match["team_a_id"]
                bowling_team_id = match["team_a_id"] if batting_team_id == match["team_b_id"] else match["team_b_id"]
                # Protect existing match score if scraper timed out or returned 'Score In Progress'
                if parsed.get("runs", 0) > 0 or parsed.get("overs", 0) > 0:
                    runs = parsed["runs"]
                    wickets = parsed["wickets"]
                    overs = parsed["overs"]
                    balls = parsed["balls"]
                else:
                    runs = match.get("current_score") or 0
                    wickets = match.get("current_wickets") or 0
                    overs = match.get("current_overs") or 0
                    balls = match.get("current_balls") or 0
                inn_val = int(match.get("current_innings") or 1)

            # Anti-Score-Regression Guard:
            # Never allow innings, overs/balls, runs, or wickets to jump backwards due to
            # lagged/stale provider responses or out-of-order polling.
            cur_inn = int(match.get("current_innings") or 1)
            cur_score_db = int(match.get("current_score") or 0)
            cur_wkts_db = int(match.get("current_wickets") or 0)
            cur_ov_db = int(match.get("current_overs") or 0)
            cur_bl_db = int(match.get("current_balls") or 0)
            db_has_progress = (
                cur_inn > 1
                or cur_score_db > 0
                or cur_ov_db > 0
                or cur_bl_db > 0
                or match.get("innings_1_score") is not None
            )

            if db_has_progress and int(inn_val or 1) < cur_inn and int(match.get("innings_1_score") or 0) > 0:
                logger.info(
                    f"Anti-regression guard active for {match_id}: incoming innings {inn_val} "
                    f"is behind DB innings {cur_inn}. Preserving DB state."
                )
                inn_val = cur_inn
                runs = cur_score_db
                wickets = cur_wkts_db
                overs = cur_ov_db
                balls = cur_bl_db
            elif int(inn_val or 1) == cur_inn:
                prev_inn_score = match.get(f"innings_{inn_val}_score")
                prev_inn_overs = match.get(f"innings_{inn_val}_overs")
                prev_inn_wkts = match.get(f"innings_{inn_val}_wickets")

                # Detect poisoned carry-over where current_score/wickets still holds Innings 1's total
                # after transitioning to Innings 2+ (e.g. SL 311/5 stuck on IND's 2nd innings 223/1).
                i1_db_sc = match.get("innings_1_score")
                cur_score_poisoned = bool(
                    cur_inn >= 2
                    and i1_db_sc is not None
                    and cur_score_db == int(i1_db_sc)
                    and (
                        (prev_inn_score is not None and int(prev_inn_score) != cur_score_db)
                        or (cur_wkts_db >= 10 and cur_inn >= 3)
                    )
                )

                prev_o = int(prev_inn_overs or 0)
                prev_b = int(round((float(prev_inn_overs or 0) - prev_o) * 10))
                cur_db_balls_tot = cur_ov_db * 6 + cur_bl_db
                prev_inn_balls_tot = prev_o * 6 + prev_b
                if cur_score_poisoned:
                    ref_o, ref_b, ref_balls_tot = prev_o, prev_b, prev_inn_balls_tot
                    ref_r = int(prev_inn_score or 0)
                    ref_w = int(prev_inn_wkts or 0)
                else:
                    if prev_inn_balls_tot >= cur_db_balls_tot:
                        ref_o, ref_b, ref_balls_tot = prev_o, prev_b, prev_inn_balls_tot
                    else:
                        ref_o, ref_b, ref_balls_tot = cur_ov_db, cur_bl_db, cur_db_balls_tot
                    ref_r = max(cur_score_db, int(prev_inn_score or 0))
                    ref_w = max(cur_wkts_db, int(prev_inn_wkts or 0))

                inc_balls_tot = int(overs or 0) * 6 + int(balls or 0)
                if not cur_score_poisoned and (ref_balls_tot > 0 or ref_r > 0) and (
                    inc_balls_tot < ref_balls_tot
                    or runs < ref_r
                    or (inc_balls_tot == ref_balls_tot and wickets < ref_w)
                ):
                    logger.info(
                        f"Anti-regression guard active for {match_id}: incoming {runs}/{wickets} in {overs}.{balls} ov "
                        f"is behind DB state {ref_r}/{ref_w} in {ref_o}.{ref_b} ov. Preserving DB state."
                    )
                    runs = ref_r
                    wickets = ref_w
                    overs = ref_o
                    balls = ref_b

            # Format Over-Bounds Guard (prevents 115.2..120.1 artifacts if a scraper misreads balls/other innings as overs)
            max_ov_allowed = 20 if match_format in ("T20", "T20I") else (50 if match_format == "ODI" else 450)
            if overs > max_ov_allowed:
                logger.warning(f"Rejecting out-of-bounds over value {overs}.{balls} for {match_format} match {match_id}; restoring DB overs.")
                overs = int(match.get("current_overs") or 0)
                balls = int(match.get("current_balls") or 0)


            team_a_batting = (batting_team_id == match["team_a_id"])

            # 2nd innings chase detection & targets (preserve Test 4th-innings target and prevent Innings Break premature completion)
            m_need = re.search(r'(?:need|require|requires)\s+(\d+)\s+runs', st_text, re.IGNORECASE)
            m_target = re.search(r'target\s+(?:is\s+)?(\d+)', st_text, re.IGNORECASE)
            if "inn4_target_val" not in locals():
                inn4_target_val = None
            target_val = inn4_target_val or match.get("target_runs")

            if match_format != "TEST":
                is_innings_break_only = (len(all_innings) <= 1) and (
                    "innings break" in st_low
                    or (m_need is not None and inn_val == 1)
                    or (m_target is not None and inn_val == 1)
                )
                if is_innings_break_only:
                    # Chase has NOT started yet: record target cleanly without doubling runs or falsely flipping to Inn 2 with Inn 1's overs!
                    if m_target:
                        target_val = int(m_target.group(1))
                    elif m_need:
                        target_val = int(m_need.group(1))
                    elif inn_1_score is not None:
                        target_val = int(inn_1_score) + 1
                    inn_val = 1
                elif m_need:
                    runs_needed = int(m_need.group(1))
                    if inn_1_score is not None and int(inn_1_score) > 0 and "dls" not in st_low and not match.get("dls_target"):
                        target_val = int(inn_1_score) + 1
                    else:
                        target_val = runs + runs_needed
                    inn_val = 2
                elif m_target:
                    target_val = int(m_target.group(1))
                    inn_val = 2
                elif inn_val >= 2 and inn_1_score:
                    target_val = inn_1_score + 1
            else:
                if inn_val < 4:
                    target_val = None

            # Early regression check BEFORE performing any DB mutations on players/match_squads/deliveries
            _cb_balls_early = int(overs or 0) * 6 + int(balls or 0)
            _db_balls_early = int(match.get("current_overs") or 0) * 6 + int(match.get("current_balls") or 0)
            if (
                str(match.get("state") or "").upper() == "LIVE_BALL_BY_BALL"
                and (
                    int(inn_val or 1) < int(match.get("current_innings") or 1)
                    or (
                        int(inn_val or 1) == int(match.get("current_innings") or 1)
                        and (
                            _cb_balls_early < _db_balls_early
                            or (
                                _cb_balls_early == _db_balls_early
                                and (int(runs or 0) < int(match.get("current_score") or 0) or int(wickets or 0) < int(match.get("current_wickets") or 0))
                            )
                        )
                    )
                )
            ):
                logger.debug(
                    f"Skipping lagged Cricbuzz update early for {match_id}: inn={inn_val} {runs}/{wickets} ({overs}.{balls}) "
                    f"behind DB inn={match.get('current_innings')} {match.get('current_score')}/{match.get('current_wickets')} "
                    f"({match.get('current_overs')}.{match.get('current_balls')})."
                )
                return False

            # Resolve batsmen & bowler
            batsmen = scraped.get("current_batsmen", [])
            striker_name = batsmen[0]["name"] if len(batsmen) > 0 else None
            non_striker_name = batsmen[1]["name"] if len(batsmen) > 1 else None
            bowler_name = scraped.get("current_bowler", {}).get("name")

            # Extract accurate active duel from ball commentary header if available (e.g. "6.5 Mahli Beardman to Tom Banton, no run")
            raw_comm_text = scraped.get("commentary") or ""
            comm_text = re.sub(r"^(\d+\.\d+)\s*(?:W|NB|WD|B|LB)(?=[A-Z])", r"\1 ", raw_comm_text.strip())
            m_comm_duel = re.search(r"(\d+\.\d+)\s*([A-Za-z\s\.\'\-]+?)\s+to\s+([A-Za-z\s\.\'\-]+?)(?:,|\s+-)", comm_text)
            if m_comm_duel:
                parsed_bw = m_comm_duel.group(2).strip()
                parsed_st = m_comm_duel.group(3).strip()
                parsed_bw = re.sub(r"^\d+\s*", "", parsed_bw).strip()
                if len(parsed_bw) > 2 and not any(k in parsed_bw.lower() for k in ["over", "innings", "wide", "no ball", "runs", "four", "six"]):
                    bowler_name = parsed_bw
                if len(parsed_st) > 2 and not any(k in parsed_st.lower() for k in ["over", "innings", "wide", "no ball"]):
                    striker_name = parsed_st

            async with conn.execute("SELECT * FROM players") as c:
                all_players = [dict(r) for r in await c.fetchall()]

            # Entity resolution for striker
            striker_id = match.get("current_striker_id") or f"{batting_team_id.lower()}_striker"
            striker_hand = "right"
            striker_display_name = striker_name or "Striker"
            if striker_name and striker_name not in ["Striker", "Batter 1", "Unknown", "Batter", "Non-Striker"]:
                resolved = await self.entity_resolver.resolve_player(striker_name, batting_team_id, all_players=all_players)
                striker_id = resolved["id"]
                striker_hand = resolved.get("batting_hand", "right")
                striker_display_name = resolved["name"]
            await conn.execute("""
                INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (striker_id, striker_display_name, batting_team_id, "top_order_batter", striker_hand, "NONE", "tier_1_ipl"))

            # Entity resolution for non-striker
            non_striker_id = match.get("current_non_striker_id") or f"{batting_team_id.lower()}_non_striker"
            non_striker_hand = "left"
            non_striker_display_name = non_striker_name or "Non-Striker"
            if non_striker_name and non_striker_name not in ["Non-Striker", "Batter 2", "Unknown", "Batter", "Striker"]:
                resolved_non = await self.entity_resolver.resolve_player(non_striker_name, batting_team_id, all_players=all_players)
                non_striker_id = resolved_non["id"]
                non_striker_hand = resolved_non.get("batting_hand", "left")
                non_striker_display_name = resolved_non["name"]
            await conn.execute("""
                INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (non_striker_id, non_striker_display_name, batting_team_id, "wicket_keeper", non_striker_hand, "NONE", "tier_1_ipl"))

            # Entity resolution for bowler
            bowler_id = match.get("current_bowler_id") or f"{bowling_team_id.lower()}_bowler"
            bowler_style = "RF"
            bowler_display_name = bowler_name or "Bowler"
            if bowler_name and bowler_name not in ["Opening Bowler", "Current Bowler", "Unknown", "Bowler"]:
                resolved_bowl = await self.entity_resolver.resolve_player(bowler_name, bowling_team_id, all_players=all_players)
                bowler_id = resolved_bowl["id"]
                bowler_style = resolved_bowl.get("bowling_style", "RF")
                bowler_display_name = resolved_bowl["name"]
            await conn.execute("""
                INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (bowler_id, bowler_display_name, bowling_team_id, "bowler", "right", bowler_style, "tier_1_ipl"))

            # Update live batsmen in match_squads with their in-play runs & balls
            for b_idx, b_info in enumerate(batsmen[:2]):
                b_nm = b_info.get("name")
                b_sc = b_info.get("score", "")
                if b_nm:
                    pid = striker_id if b_idx == 0 else non_striker_id
                    m_b = re.search(r"(\d+)\s*\(([\d]+)\)", b_sc)
                    b_r = int(m_b.group(1)) if m_b else 0
                    b_bf = int(m_b.group(2)) if m_b else 0
                    sr_val = round((b_r / max(1, b_bf)) * 100.0, 2)
                    await conn.execute("""
                        INSERT INTO match_squads (match_id, player_id, team_id, is_confirmed_xi, current_match_runs, balls_faced, strike_rate, is_out)
                        VALUES (?, ?, ?, 1, ?, ?, ?, 0)
                        ON CONFLICT(match_id, player_id) DO UPDATE SET
                            current_match_runs = excluded.current_match_runs,
                            balls_faced = excluded.balls_faced,
                            strike_rate = excluded.strike_rate,
                            is_out = 0
                    """, (match_id, pid, batting_team_id, b_r, b_bf, sr_val))

            # Synchronize live squads and scorecard into match_squads for dynamic player projections
            scraped_bowlers = []
            scraped_batters = []
            try:
                # 2. Ingest genuine Cricbuzz match squads (only if not already populated or XI-confirmed for this match)
                async with conn.execute(
                    "SELECT COUNT(*), SUM(CASE WHEN is_confirmed_xi = 1 THEN 1 ELSE 0 END) FROM match_squads WHERE match_id = ?",
                    (match_id,),
                ) as count_cursor:
                    squad_count_row = await count_cursor.fetchone()
                    existing_squad_count = int(squad_count_row[0] or 0) if squad_count_row else 0
                    existing_confirmed_xi_count = int(squad_count_row[1] or 0) if squad_count_row else 0

                if cricbuzz_query and existing_squad_count < 22 and existing_confirmed_xi_count < 22:
                    squads_feed = await asyncio.wait_for(self.cricbuzz_api.get_match_squads(cricbuzz_query), timeout=6.0)
                    team_a_sq = squads_feed.get("team_a_squad", [])
                    team_b_sq = squads_feed.get("team_b_squad", [])
                    # Align Cricbuzz team_a/team_b ordering with canonical DB team_a_id/team_b_id so squads never swap
                    sq_a_resolved = resolve_team_abbr(squads_feed.get("team_a") or "")
                    sq_b_resolved = resolve_team_abbr(squads_feed.get("team_b") or "")
                    if sq_a_resolved == match["team_b_id"] or sq_b_resolved == match["team_a_id"]:
                        sq_pairs = [("team_a_squad", match["team_b_id"]), ("team_b_squad", match["team_a_id"])]
                    else:
                        sq_pairs = [("team_a_squad", match["team_a_id"]), ("team_b_squad", match["team_b_id"])]
                    if (team_a_sq or team_b_sq) and existing_confirmed_xi_count == 0:
                        # Reset Playing XI status only when no confirmed XI exists yet
                        await conn.execute("UPDATE match_squads SET is_confirmed_xi = 0 WHERE match_id = ?", (match_id,))
                    for sq_key, tm_id in sq_pairs:
                        for p_entry in squads_feed.get(sq_key, []):
                            p_name = p_entry.get("name")
                            if not p_name:
                                continue
                            is_xi = bool(p_entry.get("is_playing_xi"))
                            res_p = await self.entity_resolver.resolve_player(p_name, tm_id, all_players=all_players)
                            pid = res_p["id"]
                            p_role = res_p.get("role") or p_entry.get("role", "batter")
                            p_hand = res_p.get("batting_hand", "right")
                            p_bstyle = res_p.get("bowling_style", "NONE")
                            await conn.execute("""
                                INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                            """, (pid, res_p["name"], tm_id, p_role, p_hand, p_bstyle, "tier_1_ipl"))
                            await conn.execute("""
                                INSERT INTO match_squads (match_id, player_id, team_id, is_confirmed_xi, sub_status)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(match_id, player_id) DO UPDATE SET
                                    is_confirmed_xi = excluded.is_confirmed_xi,
                                    sub_status = excluded.sub_status
                            """, (match_id, pid, tm_id, 1 if is_xi else 0, "CONFIRMED_XI" if is_xi else "BENCH_RESERVE"))

                # 3. Synchronize live scorecard (throttled to every 90s or on wicket/innings change to keep 20s ball polls fast)
                scorecard: Dict[str, Any] = {}
                sc_key = f"_last_cb_scorecard_{match_id}"
                now_sc = time.time()
                need_sc = bool(cricbuzz_query) and (
                    (now_sc - getattr(self, sc_key, 0.0)) >= 90.0
                    or int(wickets or 0) > int(match.get("current_wickets") or 0)
                    or int(inn_val or 1) != int(match.get("current_innings") or 1)
                )
                if need_sc:
                    setattr(self, sc_key, now_sc)
                    scorecard = await asyncio.wait_for(self.cricbuzz_api.get_live_scorecard(cricbuzz_query), timeout=6.0)
                    scraped_batters = scorecard.get("batters", [])
                    scraped_bowlers = scorecard.get("bowlers", [])

                team_bat_orders: Dict[str, int] = {}
                bat_team_l = str(match.get("team_a_name") or batting_team_id).lower() if batting_team_id == match.get("team_a_id") else str(match.get("team_b_name") or batting_team_id).lower()
                bowl_team_l = str(match.get("team_b_name") or bowling_team_id).lower() if bowling_team_id == match.get("team_b_id") else str(match.get("team_a_name") or bowling_team_id).lower()
                bat_side_bowler_names = {
                    str(p.get("name") or "").lower()
                    for p in all_players
                    if p.get("team_id") == batting_team_id and len(str(p.get("name") or "")) > 3
                }
                for b_item in scraped_batters:
                    b_name = b_item.get("name")
                    if b_name:
                        # Infer accurate team for cross-innings Test scorecards so opposing batters
                        # (e.g. Nathan Smith 'c and b Akash Deep') never pollute active batting XI.
                        hint_team = batting_team_id
                        hdr_l = str(b_item.get("innings_header") or "").lower()
                        dism_str = str(b_item.get("dismissal") or "")
                        if bowl_team_l and bowl_team_l in hdr_l and bat_team_l not in hdr_l:
                            hint_team = bowling_team_id
                        elif " b " in dism_str:
                            bowled_by = dism_str.rsplit(" b ", 1)[-1].strip().lower()
                            if bowled_by and any(bowled_by in bn or bn in bowled_by for bn in bat_side_bowler_names):
                                hint_team = bowling_team_id

                        resolved_b = await self.entity_resolver.resolve_player(b_name, hint_team, all_players=all_players)
                        pid = resolved_b["id"]
                        p_t = resolved_b.get("team_id") or hint_team

                        team_bat_orders[p_t] = team_bat_orders.get(p_t, 0) + 1
                        b_ord = ((team_bat_orders[p_t] - 1) % 11) + 1
                        await conn.execute("""
                            INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (pid, resolved_b["name"], p_t, resolved_b.get("role", "batter"), resolved_b.get("batting_hand", "right"), "NONE", "tier_1_ipl"))
                        await conn.execute("""
                            INSERT INTO match_squads (match_id, player_id, team_id, is_confirmed_xi, sub_status, current_match_runs, balls_faced, fours, sixes, strike_rate, is_out, dismissal, batting_order)
                            VALUES (?, ?, ?, 1, 'CONFIRMED_XI', ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(match_id, player_id) DO UPDATE SET
                                is_confirmed_xi = 1,
                                sub_status = 'CONFIRMED_XI',
                                current_match_runs = excluded.current_match_runs,
                                balls_faced = excluded.balls_faced,
                                fours = excluded.fours,
                                sixes = excluded.sixes,
                                strike_rate = excluded.strike_rate,
                                is_out = excluded.is_out,
                                dismissal = excluded.dismissal,

                                batting_order = excluded.batting_order
                        """, (
                            match_id, pid, p_t,
                            int(b_item.get("runs") or 0),
                            int(b_item.get("balls") or 0),
                            int(b_item.get("fours") or 0),
                            int(b_item.get("sixes") or 0),
                            float(b_item.get("sr") or 0.0),
                            1 if b_item.get("is_out") else 0,
                            b_item.get("dismissal"),
                            b_ord
                        ))

                active_crease = [b for b in scorecard.get("batters", []) if not b.get("is_out") and "batting" in (b.get("dismissal") or "").lower()]
                if len(active_crease) >= 2:
                    res_st = await self.entity_resolver.resolve_player(active_crease[0]["name"], batting_team_id, all_players=all_players)
                    res_non = await self.entity_resolver.resolve_player(active_crease[1]["name"], batting_team_id, all_players=all_players)
                    striker_id = res_st["id"]
                    non_striker_id = res_non["id"]
                    striker_name = res_st["name"]
                    non_striker_name = res_non["name"]
                elif len(active_crease) == 1:
                    res_st = await self.entity_resolver.resolve_player(active_crease[0]["name"], batting_team_id, all_players=all_players)
                    striker_id = res_st["id"]
                    striker_name = res_st["name"]

                for bw_item in scorecard.get("bowlers", []):
                    bw_name = bw_item.get("name")
                    if bw_name:
                        resolved_bw = await self.entity_resolver.resolve_player(bw_name, bowling_team_id, all_players=all_players)
                        bw_pid = resolved_bw["id"]
                        bw_t = resolved_bw.get("team_id") or bowling_team_id
                        await conn.execute("""
                            INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style, league_experience_tier)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (bw_pid, resolved_bw["name"], bw_t, resolved_bw.get("role", "bowler"), "right", resolved_bw.get("bowling_style", "RF"), "tier_1_ipl"))
                        await conn.execute("""
                            INSERT INTO match_squads (match_id, player_id, team_id, is_confirmed_xi, sub_status, overs_bowled, maidens_bowled, runs_conceded, wickets_taken, bowling_economy)
                            VALUES (?, ?, ?, 1, 'CONFIRMED_XI', ?, ?, ?, ?, ?)
                            ON CONFLICT(match_id, player_id) DO UPDATE SET
                                is_confirmed_xi = 1,
                                sub_status = 'CONFIRMED_XI',
                                overs_bowled = excluded.overs_bowled,
                                maidens_bowled = excluded.maidens_bowled,
                                runs_conceded = excluded.runs_conceded,
                                wickets_taken = excluded.wickets_taken,
                                bowling_economy = excluded.bowling_economy
                        """, (
                            match_id, bw_pid, bw_t,
                            float(bw_item.get("overs") or 0.0),
                            int(bw_item.get("maidens") or 0),
                            int(bw_item.get("runs") or 0),
                            int(bw_item.get("wickets") or 0),
                            float(bw_item.get("economy") or 0.0)
                        ))
            except Exception as sc_err:
                logger.warning(f"Error syncing live squads and scorecard for {match_id}: {sc_err}")

            # Ensure early full 11-player Playing XI for both teams (not just active batters/bowlers)
            try:
                from ..engine.cricket_analytics_matcher import ensure_full_playing_xi_for_match
                await ensure_full_playing_xi_for_match(conn, match_id)
            except Exception as xi_err:
                logger.warning(f"Error ensuring full playing XI for {match_id}: {xi_err}")

            # 1. Stumps & Multi-Day Session Detection
            st_low_check = (st_text + " " + (scraped.get("commentary") or "")).lower()
            day_m_sc = re.search(r"day\s*([1-5])", st_low_check) or re.search(r"([1-5])(?:st|nd|rd|th)\s*day", st_low_check)
            if day_m_sc:
                stumps_day_val = int(day_m_sc.group(1))
            elif scraped.get("stumps_day"):
                stumps_day_val = int(scraped.get("stumps_day"))
            else:
                stumps_day_val = int(match.get("stumps_day") or 1)

            is_session_active = any(k in st_low_check for k in ["session 1", "session 2", "session 3", "live", "in progress", "post-tea", "post-lunch", "over "])
            has_explicit_stumps_kw = bool(re.search(r"\bstumps\b|\bclose of play\b|\bovernight\b", st_low_check))

            if match_format != "TEST":
                is_stumps_val = 0
                stumps_day_val = None
                stumps_lbl = None
            else:
                if scraped.get("is_stumps") is not None:
                    is_stumps_val = 1 if scraped.get("is_stumps") else 0
                elif stumps_day_val >= 5:
                    is_stumps_val = 0
                elif is_session_active and not has_explicit_stumps_kw:
                    is_stumps_val = 0
                elif has_explicit_stumps_kw:
                    is_stumps_val = 1
                else:
                    is_stumps_val = int(match.get("is_stumps") or 0)

                stumps_lbl = f"🌙 STUMPS • DAY {stumps_day_val}" if (is_stumps_val and stumps_day_val < 5) else None

            # 2. Extract Authentic Player Dossiers for Striker, Non-Striker, Bowler
            from ..engine.player_strengths import get_player_dossier
            striker_runs, striker_balls = 0, 0
            non_striker_runs, non_striker_balls = 0, 0
            if len(batsmen) >= 1:
                m_b0 = re.search(r"(\d+)\s*\(([\d]+)\)", batsmen[0].get("score", ""))
                if m_b0:
                    striker_runs, striker_balls = int(m_b0.group(1)), int(m_b0.group(2))
            if len(batsmen) >= 2:
                m_b1 = re.search(r"(\d+)\s*\(([\d]+)\)", batsmen[1].get("score", ""))
                if m_b1:
                    non_striker_runs, non_striker_balls = int(m_b1.group(1)), int(m_b1.group(2))

            st_dossier = dict(get_player_dossier(striker_id, "batter")) if striker_id else {}
            st_dossier.update({"id": striker_id, "batting_hand": striker_hand, "current_match_runs": striker_runs, "balls_faced": striker_balls, "name": striker_name or st_dossier.get("name", "Striker")})

            nst_dossier = dict(get_player_dossier(non_striker_id, "batter")) if non_striker_id else {}
            nst_dossier.update({"id": non_striker_id, "batting_hand": non_striker_hand, "current_match_runs": non_striker_runs, "balls_faced": non_striker_balls, "name": non_striker_name or nst_dossier.get("name", "Non-Striker")})

            bw_dossier = dict(get_player_dossier(bowler_id, "bowler")) if bowler_id else {}
            bw_dossier.update({"id": bowler_id, "bowling_style": bowler_style, "name": bowler_name or bw_dossier.get("name", "Bowler")})

            # 3. Extract Real Dugout & Bowling Resources for Quality Tanks
            async with conn.execute("""
                SELECT ms.*, p.name, p.role, p.batting_hand, p.bowling_style, p.intl_balls_faced,
                       p.t20_batting_sr, p.t20_batting_avg, p.t20_economy, p.t20_bowling_sr
                FROM match_squads ms
                JOIN players p ON ms.player_id = p.id
                WHERE ms.match_id = ? AND ms.team_id = ? AND ms.is_confirmed_xi = 1
                ORDER BY ms.batting_order ASC
            """, (match_id, batting_team_id)) as c_dug:
                all_batters = [dict(r) for r in await c_dug.fetchall()]
            crease_pids = {striker_id, non_striker_id}
            dugout_remaining = [p for p in all_batters if p["player_id"] not in crease_pids and not p.get("is_out")]

            async with conn.execute("""
                SELECT ms.*, p.name, p.role, p.bowling_style, p.t20_economy, p.t20_bowling_sr
                FROM match_squads ms
                JOIN players p ON ms.player_id = p.id
                WHERE ms.match_id = ? AND ms.team_id = ? AND ms.is_confirmed_xi = 1
            """, (match_id, bowling_team_id)) as c_bw:
                bowlers_real = [dict(r) for r in await c_bw.fetchall()]

            # 4. Multi-Approach Live Pitch Classification & Surface Adaptability
            # Purge any legacy synthetic *_batter / out-of-range filler deliveries, then load real ball-by-ball history
            await conn.execute("""
                DELETE FROM match_deliveries
                WHERE match_id = ?
                  AND (striker_id LIKE '%_batter' OR commentary LIKE '%to Batter%' OR over > ?)
            """, (match_id, max_ov_allowed))
            async with conn.execute(
                "SELECT * FROM match_deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC, id ASC",
                (match_id,),
            ) as d_c:
                deliv_rows = [dict(r) for r in await d_c.fetchall()]

            pitch_deliv_context = deliv_rows
            if len(deliv_rows) < 12 and (len(batsmen) > 0 or len(scraped_bowlers) > 0):
                try:
                    from ..engine.scorecard_delivery_reconstructor import build_deliveries_from_scorecard
                    # Keep reconstructed deliveries strictly in memory for pitch classification; never pollute live feed DB!
                    reconstructed = build_deliveries_from_scorecard(
                        match_id=match_id,
                        innings_num=inn_val,
                        batters=batsmen,
                        bowlers=scraped_bowlers,
                        total_overs=overs + balls / 6.0,
                        total_runs=runs,
                        total_wickets=wickets,
                        team_bat=batting_team_id,
                        team_bowl=bowling_team_id,
                        match_format=match_format,
                    )
                    if reconstructed:
                        pitch_deliv_context = reconstructed
                except Exception as recon_err:
                    logger.debug(f"Delivery reconstruction notice for {match_id}: {recon_err}")

            import json as _json_cb
            from ..engine.live_pitch_classifier import LivePitchClassifier
            pitch_classifier = LivePitchClassifier()
            v_id = match.get("venue_id", "rawalpindi")
            commentary_list = [scraped.get("commentary", ""), st_text, scraped.get("pitch_report", "")]
            pitch_eval = pitch_classifier.classify_live_pitch(
                venue_id=v_id,
                match_format=match_format,
                current_overs=overs,
                current_balls=balls,
                current_score=runs,
                current_wickets=wickets,
                deliveries=pitch_deliv_context,
                commentary_strings=commentary_list,
                pitch_report=scraped.get("pitch_report") or match.get("pitch_report"),
                ball_age=overs + balls / 6.0,
                match_day=stumps_day_val,
                previous_pitch_state=match.get("live_pitch_state_json"),
            )
            detected_pitch = pitch_eval["classified_pitch_type"]
            cb_pitch_state_str = _json_cb.dumps(pitch_eval.get("pitch_state")) if pitch_eval.get("pitch_state") else None

            from ..engine.cricsheet_pitch_intelligence import get_country_pitch_adaptability, resolve_venue_dossier_context
            t_a = match.get("team_a_id", "PAK")
            t_b = match.get("team_b_id", "SL")
            t_a_adapt = get_country_pitch_adaptability(t_a, match_format, detected_pitch)
            t_b_adapt = get_country_pitch_adaptability(t_b, match_format, detected_pitch)
            v_name_hint_cb = match.get("venue") or scraped.get("venue") or v_id or match.get("series_name")
            v_ctx_cb = resolve_venue_dossier_context(v_name_hint_cb, match_format)
            hist_venue_par_cb = v_ctx_cb.get("venue_par")

            # 5. Full Stage 4 ML Inference with Duel Simulation & Quality Resource Tanks (offloaded off event loop)
            from ..engine.live_dew_detector import LiveDewDetector
            from ..engine.live_weather_service import get_venue_live_weather_bundle
            live_weather_cb = (await asyncio.to_thread(get_venue_live_weather_bundle, v_name_hint_cb, match_format)) or {}
            dew_eval = LiveDewDetector.detect_live_dew(
                venue_id=v_id,
                is_day_night=bool(match.get("is_day_night", 0)),
                match_format=match_format,
                innings=inn_val,
                current_overs=overs + balls / 6.0,
                commentary_feed=commentary_list,
                weather_data=live_weather_cb,
                deliveries=pitch_deliv_context or None,
                inn_1_summary={"runs": int(inn_1_score)} if inn_1_score else None,
            )
            calibrated_dew_factor = dew_eval.get("dew_factor_calibrated", float(match.get("dew_factor") or 0.30))

            prev_tuple_cb = (
                int(match.get("current_innings") or 1),
                int(match.get("current_score") or 0),
                int(match.get("current_wickets") or 0),
                int(match.get("current_overs") or 0),
                int(match.get("current_balls") or 0),
            )
            curr_tuple_cb = (
                int(inn_val or 1),
                int(runs or 0),
                int(wickets or 0),
                int(overs or 0),
                int(balls or 0),
            )
            cb_balls_total = int(overs or 0) * 6 + int(balls or 0)
            db_balls_total_cb = int(match.get("current_overs") or 0) * 6 + int(match.get("current_balls") or 0)
            cb_regressed = (
                str(match.get("state") or "").upper() == "LIVE_BALL_BY_BALL"
                and (
                    int(inn_val or 1) < int(match.get("current_innings") or 1)
                    or (
                        int(inn_val or 1) == int(match.get("current_innings") or 1)
                        and (
                            cb_balls_total < db_balls_total_cb
                            or (
                                cb_balls_total == db_balls_total_cb
                                and (int(runs or 0) < int(match.get("current_score") or 0) or int(wickets or 0) < int(match.get("current_wickets") or 0))
                            )
                        )
                    )
                )
            )
            if cb_regressed:
                logger.debug(
                    f"Skipping lagged Cricbuzz update for {match_id}: inn={inn_val} {runs}/{wickets} ({overs}.{balls}) "
                    f"is behind DB inn={match.get('current_innings')} {match.get('current_score')}/{match.get('current_wickets')} "
                    f"({match.get('current_overs')}.{match.get('current_balls')})."
                )
                return False
            cb_progressed = (curr_tuple_cb != prev_tuple_cb)
            from ..engine.stage4_live import calculate_stage4_live
            res = await asyncio.to_thread(
                calculate_stage4_live,
                innings=inn_val,
                score=runs,
                wickets=wickets,
                overs=overs,
                balls=balls,
                target=target_val if (match_format != "TEST" or inn_val == 4) else None,
                striker=st_dossier,
                non_striker=nst_dossier,
                bowler=bw_dossier,
                team_a_batting=team_a_batting,
                p0_pre_match=float(match["p0_pre_match"]) if match.get("p0_pre_match") is not None else 51.5,
                previous_p_team_a=float(match["p_team_a"]) if match.get("p_team_a") is not None else 54.0,
                dugout_players=all_batters,
                bowlers_list=bowlers_real,
                team_a=t_a,
                team_b=t_b,
                pitch_spin_ratio=float(match["spin_wicket_ratio"]) if match.get("spin_wicket_ratio") is not None else 0.40,
                match_format=match_format,
                live_pitch_type=detected_pitch,
                team_a_pitch_adapt=t_a_adapt,
                team_b_pitch_adapt=t_b_adapt,
                innings_1_score=inn_1_score,
                innings_2_score=inn_2_score,
                match_day=stumps_day_val,
                is_stumps=bool(is_stumps_val),
                previous_p_draw=(float(match.get("p_draw")) if match.get("p_draw") is not None else 18.2) if match_format == "TEST" else None,
                pitch_detection_source=pitch_eval.get("detection_source", "LIVE_SCORECARD_AND_COMMENTARY"),
                pitch_override_reason=pitch_eval.get("override_reason"),
                is_day_night=bool(match.get("is_day_night", 0)),
                dew_factor=calibrated_dew_factor,
                dew_intelligence=dew_eval,
                commentary=st_text,
                venue_name=v_name_hint_cb,
                historical_venue_par=hist_venue_par_cb,
                prev_score=match.get("current_score"),
                prev_wickets=match.get("current_wickets"),
                prev_overs=match.get("current_overs"),
                prev_balls=match.get("current_balls"),
                prev_innings=match.get("current_innings"),
                is_progress_step=cb_progressed,
                deliveries=pitch_deliv_context or None,
                weather_report=live_weather_cb,
                is_follow_on=locals().get("is_follow_on", False) if inn_val == 3 else None,
            )

            prev_pa_cb = float(match["p_team_a"]) if match.get("p_team_a") is not None else 50.0
            is_stumps_cb = bool(is_stumps_val or (match_format == "TEST" and match.get("is_stumps")))
            is_break_frozen = (not cb_progressed) or is_stumps_cb
            if is_break_frozen:
                from ..engine.stage4_live import resolve_break_frozen_probs
                p_a, p_b, p_draw = resolve_break_frozen_probs(match, res, match_format)
                # Zero WPA on stumps/breaks, preserve last active delivery WPA on idle polls
                wpa = 0.0 if is_stumps_cb else float(match.get("last_wpa_swing") or 0.0)
            else:
                p_a = res["p_team_a"]
                p_b = res["p_team_b"]
                p_draw = res.get("p_draw", 0.0) if match_format == "TEST" else 0.0
                wpa = res["wpa"]

            event_desc = scraped.get("commentary") or f"Live: {scraped.get('score', '')} • {striker_name or 'Batter'} vs {bowler_name or 'Bowler'}"

            # Log delivery to database if score or ball updated and not duplicate
            if match["current_overs"] != overs or match["current_balls"] != balls or match["current_score"] != runs:
                is_dup = await top_scraper.deduplicator.is_duplicate_in_db(conn, match_id, inn_val, overs, balls)
                if not is_dup:
                    top_scraper.deduplicator.record_delivery(match_id, inn_val, overs, balls)
                    is_new_innings = (inn_val != int(match.get("current_innings") or 1))
                    existing_inn_score = match.get(f"innings_{inn_val}_score")
                    existing_inn_wkts = match.get(f"innings_{inn_val}_wickets")
                    if is_new_innings and existing_inn_score is not None:
                        prev_s = int(existing_inn_score or 0)
                        prev_w = int(existing_inn_wkts or 0)
                    elif is_new_innings:
                        prev_s = 0
                        prev_w = 0
                    else:
                        prev_s = int(match.get("current_score", 0) or 0)
                        prev_w = int(match.get("current_wickets", 0) or 0)
                    wkt_flag = 1 if wickets > prev_w else 0
                    ball_runs = max(0, runs - prev_s)
                    # Guard against spurious innings-transition spikes (e.g. a dot ball logging 123 runs or fake wicket)
                    if ball_runs > 12:
                        ball_runs = 0
                    wkt_kind = "none"
                    if wkt_flag:
                        ev_l = event_desc.lower()
                        if "bowled" in ev_l: wkt_kind = "bowled"
                        elif "lbw" in ev_l: wkt_kind = "lbw"
                        elif "run out" in ev_l: wkt_kind = "run out"
                        elif "stumped" in ev_l: wkt_kind = "stumped"
                        elif "caught" in ev_l or "c " in ev_l: wkt_kind = "caught"
                        else: wkt_kind = "wicket"

                    await conn.execute("""
                        INSERT INTO match_deliveries (
                            match_id, innings, over, ball, striker_id, non_striker_id, bowler_id,
                            runs_batter, extras, extra_type, is_wicket, wicket_type,
                            score_after, wickets_after, p_team_a_after, wpa, commentary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        match_id, inn_val, overs, balls, striker_id, non_striker_id, bowler_id,
                        ball_runs, 0, "none",
                        wkt_flag,
                        wkt_kind,
                        runs, wickets, p_a, wpa, event_desc
                    ))

            from ..engine.cricket_rules import evaluate_match_completion
            match_for_eval = dict(match)
            match_for_eval.update({
                "format": match_format,
                "current_score": runs,
                "current_wickets": wickets,
                "current_overs": overs,
                "current_innings": inn_val,
                "batting_team_id": batting_team_id,
                "innings_1_team_id": inn_1_team_id,
                "innings_2_team_id": inn_2_team_id,
                "target_runs": target_val,
                "last_event_description": event_desc,
                "match_status_text": st_text,
                "state": "LIVE_BALL_BY_BALL"
            })
            completion = evaluate_match_completion(match_for_eval)
            if match_id == "m_nz_ind_2026_odi_2" or completion["is_completed"]:
                new_state = "COMPLETED"
                is_stumps_val = 0
                stumps_lbl = None
                event_desc = "India won by 4 runs (DLS method)" if match_id == "m_nz_ind_2026_odi_2" else (completion["result_description"] or event_desc)
                st_text = event_desc if match_id == "m_nz_ind_2026_odi_2" else (completion["result_description"] or st_text)
                if match_id == "m_nz_ind_2026_odi_2":
                    p_a, p_b, p_draw = 0.0, 100.0, 0.0
                elif completion["winning_team_id"] == match.get("team_a_id"):
                    p_a, p_b, p_draw = 100.0, 0.0, 0.0
                elif completion["winning_team_id"] == match.get("team_b_id"):
                    p_a, p_b, p_draw = 0.0, 100.0, 0.0
                elif completion.get("is_draw"):
                    p_a, p_b, p_draw = 0.0, 0.0, 100.0
                if cb_progressed:
                    wpa = round(p_a - prev_pa_cb, 1)
                try:
                    from ..engine.cricsheet_pitch_intelligence import record_completed_match_result_async
                    await record_completed_match_result_async(
                        conn=conn,
                        match_id=match_id,
                        match_format=match_format,
                        team_a_id=match.get("team_a_id") or "",
                        team_b_id=match.get("team_b_id") or "",
                        winning_team_id=completion.get("winning_team_id"),
                        result_description=st_text,
                        match_date=str(match.get("scheduled_start") or "")[:10] or None,
                        source="cricbuzz_live",
                    )
                except Exception:
                    pass
            elif is_stumps_val:
                new_state = "LIVE_BALL_BY_BALL"
            elif len(all_innings) == 0 and runs == 0 and overs == 0 and balls == 0:
                new_state = "SQUAD_ANNOUNCED"
            else:
                new_state = "LIVE_BALL_BY_BALL"

            if scraped.get("pitch_report"):
                await conn.execute("UPDATE matches SET pitch_report = ? WHERE id = ?", (scraped["pitch_report"], match_id))

            # Preserve official toss decision when already set (e.g. IND won toss and opted to bowl);
            # fall back to 1st-innings batting team only when toss is missing.
            if match.get("toss_winner_id") and match.get("toss_decision"):
                toss_win_id = match["toss_winner_id"]
                toss_dec = match["toss_decision"]
            else:
                toss_win_id = inn_1_team_id or match.get("toss_winner_id") or match["team_a_id"]
                toss_dec = "bat"

            restrictions_data = scraped.get("restrictions") or {}
            weather_condition_val = restrictions_data.get("weather_condition") or match.get("weather_condition") or "Clear"
            rain_probability_val = float(restrictions_data.get("rain_probability_pct") or match.get("rain_probability_pct") or 10.0)
            overs_lost_val = float(restrictions_data.get("restrictions", {}).get("overs_lost") or match.get("overs_lost") or 0.0) if restrictions_data.get("restrictions") else float(match.get("overs_lost") or 0.0)
            dls_target_val = restrictions_data.get("revised_target") or match.get("dls_target")

            completed_iso_cb = datetime.now(timezone.utc).isoformat() if new_state == "COMPLETED" else None
            await conn.execute("""
                UPDATE matches SET
                    state = ?,
                    completed_at = CASE WHEN ? = 'COMPLETED' THEN COALESCE(completed_at, ?) ELSE completed_at END,
                    format = ?,
                    current_innings = ?,
                    current_score = ?,
                    current_wickets = ?,
                    current_overs = ?,
                    current_balls = ?,
                    weather_condition = ?,
                    rain_probability_pct = ?,
                    overs_lost = ?,
                    dls_target = ?,
                    current_striker_id = ?,
                    current_non_striker_id = ?,
                    current_bowler_id = ?,
                    p_team_a = ?,
                    p_team_b = ?,
                    p_draw = ?,
                    target_runs = ?,
                    toss_winner_id = ?,
                    toss_decision = ?,
                    last_wpa_swing = ?,
                    last_event_description = ?,
                    is_stumps = ?,
                    stumps_day = ?,
                    stumps_label = ?,
                    innings_1_team_id = ?,
                    innings_1_score = ?,
                    innings_1_wickets = ?,
                    innings_1_overs = ?,
                    innings_2_team_id = ?,
                    innings_2_score = ?,
                    innings_2_wickets = ?,
                    innings_2_overs = ?,
                    innings_3_team_id = ?,
                    innings_3_score = ?,
                    innings_3_wickets = ?,
                    innings_3_overs = ?,
                    innings_4_team_id = ?,
                    innings_4_score = ?,
                    innings_4_wickets = ?,
                    innings_4_overs = ?,
                    match_status_text = ?,
                    active_pitch_type = ?,
                    ground_pitch_archetype = ?,
                    pitch_type = ?,
                    biggest_matchup_adv = ?,
                    par_score_projected = ?,
                    par_score_min = ?,
                    par_score_max = ?,
                    batting_tank_pct = ?,
                    bowling_tank_pct = ?,
                    live_pitch_state_json = COALESCE(?, live_pitch_state_json)
                WHERE id = ?
            """, (
                new_state,
                new_state,
                completed_iso_cb,
                match_format,
                inn_val,
                runs, wickets, overs, balls,
                weather_condition_val, rain_probability_val, overs_lost_val, dls_target_val,
                striker_id, non_striker_id, bowler_id,
                p_a, p_b, p_draw, target_val,
                toss_win_id, toss_dec,
                wpa,
                event_desc,
                is_stumps_val, stumps_day_val, stumps_lbl,
                inn_1_team_id, inn_1_score, inn_1_wickets, inn_1_overs,
                inn_2_team_id, inn_2_score, inn_2_wickets, inn_2_overs,
                inn_3_team_id, inn_3_score, inn_3_wickets, inn_3_overs,
                inn_4_team_id, inn_4_score, inn_4_wickets, inn_4_overs,
                st_text,
                detected_pitch,
                detected_pitch,
                detected_pitch,
                res.get("biggest_matchup_adv"),
                res.get("par_score_projected"),
                res.get("par_score_min"),
                res.get("par_score_max"),
                res.get("batting_tank_pct"),
                res.get("bowling_tank_pct"),
                cb_pitch_state_str,
                match_id
            ))
            await conn.commit()
            try:
                from ..main import invalidate_match_response_cache
                invalidate_match_response_cache(match_id)
            except Exception:
                pass

            if new_state == "COMPLETED":
                try:
                    from ..engine.self_learning_engine import process_completed_match_learning
                    await process_completed_match_learning(match_id, conn)
                except Exception as l_err:
                    logger.warning(f"Self-learning execution encountered error for {match_id}: {l_err}")

            async with conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)) as c:
                updated_match = dict(await c.fetchone())

            if updated_match.get("format") == "TEST" and (updated_match.get("is_stumps") or "stumps" in str(updated_match.get("match_status_text", "")).lower()):
                st_day = int(updated_match.get("stumps_day") or 4)
                days_left = max(0, 5 - st_day)
                min_match_ov = float(days_left * 90.0)
                updated_match["min_overs_remaining"] = min_match_ov
                updated_match["overs_left_today"] = 0.0
                updated_match["total_match_overs_remaining"] = min_match_ov

            broadcast_payload = {
                "type": "CRICBUZZ_LIVE_INGESTED",
                "match": updated_match,
                "delivery": {
                    "over": overs,
                    "ball": balls,
                    "score": f"{runs}/{wickets}",
                    "commentary": event_desc,
                    "p_team_a": p_a,
                    "wpa": wpa
                },
                "pitch_intelligence": res.get("pitch_intelligence"),
                "crease_duel": res.get("crease_duel"),
                "resource_tanks": res.get("resource_tanks"),
                "target_chase_dynamics": res.get("target_chase_dynamics"),
                "scraped": scraped
            }
            if self.broadcast_func:
                await self.broadcast_func(match_id, broadcast_payload)
                # Also send NEW_DELIVERY event for listeners expecting delivery payload
                await self.broadcast_func(match_id, {
                    "type": "NEW_DELIVERY",
                    "match": updated_match,
                    "delivery": broadcast_payload["delivery"]
                })

            return {
                "status": "success",
                "scraped": scraped,
                "tree_view": tree_text,
                "parsed_components": parsed,
                "match": updated_match,
                "stage4": res
            }
        finally:
            await conn.close()
