"""
Temporary Cricsheet Live Replay Manager for 1539432 (NZ vs IND 1st T20I, 22 Oct 2026).
Streams the match delivery-by-delivery from Ball 1 on the live site.
"""

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("cricoracle.replay")

REPLAY_MATCH_ID = "m_replay_nz_ind_2026_t20_1"
REPLAY_JSON_PATH = Path(__file__).resolve().parent.parent / "data" / "replay_nz_ind_1539432.json"
_replay_task: Optional[asyncio.Task] = None


def _slug_player_id(name: str, team_code: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"replay_{team_code.lower()}_{clean}"


def _flatten_cricsheet_deliveries(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    innings_list = data.get("innings", [])
    inn1_total = None

    for inn_idx, inn in enumerate(innings_list, start=1):
        score = 0
        wkts = 0
        bat_team = "NZ" if inn_idx == 1 else "IND"
        bowl_team = "IND" if inn_idx == 1 else "NZ"
        for ov_entry in inn.get("overs", []):
            ov = int(ov_entry.get("over", 0))
            legal_b = 0
            for d in ov_entry.get("deliveries", []):
                runs_obj = d.get("runs", {})
                runs_bat = int(runs_obj.get("batter", 0))
                runs_ext = int(runs_obj.get("extras", 0))
                runs_tot = int(runs_obj.get("total", runs_bat + runs_ext))
                extras_dict = d.get("extras", {})
                is_legal = "wides" not in extras_dict and "noballs" not in extras_dict
                if is_legal:
                    legal_b += 1

                extra_type = "none"
                if "wides" in extras_dict:
                    extra_type = "wide"
                elif "noballs" in extras_dict:
                    extra_type = "noball"
                elif "legbyes" in extras_dict:
                    extra_type = "legbye"
                elif "byes" in extras_dict:
                    extra_type = "bye"

                score += runs_tot
                wkts_list = d.get("wickets") or []
                is_wkt = 1 if wkts_list else 0
                wkt_kind = "none"
                players_out = []
                if wkts_list:
                    wkts += len(wkts_list)
                    wkt_kind = str(wkts_list[0].get("kind") or "wicket")
                    players_out = [str(w.get("player_out") or "") for w in wkts_list if w.get("player_out")]

                disp_ov = ov + (1 if legal_b == 6 else 0)
                disp_b = 0 if legal_b == 6 else legal_b

                striker = str(d.get("batter") or "")
                non_striker = str(d.get("non_striker") or "")
                bowler = str(d.get("bowler") or "")

                if is_wkt:
                    outcome_txt = f"OUT ({wkt_kind})"
                elif extra_type != "none":
                    outcome_txt = f"{runs_tot} ({extra_type})"
                elif runs_tot == 0:
                    outcome_txt = "no run"
                elif runs_tot == 1:
                    outcome_txt = "1 run"
                elif runs_tot == 4:
                    outcome_txt = "FOUR"
                elif runs_tot == 6:
                    outcome_txt = "SIX"
                else:
                    outcome_txt = f"{runs_tot} runs"

                cmt = f"{ov}.{legal_b if legal_b > 0 else 1} {bowler} to {striker}, {outcome_txt}"

                steps.append({
                    "innings": inn_idx,
                    "over": disp_ov,
                    "ball": disp_b,
                    "bat_team": bat_team,
                    "bowl_team": bowl_team,
                    "striker_name": striker,
                    "non_striker_name": non_striker,
                    "bowler_name": bowler,
                    "striker_id": _slug_player_id(striker, bat_team),
                    "non_striker_id": _slug_player_id(non_striker, bat_team),
                    "bowler_id": _slug_player_id(bowler, bowl_team),
                    "runs_batter": runs_bat,
                    "extras": runs_ext,
                    "runs_total": runs_tot,
                    "is_wide": ("wides" in extras_dict),
                    "is_noball": ("noballs" in extras_dict),
                    "extra_type": extra_type,
                    "is_wicket": is_wkt,
                    "wicket_type": wkt_kind,
                    "players_out": players_out,
                    "score_after": score,
                    "wickets_after": wkts,
                    "inn1_score": inn1_total if inn_idx == 2 else None,
                    "target_runs": (inn1_total + 1) if (inn_idx == 2 and inn1_total is not None) else None,
                    "commentary": cmt,
                })
        if inn_idx == 1:
            inn1_total = score
    return steps


def build_replay_context(data: Dict[str, Any]) -> Dict[str, Any]:
    """Builds Stage 3 pre-match priors and resolved 11-player XI objects for replay."""
    from .render_analytics_bridge import _load_players_cache
    from .stage3_ground_pitch_model import (
        compute_stage3_dual_first_innings_projections,
        load_stage3_calibrated_priors,
        normalize_venue_key,
    )

    info = data.get("info", {})
    dt = str((info.get("dates") or [""])[0])
    reg = info.get("registry", {}).get("people", {})
    players_map = info.get("players", {})
    p_cache = _load_players_cache("T20")

    xis: Dict[str, List[Dict[str, Any]]] = {}
    for team_name, team_code in (("New Zealand", "NZ"), ("India", "IND")):
        team_xi: List[Dict[str, Any]] = []
        for idx, pname in enumerate(players_map.get(team_name, [])[:11]):
            cid = str(reg.get(pname, "") or "")
            rec = p_cache.get(cid, {})
            pid = _slug_player_id(pname, team_code)
            raw_role = str(rec.get("player_role") or "").lower()
            if "bowl" in raw_role:
                role = "bowler"
            elif "all" in raw_role:
                role = "all_rounder"
            elif raw_role:
                role = "batter"
            else:
                role = "bowler" if idx >= 8 else ("all_rounder" if idx >= 6 else "batter")
            team_xi.append({
                "id": cid or pid,
                "db_id": pid,
                "cricsheet_id": cid,
                "render_id": cid,
                "name": pname,
                "country": team_name,
                "team_id": team_code,
                "batting_order": idx + 1,
                "is_confirmed_xi": 1,
                "role": role,
                "bowling_style": rec.get("bowling_style") or "RF",
                "batting_hand": "left" if "left" in str(rec.get("batting_style") or "").lower() else "right",
            })
        xis[team_code] = team_xi

    priors = load_stage3_calibrated_priors()
    venue_name = str(info.get("venue") or "Hagley Oval, Christchurch")
    city_name = str(info.get("city") or "Christchurch")
    dual = compute_stage3_dual_first_innings_projections(
        fmt="T20I",
        team_a_id="NZ",
        team_b_id="IND",
        xi_a=xis["NZ"],
        xi_b=xis["IND"],
        venue_name=venue_name,
        city=city_name,
        toss_winner_id="IND",
        toss_decision="field",
        match_date=dt,
        priors=priors,
    )
    p0_nz = float(dual.get("p0_team_a", 50.0))
    vkey = normalize_venue_key(venue_name)
    v_meta = priors.get("T20I", {}).get("venues", {}).get(vkey, {})
    proj1 = dual.get("if_team_a_bats_first", {})
    par_proj = int(round(float(proj1.get("projected_score") or 172)))
    hist_par = float(v_meta.get("mean") or priors.get("T20I", {}).get("overall_mean") or par_proj)

    return {
        "xis": xis,
        "p_cache": p_cache,
        "registry": reg,
        "p0_pre_match": p0_nz,
        "hist_venue_par": hist_par,
        "par_proj": par_proj,
        "par_min": int(round(float(proj1.get("min_score") or max(90, par_proj - 30)))),
        "par_max": int(round(float(proj1.get("max_score") or (par_proj + 30)))),
    }


async def _reset_replay_db(conn, data: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p0_a = round(float(ctx["p0_pre_match"]), 1)
    p0_b = round(100.0 - p0_a, 1)
    hist_par_i = int(round(float(ctx["hist_venue_par"])))
    par_proj = int(ctx["par_proj"])
    par_min = int(ctx["par_min"])
    par_max = int(ctx["par_max"])
    await conn.execute(
        """
        INSERT OR IGNORE INTO venues (id, name, city, country, region_cluster, pitch_type, avg_first_innings_score_t20)
        VALUES ('christchurch', 'Hagley Oval', 'Christchurch', 'New Zealand', 'sena', 'flat', ?)
        """,
        (hist_par_i,),
    )
    await conn.execute("DELETE FROM match_deliveries WHERE match_id = ?", (REPLAY_MATCH_ID,))
    await conn.execute("DELETE FROM match_squads WHERE match_id = ?", (REPLAY_MATCH_ID,))
    await conn.execute("DELETE FROM matches WHERE id = ?", (REPLAY_MATCH_ID,))

    await conn.execute(
        """
        INSERT INTO matches (
            id, series_name, format, team_a_id, team_b_id, venue_id, scheduled_start,
            is_day_night, state, toss_winner_id, toss_decision,
            current_innings, current_score, current_wickets, current_overs, current_balls,
            target_runs, p_team_a, p_team_b, p_draw, p1_macro, p2_squad, p0_pre_match,
            par_score_projected, par_score_min, par_score_max, last_wpa_swing,
            match_status_text, last_event_description, innings_1_team_id,
            innings_1_score, innings_1_wickets, innings_1_overs
        ) VALUES (
            ?, 'India tour of New Zealand 2026 - 1st T20I (Replay)', 'T20I', 'NZ', 'IND',
            'christchurch', ?, 1, 'LIVE_BALL_BY_BALL', 'IND', 'field',
            1, 0, 0, 0, 0, NULL, ?, ?, 0.0, ?, ?, ?,
            ?, ?, ?, 0.0,
            'Replay Live from Ball 1 • India chose to field',
            'Match starting at Hagley Oval, Christchurch (Ball 1)',
            'NZ', 0, 0, 0.0
        )
        """,
        (REPLAY_MATCH_ID, now_iso, p0_a, p0_b, p0_a, p0_a, p0_a, par_proj, par_min, par_max),
    )

    for team_code in ("NZ", "IND"):
        for idx, p_obj in enumerate(ctx["xis"].get(team_code, []), start=1):
            pid = p_obj["db_id"]
            pname = p_obj["name"]
            role = p_obj["role"]
            cid_val = str(p_obj.get("cricsheet_id") or "").strip() or None
            rid_val = str(p_obj.get("render_id") or cid_val or "").strip() or None
            await conn.execute(
                """
                INSERT INTO players (id, name, team_id, role, batting_hand, bowling_style, cricsheet_id, render_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    cricsheet_id = COALESCE(NULLIF(excluded.cricsheet_id, ''), players.cricsheet_id),
                    render_id = COALESCE(NULLIF(excluded.render_id, ''), players.render_id)
                """,
                (pid, pname, team_code, role, p_obj["batting_hand"], p_obj["bowling_style"], cid_val, rid_val),
            )
            await conn.execute(
                """
                INSERT INTO match_squads (match_id, team_id, player_id, is_in_squad, is_probable_xi, is_confirmed_xi, batting_order)
                VALUES (?, ?, ?, 1, 1, 1, ?)
                """,
                (REPLAY_MATCH_ID, team_code, pid, idx),
            )
    await conn.commit()


async def _replay_loop(get_db_fn: Callable, invalidate_cache_fn: Callable, ws_manager_obj: Any) -> None:
    from .stage4_live import calculate_stage4_live

    if not REPLAY_JSON_PATH.exists():
        logger.warning(f"Replay JSON not found at {REPLAY_JSON_PATH}")
        return
    data = json.loads(REPLAY_JSON_PATH.read_text(encoding="utf-8"))
    steps = _flatten_cricsheet_deliveries(data)
    if not steps:
        return
    ctx = build_replay_context(data)

    await asyncio.sleep(5.0)
    while True:
        try:
            conn = await get_db_fn()
            try:
                await _reset_replay_db(conn, data, ctx)
            finally:
                await conn.close()
            invalidate_cache_fn(REPLAY_MATCH_ID)

            p0_pre = float(ctx["p0_pre_match"])
            hist_par = float(ctx["hist_venue_par"])
            p_a = p0_pre
            prev_s, prev_w, prev_o, prev_b, prev_i = 0, 0, 0, 0, 1
            out_by_inn: Dict[int, set] = {1: set(), 2: set()}
            delivs_by_inn: Dict[int, List[Dict[str, Any]]] = {1: [], 2: []}

            for idx, st in enumerate(steps):
                await asyncio.sleep(5.0)
                inn_idx = st["innings"]
                bat_code = st["bat_team"]
                bowl_code = st["bowl_team"]
                bat_xi = ctx["xis"].get(bat_code, [])
                bowl_xi = ctx["xis"].get(bowl_code, [])

                for p_out in st.get("players_out") or []:
                    out_by_inn[inn_idx].add(p_out)
                by_name_bat = {p["name"]: p for p in bat_xi}
                by_name_bowl = {p["name"]: p for p in bowl_xi}
                st_obj = by_name_bat.get(st["striker_name"], {"id": st["striker_id"], "name": st["striker_name"]})
                ns_obj = by_name_bat.get(st["non_striker_name"], {"id": st["non_striker_id"], "name": st["non_striker_name"]})
                bw_obj = by_name_bowl.get(st["bowler_name"], {"id": st["bowler_id"], "name": st["bowler_name"]})
                dugout = [
                    p for p in bat_xi
                    if p["name"] not in out_by_inn[inn_idx] and p["name"] not in (st["striker_name"], st["non_striker_name"])
                ]
                bowlers = [p for p in bowl_xi if p.get("role") in ("bowler", "all_rounder")][:6] or bowl_xi[5:]

                cid_bw = str(ctx["registry"].get(st["bowler_name"], "") or "")
                bstyle = str(ctx["p_cache"].get(cid_bw, {}).get("bowling_style") or bw_obj.get("bowling_style") or "")
                delivs_by_inn[inn_idx].append({
                    "innings": inn_idx,
                    "over": max(0, st["over"] - (1 if st["ball"] == 0 and st["over"] > 0 else 0)),
                    "ball": st["ball"] if st["ball"] > 0 else 6,
                    "runs": st["runs_total"],
                    "runs_batter": st["runs_batter"],
                    "batter_runs": st["runs_batter"],
                    "extras_runs": st["extras"],
                    "is_wide": st["is_wide"],
                    "is_noball": st["is_noball"],
                    "is_wicket": st["is_wicket"],
                    "wicket_kind": st.get("wicket_type"),
                    "bowling_style": bstyle,
                    "commentary_text": st.get("commentary"),
                })

                res = calculate_stage4_live(
                    match_format="T20I",
                    innings=inn_idx,
                    score=st["score_after"],
                    wickets=st["wickets_after"],
                    overs=st["over"],
                    balls=st["ball"],
                    target=st["target_runs"],
                    innings_1_score=st["inn1_score"],
                    striker=st_obj,
                    non_striker=ns_obj,
                    bowler=bw_obj,
                    dugout_players=dugout,
                    bowlers_list=bowlers,
                    team_a="NZ",
                    team_b="IND",
                    team_a_batting=(inn_idx == 1),
                    p0_pre_match=p0_pre,
                    previous_p_team_a=p_a,
                    live_pitch_type="flat",
                    venue_name="Hagley Oval, Christchurch",
                    historical_venue_par=hist_par,
                    is_day_night=True,
                    deliveries=delivs_by_inn[inn_idx],
                    prev_score=prev_s,
                    prev_wickets=prev_w,
                    prev_overs=prev_o,
                    prev_balls=prev_b,
                    prev_innings=prev_i,
                    is_progress_step=True,
                )
                prev_pa_replay = float(p_a)
                p_a = float(res["p_team_a"])
                p_b = float(res["p_team_b"])
                wpa = float(res["wpa"])
                par_proj = res.get("par_score_projected", 172)
                par_min = res.get("par_score_min", 152)
                par_max = res.get("par_score_max", 192)
                is_final_ball = idx == len(steps) - 1

                if is_final_ball:
                    p_a, p_b = 0.0, 100.0
                    wpa = round(p_a - prev_pa_replay, 1)
                    st_text = "India won by 4 wickets (with 2 balls remaining)"
                elif inn_idx == 2 and st["target_runs"]:
                    need = max(0, st["target_runs"] - st["score_after"])
                    balls_rem = max(0, 120 - (st["over"] * 6 + st["ball"]))
                    st_text = f"India need {need} runs in {balls_rem} balls"
                else:
                    st_text = f"NZ {st['score_after']}/{st['wickets_after']} ({st['over']}.{st['ball']} ov)"

                ov_dec_disp = round(float(st["over"]) + float(st["ball"]) / 10.0, 1)
                conn = await get_db_fn()
                try:
                    await conn.execute(
                        """
                        UPDATE matches SET
                            state = 'LIVE_BALL_BY_BALL',
                            current_innings = ?,
                            current_score = ?,
                            current_wickets = ?,
                            current_overs = ?,
                            current_balls = ?,
                            target_runs = ?,
                            current_striker_id = ?,
                            current_non_striker_id = ?,
                            current_bowler_id = ?,
                            p_team_a = ?,
                            p_team_b = ?,
                            p_draw = 0.0,
                            par_score_projected = ?,
                            par_score_min = ?,
                            par_score_max = ?,
                            last_wpa_swing = ?,
                            match_status_text = ?,
                            last_event_description = ?,
                            innings_1_score = COALESCE(?, innings_1_score),
                            innings_1_wickets = CASE WHEN ? = 1 THEN ? ELSE innings_1_wickets END,
                            innings_1_overs = CASE WHEN ? = 1 THEN ? ELSE innings_1_overs END,
                            innings_2_team_id = CASE WHEN ? = 2 THEN 'IND' ELSE innings_2_team_id END,
                            innings_2_score = CASE WHEN ? = 2 THEN ? ELSE innings_2_score END,
                            innings_2_wickets = CASE WHEN ? = 2 THEN ? ELSE innings_2_wickets END,
                            innings_2_overs = CASE WHEN ? = 2 THEN ? ELSE innings_2_overs END
                        WHERE id = ?
                        """,
                        (
                            inn_idx, st["score_after"], st["wickets_after"], st["over"], st["ball"],
                            st["target_runs"], st["striker_id"], st["non_striker_id"], st["bowler_id"],
                            p_a, p_b, par_proj, par_min, par_max, wpa, st_text, st["commentary"],
                            st["score_after"] if inn_idx == 1 else st["inn1_score"],
                            inn_idx, st["wickets_after"],
                            inn_idx, ov_dec_disp,
                            inn_idx,
                            inn_idx, st["score_after"],
                            inn_idx, st["wickets_after"],
                            inn_idx, ov_dec_disp,
                            REPLAY_MATCH_ID,
                        ),
                    )
                    await conn.execute(
                        """
                        INSERT INTO match_deliveries (
                            match_id, innings, over, ball, striker_id, non_striker_id, bowler_id,
                            runs_batter, extras, extra_type, is_wicket, wicket_type,
                            score_after, wickets_after, p_team_a_after, wpa, commentary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            REPLAY_MATCH_ID, inn_idx, st["over"], st["ball"],
                            st["striker_id"], st["non_striker_id"], st["bowler_id"],
                            st["runs_batter"], st["extras"], st["extra_type"],
                            st["is_wicket"], st["wicket_type"],
                            st["score_after"], st["wickets_after"], p_a, wpa, st["commentary"],
                        ),
                    )
                    await conn.commit()
                finally:
                    await conn.close()

                invalidate_cache_fn(REPLAY_MATCH_ID)
                if ws_manager_obj:
                    try:
                        await ws_manager_obj.broadcast({"type": "NEW_DELIVERY", "match_id": REPLAY_MATCH_ID})
                    except Exception:
                        pass

                prev_s, prev_w, prev_o, prev_b, prev_i = (
                    st["score_after"], st["wickets_after"], st["over"], st["ball"], inn_idx
                )

            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Replay loop error: {exc}")
            await asyncio.sleep(10.0)


def start_replay_scheduler(get_db_fn: Callable, invalidate_cache_fn: Callable, ws_manager_obj: Any) -> asyncio.Task:
    global _replay_task
    if _replay_task is None or _replay_task.done():
        _replay_task = asyncio.create_task(_replay_loop(get_db_fn, invalidate_cache_fn, ws_manager_obj))
        logger.info("Temporary Cricsheet replay scheduler started for NZ vs IND 1st T20I (1539432).")
    return _replay_task
