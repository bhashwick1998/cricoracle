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
                if wkts_list:
                    wkts += len(wkts_list)
                    wkt_kind = str(wkts_list[0].get("kind") or "wicket")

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
                    "extra_type": extra_type,
                    "is_wicket": is_wkt,
                    "wicket_type": wkt_kind,
                    "score_after": score,
                    "wickets_after": wkts,
                    "inn1_score": inn1_total if inn_idx == 2 else None,
                    "target_runs": (inn1_total + 1) if (inn_idx == 2 and inn1_total is not None) else None,
                    "commentary": cmt,
                })
        if inn_idx == 1:
            inn1_total = score
    return steps


async def _reset_replay_db(conn, data: Dict[str, Any]) -> None:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    await conn.execute(
        """
        INSERT OR IGNORE INTO venues (id, name, city, country, region_cluster, pitch_type, avg_first_innings_score_t20)
        VALUES ('christchurch', 'Hagley Oval', 'Christchurch', 'New Zealand', 'sena', 'flat', 172)
        """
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
            1, 0, 0, 0, 0, NULL, 45.0, 55.0, 0.0, 45.0, 45.0, 45.0,
            172, 152, 192, 0.0,
            'Replay Live from Ball 1 • India chose to field',
            'Match starting at Hagley Oval, Christchurch (Ball 1)',
            'NZ', 0, 0, 0.0
        )
        """,
        (REPLAY_MATCH_ID, now_iso),
    )

    players_map = data.get("info", {}).get("players", {})
    for team_name, team_code in (("New Zealand", "NZ"), ("India", "IND")):
        for idx, pname in enumerate(players_map.get(team_name, []), start=1):
            pid = _slug_player_id(pname, team_code)
            role = "bowler" if idx >= 8 else ("all_rounder" if idx >= 6 else "batter")
            await conn.execute(
                """
                INSERT OR IGNORE INTO players (id, name, team_id, role, batting_hand, bowling_style)
                VALUES (?, ?, ?, ?, 'RHB', 'RMF')
                """,
                (pid, pname, team_code, role),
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

    await asyncio.sleep(5.0)
    while True:
        try:
            conn = await get_db_fn()
            try:
                await _reset_replay_db(conn, data)
            finally:
                await conn.close()
            invalidate_cache_fn(REPLAY_MATCH_ID)

            p_a = 45.0
            prev_s, prev_w, prev_o, prev_b, prev_i = 0, 0, 0, 0, 1

            for idx, st in enumerate(steps):
                await asyncio.sleep(5.0)
                inn_idx = st["innings"]
                res = calculate_stage4_live(
                    match_format="T20I",
                    innings=inn_idx,
                    score=st["score_after"],
                    wickets=st["wickets_after"],
                    overs=st["over"],
                    balls=st["ball"],
                    target=st["target_runs"],
                    innings_1_score=st["inn1_score"],
                    striker={"id": st["striker_id"], "name": st["striker_name"]},
                    non_striker={"id": st["non_striker_id"], "name": st["non_striker_name"]},
                    bowler={"id": st["bowler_id"], "name": st["bowler_name"]},
                    dugout_players=[],
                    bowlers_list=[],
                    team_a="NZ",
                    team_b="IND",
                    team_a_batting=(inn_idx == 1),
                    p0_pre_match=45.0,
                    previous_p_team_a=p_a,
                    live_pitch_type="flat",
                    venue_name="Hagley Oval, Christchurch",
                    historical_venue_par=172.0,
                    prev_score=prev_s,
                    prev_wickets=prev_w,
                    prev_overs=prev_o,
                    prev_balls=prev_b,
                    prev_innings=prev_i,
                    is_progress_step=True,
                )
                p_a = float(res["p_team_a"])
                p_b = float(res["p_team_b"])
                wpa = float(res["wpa"])
                par_proj = res.get("par_score_projected", 172)
                par_min = res.get("par_score_min", 152)
                par_max = res.get("par_score_max", 192)
                is_final_ball = idx == len(steps) - 1

                if is_final_ball:
                    p_a, p_b = 0.0, 100.0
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
