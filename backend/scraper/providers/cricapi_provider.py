"""
CricAPI Official Playing XI Provider & Credit-Saving Telemetry Adapter
Extracts confirmed Playing XI (11 players) exclusively when matches are about to start (~30-45 mins before first ball)
or currently live.
Strictly adheres to daily credit quotas (2,000 hits/day tier) with multi-layer deduplication and in-memory/DB caching.
API hit conservation: Automatically suspends live polling during recognised match breaks
(Lunch, Tea, Drinks, Innings Break, Stumps) to save quota.
"""

import asyncio
import os
import logging
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional
import httpx
import requests
from ...engine.cricapi_match_parser import parse_cricapi_match_state, MatchStateContext

logger = logging.getLogger("cricapi_provider")

# Test matches are disabled by default to conserve CricAPI daily rate limits (ODI & T20I only).
ENABLE_TEST_MATCH_PREDICTIONS = os.environ.get("CRICORACLE_ENABLE_TEST_MATCHES", "0").strip().lower() in ("1", "true", "yes")

# Wall-clock Test rain/bad-light halt timer (15 overs/hr = 0.25 overs/min)
_RAIN_HALT_TIMERS: Dict[str, Dict[str, Any]] = {}


def get_active_rain_halt_overs_lost(
    match_id: str,
    current_overs_lost: float = 0.0,
    now_utc: Optional[datetime] = None,
) -> float:
    """Returns effective overs_lost including live elapsed wall-clock minutes for an active rain halt."""
    timer = _RAIN_HALT_TIMERS.get(match_id)
    if not timer:
        return float(current_overs_lost or 0.0)
    now = now_utc or datetime.now(timezone.utc)
    started_at = timer["started_at"]
    elapsed_min = max(0.0, (now - started_at).total_seconds() / 60.0)
    ticked = round(float(timer.get("base_overs_lost") or 0.0) + elapsed_min * 0.25, 1)
    return min(450.0, max(float(current_overs_lost or 0.0), ticked))


async def update_test_rain_halt_timer(
    conn,
    match_id: str,
    is_rain_halt: bool,
    is_stumps: bool,
    current_overs_lost: float,
    now_utc: Optional[datetime] = None,
) -> float:
    """Starts, ticks, or clears a persistent wall-clock rain-halt timer for Test matches."""
    now = now_utc or datetime.now(timezone.utc)
    base_ol = float(current_overs_lost or 0.0)
    try:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS rain_halt_timers (match_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, base_overs_lost REAL NOT NULL DEFAULT 0.0)"
        )
    except Exception:
        pass

    if is_rain_halt and not is_stumps:
        timer = _RAIN_HALT_TIMERS.get(match_id)
        if not timer:
            try:
                async with conn.execute("SELECT started_at, base_overs_lost FROM rain_halt_timers WHERE match_id = ?", (match_id,)) as cur:
                    row = await cur.fetchone()
                if row:
                    r_d = dict(row) if not isinstance(row, tuple) else {"started_at": row[0], "base_overs_lost": row[1]}
                    timer = {
                        "started_at": datetime.fromisoformat(str(r_d["started_at"])),
                        "base_overs_lost": float(r_d["base_overs_lost"] or base_ol),
                    }
                    _RAIN_HALT_TIMERS[match_id] = timer
            except Exception:
                timer = None
        if not timer:
            timer = {"started_at": now, "base_overs_lost": base_ol}
            _RAIN_HALT_TIMERS[match_id] = timer
            try:
                await conn.execute(
                    "INSERT OR REPLACE INTO rain_halt_timers (match_id, started_at, base_overs_lost) VALUES (?, ?, ?)",
                    (match_id, now.isoformat(), base_ol),
                )
            except Exception:
                pass
        return get_active_rain_halt_overs_lost(match_id, base_ol, now_utc=now)
    else:
        if match_id in _RAIN_HALT_TIMERS:
            # Finalize any elapsed minutes before clearing
            base_ol = get_active_rain_halt_overs_lost(match_id, base_ol, now_utc=now)
            _RAIN_HALT_TIMERS.pop(match_id, None)
        try:
            await conn.execute("DELETE FROM rain_halt_timers WHERE match_id = ?", (match_id,))
        except Exception:
            pass
        return base_ol

# Dual API Key Architecture: Primary Paid (2,000 hits/day) + Fallback Free
PRIMARY_CRICAPI_KEY = os.environ.get("CRICAPI_KEY_PAID", "0cee2b6c-fc19-4253-a6f7-1db11fef9b82")
FALLBACK_CRICAPI_KEY = os.environ.get("CRICAPI_KEY_FREE", os.environ.get("CRICAPI_KEY", "d0e9f357-ae08-4700-9634-1a26bc27501b"))
CRICAPI_KEY = PRIMARY_CRICAPI_KEY
MAX_DAILY_CALLS = 1950  # 2,000 hits/day tier (with 50-call safety buffer)

# CricketData.org endpoint constants
CRICAPI_BASE_GENERIC = "https://api.cricapi.com/v1"
CRICAPI_BASE_FANTASY = "https://api.cricapi.com/v1"

class CricApiSquadProvider:
    def __init__(self, api_key: str = PRIMARY_CRICAPI_KEY, fallback_key: str = FALLBACK_CRICAPI_KEY):
        self.primary_key = api_key
        self.fallback_key = fallback_key
        self.api_key = self.primary_key
        self.call_count_today = 0
        self.exhausted_keys = set()
        self._paid_exhausted_until: Dict[str, float] = {}
        self.last_reset_day = datetime.now(timezone.utc).date()
        self.cached_match_squads: Dict[str, Dict[str, Any]] = {}
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        }

    def get_paid_live_api_key(self) -> str:
        """
        Always returns the paid CricAPI key (CRICAPI_KEY_PAID) for live match scores.
        Never rotates live score fetching onto the free fallback key.
        """
        if self.primary_key and self.primary_key != PRIMARY_CRICAPI_KEY:
            return self.primary_key.strip()
        env_paid = (os.environ.get("CRICAPI_KEY_PAID") or "").strip()
        if env_paid:
            self.primary_key = env_paid
            return env_paid
        return (self.primary_key or PRIMARY_CRICAPI_KEY).strip()

    def get_active_api_key(self) -> str:
        """Returns the primary key, or fallback key if primary is exhausted."""
        if self.primary_key not in self.exhausted_keys:
            self.api_key = self.primary_key
            return self.primary_key
        if self.fallback_key and self.fallback_key not in self.exhausted_keys:
            self.api_key = self.fallback_key
            return self.fallback_key
        return self.primary_key

    def mark_key_exhausted(self, key: str, reason: str = "quota reached", cooldown_seconds: float = 300.0):
        """Marks a key as exhausted and applies a cooldown before retrying."""
        self.exhausted_keys.add(key)
        if not hasattr(self, "_paid_exhausted_until"):
            self._paid_exhausted_until = {}
        self._paid_exhausted_until[key] = time.time() + cooldown_seconds
        logger.warning(f"CricAPI key ...{key[-6:]} marked exhausted ({reason}).")
        if key == self.primary_key and self.fallback_key:
            logger.debug(f"Non-live helpers may fail over to fallback key ...{self.fallback_key[-6:]}; live scores remain pinned to paid key.")
            self.api_key = self.fallback_key

    def _check_and_increment_quota(self, key: Optional[str] = None, force: bool = False) -> bool:
        """
        Quota Guard: Checks daily usage and resets at UTC midnight.
        Returns True if call is permitted; False if quota threshold reached.
        """
        today = datetime.now(timezone.utc).date()
        if today != self.last_reset_day:
            self.call_count_today = 0
            self.exhausted_keys.clear()
            if hasattr(self, "_paid_exhausted_until"):
                self._paid_exhausted_until.clear()
            self.api_key = self.primary_key
            self.last_reset_day = today
            logger.info("CricAPI quota counter reset for new UTC day.")

        target_k = key if key is not None else self.get_active_api_key()
        if key is not None:
            if not force and target_k in self.exhausted_keys:
                until = getattr(self, "_paid_exhausted_until", {}).get(target_k, 0.0)
                if time.time() < until:
                    logger.warning(
                        f"Paid CricAPI key ...{target_k[-6:]} is in quota cooldown. Serving cached live scores."
                    )
                    return False
        else:
            if target_k in self.exhausted_keys and len(self.exhausted_keys) >= 2:
                logger.warning("All CricAPI keys exhausted today. Preserving system stability.")
                return False

        if self.call_count_today >= MAX_DAILY_CALLS:
            logger.warning(
                f"CricAPI rate limit protection active: {self.call_count_today}/{MAX_DAILY_CALLS} calls used today."
            )
            return False

        self.call_count_today += 1
        logger.info(f"CricAPI call approved (key ...{target_k[-6:]}). Daily usage: {self.call_count_today}/{MAX_DAILY_CALLS}")
        return True

    def is_match_about_to_start(self, scheduled_start_iso: str, window_minutes: int = 45) -> bool:
        """
        Calculates if match start time is within the next 45 minutes or has just started.
        Prevents unnecessary early API calls before Playing XI is declared at toss time.
        """
        try:
            start_dt = datetime.fromisoformat(scheduled_start_iso.replace("Z", "+00:00"))
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=timezone.utc)
            now_dt = datetime.now(timezone.utc)
            delta = (start_dt - now_dt).total_seconds() / 60.0

            # Match is about to start (-15 mins past start to +window_minutes before start)
            return -120 <= delta <= window_minutes
        except Exception as e:
            logger.error(f"Error parsing match start timestamp: {e}")
            return False

    def fetch_playing_xi_for_match(
        self,
        cricapi_match_id: str,
        scheduled_start_iso: Optional[str] = None,
        force_call: bool = False
    ) -> Dict[str, Any]:
        """
        Fetches the official Playing XI (extracting 11 players per team).
        Uses /v1/match_squad, with intelligent fallback to /v1/match_scorecard if live.
        Strictly caches per match ID so it consumes at most 1 hit per match.
        """
        if not cricapi_match_id:
            return {"status": "error", "reason": "No match ID provided"}

        # 1. Deduplication: Return cached squad if already fetched
        if cricapi_match_id in self.cached_match_squads:
            logger.info(f"Returning cached Playing XI for match {cricapi_match_id} (0 API credits used).")
            return self.cached_match_squads[cricapi_match_id]

        # 2. Timing Guard: Only fetch for matches about to start unless explicitly forced
        if not force_call and scheduled_start_iso:
            if not self.is_match_about_to_start(scheduled_start_iso):
                logger.info(
                    f"Match {cricapi_match_id} is not within 45 mins of start ({scheduled_start_iso}). "
                    "Skipping CricAPI call to save daily credits."
                )
                return {
                    "status": "skipped",
                    "reason": "Match is not within toss window. Credits preserved."
                }

        # 3. Quota Guard
        if not self._check_and_increment_quota():
            return {
                "status": "error",
                "reason": "Daily API call limit reached (2,000 calls/day). Preserving system integrity."
            }

        # 4. Execute CricAPI Call: /v1/match_squad
        active_k = self.get_active_api_key()
        url = f"https://api.cricapi.com/v1/match_squad?apikey={active_k}&id={cricapi_match_id}"
        try:
            resp = requests.get(url, headers=self.headers, timeout=12)
            if resp.status_code != 200:
                logger.error(f"CricAPI request failed: HTTP {resp.status_code}")
                return {"status": "error", "reason": f"HTTP {resp.status_code}"}

            data = resp.json()
            teams_data = data.get("data", []) if data.get("status") == "success" else []
            parsed_teams = []

            if teams_data:
                for team in teams_data:
                    team_name = team.get("teamName", "Team")
                    players = team.get("players", [])

                    playing_xi = []
                    for idx, player in enumerate(players[:11], start=1):
                        p_name = player.get("name", "").strip()
                        playing_xi.append({
                            "order": idx,
                            "name": p_name,
                            "role": player.get("role", "Player"),
                            "batting_style": player.get("battingStyle", ""),
                            "bowling_style": player.get("bowlingStyle", ""),
                            "is_confirmed_xi": 1,
                            "is_probable_xi": 1
                        })

                    bench_reserves = []
                    for player in players[11:]:
                        bench_reserves.append({
                            "order": 99,
                            "name": player.get("name", "").strip(),
                            "role": player.get("role", "Player"),
                            "batting_style": player.get("battingStyle", ""),
                            "bowling_style": player.get("bowlingStyle", ""),
                            "is_confirmed_xi": 0,
                            "is_probable_xi": 0
                        })

                    parsed_teams.append({
                        "team_name": team_name,
                        "playing_xi": playing_xi,
                        "bench_reserves": bench_reserves,
                        "total_squad_count": len(players)
                    })

            # 5. Fallback for Live Matches: If match_squad returned empty, check scorecard for confirmed 11
            if not parsed_teams and self._check_and_increment_quota():
                sc_url = f"https://api.cricapi.com/v1/match_scorecard?apikey={active_k}&id={cricapi_match_id}"
                sc_resp = requests.get(sc_url, headers=self.headers, timeout=12)
                if sc_resp.status_code == 200:
                    sc_json = sc_resp.json()
                    if sc_json.get("status") == "success":
                        sc_data = sc_json.get("data", {})
                        scorecard_list = sc_data.get("scorecard", [])
                        team_players_map: Dict[str, List[str]] = {}
                        for inn in scorecard_list:
                            inn_name = inn.get("inning", "")
                            t_name = inn_name.replace(" Inning 1", "").replace(" Inning 2", "").strip()
                            t_list = team_players_map.setdefault(t_name, [])
                            for b in inn.get("batting", []):
                                nm = b.get("batsman", {}).get("name")
                                if nm and nm not in t_list:
                                    t_list.append(nm)
                            # Bowlers belong to opposition team
                            opp_team = [t for t in sc_data.get("teams", []) if t != t_name]
                            if opp_team:
                                opp_t_name = opp_team[0]
                                opp_list = team_players_map.setdefault(opp_t_name, [])
                                for bw in inn.get("bowling", []):
                                    nm = bw.get("bowler", {}).get("name")
                                    if nm and nm not in opp_list:
                                        opp_list.append(nm)

                        for t_name, plist in team_players_map.items():
                            xi = [{"order": i+1, "name": nm, "role": "Player", "is_confirmed_xi": 1, "is_probable_xi": 1} for i, nm in enumerate(plist[:11])]
                            reserves = [{"order": 99, "name": nm, "role": "Player", "is_confirmed_xi": 0, "is_probable_xi": 0} for nm in plist[11:]]
                            parsed_teams.append({
                                "team_name": t_name,
                                "playing_xi": xi,
                                "bench_reserves": reserves,
                                "total_squad_count": len(plist)
                            })

            result = {
                "status": "success",
                "match_id": cricapi_match_id,
                "teams": parsed_teams,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            if parsed_teams:
                self.cached_match_squads[cricapi_match_id] = result
            return result

        except Exception as e:
            logger.error(f"Exception during CricAPI fetch for {cricapi_match_id}: {e}")
            return {"status": "error", "reason": str(e)}

    # ------------------------------------------------------------------ #
    # BREAK DETECTION: Suspend API polling during scheduled match breaks  #
    # Covers: Lunch, Tea, Drinks, Innings Break, Stumps (Test / ODI)     #
    # Saves approx 100-250 API hits per Test match day during breaks.    #
    # ------------------------------------------------------------------ #
    BREAK_KEYWORDS = [
        "lunch", "tea break", "tea time", "drinks break",
        "innings break", "interval", "stumps", "close of play",
        "day's play", "end of day", "rain", "bad light", "covers on",
        "wet outfield", "play suspended", "play delayed",
    ]

    def is_match_in_break(self, status_text: str) -> bool:
        """
        Returns True when the match is in a known break (Lunch / Tea / Drinks /
        Innings Break / Stumps / Rain delay) so live polling can be throttled
        to save daily API hits.
        """
        if not status_text:
            return False
        st_low = status_text.lower()
        return any(k in st_low for k in self.BREAK_KEYWORDS)

    def resolve_venue_from_text(self, venue_text: str) -> Optional[str]:
        """
        Resolves authentic venue ID from CricketData.org venue name string.
        e.g. 'Bellerive Oval, Hobart' -> 'hobart'
             'Rawalpindi Cricket Stadium, Rawalpindi' -> 'rawalpindi'
             'Melbourne Cricket Ground, Melbourne' -> 'mcg'
        """
        if not venue_text:
            return None
        v_low = venue_text.lower()
        venue_map = {
            "bellerive": "hobart",
            "hobart": "hobart",
            "manuka": "canberra",
            "canberra": "canberra",
            "kardinia": "geelong",
            "geelong": "geelong",
            "mcg": "mcg",
            "melbourne": "mcg",
            "scg": "scg",
            "sydney": "scg",
            "adelaide": "adelaide",
            "perth": "perth",
            "optus": "perth",
            "gabba": "gabba",
            "brisbane": "gabba",
            "rawalpindi": "rawalpindi",
            "gaddafi": "lahore",
            "lahore": "lahore",
            "karachi": "karachi",
            "multan": "multan",
            "wankhede": "wankhede",
            "eden gardens": "eden_gardens",
            "chepauk": "chepauk",
            "chidambaram": "chepauk",
            "chinnaswamy": "chinnaswamy",
            "narendra modi": "narendra_modi",
            "ahmedabad": "narendra_modi",
            "dharamshala": "dharamshala",
            "bay oval": "bay_oval",
            "mount maunganui": "bay_oval",
            "eden park": "eden_park",
            "auckland": "eden_park",
            "basin reserve": "basin_reserve",
            "sky stadium": "wellington",
            "wellington": "wellington",
            "seddon": "seddon_park",
            "hagley": "christchurch",
            "sharjah": "sharjah",
            "dubai": "dubai_dsc",
            "galle": "galle",
            "premadasa": "premadasa",
            "colombo": "premadasa",
            "pallekele": "pallekele",
            "kandy": "pallekele",
            "lords": "lords",
            "lord's": "lords",
            "the oval": "the_oval",
            "kennington oval": "the_oval",
            "kia oval": "the_oval",
            "edgbaston": "edgbaston",
            "trent bridge": "trent_bridge",
            "headingley": "headingley",
            "old trafford": "old_trafford",
            "east london": "east_london",
            "buffalo park": "east_london",
            "kugompo": "east_london",
            "kugumpo": "east_london",
            "centurion": "centurion",
            "supersport": "centurion",
            "supersport park": "centurion",
            "wanderers": "wanderers",
            "newlands": "newlands",
            "kingsmead": "kingsmead",
            "gqeberha": "gqeberha",
            "st george": "gqeberha",
            "mangaung": "bloemfontein",
            "bloemfontein": "bloemfontein",
            "boland park": "paarl",
            "paarl": "paarl",
            "kensington oval": "kensington_oval",
            "bridgetown": "kensington_oval",
            "queen's park": "queens_park_oval",
            "queens park": "queens_park_oval",
            "university oval": "dunedin",
            "dunedin": "dunedin",
            "mirpur": "mirpur",
            "sher-e-bangla": "mirpur",
            "chattogram": "chattogram",
            "sylhet": "sylhet",
            "abu dhabi": "abu_dhabi",
            "sheikh zayed": "abu_dhabi",
            "harare": "harare"
        }
        for kw, vid in venue_map.items():
            if kw in v_low:
                return vid
        return None

    @staticmethod
    def infer_host_country_from_series(series_text: str) -> Optional[str]:
        """
        Infers the host team code from standard international series naming
        (e.g., 'New Zealand tour of Australia 2026' -> 'AUS', 'India in England' -> 'ENG')
        so fallback venue selection never picks the visiting team's home ground.
        """
        if not series_text:
            return None
        s_low = str(series_text).lower()
        host_patterns = [
            ("australia", "AUS"),
            ("new zealand", "NZ"),
            ("south africa", "SA"),
            ("west indies", "WI"),
            ("sri lanka", "SL"),
            ("england", "ENG"),
            ("india", "IND"),
            ("pakistan", "PAK"),
            ("bangladesh", "BAN"),
            ("zimbabwe", "ZIM"),
            ("ireland", "IRE"),
            ("afghanistan", "AFG"),
            ("united arab emirates", "UAE"),
            ("uae", "UAE"),
        ]
        # Primary: explicit "tour of <Country>" or "in <Country>"
        for name, code in host_patterns:
            if f"tour of {name}" in s_low or re.search(rf"\bin\s+{re.escape(name)}\b", s_low):
                return code
        return None

    @staticmethod
    def resolve_host_home_venue(host_code: Optional[str]) -> Optional[str]:
        home_venues = {
            "IND": "wankhede", "AUS": "mcg", "ENG": "lords", "SA": "centurion",
            "NZ": "wellington", "PAK": "rawalpindi", "SL": "premadasa",
            "BAN": "mirpur", "WI": "kensington_oval", "AFG": "sharjah",
            "ZIM": "harare", "IRE": "lords", "UAE": "dubai_dsc",
        }
        if not host_code:
            return None
        return home_venues.get(str(host_code).upper())

    @staticmethod
    async def ensure_venue_row(
        conn,
        venue_id: str,
        venue_name: Optional[str] = None,
        host_country: Optional[str] = None,
    ) -> None:
        """Ensures venue_id exists in the venues table before inserting/updating matches.venue_id."""
        if not venue_id:
            return
        v_nm = (venue_name or "").strip() or venue_id.replace("_", " ").title()
        city = v_nm.split(",", 1)[1].strip() if "," in v_nm else venue_id.replace("_", " ").title()
        country_map = {
            "AUS": ("Australia", "sena"),
            "NZ": ("New Zealand", "sena"),
            "ENG": ("England", "sena"),
            "SA": ("South Africa", "sena"),
            "IND": ("India", "subcontinent"),
            "PAK": ("Pakistan", "subcontinent"),
            "SL": ("Sri Lanka", "subcontinent"),
            "BAN": ("Bangladesh", "subcontinent"),
            "WI": ("West Indies", "caribbean"),
            "ZIM": ("Zimbabwe", "other"),
            "IRE": ("Ireland", "sena"),
            "UAE": ("UAE", "other"),
        }
        country, region = country_map.get(str(host_country or "").upper(), ("International", "other"))
        await conn.execute(
            "INSERT OR IGNORE INTO venues (id, name, city, country, region_cluster, pitch_type) "
            "VALUES (?, ?, ?, ?, ?, 'balanced')",
            (venue_id, v_nm, city, country, region),
        )

    def fetch_match_toss_and_venue(self, cricapi_match_id: str, force: bool = False) -> Dict[str, Any]:
        """
        Fetches official pre-match toss details and authentic venue from CricketData.org (/v1/match_info).
        Caches venue/status responses with a 5-minute TTL (10 minutes once toss is already locked)
        so polling conserves CricAPI daily credits.
        """
        if not cricapi_match_id:
            return {"status": "error", "reason": "No match ID provided"}

        cache_map = getattr(self, "_cached_match_info", None)
        if cache_map is None:
            cache_map = {}
            self._cached_match_info = cache_map
        cached = cache_map.get(cricapi_match_id)
        if not force and cached:
            ttl = 600.0 if (cached.get("toss_winner") and cached.get("venue_name")) else 300.0
            if (time.time() - cached.get("_ts", 0.0)) < ttl:
                return cached

        if not self._check_and_increment_quota():
            return cached or {"status": "error", "reason": "Daily API quota guard reached"}

        active_k = self.get_active_api_key()
        url = f"https://api.cricapi.com/v1/match_info?apikey={active_k}&id={cricapi_match_id}"
        try:
            resp = requests.get(url, headers=self.headers, timeout=10)
            if resp.status_code != 200:
                return {"status": "error", "reason": f"HTTP {resp.status_code}"}

            data = resp.json().get("data", {})
            toss_winner = data.get("tossWinner")
            toss_choice = str(data.get("tossChoice") or "").lower()
            venue_str = data.get("venue", "")
            status_str = data.get("status", "")
            
            resolved_venue_id = self.resolve_venue_from_text(venue_str)
            if not resolved_venue_id and venue_str and str(venue_str).strip():
                slug_v = re.sub(r"[^a-z0-9]+", "_", str(venue_str).lower().split(",")[0]).strip("_")
                if slug_v and slug_v not in ("tba", "tbd", "unknown"):
                    resolved_venue_id = slug_v

            # Also parse toss from status string if tossWinner field is blank
            st_low = status_str.lower()
            if not toss_winner:
                m_toss = re.search(r"([A-Za-z\s]+)\s+(?:won the toss|opt to|chose to|elected to)", st_low)
                if m_toss:
                    toss_winner = m_toss.group(1).strip()
            if not toss_choice:
                if any(k in st_low for k in ["opt to bat", "chose to bat", "elected to bat", "bat first"]):
                    toss_choice = "bat"
                elif any(k in st_low for k in ["opt to bowl", "opt to field", "chose to bowl", "chose to field", "elected to bowl", "bowl first"]):
                    toss_choice = "bowl"

            res_obj = {
                "status": "success",
                "cricapi_match_id": cricapi_match_id,
                "match_name": data.get("name", ""),
                "match_type": data.get("matchType", ""),
                "toss_winner": toss_winner,
                "toss_choice": toss_choice,
                "venue_name": venue_str,
                "venue_id": resolved_venue_id,
                "match_status": status_str,
                "teams": data.get("teams", []),
                "team_info": data.get("teamInfo", []),
                "_ts": time.time(),
            }
            cache_map[cricapi_match_id] = res_obj
            return res_obj
        except Exception as e:
            logger.error(f"Error fetching match toss/venue from CricAPI for {cricapi_match_id}: {e}")
            return {"status": "error", "reason": str(e)}

    def sync_senior_international_fixtures(self, force: bool = False) -> List[Dict[str, Any]]:
        """
        Fetches senior international fixtures from CricketData.org (cricScore).
        Filters strictly for live matches and matches starting within 3 days.
        Strictly respects the 100 hits/day quota with a 4-hour cache TTL.
        NEVER fetches live scores from this endpoint.
        """
        now = time.time()
        if not force and hasattr(self, "_cached_fixtures_time"):
            if (now - self._cached_fixtures_time) < 14400:  # 4-hour TTL
                return getattr(self, "_cached_fixtures", [])

        if not self._check_and_increment_quota():
            logger.warning("CricAPI quota guard active. Using cached fixtures.")
            return getattr(self, "_cached_fixtures", [])

        active_k = self.get_active_api_key()
        url = f"https://api.cricapi.com/v1/cricScore?apikey={active_k}"
        try:
            resp = requests.get(url, headers=self.headers, timeout=12)
            if resp.status_code != 200:
                logger.error(f"CricAPI fixtures failed: HTTP {resp.status_code}")
                return getattr(self, "_cached_fixtures", [])

            data = resp.json()
            if data.get("status") != "success":
                return getattr(self, "_cached_fixtures", [])

            # Filter strictly for senior international teams
            SENIOR_INTL = {"PAK", "SL", "IND", "NZ", "AUS", "ENG", "SA", "WI", "BAN", "AFG", "ZIM", "IRE"}
            raw_matches = data.get("data", [])
            intl_fixtures = []

            now_utc = datetime.now(timezone.utc)
            max_future = now_utc + timedelta(days=3)
            max_past = now_utc - timedelta(days=3)

            for m in raw_matches:
                t1 = (m.get("t1") or "").upper()
                t2 = (m.get("t2") or "").upper()
                
                # Check senior international
                m1 = re.search(r"\[([A-Z]{2,4})\]", t1) or re.search(r"\b([A-Z]{2,3})\b", t1)
                m2 = re.search(r"\[([A-Z]{2,4})\]", t2) or re.search(r"\b([A-Z]{2,3})\b", t2)
                c1 = m1.group(1) if m1 else t1[:3]
                c2 = m2.group(1) if m2 else t2[:3]

                # Senior national teams only (exclude A-teams, U19, and Women if requested)
                is_senior_a = c1 in SENIOR_INTL and not any(w in t1 for w in ["U19", "WOMEN", " LIONS", " A ["])
                is_senior_b = c2 in SENIOR_INTL and not any(w in t2 for w in ["U19", "WOMEN", " LIONS", " A ["])

                if is_senior_a and is_senior_b:
                    s_low = str(m.get("series") or "").lower()
                    m_type = str(m.get("matchType") or "").lower()
                    if "test" in s_low or "test" in m_type:
                        fmt = "TEST"
                    elif "odi" in s_low or "odi" in m_type or "one-day" in s_low:
                        fmt = "ODI"
                    else:
                        fmt = "T20I" 
                    if fmt == "TEST" and not ENABLE_TEST_MATCH_PREDICTIONS:
                        continue
                    is_live = bool(m.get("ms") == "live" or "live" in str(m.get("status") or "").lower())
                    
                    intl_fixtures.append({
                        "cricapi_id": m.get("id"),
                        "series_name": m.get("series"),
                        "team_a_code": c1,
                        "team_b_code": c2,
                        "team_a_name": m.get("t1"),
                        "team_b_name": m.get("t2"),
                        "format": fmt,
                        "scheduled_start": m.get("dateTimeGMT"),
                        "is_live": is_live,
                        "status_text": m.get("status")
                    })

            self._cached_fixtures = intl_fixtures
            self._cached_fixtures_time = now
            logger.info(f"Successfully cached {len(intl_fixtures)} senior international fixtures from CricAPI.")
            return intl_fixtures
        except Exception as e:
            logger.error(f"Error fetching CricAPI fixtures: {e}")
            return getattr(self, "_cached_fixtures", [])

    def parse_score_string(self, score_str: str, is_completed: bool = False, is_declared: bool = False) -> Dict[str, Any]:
        """
        Parses scores like '220/9 (43.5)', '328/10 (48.3)', '91 (33.3)', or compound Test strings '91 & 184/4 (50.0)'.
        Returns the latest/active innings runs, wickets, overs, and balls.
        """
        runs, wickets, overs, balls = 0, 0, 0, 0
        if not score_str:
            return {"runs": 0, "wickets": 0, "overs": 0, "balls": 0}
        try:
            s_clean = score_str.strip()
            if "&" in s_clean:
                s_clean = s_clean.split("&")[-1].strip()
            s_low = s_clean.lower()
            is_all_out = any(k in s_low for k in ["all out", "all-out", "allout"])

            # Extract overs and balls from parentheses e.g. (33.3) or (33.3 ov)
            m_ov = re.search(r"\(([\d.]+)\s*(?:ov)?\)", s_clean)
            if m_ov:
                ov_str = m_ov.group(1)
                if "." in ov_str:
                    o_s, b_s = ov_str.split(".")
                    overs, balls = int(o_s), int(b_s)
                else:
                    overs, balls = int(ov_str), 0

            # Extract score part (e.g. '91/10', '720/9d', '450/8dec', '91', '220/9')
            parts = s_clean.split()
            score_part = parts[0]
            m_rw = re.match(r"^(\d+)\s*[/-]\s*(\d+)(?:d|dec|\*)?$", score_part, re.IGNORECASE)
            if m_rw:
                runs, wickets = int(m_rw.group(1)), int(m_rw.group(2))
                if score_part.lower().endswith(("d", "dec")):
                    is_declared = True
            else:
                m_dig = re.match(r"^(\d+)", score_part)
                runs = int(m_dig.group(1)) if m_dig else 0
                if is_all_out or (is_completed and not is_declared):
                    wickets = 10
                else:
                    wickets = 0

            if is_all_out:
                wickets = 10
        except Exception:
            pass
        return {"runs": runs, "wickets": wickets, "overs": overs, "balls": balls}

    def fetch_live_senior_scores(self, force: bool = False) -> List[Dict[str, Any]]:
        """
        Fetches live senior international scores exclusively using CRICAPI_KEY_PAID
        (/v1/cricScore single-hit endpoint). Never falls back to the free key for live scores.

        Caches for 60 seconds in active play (<= 1,440 hits/day < 2,000 paid tier),
        90 seconds when no senior matches are live, and 5 minutes during breaks.
        """
        now = time.time()
        SENIOR_INTL = {"PAK", "SL", "IND", "NZ", "AUS", "ENG", "SA", "RSA", "WI", "BAN", "AFG", "ZIM", "IRE"}
        CODE_NORMALIZE = {"RSA": "SA", "IR": "IRE", "NET": "NED"}
        EXCLUSION_KEYWORDS = (
            "U19", "UNDER-19", "UNDER 19", "WOMEN", " W [", " LIONS",
            " A [", " A VS", " EMERGING", " LEGENDS", " MASTERS"
        )
        FINISHED_KEYWORDS = (
            "won by", "win by", "won the match", "take the game by", "takes the game by",
            "drawn", "match draw", "tied", "match tie", "abandoned", "no result",
            "called off", "concluded"
        )

        def parse_matches_list(raw_matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            live_matches: List[Dict[str, Any]] = []
            finished_matches: List[Dict[str, Any]] = []
            for m in raw_matches:
                t1 = (m.get("t1") or "").upper()
                t2 = (m.get("t2") or "").upper()
                ser_up = (m.get("series") or "").upper()
                if any(w in t1 or w in t2 or w in ser_up for w in EXCLUSION_KEYWORDS):
                    continue
                if t1.rstrip().endswith(" A") or t2.rstrip().endswith(" A"):
                    continue

                m1 = re.search(r"\[([A-Z]{2,4})\]", t1) or re.search(r"\b([A-Z]{2,3})\b", t1)
                m2 = re.search(r"\[([A-Z]{2,4})\]", t2) or re.search(r"\b([A-Z]{2,3})\b", t2)
                c1_raw = m1.group(1) if m1 else t1[:3]
                c2_raw = m2.group(1) if m2 else t2[:3]
                c1 = CODE_NORMALIZE.get(c1_raw, c1_raw)
                c2 = CODE_NORMALIZE.get(c2_raw, c2_raw)

                if c1 in SENIOR_INTL and c2 in SENIOR_INTL:
                    ms = (m.get("ms") or "").strip().lower()
                    status_text = m.get("status") or ""
                    st_low = status_text.lower()
                    mt_low = str(m.get("matchType") or "").strip().lower()
                    if not ENABLE_TEST_MATCH_PREDICTIONS and (
                        "test" in mt_low
                        or "test" in ser_up.lower()
                        or any(k in st_low for k in ("day 1", "day 2", "day 3", "day 4", "day 5", "trail by", "lead by", "follow-on", "stumps"))
                    ):
                        continue

                    is_result = (ms == "result") or any(k in st_low for k in FINISHED_KEYWORDS)
                    if is_result:
                        finished_matches.append({
                            "cricapi_id": m.get("id"),
                            "series_name": m.get("series"),
                            "team_a_code": c1,
                            "team_b_code": c2,
                            "team_a_name": m.get("t1"),
                            "team_b_name": m.get("t2"),
                            "status_text": status_text,
                            "match_type": m.get("matchType"),
                            "date_time_gmt": m.get("dateTimeGMT"),
                        })
                        continue

                    raw_t1s = (m.get("t1s") or "").strip()
                    raw_t2s = (m.get("t2s") or "").strip()
                    has_score_text = bool(raw_t1s or raw_t2s)
                    live_status_kws = (
                        "need ", "opt to ", "won the toss", "day 1", "day 2", "day 3", "day 4", "day 5",
                        "trail by", "lead by", "stumps", "session", "rain", "wet outfield",
                        "lunch", "tea", "drinks", "innings break"
                    )
                    has_live_kw = any(k in st_low for k in live_status_kws)

                    if any(k in st_low for k in ("starts at", "match yet to begin", "toss at")) and not has_score_text:
                        continue
                    if ms == "fixture" and not has_score_text and not has_live_kw:
                        continue

                    is_live = bool(
                        ms == "live"
                        or has_score_text
                        or has_live_kw
                    )
                    if is_live:
                        # Determine batting/done flags accurately even when Team 2 batted first
                        _t1_decl = bool(re.search(r"\d+[/-]\d+(?:d|dec)\b|\bdec\b", raw_t1s.lower()))
                        _t2_decl = bool(re.search(r"\d+[/-]\d+(?:d|dec)\b|\bdec\b", raw_t2s.lower()))
                        _t1_raw_p = self.parse_score_string(raw_t1s, is_completed=False, is_declared=_t1_decl)
                        _t2_raw_p = self.parse_score_string(raw_t2s, is_completed=False, is_declared=_t2_decl)
                        _mt_u = str(m.get("matchType") or "").upper()
                        _fmt_cap = 50.0 if "ODI" in _mt_u else (20.0 if "T20" in _mt_u else 999.0)
                        _t1_o = float(_t1_raw_p["overs"]) + float(_t1_raw_p["balls"]) / 6.0
                        _t2_o = float(_t2_raw_p["overs"]) + float(_t2_raw_p["balls"]) / 6.0

                        _t1_toks = [c1.lower(), re.sub(r"\s*\[.*?\]", "", str(m.get("t1") or "")).strip().lower()]
                        _t2_toks = [c2.lower(), re.sub(r"\s*\[.*?\]", "", str(m.get("t2") or "")).strip().lower()]
                        _t1_in_st = any(tok and re.search(rf"\b{re.escape(tok)}\b", st_low) for tok in _t1_toks)
                        _t2_in_st = any(tok and re.search(rf"\b{re.escape(tok)}\b", st_low) for tok in _t2_toks)

                        if ms == "result" or "won by" in st_low:
                            t1_is_done, t2_is_done = bool(raw_t1s), bool(raw_t2s)
                        elif "innings break" in st_low:
                            t1_is_done = bool(raw_t1s) and not bool(raw_t2s)
                            t2_is_done = bool(raw_t2s) and not bool(raw_t1s)
                        elif any(k in st_low for k in ("need ", "trail by", "lead by")) and (_t1_in_st ^ _t2_in_st):
                            # The team mentioned in "X need Y" / "X trail by Y" is the ACTIVE batting side
                            t1_is_done = bool(_t2_in_st and raw_t1s)
                            t2_is_done = bool(_t1_in_st and raw_t2s)
                        elif raw_t1s and raw_t2s:
                            _t1_looks_done = (_t1_raw_p["wickets"] >= 10) or _t1_decl or (_t1_o >= _fmt_cap)
                            _t2_looks_done = (_t2_raw_p["wickets"] >= 10) or _t2_decl or (_t2_o >= _fmt_cap)
                            if _t2_looks_done and not _t1_looks_done:
                                t1_is_done, t2_is_done = False, True
                            elif _t1_looks_done and not _t2_looks_done:
                                t1_is_done, t2_is_done = True, False
                            else:
                                # Compare overs: a side with no "/" and full/higher overs finished first
                                t1_is_done = (_t1_o >= _t2_o)
                                t2_is_done = not t1_is_done
                        else:
                            t1_is_done = bool(raw_t1s and not raw_t2s and ("need " in st_low or "innings break" in st_low))
                            t2_is_done = bool(raw_t2s and not raw_t1s and ("need " in st_low or "innings break" in st_low))

                        t1_score = self.parse_score_string(
                            m.get("t1s", ""),
                            is_completed=t1_is_done,
                            is_declared=_t1_decl,
                        )
                        t2_score = self.parse_score_string(
                            m.get("t2s", ""),
                            is_completed=t2_is_done,
                            is_declared=_t2_decl,
                        )
                        live_matches.append({
                            "cricapi_id": m.get("id"),
                            "series_name": m.get("series"),
                            "team_a_code": c1,
                            "team_b_code": c2,
                            "team_a_name": m.get("t1"),
                            "team_b_name": m.get("t2"),
                            "team_a_score": t1_score,
                            "team_b_score": t2_score,
                            "raw_t1s": m.get("t1s"),
                            "raw_t2s": m.get("t2s"),
                            "status_text": status_text,
                            "match_type": m.get("matchType"),
                            "date_time_gmt": m.get("dateTimeGMT"),
                            "ms": ms,
                        })
            self._cached_finished_scores = finished_matches
            return live_matches

        cached_scores = getattr(self, "_cached_live_scores", None)
        cached_t = getattr(self, "_cached_live_scores_time", 0.0)
        if not force and cached_scores is not None:
            all_in_break = bool(cached_scores) and all(
                self.is_match_in_break(m.get("status_text", "")) for m in cached_scores
            )
            if all_in_break:
                cache_ttl = 120.0
            elif not cached_scores:
                cache_ttl = 90.0
            else:
                cache_ttl = 60.0
            if (now - cached_t) < cache_ttl:
                if all_in_break:
                    logger.debug("All live matches are in a break. Using cached scores (2-min break TTL).")
                return cached_scores

        paid_k = self.get_paid_live_api_key()
        if not self._check_and_increment_quota(key=paid_k, force=force):
            self._last_fetch_succeeded = False
            if cached_scores is not None and (now - cached_t) < 600.0:
                return cached_scores
            return []

        self._last_fetch_succeeded = False
        url = f"https://api.cricapi.com/v1/cricScore?apikey={paid_k}"
        try:
            with httpx.Client(timeout=8.0, headers=self.headers) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    info = data.get("info", {})
                    if data.get("status") == "success":
                        self.exhausted_keys.discard(paid_k)
                        if hasattr(self, "_paid_exhausted_until"):
                            self._paid_exhausted_until.pop(paid_k, None)
                        raw_matches = data.get("data", [])
                        live_matches = parse_matches_list(raw_matches)
                        self._cached_live_scores = live_matches
                        self._cached_live_scores_time = now
                        self._last_fetch_succeeded = True
                        logger.info(
                            f"Successfully fetched and cached {len(live_matches)} live matches from CricAPI "
                            f"(paid key ...{paid_k[-6:]}, hits: {info.get('hitsToday')}/{info.get('hitsLimit')})."
                        )
                        return live_matches
                    else:
                        reason = data.get("reason") or "status not success"
                        self.mark_key_exhausted(paid_k, reason, cooldown_seconds=300.0)
                elif resp.status_code in (401, 402, 429):
                    self.mark_key_exhausted(paid_k, f"HTTP {resp.status_code}", cooldown_seconds=300.0)
                else:
                    logger.warning(f"Live CricAPI cricScore returned HTTP {resp.status_code} (paid key ...{paid_k[-6:]}).")
        except Exception as e:
            logger.error(f"Error calling live CricAPI scores with paid key ...{paid_k[-6:]}: {e}")

        if cached_scores is not None and (now - cached_t) < 600.0:
            return cached_scores
        return []

    async def _ensure_and_insert_live_match(
        self,
        conn,
        m: Dict[str, Any],
        c1: str,
        c2: str,
        fmt: str,
        cricapi_mid: str,
    ) -> Optional[Dict[str, Any]]:
        """Creates a LIVE_BALL_BY_BALL match record when CricAPI reports a new live match."""
        team_colors = {
            "IND": "#0284c7", "AUS": "#EAB308", "ENG": "#DC2626", "SA": "#16A34A",
            "PAK": "#059669", "NZ": "#27272A", "WI": "#831843", "SL": "#1D4ED8",
            "BAN": "#047857", "AFG": "#0056B3", "ZIM": "#DC2626", "IRE": "#15803D",
        }
        home_venues = {
            "IND": "wankhede", "AUS": "mcg", "ENG": "lords", "SA": "centurion",
            "NZ": "wellington", "PAK": "rawalpindi", "SL": "premadasa",
            "BAN": "mirpur", "WI": "dubai_dsc", "AFG": "sharjah",
            "ZIM": "sharjah", "IRE": "lords",
        }
        for code, raw_name in ((c1, m.get("team_a_name")), (c2, m.get("team_b_name"))):
            clean_name = re.sub(r"\s*\[.*?\]\s*", "", str(raw_name or "")).strip() or code
            await conn.execute("""
                INSERT OR IGNORE INTO teams (id, name, short_name, color)
                VALUES (?, ?, ?, ?)
            """, (code, clean_name, code, team_colors.get(code, "#3B82F6")))

        async with conn.execute("SELECT id, name, city FROM venues") as cur:
            venue_rows = await cur.fetchall()
        venue_ids = [r[0] for r in venue_rows]
        ser_low = f"{m.get('series_name') or ''} {m.get('name') or ''} {m.get('venue') or ''} {m.get('venue_name') or ''}".lower()
        host_cc = self.infer_host_country_from_series(ser_low)

        explicit_vid = m.get("venue_id")
        if explicit_vid:
            if explicit_vid not in venue_ids:
                await self.ensure_venue_row(
                    conn,
                    explicit_vid,
                    venue_name=m.get("venue_name") or m.get("venue"),
                    host_country=host_cc,
                )
            v_id = explicit_vid
        else:
            resolved_from_text = self.resolve_venue_from_text(ser_low)
            if resolved_from_text:
                if resolved_from_text not in venue_ids:
                    if resolved_from_text == "east_london":
                        await conn.execute("""
                            INSERT OR IGNORE INTO venues (id, name, city, country, region_cluster, pitch_type, avg_first_innings_score_odi, avg_first_innings_score_t20, chase_win_pct, dew_factor, dimensions_avg_boundary_m)
                            VALUES ('east_london', 'Buffalo Park', 'East London (KuGompo City)', 'South Africa', 'sena', 'balanced', 260, 165, 0.48, 0.20, 68.0)
                        """)
                    else:
                        await self.ensure_venue_row(
                            conn,
                            resolved_from_text,
                            venue_name=m.get("venue_name") or m.get("venue"),
                            host_country=host_cc,
                        )
                v_id = resolved_from_text
            else:
                v_id = next(
                    (
                        r[0] for r in venue_rows
                        if (r[2] and str(r[2]).lower() in ser_low)
                        or (r[1] and str(r[1]).lower() in ser_low)
                    ),
                    None,
                )
            if not v_id:
                host_vid = self.resolve_host_home_venue(host_cc) if host_cc else None
                candidate = host_vid or home_venues.get(c1) or home_venues.get(c2) or "wellington"
                if candidate not in venue_ids:
                    await self.ensure_venue_row(conn, candidate, host_country=host_cc or c1)
                v_id = candidate

        series_name = m.get("series_name") or f"{c1} vs {c2} {fmt}"
        scheduled = m.get("date_time_gmt") or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        status_text = m.get("status_text") or f"Live {fmt} via CricAPI"
        try:
            from ...engine.cricsheet_pitch_intelligence import get_country_pitch_adaptability, get_ground_pitch_archetype
            init_arch = get_ground_pitch_archetype(v_id or "", fmt)
            ad_a = get_country_pitch_adaptability(c1, fmt, init_arch)
            ad_b = get_country_pitch_adaptability(c2, fmt, init_arch)
            init_diff = (ad_a - ad_b) * 0.45
            if fmt == "TEST":
                p_draw_init = 14.0
                dec_pool = 100.0 - p_draw_init
                init_pa = round(max(12.0, min(dec_pool - 12.0, dec_pool * (0.5 + init_diff / 100.0))), 1)
                init_pb = round(dec_pool - init_pa, 1)
            else:
                p_draw_init = 0.0
                init_pa = round(max(15.0, min(85.0, 50.0 + init_diff)), 1)
                init_pb = round(100.0 - init_pa, 1)
        except Exception:
            p_draw_init = 14.0 if fmt == "TEST" else 0.0
            init_pa = 44.0 if fmt == "TEST" else 51.0
            init_pb = 42.0 if fmt == "TEST" else 49.0
        par_init = 340 if fmt == "TEST" else (275 if fmt == "ODI" else 170)

        is_dn_init = 0 if fmt == "TEST" else 1
        await conn.execute("""
            INSERT OR IGNORE INTO matches (
                id, series_name, format, team_a_id, team_b_id, venue_id,
                scheduled_start, is_day_night, state, p_team_a, p_team_b, p_draw,
                p1_macro, p2_squad, p0_pre_match, par_score_projected,
                par_score_min, par_score_max, delta_squad_shift, delta_toss_shift,
                match_status_text, last_wpa_swing, last_event_description
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, 'LIVE_BALL_BY_BALL', ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, 0.0, 0.0,
                ?, 0.0, ?
            )
        """, (
            cricapi_mid, series_name, fmt, c1, c2, v_id,
            scheduled, is_dn_init, init_pa, init_pb, p_draw_init,
            init_pa, init_pa, init_pa, par_init,
            par_init - 25, par_init + 25,
            status_text, status_text,
        ))
        async with conn.execute("SELECT * FROM matches WHERE id = ?", (cricapi_mid,)) as cur:
            row = await cur.fetchone()
        return dict(row) if row else None

    async def sync_live_senior_mens_matches(self, conn) -> List[str]:
        """
        Automatically discovers and synchronizes live senior men's international matches
        between the Top 20 ICC teams from CricketData.org into the SQLite database using CRICAPI_KEY_PAID.
        Always updates existing matches and auto-inserts newly discovered live matches.
        """
        TOP_20_MAP = {
            "IND": "IND", "AUS": "AUS", "ENG": "ENG", "SA": "SA", "RSA": "SA",
            "NZ": "NZ", "PAK": "PAK", "SL": "SL", "WI": "WI", "BAN": "BAN",
            "AFG": "AFG", "ZIM": "ZIM", "IRE": "IRE", "IR": "IRE", "NED": "NED",
            "NET": "NED", "SCO": "SCO", "NAM": "NAM", "NEP": "NEP", "USA": "USA",
            "UAE": "UAE", "OMA": "OMA", "CAN": "CAN"
        }

        live_scores = await asyncio.to_thread(self.fetch_live_senior_scores)
        updated_matches = []

        for m in live_scores:
            c1_raw = m.get("team_a_code", "")
            c2_raw = m.get("team_b_code", "")
            c1 = TOP_20_MAP.get(c1_raw)
            c2 = TOP_20_MAP.get(c2_raw)

            if not c1 or not c2:
                continue

            status_text = m.get("status_text", "")
            t1_sc = m.get("team_a_score", {})
            t2_sc = m.get("team_b_score", {})
            st_low = status_text.lower()

            mt_low = str(m.get("match_type") or "").strip().lower()
            ser_low = str(m.get("series_name") or "").strip().lower()
            raw_cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(m.get("cricapi_id") or ""))
            is_real_uuid = bool(re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-", raw_cid, re.I))
            max_ov_seen = max(float(t1_sc.get("overs") or 0), float(t2_sc.get("overs") or 0))

            # Early skip for TEST matches BEFORE calling /v1/match_info to conserve daily CricAPI quota
            if not ENABLE_TEST_MATCH_PREDICTIONS and (
                "test" in mt_low
                or "test" in ser_low
                or any(k in st_low for k in ("day 1", "day 2", "day 3", "day 4", "day 5", "trail by", "lead by", "follow-on", "stumps", "session"))
                or max_ov_seen > 50.0
            ):
                continue

            # When cricScore omits matchType / venue / toss, consult cached /v1/match_info for real CricAPI fixtures
            match_info_meta: Dict[str, Any] = {}
            if is_real_uuid and (not mt_low or not any(k in ser_low for k in ("test", "t20", "odi", "one-day"))):
                match_info_meta = (await asyncio.to_thread(self.fetch_match_toss_and_venue, raw_cid)) or {}
            elif is_real_uuid:
                cached_mi = getattr(self, "_cached_match_info", {}).get(raw_cid)
                if cached_mi:
                    match_info_meta = cached_mi

            mi_name_low = str(match_info_meta.get("match_name") or "").lower()
            mi_type_low = str(match_info_meta.get("match_type") or "").lower()

            if "test" in mt_low or "test" in mi_type_low or "test" in ser_low or "test" in mi_name_low or any(
                k in st_low for k in ("day 1", "day 2", "day 3", "day 4", "day 5", "trail by", "lead by", "follow-on", "stumps", "session")
            ) or max_ov_seen > 50.0:
                fmt = "TEST"
            elif "t20" in mt_low or "t20" in mi_type_low or "t20" in ser_low or "t20" in mi_name_low:
                fmt = "T20I"
            elif "odi" in mt_low or "odi" in mi_type_low or "odi" in ser_low or "one-day" in mi_name_low or "odi" in mi_name_low:
                fmt = "ODI"
            else:
                fmt = "TEST" if "opt to " in st_low and max_ov_seen >= 50.0 else "ODI"

            if fmt == "TEST" and not ENABLE_TEST_MATCH_PREDICTIONS:
                continue

            cricapi_mid = (
                f"m_cricapi_{c1.lower()}_{c2.lower()}_{raw_cid[:16]}"
                if raw_cid else f"m_cricapi_{c1.lower()}_{c2.lower()}_{fmt.lower()}"
            )

            is_finished = any(k in st_low for k in [
                "won by", "win by", "won the match", "take the game by", "takes the game by",
                "match drawn", "drawn", "match tied", "tied", "abandoned", "no result", "concluded"
            ])

            # 1. Exact check by deterministic CricAPI match ID (never re-open a completed match)
            db_m = None
            newly_created = False
            async with conn.execute("SELECT * FROM matches WHERE id = ?", (cricapi_mid,)) as cur:
                exact_row = await cur.fetchone()
            if exact_row:
                exact_dict = dict(exact_row)
                if exact_dict.get("state") == "COMPLETED":
                    _ex_st_low = str(exact_dict.get("match_status_text") or "").lower()
                    _has_official_result = any(
                        k in _ex_st_low for k in (
                            "won by", "win by", "won the match", "take the game by", "takes the game by",
                            "match drawn", "drawn", "match tied", "tied", "abandoned", "no result", "concluded",
                        )
                    )
                    if is_finished or _has_official_result:
                        continue
                    # Self-heal: CricAPI reports the match is still LIVE and DB has no official result phrase
                    logger.warning(
                        f"Re-opening falsely COMPLETED match {cricapi_mid} ({status_text}) back to LIVE_BALL_BY_BALL."
                    )
                    await conn.execute(
                        "UPDATE matches SET state = 'LIVE_BALL_BY_BALL', completed_at = NULL WHERE id = ?",
                        (cricapi_mid,),
                    )
                    exact_dict["state"] = "LIVE_BALL_BY_BALL"
                    exact_dict["completed_at"] = None
                db_m = exact_dict

            # 2. Only fall back to canonical existing non-completed DB fixture if exact ID did not match
            if not db_m:
                async with conn.execute("""
                    SELECT * FROM matches
                    WHERE ((team_a_id = ? AND team_b_id = ?) OR (team_a_id = ? AND team_b_id = ?))
                      AND state != 'COMPLETED'
                      AND id NOT LIKE 'm_replay_%'
                      AND UPPER(format) = ?
                    ORDER BY CASE WHEN id NOT LIKE 'm_cricapi_%' THEN 0 ELSE 1 END,
                             CASE WHEN state = 'LIVE_BALL_BY_BALL' THEN 0 ELSE 1 END,
                             scheduled_start ASC
                """, (c1, c2, c2, c1, fmt)) as cur:
                    cand_rows = [dict(r) for r in await cur.fetchall()]
                max_day_diff = 6.5 if fmt == "TEST" else 2.5
                dt_api = None
                if m.get("date_time_gmt"):
                    try:
                        dt_api = datetime.fromisoformat(str(m["date_time_gmt"]).replace("Z", "+00:00"))
                        if dt_api.tzinfo is None:
                            dt_api = dt_api.replace(tzinfo=timezone.utc)
                    except Exception:
                        dt_api = None
                for cand in cand_rows:
                    if dt_api is not None and cand.get("scheduled_start"):
                        try:
                            dt_db = datetime.fromisoformat(str(cand["scheduled_start"]).replace("Z", "+00:00"))
                            if dt_db.tzinfo is None:
                                dt_db = dt_db.replace(tzinfo=timezone.utc)
                            if abs((dt_api - dt_db).total_seconds()) / 86400.0 > max_day_diff:
                                continue
                        except Exception:
                            pass
                    db_m = cand
                    break

            # 3. Auto-insert brand-new live match from CricAPI so it is shown live
            if is_real_uuid and (not match_info_meta or match_info_meta.get("status") != "success"):
                match_info_meta = (await asyncio.to_thread(self.fetch_match_toss_and_venue, raw_cid)) or {}

            if match_info_meta.get("venue_id"):
                v_id_mi = match_info_meta["venue_id"]
                v_nm_mi = (match_info_meta.get("venue_name") or "").strip() or None
                host_cc_mi = self.infer_host_country_from_series(
                    f"{match_info_meta.get('match_name') or ''} {m.get('series_name') or ''}"
                )
                await self.ensure_venue_row(conn, v_id_mi, venue_name=v_nm_mi, host_country=host_cc_mi)
                m = {**m, "venue_id": v_id_mi, "venue_name": v_nm_mi or m.get("venue_name")}

            if not db_m and not is_finished:
                if match_info_meta.get("match_name"):
                    m = {**m, "series_name": match_info_meta["match_name"]}
                db_m = await self._ensure_and_insert_live_match(conn, m, c1, c2, fmt, cricapi_mid)
                newly_created = bool(db_m)

            # --- Break-Aware API Hit Saving (only throttle unchanged already-live rows with valid Stage 4) ---
            prev_status_txt = str(db_m.get("match_status_text") or "").strip() if db_m else ""
            status_changed_pre = (prev_status_txt != str(status_text or "").strip()) if db_m else True
            venue_mismatch_pre = bool(
                db_m
                and match_info_meta.get("venue_id")
                and str(db_m.get("venue_id") or "") != str(match_info_meta.get("venue_id"))
            )
            if venue_mismatch_pre:
                status_changed_pre = True
            _db_pa_pre = float(db_m["p_team_a"]) if (db_m and db_m.get("p_team_a") is not None) else 50.0
            _db_pb_pre = float(db_m["p_team_b"]) if (db_m and db_m.get("p_team_b") is not None) else 50.0
            missing_stats_pre = bool(
                db_m
                and (
                    db_m.get("par_score_projected") is None
                    or db_m.get("p_team_a") is None
                    or db_m.get("batting_tank_pct") is None
                    or (fmt == "TEST" and abs(_db_pa_pre - 50.0) < 0.05 and float(db_m.get("p_draw") or 0.0) == 0.0)
                    or (
                        fmt == "TEST"
                        and int(db_m.get("current_innings") or 1) == 2
                        and (int(db_m.get("innings_1_score") or 0) - int(db_m.get("current_score") or 0)) >= 120
                        and int(db_m.get("current_wickets") or 0) >= 4
                        and (
                            (db_m.get("innings_2_team_id") == db_m.get("team_b_id") and _db_pa_pre < 35.0)
                            or (db_m.get("innings_2_team_id") == db_m.get("team_a_id") and _db_pb_pre < 35.0)
                        )
                    )
                )
            )
            if (
                db_m
                and not newly_created
                and not status_changed_pre
                and not missing_stats_pre
                and db_m.get("state") == "LIVE_BALL_BY_BALL"
                and self.is_match_in_break(status_text)
            ):
                break_key = f"_break_poll_{c1}_{c2}"
                last_break_poll = getattr(self, break_key, 0.0)
                now_ts = time.time()
                if (now_ts - last_break_poll) < 120.0:
                    logger.debug(
                        f"Match {c1} vs {c2} is in break ({status_text[:40]}). "
                        "Skipping sync to conserve API hits (throttled to 2-min cadence)."
                    )
                    continue
                setattr(self, break_key, now_ts)

            if db_m:
                mid = db_m["id"]
                if is_finished:
                    logger.info(f"CricAPI match concluded: {mid} ({status_text}). Marking COMPLETED.")
                    p_a_fin = float(db_m["p_team_a"]) if db_m.get("p_team_a") is not None else 50.0
                    p_b_fin = float(db_m["p_team_b"]) if db_m.get("p_team_b") is not None else round(100.0 - p_a_fin, 1)
                    p_d_fin = float(db_m.get("p_draw") or 0.0) if (db_m.get("format") or fmt) == "TEST" else 0.0
                    comp_in = {}
                    try:
                        from ...engine.cricket_rules import evaluate_match_completion
                        comp_in = evaluate_match_completion({**db_m, "match_status_text": status_text, "state": "COMPLETED"})
                        win_id_fin = comp_in.get("winning_team_id")
                        st_low_fin = str(status_text or "").lower()
                        if win_id_fin == db_m.get("team_a_id"):
                            p_a_fin, p_b_fin, p_d_fin = 100.0, 0.0, 0.0
                        elif win_id_fin == db_m.get("team_b_id"):
                            p_a_fin, p_b_fin, p_d_fin = 0.0, 100.0, 0.0
                        elif any(k in st_low_fin for k in ("draw", "drawn")):
                            p_a_fin, p_b_fin, p_d_fin = 0.0, 0.0, 100.0
                        elif any(k in st_low_fin for k in ("tied", "tie")):
                            p_a_fin, p_b_fin, p_d_fin = 50.0, 50.0, 0.0
                    except Exception:
                        pass
                    completed_iso = datetime.now(timezone.utc).isoformat()
                    await conn.execute("""
                        UPDATE matches SET
                            state = 'COMPLETED',
                            completed_at = COALESCE(completed_at, ?),
                            is_stumps = 0,
                            stumps_label = NULL,
                            p_team_a = ?,
                            p_team_b = ?,
                            p_draw = ?,
                            match_status_text = ?,
                            last_event_description = ?
                        WHERE id = ?
                    """, (completed_iso, p_a_fin, p_b_fin, p_d_fin, status_text, status_text, mid))
                    try:
                        from ...engine.cricsheet_pitch_intelligence import record_completed_match_result_async
                        from ...engine.self_learning_engine import process_completed_match_learning
                        await record_completed_match_result_async(
                            conn=conn,
                            match_id=mid,
                            match_format=db_m.get("format") or fmt,
                            team_a_id=db_m.get("team_a_id") or c1,
                            team_b_id=db_m.get("team_b_id") or c2,
                            winning_team_id=comp_in.get("winning_team_id"),
                            result_description=status_text,
                            match_date=str(db_m.get("scheduled_start") or "")[:10] or None,
                            source="cricapi_live",
                        )
                        await process_completed_match_learning(
                            mid, conn, winning_team_id=comp_in.get("winning_team_id")
                        )
                    except Exception:
                        pass
                    updated_matches.append(mid)
                else:
                    # ------------------------------------------------------------------ #
                    # ROBUST INNINGS ASSIGNMENT ENGINE                                   #
                    # Correctly handles:                                                  #
                    # 1. 1st innings: only one team has scored (r2 is None / 0)          #
                    # 2. Test 2nd innings: Team A all out (w1==10), Team B now batting   #
                    # 3. Test 2nd innings: Team B all out (w2==10), Team A now batting   #
                    # 4. Test 3rd/4th innings: preserve DB innings >= 3 & 1st/2nd totals #
                    # 5. Status-driven active-team detection ("trail by", "lead by" etc) #
                    # ------------------------------------------------------------------ #
                    w1 = int(t1_sc.get("wickets") or 0)
                    w2 = int(t2_sc.get("wickets") or 0)
                    r1 = t1_sc.get("runs")
                    r2 = t2_sc.get("runs")
                    o1 = float(t1_sc.get("overs") or 0.0)
                    o2 = float(t2_sc.get("overs") or 0.0)
                    has_t1 = bool((m.get("raw_t1s") or "").strip()) if "raw_t1s" in m else (r1 is not None)
                    has_t2 = bool((m.get("raw_t2s") or "").strip()) if "raw_t2s" in m else (r2 is not None and (r2 > 0 or w1 >= 10))

                    # Determine how many innings have been completed from wickets
                    t1_all_out = has_t1 and (w1 >= 10)
                    t2_all_out = has_t2 and (w2 >= 10)

                    db_curr_inn = int(db_m.get("current_innings") or 1)
                    db_fmt = str(db_m.get("format") or fmt).upper()
                    if db_fmt == "TEST" and db_curr_inn >= 3:
                        # Test match is already in 3rd or 4th innings (tracked by Cricbuzz / top-scraper).
                        # CricAPI /currentMatches only carries 2 team score slots, so NEVER downgrade
                        # current_innings back to 1/2 or overwrite innings_1 / innings_2 totals.
                        inn_val = db_curr_inn
                        inn_1_team = db_m.get("innings_1_team_id") or c1
                        inn_2_team = db_m.get("innings_2_team_id") or c2
                        inn_1_sc = {
                            "runs": db_m.get("innings_1_score"),
                            "wickets": db_m.get("innings_1_wickets"),
                            "overs": db_m.get("innings_1_overs"),
                        }
                        inn_2_sc = {
                            "runs": db_m.get("innings_2_score"),
                            "wickets": db_m.get("innings_2_wickets"),
                            "overs": db_m.get("innings_2_overs"),
                        }
                        expected_bat = (
                            db_m.get(f"innings_{inn_val}_team_id")
                            or (inn_1_team if inn_val == 3 else inn_2_team)
                        )
                        if expected_bat == c1:
                            bat_team, bat_sc = c1, t1_sc
                        elif expected_bat == c2:
                            bat_team, bat_sc = c2, t2_sc
                        else:
                            bat_team, bat_sc = c1, t1_sc
                    elif has_t1 and has_t2 and ((r2 or 0) > 0 or t1_all_out or o2 > 0 or (fmt.upper() != "TEST" and o1 >= (50.0 if fmt.upper() == "ODI" else 20.0))):
                        # Both teams have batted → 2nd innings in progress
                        inn_val = 2

                        lo_max_ov = 50.0 if (fmt or db_m.get("format") or "").upper() == "ODI" else 20.0
                        t1_done = t1_all_out or ((fmt or db_m.get("format") or "").upper() != "TEST" and (o1 or 0) >= lo_max_ov)
                        t2_done = t2_all_out or ((fmt or db_m.get("format") or "").upper() != "TEST" and (o2 or 0) >= lo_max_ov)
                        if t1_done and not t2_done:
                            # t1 (team-A in API) finished their innings; t2 currently batting
                            # → t1 is 1st innings scorer; t2 is active 2nd innings batter
                            bat_sc = t2_sc
                            bat_team = c2
                            inn_1_team, inn_1_sc = c1, t1_sc
                            inn_2_team, inn_2_sc = c2, t2_sc

                        elif t2_done and not t1_done:
                            # t2 (team-B in API) finished their innings; t1 currently batting
                            # → t2 is 1st innings scorer; t1 is active 2nd innings batter
                            bat_sc = t1_sc
                            bat_team = c1
                            inn_1_team, inn_1_sc = c2, t2_sc
                            inn_2_team, inn_2_sc = c1, t1_sc

                        elif any(k in st_low for k in ["lead by", "trail by", "need", "target"]):
                            # Status tells us who is batting in 2nd innings
                            # The team mentioned FIRST in "trail by X runs" is the CHASING team
                            # e.g. "South Africa trail by 86 runs" → SA is batting (chasing)
                            # We detect which team code matches the status text
                            c1_names = [c1.lower()]
                            c2_names = [c2.lower()]
                            # Add expanded team name mappings
                            TEAM_LONG = {
                                "BAN": ["bangladesh", "ban"], "SA": ["south africa", "sa"],
                                "IND": ["india", "ind"], "AUS": ["australia", "aus"],
                                "ENG": ["england", "eng"], "NZ": ["new zealand", "nz"],
                                "PAK": ["pakistan", "pak"], "SL": ["sri lanka", "sl"],
                                "WI": ["west indies", "wi"], "AFG": ["afghanistan", "afg"],
                                "ZIM": ["zimbabwe", "zim"], "IRE": ["ireland", "ire"],
                            }
                            c1_names += TEAM_LONG.get(c1, [])
                            c2_names += TEAM_LONG.get(c2, [])
                            _st_clean_wi = st_low.replace("west indies", "west_indies")
                            def _team_in_status(names_list):
                                for k in names_list:
                                    if not k:
                                        continue
                                    probe = _st_clean_wi if k == "ind" else st_low
                                    if re.search(rf"\b{re.escape(k)}\b", probe):
                                        return True
                                return False
                            c1_in_status = _team_in_status(c1_names)
                            c2_in_status = _team_in_status(c2_names)

                            if c1_in_status and not c2_in_status:
                                # c1 is the team mentioned → c1 is active (chasing/leading)
                                bat_sc = t1_sc
                                bat_team = c1
                                inn_1_team, inn_1_sc = c2, t2_sc
                                inn_2_team, inn_2_sc = c1, t1_sc
                            else:
                                # c2 is the team mentioned → c2 is active (chasing/leading)
                                bat_sc = t2_sc
                                bat_team = c2
                                inn_1_team, inn_1_sc = c1, t1_sc
                                inn_2_team, inn_2_sc = c2, t2_sc
                        else:
                            # Default: t2 is 2nd innings (most common API convention)
                            bat_sc = t2_sc
                            bat_team = c2
                            inn_1_team, inn_1_sc = c1, t1_sc
                            inn_2_team, inn_2_sc = c2, t2_sc
                    else:
                        # Only one team has batted → 1st innings
                        inn_val = 1
                        if has_t1 or not has_t2:
                            bat_sc = t1_sc
                            bat_team = c1
                        else:
                            bat_sc = t2_sc
                            bat_team = c2
                        inn_1_team, inn_1_sc = bat_team, bat_sc
                        inn_2_team, inn_2_sc = None, None

                    runs = bat_sc["runs"] if bat_sc.get("runs") is not None else (db_m.get("current_score") or 0)
                    wkts = bat_sc["wickets"] if bat_sc.get("wickets") is not None else (db_m.get("current_wickets") or 0)
                    ovs = bat_sc["overs"] if bat_sc.get("overs") is not None else (db_m.get("current_overs") or 0)
                    balls = bat_sc["balls"] if bat_sc.get("balls") is not None else (db_m.get("current_balls") or 0)

                    # Anti-score-regression guard: only compare within the SAME innings & batting team against prior score
                    prev_inn_score = db_m.get(f"innings_{inn_val}_score")
                    prev_inn_wkts = db_m.get(f"innings_{inn_val}_wickets")
                    prev_inn_team = db_m.get(f"innings_{inn_val}_team_id")
                    if inn_val == db_m.get("current_innings") and prev_inn_score is not None and prev_inn_team in (None, bat_team):
                        if runs < int(prev_inn_score):
                            runs = int(prev_inn_score)
                            wkts = int(prev_inn_wkts or 0)
                            ovs = int(db_m.get("current_overs") or 0)
                            balls = int(db_m.get("current_balls") or 0)

                    is_stumps = 1 if "stumps" in st_low else int(db_m.get("is_stumps") or 0)
                    day_m = re.search(r"day\s*([1-5])", st_low)
                    s_day = int(day_m.group(1)) if day_m else int(db_m.get("stumps_day") or 1)
                    s_lbl = f"🌙 STUMPS • DAY {s_day}" if is_stumps else None

                    # Prepare 1st & 2nd innings values (preserving fractional balls e.g. 16.4)
                    i1_team = inn_1_team or db_m.get("innings_1_team_id")
                    i1_runs = inn_1_sc.get("runs") if inn_1_sc else db_m.get("innings_1_score")
                    i1_wkts = inn_1_sc.get("wickets") if inn_1_sc else db_m.get("innings_1_wickets")
                    i1_ovs = (
                        round(float(inn_1_sc.get("overs") or 0) + float(inn_1_sc.get("balls") or 0) / 10.0, 1)
                        if inn_1_sc else db_m.get("innings_1_overs")
                    )

                    # In Test cricket or completed limited-overs 1st innings (all-out omitted like "108 (16.5)"),
                    # if Innings 1 has finished and Innings 2 is underway, Innings 1 is ALL OUT (10) unless declared!
                    m_fmt_check = str(db_m.get("format") or "").upper()
                    max_fmt_ov = 20.0 if "T20" in m_fmt_check else (50.0 if m_fmt_check == "ODI" else 999.0)
                    if inn_val >= 2 and (i1_wkts is None or int(i1_wkts) == 0) and int(i1_runs or 0) > 0:
                        if "TEST" in m_fmt_check or "test" in str(db_m.get("series_name", "")).lower():
                            if not any(k in st_low for k in ["dec", "declared", " d"]):
                                i1_wkts = 10
                                logger.info(f"Auto-corrected 1st innings wickets to 10 (all out) for {mid} in Test match.")
                        elif i1_ovs is None or float(i1_ovs) < max_fmt_ov or "all out" in st_low:
                            i1_wkts = 10
                            logger.info(f"Auto-corrected 1st innings wickets to 10 (all out) for {mid} ({m_fmt_check}).")
                    if inn_val == 1 and (wkts is None or int(wkts) == 0) and int(runs or 0) > 0:
                        if ("all out" in st_low or "innings break" in st_low or "need " in st_low) and float(ovs or 0) < max_fmt_ov:
                            wkts = 10
                            i1_wkts = 10

                    if inn_val == 1:
                        i2_team, i2_runs, i2_wkts, i2_ovs = None, None, None, None
                    else:
                        i2_team = inn_2_team or db_m.get("innings_2_team_id")
                        i2_runs = inn_2_sc.get("runs") if inn_2_sc else db_m.get("innings_2_score")
                        i2_wkts = inn_2_sc.get("wickets") if inn_2_sc else db_m.get("innings_2_wickets")
                        i2_ovs = (
                            round(float(inn_2_sc.get("overs") or 0) + float(inn_2_sc.get("balls") or 0) / 10.0, 1)
                            if inn_2_sc else db_m.get("innings_2_overs")
                        )

                    # Apply verified venue, toss & format from match_info_meta (with status_text fallback)
                    mi_vid = match_info_meta.get("venue_id")
                    mi_tw_raw = str(match_info_meta.get("toss_winner") or "").strip().lower()
                    mi_tc_raw = str(match_info_meta.get("toss_choice") or "").strip().lower()
                    if not mi_tw_raw and st_low:
                        m_toss_st = re.search(r"([a-z\s]{2,30}?)\s+(?:won the toss|opt to|opted to|chose to|elected to)", st_low)
                        if m_toss_st:
                            mi_tw_raw = m_toss_st.group(1).strip()
                    if not mi_tc_raw and st_low:
                        if any(k in st_low for k in ("opt to bat", "opted to bat", "chose to bat", "elected to bat", "bat first")):
                            mi_tc_raw = "bat"
                        elif any(k in st_low for k in ("opt to bowl", "opted to bowl", "opt to field", "opted to field", "chose to bowl", "chose to field", "elected to bowl", "bowl first")):
                            mi_tc_raw = "bowl"
                    mi_tw_code = None
                    if mi_tw_raw:
                        from ...engine.cricsheet_pitch_intelligence import normalize_team_code as _norm_tc
                        tw_guess = _norm_tc(mi_tw_raw)
                        if tw_guess in (db_m.get("team_a_id"), db_m.get("team_b_id")):
                            mi_tw_code = tw_guess
                    mi_tc_norm = "bat" if "bat" in mi_tc_raw else ("bowl" if ("bowl" in mi_tc_raw or "field" in mi_tc_raw) else None)

                    # Parse DLS, revised overs, rain delay, and bowler restrictions via CricApiMatchParser
                    _parser_payload = {
                        **m,
                        "id": raw_cid or mid,
                        "status": status_text,
                        "matchType": fmt or db_m.get("format"),
                        "r": runs,
                        "w": wkts,
                        "o": round(float(ovs) + float(balls) / 10.0, 1),
                        "score": [
                            {"r": int(runs), "w": int(wkts), "o": round(float(ovs) + float(balls) / 10.0, 1)}
                        ],
                    }
                    ctx: MatchStateContext = parse_cricapi_match_state(
                        data=_parser_payload,
                        match_id=mid,
                        match_format=fmt or db_m.get("format")
                    )

                    _fmt_up_tgt = (fmt or db_m.get("format") or "").upper()
                    tgt_runs = ctx.revised_target or ctx.target_runs or db_m.get("target_runs")
                    if _fmt_up_tgt == "TEST" and inn_val == 4 and not tgt_runs:
                        if i1_runs is not None and i2_runs is not None and db_m.get("innings_3_score") is not None:
                            tgt_runs = int(i1_runs) + int(db_m.get("innings_3_score")) - int(i2_runs) + 1
                    elif _fmt_up_tgt in ("ODI", "T20", "T20I") and inn_val == 2 and i1_runs is not None and int(i1_runs) > 0:
                        # Non-DLS limited-overs 2nd innings target is ALWAYS innings_1_score + 1
                        if not ctx.is_dls_applied:
                            tgt_runs = int(i1_runs) + 1
                        elif not tgt_runs:
                            tgt_runs = int(i1_runs) + 1
                    dls_tgt = ctx.revised_target if ctx.is_dls_applied else db_m.get("dls_target")
                    ov_lost = max(0.0, ctx.standard_max_overs - ctx.revised_max_overs) if ctx.is_reduced_overs else float(db_m.get("overs_lost") or 0.0)
                    weather_cond = "RAIN_DELAY" if (ctx.is_interrupted and not ctx.is_abandoned) else ("WASHED_OUT" if ctx.is_abandoned else (db_m.get("weather_condition") or "CLEAR"))
                    if (fmt or db_m.get("format") or "").upper() == "TEST":
                        ov_lost = await update_test_rain_halt_timer(
                            conn=conn,
                            match_id=mid,
                            is_rain_halt=bool(ctx.is_interrupted and not ctx.is_abandoned),
                            is_stumps=bool(is_stumps),
                            current_overs_lost=ov_lost,
                        )

                    i3_runs = runs if inn_val == 3 else db_m.get("innings_3_score")
                    i3_wkts = wkts if inn_val == 3 else db_m.get("innings_3_wickets")
                    i3_ovs = round(float(ovs) + float(balls) / 10.0, 1) if inn_val == 3 else db_m.get("innings_3_overs")
                    i4_runs = runs if inn_val == 4 else db_m.get("innings_4_score")
                    i4_wkts = wkts if inn_val == 4 else db_m.get("innings_4_wickets")
                    i4_ovs = round(float(ovs) + float(balls) / 10.0, 1) if inn_val == 4 else db_m.get("innings_4_overs")

                    db_inn_pre = int(db_m.get("current_innings") or 1)
                    db_ovs_pre = int(db_m.get("current_overs") or 0)
                    db_balls_pre = int(db_m.get("current_balls") or 0)
                    db_runs_pre = int(db_m.get("current_score") or 0)
                    db_wkts_pre = int(db_m.get("current_wickets") or 0)
                    prev_inn_s_raw = db_m.get(f"innings_{db_inn_pre}_score")
                    prev_inn_w_raw = db_m.get(f"innings_{db_inn_pre}_wickets")
                    prev_inn_o_raw = db_m.get(f"innings_{db_inn_pre}_overs")
                    prev_inn_o_int = int(prev_inn_o_raw or 0)
                    prev_inn_b_int = int(round((float(prev_inn_o_raw or 0) - prev_inn_o_int) * 10))

                    # Detect poisoned carry-over where current_score/wickets still holds Innings 1's total
                    # after moving to Innings 2+ (e.g. SL 311/5 stuck on IND's 2nd innings chase 223/1,
                    # or NZ 384/10 stuck on NZ's 3rd innings). Never block healing updates in that state!
                    db_i1_sc_pre = db_m.get("innings_1_score")
                    db_score_poisoned = bool(
                        db_inn_pre >= 2
                        and db_i1_sc_pre is not None
                        and db_runs_pre == int(db_i1_sc_pre)
                        and (
                            (prev_inn_s_raw is not None and int(prev_inn_s_raw) != db_runs_pre)
                            or (db_wkts_pre >= 10 and db_inn_pre >= 3)
                        )
                    )
                    if db_score_poisoned:
                        db_balls_total = prev_inn_o_int * 6 + prev_inn_b_int
                        db_runs_ref = int(prev_inn_s_raw or 0)
                        db_wkts_ref = int(prev_inn_w_raw or 0)
                    else:
                        db_balls_total = max(db_ovs_pre * 6 + db_balls_pre, prev_inn_o_int * 6 + prev_inn_b_int)
                        db_runs_ref = max(db_runs_pre, int(prev_inn_s_raw or 0))
                        db_wkts_ref = max(db_wkts_pre, int(prev_inn_w_raw or 0))
                    cricapi_balls_total = int(ovs or 0) * 6 + int(balls or 0)
                    db_has_progress = (db_inn_pre > 1 or db_balls_total > 0 or db_runs_ref > 0)
                    has_valid_prior_inn = (db_inn_pre > 1 and int(db_m.get("innings_1_score") or 0) > 0)
                    cricapi_behind_db = (
                        not newly_created
                        and not db_score_poisoned
                        and db_has_progress
                        and (
                            (has_valid_prior_inn and int(inn_val or 1) < db_inn_pre)
                            or (
                                int(inn_val or 1) == db_inn_pre
                                and (
                                    cricapi_balls_total < db_balls_total
                                    or int(runs or 0) < db_runs_ref
                                    or (
                                        cricapi_balls_total == db_balls_total
                                        and int(wkts or 0) < db_wkts_ref
                                    )
                                )
                            )
                        )
                    )
                    if cricapi_behind_db:
                        logger.debug(
                            f"Skipping lagged CricAPI update for {mid}: CricAPI inn={inn_val} {runs}/{wkts} ({ovs}.{balls}) "
                            f"is behind DB inn={db_inn_pre} {db_runs_ref}/{db_wkts_ref} ({db_balls_total // 6}.{db_balls_total % 6})."
                        )
                        continue

                    # Reconcile stale upstream "need X runs [in Y balls]" status text against exact (tgt_runs - runs)
                    if (
                        status_text
                        and tgt_runs is not None
                        and int(tgt_runs) > 0
                        and ((_fmt_up_tgt in ("ODI", "T20", "T20I") and inn_val == 2) or (_fmt_up_tgt == "TEST" and inn_val == 4))
                        and re.search(r"\b(?:needs?|requires?)\s+\d+\s+runs?\b", status_text, re.IGNORECASE)
                    ):
                        _true_need = max(0, int(tgt_runs) - int(runs or 0))
                        _rw = "run" if _true_need == 1 else "runs"
                        status_text = re.sub(
                            r"\b(needs?|requires?)\s+\d+\s+runs?\b",
                            rf"\g<1> {_true_need} {_rw}",
                            status_text,
                            count=1,
                            flags=re.IGNORECASE,
                        )
                        if _fmt_up_tgt in ("ODI", "T20", "T20I") and re.search(r"\b(?:in|from)\s+\d+\s+balls?\b", status_text, re.IGNORECASE):
                            _std_ov = 50.0 if _fmt_up_tgt == "ODI" else 20.0
                            _max_b = int(round(max(30.0 if _fmt_up_tgt != "ODI" else 120.0, (_std_ov - float(ov_lost or 0.0)) * 6.0)))
                            _tb = max(0, _max_b - (int(ovs or 0) * 6 + int(balls or 0)))
                            _bw = "ball" if _tb == 1 else "balls"
                            status_text = re.sub(
                                r"\b(in|from)\s+\d+\s+balls?\b",
                                rf"\g<1> {_tb} {_bw}",
                                status_text,
                                count=1,
                                flags=re.IGNORECASE,
                            )

                    live_start_iso = None
                    raw_dt_gmt = str(m.get("date_time_gmt") or "").strip()
                    if raw_dt_gmt:
                        live_start_iso = raw_dt_gmt if raw_dt_gmt.endswith("Z") or "+" in raw_dt_gmt else f"{raw_dt_gmt}Z"

                    await conn.execute("""
                        UPDATE matches SET
                            state = 'LIVE_BALL_BY_BALL',
                            scheduled_start = COALESCE(?, scheduled_start),
                            format = COALESCE(?, format),
                            venue_id = COALESCE(?, venue_id),
                            toss_winner_id = COALESCE(?, toss_winner_id),
                            toss_decision = COALESCE(?, toss_decision),
                            current_innings = ?,
                            current_score = ?,
                            current_wickets = ?,
                            current_overs = ?,
                            current_balls = ?,
                            target_runs = ?,
                            dls_target = ?,
                            overs_lost = ?,
                            weather_condition = ?,
                            match_status_text = ?,
                            last_event_description = COALESCE(NULLIF(NULLIF(last_event_description, ''), 'Match scheduled'), ?),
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
                            innings_3_score = ?,
                            innings_3_wickets = ?,
                            innings_3_overs = ?,
                            innings_4_score = ?,
                            innings_4_wickets = ?,
                            innings_4_overs = ?
                        WHERE id = ?
                    """, (
                        live_start_iso, fmt, mi_vid, mi_tw_code, mi_tc_norm,
                        inn_val, runs, wkts, ovs, balls, tgt_runs, dls_tgt, ov_lost, weather_cond,
                        status_text, status_text, is_stumps, s_day, s_lbl,
                        i1_team, i1_runs, i1_wkts, i1_ovs,
                        i2_team, i2_runs, i2_wkts, i2_ovs,
                        i3_runs, i3_wkts, i3_ovs,
                        i4_runs, i4_wkts, i4_ovs,
                        mid
                    ))

                    # ------------------------------------------------------------------ #
                    # WIN PROBABILITY & SCORE PROJECTION UPDATE (ball-by-ball)           #
                    # Recalculate Stage 4 probability on EVERY delivery update (runs,    #
                    # overs, or wickets change). Wicket-fall triggers mandatory refresh. #
                    # ------------------------------------------------------------------ #
                    prev_wkts = int(db_m.get("current_wickets") or 0)
                    prev_runs = int(db_m.get("current_score") or 0)
                    prev_ovs  = float(db_m.get("current_overs") or 0)
                    score_changed  = (runs != prev_runs or ovs != prev_ovs or balls != int(db_m.get("current_balls") or 0))
                    wicket_fell    = (wkts > prev_wkts)  # Strictly monotone wicket counter
                    innings_changed = (inn_val != int(db_m.get("current_innings") or 1))
                    status_changed = (str(db_m.get("match_status_text") or "").strip() != str(status_text or "").strip())
                    stumps_changed = (int(is_stumps) != int(db_m.get("is_stumps") or 0))
                    _db_pa_cur = float(db_m["p_team_a"]) if db_m.get("p_team_a") is not None else 50.0
                    _db_pb_cur = float(db_m["p_team_b"]) if db_m.get("p_team_b") is not None else 50.0
                    inverted_test_deficit = (
                        str(db_m.get("format") or fmt).upper() == "TEST"
                        and inn_val == 2
                        and i1_runs is not None
                        and (int(i1_runs) - int(runs or 0)) >= 120
                        and int(wkts or 0) >= 4
                        and (
                            (bat_team == db_m.get("team_b_id") and _db_pa_cur < 35.0)
                            or (bat_team == db_m.get("team_a_id") and _db_pb_cur < 35.0)
                        )
                    )
                    missing_live_stats = (
                        db_m.get("p_team_a") is None
                        or db_m.get("par_score_projected") is None
                        or db_m.get("batting_tank_pct") is None
                        or inverted_test_deficit
                        or int(db_m.get("par_score_projected") or 0) <= int(runs or 0)
                        or (
                            str(db_m.get("format") or fmt).upper() == "TEST"
                            and abs(_db_pa_cur - 50.0) < 0.05
                            and float(db_m.get("p_draw") or 0.0) == 0.0
                        )
                    )

                    is_pre_ball_one_ca = (
                        int(inn_val or 1) == 1
                        and int(runs or 0) == 0
                        and int(wkts or 0) == 0
                        and float(ovs or 0.0) == 0.0
                        and int(balls or 0) == 0
                    )
                    if is_pre_ball_one_ca:
                        # Pre-ball-1 (e.g., right after toss "opt to bowl"): never drift Stage 4 probabilities;
                        # keep p_team_a/p_team_b/p_draw locked to Stage 3 pre-match baseline until ball 1 is bowled.
                        await conn.execute(
                            "UPDATE matches SET last_wpa_swing = 0.0 WHERE id = ?",
                            (mid,),
                        )
                    elif newly_created or score_changed or wicket_fell or innings_changed or status_changed or stumps_changed or missing_live_stats:
                        try:
                            from ...engine.stage4_live import calculate_stage4_live
                            from ...engine.cricsheet_pitch_intelligence import get_country_pitch_adaptability, resolve_venue_dossier_context
                            from ...engine.live_pitch_classifier import LivePitchClassifier
                            from ...engine.live_dew_detector import LiveDewDetector
                            from ...engine.live_weather_service import get_venue_live_weather_bundle

                            match_format = db_m.get("format", "TEST")
                            v_id = db_m.get("venue_id", "")
                            v_name_hint = match_info_meta.get("venue_name") or v_id or db_m.get("series_name") or ""
                            try:
                                async with conn.execute("SELECT name, city FROM venues WHERE id = ?", (v_id,)) as vcur:
                                    vrow = await vcur.fetchone()
                                    if vrow and vrow[0]:
                                        v_name_hint = f"{vrow[0]}, {vrow[1]}" if vrow[1] else vrow[0]
                            except Exception:
                                pass

                            # Always preserve canonical DB team_a / team_b ordering so CricAPI alphabetical/API
                            # ordering (e.g. IND vs NZ when DB has NZ vs IND) never swaps p_team_a vs p_team_b.
                            t_a = str(db_m.get("team_a_id") or c1)
                            t_b = str(db_m.get("team_b_id") or c2)
                            team_a_batting = (bat_team == t_a)
                            bat_code = t_a if team_a_batting else t_b
                            bowl_code = t_b if team_a_batting else t_a

                            # Fetch recent DB deliveries + real squads when available
                            recent_dels: List[Dict[str, Any]] = []
                            try:
                                async with conn.execute(
                                    "SELECT innings, over, ball, runs_batter, extras, is_wicket, extra_type, commentary "
                                    "FROM match_deliveries WHERE match_id = ? ORDER BY innings ASC, over ASC, ball ASC LIMIT 300",
                                    (mid,),
                                ) as dcur:
                                    for dr in await dcur.fetchall():
                                        ex_t = str(dr[6] or "").lower()
                                        recent_dels.append({
                                            "innings": dr[0], "over": dr[1], "ball": dr[2],
                                            "runs_batter": dr[3], "extras": dr[4],
                                            "is_wicket": bool(dr[5]), "is_wide": ("wide" in ex_t),
                                            "is_noball": ("noball" in ex_t or "no-ball" in ex_t), "extra_type": dr[6],
                                            "commentary": dr[7] or "",
                                        })
                            except Exception:
                                recent_dels = []

                            real_dugout: List[Dict[str, Any]] = []
                            real_bowlers: List[Dict[str, Any]] = []
                            try:
                                async with conn.execute("""
                                    SELECT p.*, ms.team_id, ms.is_confirmed_xi, ms.batting_order,
                                           ms.is_out, ms.dismissal, ms.current_match_runs, ms.balls_faced,
                                           ms.overs_bowled, ms.wickets_taken
                                    FROM match_squads ms
                                    JOIN players p ON ms.player_id = p.id
                                    WHERE ms.match_id = ? AND ms.is_confirmed_xi = 1
                                    ORDER BY COALESCE(ms.batting_order, 99) ASC
                                """, (mid,)) as sqcur:
                                    for sr in await sqcur.fetchall():
                                        sd = dict(sr)
                                        if sd.get("team_id") == bat_code:
                                            real_dugout.append(sd)
                                        elif sd.get("team_id") == bowl_code:
                                            role_l = str(sd.get("role") or "").lower()
                                            if any(k in role_l for k in ("bowl", "all", "pacer", "spinner", "seam", "fast")) or float(sd.get("overs_bowled") or 0) > 0:
                                                real_bowlers.append(sd)
                            except Exception:
                                pass

                            # Quick pitch classification (uses DB deliveries if available + commentary)
                            import json as _json_prov
                            pitch_classifier = LivePitchClassifier()
                            pitch_eval = pitch_classifier.classify_live_pitch(
                                venue_id=v_id,
                                match_format=match_format,
                                current_overs=ovs,
                                current_balls=balls,
                                current_score=runs,
                                current_wickets=wkts,
                                deliveries=recent_dels[-36:],
                                commentary_strings=[status_text],
                                match_day=s_day,
                                previous_pitch_state=db_m.get("live_pitch_state_json"),
                            )
                            detected_pitch = pitch_eval.get("classified_pitch_type", "balanced")
                            prov_pitch_state_str = _json_prov.dumps(pitch_eval.get("pitch_state")) if pitch_eval.get("pitch_state") else None

                            t_a_adapt = get_country_pitch_adaptability(t_a, match_format, detected_pitch)
                            t_b_adapt = get_country_pitch_adaptability(t_b, match_format, detected_pitch)
                            v_ctx_prov = resolve_venue_dossier_context(v_name_hint, match_format)
                            hist_v_par = v_ctx_prov.get("venue_par")

                            # Live Weather + Dew Intelligence
                            is_dn_prov = bool(db_m.get("is_day_night")) if db_m.get("is_day_night") is not None else (match_format != "TEST")
                            live_w_bundle = (await asyncio.to_thread(get_venue_live_weather_bundle, v_name_hint, match_format)) or {}
                            if isinstance(live_w_bundle, dict):
                                if ctx.is_interrupted and not ctx.is_abandoned:
                                    live_w_bundle["is_live_interruption"] = True
                                    live_w_bundle["condition"] = weather_cond
                                    live_w_bundle["rain_probability_pct"] = max(float(live_w_bundle.get("rain_probability_pct") or 0.0), 80.0)
                                elif db_m.get("rain_probability_pct") is not None:
                                    live_w_bundle.setdefault("rain_probability_pct", float(db_m.get("rain_probability_pct") or 0.0))
                            inn1_sum_prov = {"runs": i1_runs, "overs": float(i1_ovs or (20.0 if "T20" in match_format else 50.0))} if i1_runs else None
                            dew_eval_prov = LiveDewDetector.detect_live_dew(
                                venue_id=v_name_hint or v_id,
                                is_day_night=is_dn_prov,
                                match_format=match_format,
                                innings=inn_val,
                                current_overs=float(ovs) + float(balls) / 6.0,
                                commentary_feed=[status_text],
                                weather_data=live_w_bundle,
                                deliveries=recent_dels,
                                inn_1_summary=inn1_sum_prov,
                            )
                            cal_dew_prov = float(dew_eval_prov.get("dew_factor_calibrated") or v_ctx_prov.get("dew_factor") or 0.25)

                            # Build dugout / bowlers fallback cleanly if DB has no squad rows yet
                            wkts_left = max(0, 10 - wkts)
                            ref_avg = 35.0 if match_format == "TEST" else (30.0 if match_format == "ODI" else 25.0)
                            eff_dugout = real_dugout if len(real_dugout) >= 4 else [{"t20_batting_avg": ref_avg, "batting_order": 10 - wkts_left + i + 1} for i in range(wkts_left)]
                            active_dugout = [
                                p for p in eff_dugout
                                if not int(p.get("is_out") or 0) and not str(p.get("dismissal") or "").strip()
                            ] or eff_dugout
                            eff_bowlers = real_bowlers if len(real_bowlers) >= 3 else [{"t20_economy": 7.5, "bowl_score": 55.0}] * 4

                            prev_b_prov = int(db_m.get("current_balls") or 0)
                            prev_inn_prov = int(db_m.get("current_innings") or 1)
                            first_live_hydration = newly_created or (prev_runs == 0 and float(prev_ovs or 0.0) == 0.0 and runs > 0)
                            step_prog = (score_changed or wicket_fell or innings_changed) and not is_stumps
                            stage4_res = await asyncio.to_thread(
                                calculate_stage4_live,
                                innings=inn_val,
                                score=runs,
                                wickets=wkts,
                                overs=ovs,
                                balls=balls,
                                target=tgt_runs if (match_format != "TEST" or inn_val == 4) else None,
                                striker=active_dugout[0] if active_dugout else {"balls_faced": 10, "batting_hand": "right"},
                                non_striker=active_dugout[1] if len(active_dugout) > 1 else {"balls_faced": 5, "batting_hand": "right"},
                                bowler=eff_bowlers[0] if eff_bowlers else {"bowling_style": "RF"},
                                team_a_batting=team_a_batting,
                                p0_pre_match=float(db_m["p0_pre_match"]) if db_m.get("p0_pre_match") is not None else 50.0,
                                previous_p_team_a=float(db_m["p_team_a"]) if db_m.get("p_team_a") is not None else 50.0,
                                dugout_players=eff_dugout,
                                bowlers_list=eff_bowlers,
                                team_a=t_a,
                                team_b=t_b,
                                pitch_spin_ratio=float(db_m.get("spin_wicket_ratio") or 0.40),
                                match_format=match_format,
                                live_pitch_type=detected_pitch,
                                team_a_pitch_adapt=t_a_adapt,
                                team_b_pitch_adapt=t_b_adapt,
                                innings_1_score=i1_runs,
                                innings_2_score=i2_runs,
                                match_day=s_day,
                                is_stumps=bool(is_stumps) and not first_live_hydration,
                                previous_p_draw=(float(db_m["p_draw"]) if (db_m.get("p_draw") is not None and (float(db_m["p_draw"]) > 0.0 or runs > 0 or ovs > 0)) else 18.2) if match_format == "TEST" else None,
                                is_day_night=is_dn_prov,
                                dew_factor=cal_dew_prov,
                                dew_intelligence=dew_eval_prov,
                                historical_venue_par=hist_v_par,
                                commentary=status_text,
                                scheduled_overs=ctx.revised_max_overs if ctx.is_reduced_overs else None,
                                overs_lost=ov_lost,
                                venue_name=v_name_hint,
                                prev_score=prev_runs,
                                prev_wickets=prev_wkts,
                                prev_overs=int(prev_ovs),
                                prev_balls=prev_b_prov,
                                prev_innings=prev_inn_prov,
                                is_progress_step=step_prog or first_live_hydration,
                                deliveries=recent_dels or None,
                                weather_report=live_w_bundle,
                            )

                            rain_draw_bump = (
                                match_format == "TEST"
                                and (ctx.is_interrupted or weather_cond in ("RAIN_DELAY", "HEAVY_RAIN_STOPPAGE"))
                                and float(stage4_res.get("p_draw") or 0.0) > float(db_m.get("p_draw") or 0.0) + 1.0
                            )
                            if (is_stumps or not step_prog) and not first_live_hydration and not rain_draw_bump:
                                from ...engine.stage4_live import resolve_break_frozen_probs
                                new_p_a, new_p_b, new_p_draw = resolve_break_frozen_probs(db_m, stage4_res, match_format)
                                # Zero WPA on stumps/breaks, but preserve the last active delivery's WPA across idle polls
                                new_wpa = 0.0 if is_stumps else float(db_m.get("last_wpa_swing") or 0.0)
                            else:
                                new_p_a = stage4_res.get("p_team_a", float(db_m["p_team_a"]) if db_m.get("p_team_a") is not None else 50.0)
                                new_p_b = stage4_res.get("p_team_b", float(db_m["p_team_b"]) if db_m.get("p_team_b") is not None else 50.0)
                                new_p_draw = stage4_res.get("p_draw", 0.0) if match_format == "TEST" else 0.0
                                if is_stumps or (innings_changed and runs == 0 and wkts == 0):
                                    new_wpa = 0.0
                                elif not step_prog:
                                    new_wpa = float(db_m.get("last_wpa_swing") or 0.0)
                                else:
                                    new_wpa = stage4_res.get("wpa", 0.0)
                            new_par = stage4_res.get("par_score_projected", stage4_res.get("projected_score", float(db_m.get("par_score_projected") or 0)))
                            new_par_min = stage4_res.get("par_score_min", db_m.get("par_score_min"))
                            new_par_max = stage4_res.get("par_score_max", db_m.get("par_score_max"))
                            new_bat_tank = stage4_res.get("batting_tank_pct")
                            new_bowl_tank = stage4_res.get("bowling_tank_pct")

                            is_wicket_flag = 1 if wicket_fell else 0
                            try:
                                await conn.execute("""
                                    UPDATE matches SET
                                        p_team_a = ?,
                                        p_team_b = ?,
                                        p_draw = ?,
                                        last_wpa_swing = ?,
                                        par_score_projected = ?,
                                        par_score_min = COALESCE(?, par_score_min),
                                        par_score_max = COALESCE(?, par_score_max),
                                        batting_tank_pct = COALESCE(?, batting_tank_pct),
                                        bowling_tank_pct = COALESCE(?, bowling_tank_pct),
                                        live_pitch_state_json = COALESCE(?, live_pitch_state_json)
                                    WHERE id = ?
                                """, (new_p_a, new_p_b, new_p_draw, new_wpa, new_par, new_par_min, new_par_max, new_bat_tank, new_bowl_tank, prov_pitch_state_str, mid))
                            except Exception:
                                await conn.execute("""
                                    UPDATE matches SET
                                        p_team_a = ?,
                                        p_team_b = ?,
                                        p_draw = ?,
                                        last_wpa_swing = ?,
                                        par_score_projected = ?
                                    WHERE id = ?
                                """, (new_p_a, new_p_b, new_p_draw, new_wpa, new_par, mid))

                            if step_prog and not is_stumps and (ovs > 0 or balls > 0 or runs > 0 or wkts > 0):
                                async with conn.execute(
                                    "SELECT 1 FROM match_deliveries WHERE match_id = ? AND innings = ? AND over = ? AND ball = ? LIMIT 1",
                                    (mid, inn_val, ovs, balls),
                                ) as dcur:
                                    has_deliv = await dcur.fetchone()
                                if not has_deliv:
                                    prev_sc_val = 0 if innings_changed else int(db_m.get("current_score") or 0)
                                    ball_runs_ca = max(0, int(runs) - prev_sc_val)
                                    if ball_runs_ca > 12:
                                        ball_runs_ca = 0
                                    # Avoid attributing stale 1st-innings crease IDs or pre-match->live jump WPA to a single ball
                                    ca_striker = "" if (innings_changed or first_live_hydration) else (db_m.get("current_striker_id") or "")
                                    ca_non_striker = "" if (innings_changed or first_live_hydration) else (db_m.get("current_non_striker_id") or "")
                                    ca_bowler = "" if (innings_changed or first_live_hydration) else (db_m.get("current_bowler_id") or "")
                                    ca_wpa = 0.0 if (newly_created or first_live_hydration or innings_changed) else round(float(new_wpa or 0.0), 1)
                                    cmt_ca = f"{ovs}.{balls} {bat_team} {runs}/{wkts}" + (f" • {status_text}" if status_text else "")
                                    await conn.execute("""
                                        INSERT INTO match_deliveries (
                                            match_id, innings, over, ball, striker_id, non_striker_id, bowler_id,
                                            runs_batter, extras, extra_type, is_wicket, wicket_type,
                                            score_after, wickets_after, p_team_a_after, wpa, commentary
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """, (
                                        mid, inn_val, ovs, balls,
                                        ca_striker,
                                        ca_non_striker,
                                        ca_bowler,
                                        ball_runs_ca, 0, "none",
                                        is_wicket_flag, "wicket" if is_wicket_flag else "none",
                                        runs, wkts, new_p_a, ca_wpa, cmt_ca,
                                    ))

                            if wicket_fell:
                                logger.info(
                                    f"[WicketFall] {mid}: wkts {prev_wkts}→{wkts}, "
                                    f"score {runs}/{wkts} ov{ovs}.{balls}. "
                                    f"WinProb recalculated → pA={new_p_a:.1f}% pB={new_p_b:.1f}% "
                                    f"WPA={new_wpa:+.2f}"
                                )
                            else:
                                logger.debug(
                                    f"[BallUpdate] {mid}: {runs}/{wkts} ov{ovs}.{balls} "
                                    f"pA={new_p_a:.1f}% WPA={new_wpa:+.2f}"
                                )
                        except Exception as prob_err:
                            logger.warning(f"Stage4 probability recalc skipped for {mid}: {prob_err}")

                    updated_matches.append(mid)

        # Prune/complete any LIVE_BALL_BY_BALL match in DB that CricAPI no longer reports as live
        if getattr(self, "_last_fetch_succeeded", False):
            active_pairs = set()
            for m in live_scores:
                c1 = TOP_20_MAP.get(m.get("team_a_code", ""))
                c2 = TOP_20_MAP.get(m.get("team_b_code", ""))
                if c1 and c2:
                    active_pairs.add((c1, c2))
                    active_pairs.add((c2, c1))

            finished_list: List[Dict[str, Any]] = []
            for fm in getattr(self, "_cached_finished_scores", []) or []:
                fc1 = TOP_20_MAP.get(fm.get("team_a_code", ""))
                fc2 = TOP_20_MAP.get(fm.get("team_b_code", ""))
                if fc1 and fc2:
                    finished_list.append({**fm, "_fc1": fc1, "_fc2": fc2})

            def _match_finished_entry(row_d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                rid = str(row_d.get("id") or "")
                ra, rb = row_d.get("team_a_id"), row_d.get("team_b_id")
                rfmt = str(row_d.get("format") or "").upper()
                # Extract embedded CricAPI ID prefix if present (m_cricapi_<a_id>_<b_id>_<cid[:16]>)
                rid_cid_part = None
                if rid.startswith("m_cricapi_"):
                    parts_r = rid.split("_", 4)
                    if len(parts_r) == 5:
                        rid_cid_part = parts_r[4].lower()
                dt_row = None
                if row_d.get("scheduled_start"):
                    try:
                        dt_row = datetime.fromisoformat(str(row_d["scheduled_start"]).replace("Z", "+00:00"))
                        if dt_row.tzinfo is None:
                            dt_row = dt_row.replace(tzinfo=timezone.utc)
                    except Exception:
                        dt_row = None
                max_d = 6.5 if rfmt == "TEST" else 2.0
                for fm in finished_list:
                    if {fm["_fc1"], fm["_fc2"]} != {ra, rb}:
                        continue
                    fm_cid = str(fm.get("cricapi_id") or "").lower()
                    if rid_cid_part:
                        # Strict ID prefix match prevents Match 1 from killing Match 2 in the same series
                        if fm_cid and fm_cid.startswith(rid_cid_part[:12]):
                            return fm
                        continue
                    fm_mt = str(fm.get("match_type") or "").upper()
                    if fm_mt and rfmt:
                        fm_norm = "TEST" if "TEST" in fm_mt else ("ODI" if "ODI" in fm_mt else "T20I")
                        if fm_norm != rfmt:
                            continue
                    if dt_row is not None and fm.get("date_time_gmt"):
                        try:
                            dt_fm = datetime.fromisoformat(str(fm["date_time_gmt"]).replace("Z", "+00:00"))
                            if dt_fm.tzinfo is None:
                                dt_fm = dt_fm.replace(tzinfo=timezone.utc)
                            if abs((dt_fm - dt_row).total_seconds()) / 86400.0 > max_d:
                                continue
                        except Exception:
                            pass
                    return fm
                return None

            async with conn.execute("""
                SELECT m.*, ta.name AS team_a_name, tb.name AS team_b_name
                FROM matches m
                LEFT JOIN teams ta ON m.team_a_id = ta.id
                LEFT JOIN teams tb ON m.team_b_id = tb.id
                WHERE m.state IN ('LIVE_BALL_BY_BALL', 'IN_PLAY')
                  AND m.id NOT LIKE 'm_replay_%'
            """) as cur:
                db_live_rows = await cur.fetchall()

            if db_live_rows:
                from ...engine.cricket_rules import evaluate_match_completion
                if not hasattr(self, "_missing_live_poll_counts"):
                    self._missing_live_poll_counts: Dict[str, int] = {}
                for row in db_live_rows:
                    row_dict = dict(row)
                    r_id = row_dict["id"]
                    r_a = row_dict["team_a_id"]
                    r_b = row_dict["team_b_id"]
                    if (r_a, r_b) in active_pairs:
                        self._missing_live_poll_counts.pop(r_id, None)
                        continue
                    if (r_a, r_b) not in active_pairs:
                        fin = _match_finished_entry(row_dict)
                        if fin and fin.get("status_text"):
                            row_dict["match_status_text"] = fin["status_text"]
                        comp = evaluate_match_completion(row_dict)
                        match_has_started = (
                            float(row_dict.get("current_overs") or 0.0) > 0.0
                            or int(row_dict.get("current_score") or 0) > 0
                            or int(row_dict.get("innings_1_score") or 0) > 0
                        )
                        explicitly_ended = bool(fin is not None or comp.get("is_completed"))
                        miss_count = self._missing_live_poll_counts.get(r_id, 0) + 1
                        self._missing_live_poll_counts[r_id] = miss_count

                        if not explicitly_ended:
                            if not match_has_started:
                                if miss_count >= 10:
                                    logger.info(
                                        f"Pre-play match {r_id} ({r_a} vs {r_b}) absent from live feed; "
                                        "keeping visible in XI_AND_TOSS_LOCKED instead of COMPLETED."
                                    )
                                    await conn.execute(
                                        "UPDATE matches SET state = 'XI_AND_TOSS_LOCKED' WHERE id = ? AND state = 'LIVE_BALL_BY_BALL'",
                                        (r_id,),
                                    )
                                    self._missing_live_poll_counts.pop(r_id, None)
                                    updated_matches.append(r_id)
                                continue

                            # Compute elapsed hours since scheduled_start before ever pruning an unconfirmed disappearance
                            r_fmt_up = str(row_dict.get("format") or "T20I").upper()
                            elapsed_hrs_prune = 0.0
                            if row_dict.get("scheduled_start"):
                                try:
                                    _dt_s = datetime.fromisoformat(str(row_dict["scheduled_start"]).replace("Z", "+00:00"))
                                    if _dt_s.tzinfo is None:
                                        _dt_s = _dt_s.replace(tzinfo=timezone.utc)
                                    elapsed_hrs_prune = (datetime.now(timezone.utc) - _dt_s).total_seconds() / 3600.0
                                except Exception:
                                    elapsed_hrs_prune = 0.0

                            if r_fmt_up == "TEST":
                                # NEVER falsely mark an ongoing 5-day Test match COMPLETED just because CricAPI
                                # dropped it during overnight Stumps, Lunch/Tea, Rain, or a temporary feed gap.
                                if elapsed_hrs_prune < (5.6 * 24.0):
                                    logger.debug(
                                        f"Test match {r_id} ({r_a} vs {r_b}) absent from CricAPI live feed "
                                        f"(miss {miss_count}, elapsed {elapsed_hrs_prune:.1f}h < 5.6d); keeping LIVE."
                                    )
                                    continue
                            else:
                                min_elapsed_prune = 9.5 if r_fmt_up == "ODI" else 5.0
                                if miss_count < 12 or elapsed_hrs_prune < min_elapsed_prune:
                                    logger.debug(
                                        f"Match {r_id} ({r_a} vs {r_b}) temporarily absent from CricAPI live feed "
                                        f"(miss {miss_count}/12, elapsed {elapsed_hrs_prune:.1f}h/{min_elapsed_prune}h); deferring prune."
                                    )
                                    continue

                        self._missing_live_poll_counts.pop(r_id, None)
                        st_txt = comp.get("result_description") or row_dict.get("match_status_text")
                        win_id = comp.get("winning_team_id")
                        res_low = str(st_txt or "").lower()
                        if win_id and win_id == r_a:
                            p_a_end, p_b_end, p_d_end = 100.0, 0.0, 0.0
                        elif win_id and win_id == r_b:
                            p_a_end, p_b_end, p_d_end = 0.0, 100.0, 0.0
                        elif any(k in res_low for k in ("draw", "drawn")):
                            p_a_end, p_b_end, p_d_end = 0.0, 0.0, 100.0
                        elif any(k in res_low for k in ("tied", "tie")):
                            p_a_end, p_b_end, p_d_end = 50.0, 50.0, 0.0
                        else:
                            p_a_end = float(row_dict["p_team_a"]) if row_dict.get("p_team_a") is not None else 50.0
                            p_b_end = float(row_dict["p_team_b"]) if row_dict.get("p_team_b") is not None else round(100.0 - p_a_end, 1)
                            p_d_end = float(row_dict["p_draw"]) if (row_dict.get("format") == "TEST" and row_dict.get("p_draw") is not None) else 0.0
                        logger.info(f"Match {r_id} ({r_a} vs {r_b}) is no longer live on CricAPI. Marking COMPLETED ({st_txt}).")
                        completed_iso = datetime.now(timezone.utc).isoformat()
                        await conn.execute("""
                            UPDATE matches SET
                                state = 'COMPLETED',
                                completed_at = COALESCE(completed_at, ?),
                                is_stumps = 0,
                                stumps_label = NULL,
                                match_status_text = COALESCE(?, match_status_text),
                                last_event_description = COALESCE(?, last_event_description),
                                p_team_a = ?,
                                p_team_b = ?,
                                p_draw = ?
                            WHERE id = ?
                        """, (completed_iso, st_txt, st_txt, p_a_end, p_b_end, p_d_end, r_id))
                        try:
                            from ...engine.cricsheet_pitch_intelligence import record_completed_match_result_async
                            from ...engine.self_learning_engine import process_completed_match_learning
                            await record_completed_match_result_async(
                                conn=conn,
                                match_id=r_id,
                                match_format=row_dict.get("format") or "T20I",
                                team_a_id=r_a,
                                team_b_id=r_b,
                                winning_team_id=win_id,
                                result_description=st_txt,
                                match_date=str(row_dict.get("scheduled_start") or "")[:10] or None,
                                source="cricapi_prune",
                            )
                            await process_completed_match_learning(r_id, conn, winning_team_id=win_id)
                        except Exception:
                            pass
                        updated_matches.append(r_id)

        await conn.commit()
        return updated_matches

cricapi_provider = CricApiSquadProvider()
