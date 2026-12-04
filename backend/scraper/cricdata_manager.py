import os
import re
import json
import time
import logging
import urllib.request
from typing import Dict, Any, List, Optional
import aiosqlite

logger = logging.getLogger("cricoracle.cricdata")

CACHE_FILE = os.path.join(os.path.dirname(__file__), "cricdata_cache.json")
DEFAULT_CACHE_TTL = 90  # seconds between API calls to strictly conserve quota

SENIOR_INTERNATIONAL_TEAMS = {
    "AUS", "ENG", "IND", "PAK", "SL", "SA", "NZ", "BAN", "AFG", "WI", "ZIM", "IRE"
}

PRIMARY_CRICAPI_KEY = os.environ.get("CRICAPI_KEY_PAID", "0cee2b6c-fc19-4253-a6f7-1db11fef9b82")
FALLBACK_CRICAPI_KEY = os.environ.get("CRICAPI_KEY_FREE", os.environ.get("CRICAPI_KEY", "d0e9f357-ae08-4700-9634-1a26bc27501b"))

class CricDataManager:
    def __init__(self, api_key: Optional[str] = None, cache_ttl: int = DEFAULT_CACHE_TTL):
        self.api_key = api_key or PRIMARY_CRICAPI_KEY
        self.fallback_api_key = FALLBACK_CRICAPI_KEY
        self.cache_ttl = cache_ttl
        self._last_fetch_time = 0.0
        self._cached_data = None
        self._load_disk_cache()

    def _load_disk_cache(self):
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                    self._cached_data = cached.get("payload")
                    self._last_fetch_time = cached.get("timestamp", 0.0)
                    logger.info(f"Loaded CricData disk cache from {CACHE_FILE} (age: {round(time.time() - self._last_fetch_time, 1)}s)")
            except Exception as e:
                logger.warning(f"Could not load disk cache: {e}")

    def _save_disk_cache(self, payload: Dict[str, Any]):
        try:
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"timestamp": time.time(), "payload": payload}, f)
        except Exception as e:
            logger.warning(f"Could not write disk cache: {e}")

    def fetch_live_matches_cached(self, force: bool = False) -> Dict[str, Any]:
        """
        Fetches all current matches from CricData.org using exactly 1 credit,
        strictly respecting the cache TTL so multiple calls within the TTL window consume 0 hits.
        """
        now = time.time()
        if not force and self._cached_data and (now - self._last_fetch_time < self.cache_ttl):
            logger.info(f"Serving CricData from cache (age: {round(now - self._last_fetch_time, 1)}s < {self.cache_ttl}s TTL)")
            return self._cached_data

        paid_key = (os.environ.get("CRICAPI_KEY_PAID") or self.api_key or PRIMARY_CRICAPI_KEY).strip()
        if self.api_key and self.api_key != PRIMARY_CRICAPI_KEY:
            paid_key = self.api_key.strip()

        url = f"https://api.cricapi.com/v1/cricScore?apikey={paid_key}"
        logger.info(f"Hitting CricketData.org API (cricScore) using paid key ending in ...{paid_key[-6:]}")
        req = urllib.request.Request(url, headers={"User-Agent": "CricOracle/2.0 (Backend Server)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "success":
                    self._cached_data = data
                    self._last_fetch_time = now
                    self._save_disk_cache(data)
                    info = data.get("info", {})
                    logger.info(f"CricData API success! Hits today: {info.get('hitsToday')} / {info.get('hitsLimit')}")
                    return data
                else:
                    logger.warning(f"CricData API returned status: {data.get('status')} ({data.get('reason')}) with paid key ending in ...{paid_key[-6:]}")
        except Exception as e:
            logger.warning(f"Error calling CricData API with paid key ending in ...{paid_key[-6:]}: {e}")

        return self._cached_data or {}

    def extract_senior_international_matches(self, data: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Filters and parses all senior international matches currently live or active.
        """
        if data is None:
            data = self.fetch_live_matches_cached()

        raw_matches = data.get("data", [])
        results = []

        for m in raw_matches:
            t1 = m.get("t1", "")
            t2 = m.get("t2", "")
            series = m.get("series", "")
            ms = m.get("ms", "")
            match_type = m.get("matchType", "")

            # Identify team abbreviation codes
            t1_code = None
            t2_code = None
            if "[" in t1 and "]" in t1:
                t1_code = t1.split("[")[1].split("]")[0].strip().upper()
            if "[" in t2 and "]" in t2:
                t2_code = t2.split("[")[1].split("]")[0].strip().upper()

            is_senior_intl = False
            if t1_code in SENIOR_INTERNATIONAL_TEAMS and t2_code in SENIOR_INTERNATIONAL_TEAMS:
                # Exclude U19, A-teams, and Women's matches
                if not any(x in t1.lower() or x in t2.lower() or x in series.lower() for x in ["u19", "under-19", " lions", " a tour", " women", "women's"]):
                    is_senior_intl = True

            if is_senior_intl:
                results.append({
                    "id": m.get("id"),
                    "t1": t1,
                    "t2": t2,
                    "t1_code": t1_code,
                    "t2_code": t2_code,
                    "series": series,
                    "match_type": match_type,
                    "ms": ms,  # 'live', 'result', 'fixture'
                    "status": m.get("status"),
                    "t1s": m.get("t1s", ""),
                    "t2s": m.get("t2s", ""),
                    "date_time_gmt": m.get("dateTimeGMT")
                })

        return results

    @staticmethod
    def parse_score_string(score_str: str) -> Dict[str, Any]:
        """
        Parses scores like '220/9 (43.5)' or '328/10 (48.3)' into runs, wickets, overs, balls.
        """
        runs = 0
        wickets = 0
        overs = 0
        balls = 0
        if not score_str:
            return {"runs": 0, "wickets": 0, "overs": 0, "balls": 0}

        try:
            parts = score_str.strip().split()
            score_part = parts[0]
            m_rw = re.match(r"^(\d+)\s*[/-]\s*(\d+)(?:d|dec|\*)?$", score_part, re.IGNORECASE)
            if m_rw:
                runs = int(m_rw.group(1))
                wickets = int(m_rw.group(2))
            else:
                m_r = re.match(r"^(\d+)", score_part)
                runs = int(m_r.group(1)) if m_r else 0

            if len(parts) > 1:
                ov_part = parts[1].replace("(", "").replace(")", "")
                if "." in ov_part:
                    o_s, b_s = ov_part.split(".")
                    overs = int(o_s)
                    balls = int(b_s)
                else:
                    overs = int(ov_part)
                    balls = 0
        except Exception:
            pass

        return {"runs": runs, "wickets": wickets, "overs": overs, "balls": balls}

    async def sync_live_matches_to_db(self, conn: aiosqlite.Connection) -> List[Dict[str, Any]]:
        """
        Delegates live senior international synchronization to the canonical cricapi_provider
        pipeline so no match is ever overwritten with hardcoded scores or probabilities.
        """
        from .providers.cricapi_provider import cricapi_provider
        updated_ids = await cricapi_provider.sync_live_senior_mens_matches(conn)
        return [{"match_id": mid, "status": "synced"} for mid in (updated_ids or [])]
