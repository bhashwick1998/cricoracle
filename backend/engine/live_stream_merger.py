"""
Canonical Ball Event Schema & Live Stream Merger
================================================
Stateful merger aligning CricAPI (`match_bbb` when `fantasyEnabled == True`, or
consecutive `match_scorecard` diffs when `fantasyEnabled == False`) with scraped
live ball-by-ball commentary into Cricsheet-parity canonical deliveries.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .feature_proxies import normalize_format_key


def _surname(name: Optional[str]) -> str:
    parts = re.sub(r"[^a-z\s]", " ", str(name or "").lower()).split()
    return parts[-1] if parts else ""


def _parse_overs_to_legal_balls(overs_val: Any) -> Tuple[int, int, int]:
    """Converts cricket overs notation (e.g. 14.3 -> over=14, ball=3, total_legal=87)."""
    try:
        s = f"{float(overs_val or 0.0):.1f}"
        whole_s, frac_s = s.split(".", 1)
        ov = max(0, int(whole_s))
        ball = max(0, min(5, int(frac_s)))
        total_legal = ov * 6 + ball
        if ball == 0 and ov > 0:
            return ov - 1, 6, total_legal
        return ov, ball, total_legal
    except Exception:
        return 0, 0, 0


def _compute_ball_age_mod_80(fmt_key: str, total_legal_balls: int) -> Optional[int]:
    if fmt_key != "TEST":
        return None
    return (max(0, int(total_legal_balls)) % 480) // 6


def make_canonical_delivery(
    *,
    fmt: str,
    innings: int,
    over: int,
    ball_in_over: int,
    total_legal_balls: int,
    runs_batter: int,
    runs_extras: int = 0,
    extra_type: Optional[str] = None,
    is_wicket: bool = False,
    wicket_kind: Optional[str] = None,
    bowler_name: str = "",
    batter_name: str = "",
    commentary_text: Optional[str] = None,
) -> Dict[str, Any]:
    fmt_key = normalize_format_key(fmt)
    return {
        "fmt": fmt_key,
        "innings": int(innings),
        "over": int(over),
        "ball_in_over": int(ball_in_over),
        "total_legal_balls": int(total_legal_balls),
        "ball_age_mod_80": _compute_ball_age_mod_80(fmt_key, total_legal_balls),
        "runs_batter": int(runs_batter),
        "runs_extras": int(runs_extras),
        "extra_type": extra_type,
        "is_wicket": bool(is_wicket),
        "wicket_kind": wicket_kind,
        "bowler_name": str(bowler_name or ""),
        "batter_name": str(batter_name or ""),
        "commentary_text": commentary_text,
    }


def canonicalize_cricsheet_delivery(
    dl: Mapping[str, Any],
    *,
    fmt: str,
    innings: int,
    over: int,
    ball_in_over: int,
    total_legal_balls: int,
) -> Dict[str, Any]:
    """Converts a raw Cricsheet JSON delivery entry into the canonical schema."""
    runs_obj = dl.get("runs") or {}
    extras_dict = dl.get("extras") or {}
    extra_type = None
    for k in ("wides", "noballs", "legbyes", "byes"):
        if k in extras_dict:
            extra_type = k
            break
    wkts = dl.get("wickets") or []
    wkt_kind = str(wkts[0].get("kind") or "wicket") if wkts else None
    return make_canonical_delivery(
        fmt=fmt,
        innings=innings,
        over=over,
        ball_in_over=ball_in_over,
        total_legal_balls=total_legal_balls,
        runs_batter=int(runs_obj.get("batter", 0) or 0),
        runs_extras=int(runs_obj.get("extras", 0) or 0),
        extra_type=extra_type,
        is_wicket=bool(wkts),
        wicket_kind=wkt_kind,
        bowler_name=str(dl.get("bowler") or ""),
        batter_name=str(dl.get("batter") or ""),
        commentary_text=None,
    )


class LiveStreamMerger:
    """
    Stateful live stream aligner joining CricAPI (`match_bbb` or `match_scorecard` diffs)
    with scraped ball-by-ball commentary, deduplicating identical polling snapshots.
    """

    def __init__(self, fmt: str):
        self.fmt = normalize_format_key(fmt)
        self._seen_snapshots: set[Tuple[int, int, int, int]] = set()
        self._last_scorecard_state: Dict[int, Tuple[int, int, int]] = {}
        self.deliveries: List[Dict[str, Any]] = []
        self._seen_ball_keys: set[Tuple[int, int, int, int, int]] = set()

    def _match_commentary(
        self,
        commentary_items: Iterable[Mapping[str, Any]],
        *,
        innings: int,
        over: int,
        ball_in_over: int,
        bowler_name: str = "",
        batter_name: str = "",
    ) -> Optional[str]:
        items = list(commentary_items or [])
        for c in items:
            c_inn = int(c.get("innings", innings) or innings)
            c_ov = int(c.get("over", -1))
            c_b = int(c.get("ball_in_over", c.get("ball", -1)))
            if c_inn == innings and c_ov == over and c_b == ball_in_over:
                txt = c.get("commentary_text") or c.get("text") or c.get("commentary")
                if txt:
                    return str(txt)
        # Fuzzy bowler + batter surname fallback
        bw_s = _surname(bowler_name)
        bt_s = _surname(batter_name)
        if bw_s and bt_s:
            for c in reversed(items):
                txt = str(c.get("commentary_text") or c.get("text") or c.get("commentary") or "")
                low = txt.lower()
                if bw_s in low and bt_s in low:
                    return txt
        return None

    def ingest_poll(
        self,
        cricapi_payload: Mapping[str, Any],
        scraped_commentary: Optional[Iterable[Mapping[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Ingests a CricAPI poll + optional scraped commentary list.
        Returns newly appended canonical deliveries after snapshot deduplication.
        """
        comm_list = list(scraped_commentary or [])
        innings = int(cricapi_payload.get("innings") or 1)
        total_runs = int(cricapi_payload.get("score") or cricapi_payload.get("total_runs") or 0)
        total_wickets = int(cricapi_payload.get("wickets") or cricapi_payload.get("total_wickets") or 0)
        ov_disp, ball_disp, total_legal = _parse_overs_to_legal_balls(cricapi_payload.get("overs", 0.0))

        snap_key = (innings, total_legal, total_runs, total_wickets)
        if snap_key in self._seen_snapshots:
            return []
        self._seen_snapshots.add(snap_key)

        added: List[Dict[str, Any]] = []
        fantasy_enabled = bool(cricapi_payload.get("fantasyEnabled", False))
        bbb_rows = cricapi_payload.get("bbb") or cricapi_payload.get("match_bbb") or []

        if fantasy_enabled and bbb_rows:
            running_legal = 0
            for b in bbb_rows:
                b_inn = int(b.get("innings") or innings)
                b_ov = int(b.get("over", 0))
                b_in_ov = int(b.get("ball_in_over", b.get("ball", 1)))
                et = b.get("extra_type")
                is_legal = str(et or "").lower() not in ("wides", "noballs")
                if is_legal:
                    running_legal += 1
                tlb = int(b.get("total_legal_balls") or running_legal)
                b_key = (b_inn, b_ov, b_in_ov, tlb, int(b.get("runs_batter", 0)) + int(b.get("runs_extras", 0)))
                if b_key in self._seen_ball_keys:
                    continue
                self._seen_ball_keys.add(b_key)
                txt = b.get("commentary_text") or self._match_commentary(
                    comm_list,
                    innings=b_inn,
                    over=b_ov,
                    ball_in_over=b_in_ov,
                    bowler_name=str(b.get("bowler_name") or ""),
                    batter_name=str(b.get("batter_name") or ""),
                )
                canon = make_canonical_delivery(
                    fmt=self.fmt,
                    innings=b_inn,
                    over=b_ov,
                    ball_in_over=b_in_ov,
                    total_legal_balls=tlb,
                    runs_batter=int(b.get("runs_batter", 0) or 0),
                    runs_extras=int(b.get("runs_extras", 0) or 0),
                    extra_type=et,
                    is_wicket=bool(b.get("is_wicket", False)),
                    wicket_kind=b.get("wicket_kind"),
                    bowler_name=str(b.get("bowler_name") or ""),
                    batter_name=str(b.get("batter_name") or ""),
                    commentary_text=txt,
                )
                self.deliveries.append(canon)
                added.append(canon)
            return added

        # Fallback when fantasyEnabled == False: synthesize delivery from consecutive match_scorecard diffs
        prev_legal, prev_runs, prev_wkts = self._last_scorecard_state.get(innings, (0, 0, 0))
        self._last_scorecard_state[innings] = (total_legal, total_runs, total_wickets)
        if total_legal <= prev_legal and total_runs == prev_runs and total_wickets == prev_wkts:
            return []

        d_runs = max(0, total_runs - prev_runs)
        d_wkts = max(0, total_wickets - prev_wkts)
        extra_type = cricapi_payload.get("extra_type")
        is_extra = str(extra_type or "").lower() in ("wides", "noballs", "legbyes", "byes")
        runs_ext = int(cricapi_payload.get("runs_extras") or (d_runs if is_extra else 0))
        runs_bat = max(0, d_runs - runs_ext)
        txt = self._match_commentary(
            comm_list,
            innings=innings,
            over=ov_disp,
            ball_in_over=max(1, ball_disp),
            bowler_name=str(cricapi_payload.get("bowler_name") or ""),
            batter_name=str(cricapi_payload.get("batter_name") or ""),
        )
        canon = make_canonical_delivery(
            fmt=self.fmt,
            innings=innings,
            over=ov_disp,
            ball_in_over=max(1, ball_disp),
            total_legal_balls=total_legal,
            runs_batter=runs_bat,
            runs_extras=runs_ext,
            extra_type=extra_type,
            is_wicket=(d_wkts > 0),
            wicket_kind=cricapi_payload.get("wicket_kind") or ("wicket" if d_wkts > 0 else None),
            bowler_name=str(cricapi_payload.get("bowler_name") or ""),
            batter_name=str(cricapi_payload.get("batter_name") or ""),
            commentary_text=txt,
        )
        self.deliveries.append(canon)
        added.append(canon)
        return added
