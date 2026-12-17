"""
Automated Weekly ML Retraining & Out-of-Sample Regression Gate for CricOracle
=============================================================================
1. Downloads latest Cricsheet JSON archives (internationals + franchise T20 leagues)
   with ETag/Last-Modified conditional caching into CRICSHEET_ZIP_DIR.
2. Evaluates current committed artifacts on the exact same leak-free holdout window
   to establish an apples-to-apples baseline.
3. Retrains Stage 3 priors, GBDT delivery hazard model, PIML XGBoost models, and
   Stage 4 calibrators on strictly `< cutoff_date`.
4. Runs full OOS evaluation on `>= cutoff_date` + replay smoothness verification.
5. Enforces strict OOS quality & smoothness gates — automatically rolling back all
   artifacts if any regression occurs.

Usage:
    python -m backend.ml.auto_retrain_pipeline --rolling-holdout-days 120
    python -m backend.ml.auto_retrain_pipeline --cutoff-date 2025-01-01 --skip-download
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.stage3_ground_pitch_model import (
    CALIBRATED_PRIORS_PATH,
    invalidate_stage3_priors_cache,
)
from backend.engine.stage4_calibrator import (
    CALIBRATOR_PATH,
    invalidate_stage4_calibrator_cache,
)
from backend.ml.eval_full_pipeline_oos import OOS_METRICS_PATH, run_full_oos_evaluation
from backend.ml.evaluate_stage3_scores import (
    FRANCHISE_T20_ZIPS,
    run_calibration_and_evaluation,
    resolve_cricsheet_zip_dir,
)
from backend.ml.train_delivery_hazard import (
    DELIVERY_HAZARD_MODEL_PATH,
    train_delivery_hazard_model,
)
from backend.ml.gbdt_delivery_hazard import invalidate_gbdt_hazard_cache
from backend.ml.train_stage4_calibrator import train_and_save as train_stage4_and_save

CRICSHEET_DOWNLOAD_BASE = "https://cricsheet.org/downloads"
CORE_INTL_ZIPS = ["t20s_male_json.zip", "odis_male_json.zip", "tests_male_json.zip"]
PIML_MODELS_DIR = Path(CALIBRATOR_PATH).resolve().parent
DATA_DIR = Path(CALIBRATED_PRIORS_PATH).resolve().parent

ARTIFACT_PATHS: List[Path] = [
    Path(CALIBRATED_PRIORS_PATH).resolve(),
    Path(OOS_METRICS_PATH).resolve(),
    Path(DELIVERY_HAZARD_MODEL_PATH).resolve(),
    Path(CALIBRATOR_PATH).resolve(),
    PIML_MODELS_DIR / "piml_clf_odi.json",
    PIML_MODELS_DIR / "piml_clf_t20.json",
    PIML_MODELS_DIR / "piml_clf_test.json",
    PIML_MODELS_DIR / "piml_reg_odi.json",
    PIML_MODELS_DIR / "piml_reg_t20.json",
    PIML_MODELS_DIR / "piml_reg_test.json",
]


def download_cricsheet_archives(
    zip_dir: Path,
    include_franchise: bool = True,
) -> Dict[str, Any]:
    """Downloads Cricsheet zip archives incrementally using ETag / Last-Modified headers."""
    zip_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = zip_dir / ".download_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    zip_names = list(CORE_INTL_ZIPS)
    if include_franchise:
        zip_names.extend(z for _, z in FRANCHISE_T20_ZIPS)

    summary: Dict[str, Any] = {"downloaded": [], "unchanged": [], "failed": []}
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for zname in zip_names:
            target = zip_dir / zname
            url = f"{CRICSHEET_DOWNLOAD_BASE}/{zname}"
            meta = manifest.get(zname, {})
            headers = {"User-Agent": "CricOracle-AutoRetrain/1.0"}
            if target.exists() and target.stat().st_size > 0:
                if meta.get("etag"):
                    headers["If-None-Match"] = meta["etag"]
                if meta.get("last_modified"):
                    headers["If-Modified-Since"] = meta["last_modified"]

            last_err = None
            resp = None
            for attempt in range(3):
                try:
                    resp = client.get(url, headers=headers)
                    if resp.status_code in (200, 304):
                        last_err = None
                        break
                    last_err = f"http_{resp.status_code}"
                except Exception as exc:
                    last_err = str(exc)
                if attempt < 2:
                    import time as _time
                    _time.sleep(2.0 * (attempt + 1))

            try:
                if last_err is not None or resp is None:
                    summary["failed"].append(f"{zname}:{last_err}")
                    continue
                if resp.status_code == 304:
                    summary["unchanged"].append(zname)
                    continue
                if resp.status_code != 200 or not resp.content:
                    summary["failed"].append(f"{zname}:http_{resp.status_code}")
                    continue

                fd, tmp_name = tempfile.mkstemp(prefix=f".{zname}.", suffix=".tmp", dir=str(zip_dir))
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(resp.content)
                    if not zipfile.is_zipfile(tmp_name):
                        os.remove(tmp_name)
                        summary["failed"].append(f"{zname}:invalid_zip")
                        continue
                    os.replace(tmp_name, target)
                except Exception:
                    if os.path.exists(tmp_name):
                        os.remove(tmp_name)
                    raise

                manifest[zname] = {
                    "etag": resp.headers.get("etag"),
                    "last_modified": resp.headers.get("last-modified"),
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "bytes": target.stat().st_size,
                }
                summary["downloaded"].append(zname)
            except Exception as exc:
                summary["failed"].append(f"{zname}:{exc}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    missing_core = [z for z in CORE_INTL_ZIPS if not (zip_dir / z).exists()]
    if missing_core:
        raise RuntimeError(f"Required core Cricsheet archives missing after download: {missing_core}")
    return summary


def detect_latest_archive_date(zip_dir: Path) -> str:
    """Finds latest match date across core Cricsheet international archives."""
    latest = ""
    for zname in CORE_INTL_ZIPS:
        zp = zip_dir / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as z:
            json_names = sorted(fn for fn in z.namelist() if fn.endswith(".json"))
            # Sample recent end + all names cleanly since Cricsheet IDs grow chronologically
            for fn in json_names[-250:]:
                try:
                    info = json.loads(z.read(fn)).get("info", {})
                    dt = str((info.get("dates") or [""])[0])
                    if len(dt) == 10 and dt > latest:
                        latest = dt
                except Exception:
                    continue
    return latest or datetime.now(timezone.utc).strftime("%Y-%m-%d")


def resolve_cutoff_date(
    zip_dir: Path,
    cutoff_date: Optional[str] = None,
    rolling_holdout_days: Optional[int] = None,
    min_cutoff_date: str = "2025-01-01",
) -> str:
    """Resolves leak-free training cutoff date."""
    if cutoff_date and cutoff_date.lower() != "auto":
        return cutoff_date
    days = int(rolling_holdout_days or 120)
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    latest_archive = detect_latest_archive_date(zip_dir)
    anchor_str = min(today_utc, latest_archive)
    anchor_dt = datetime.fromisoformat(anchor_str)
    candidate = (anchor_dt - timedelta(days=max(30, days))).strftime("%Y-%m-%d")
    return max(min_cutoff_date, candidate)


def backup_artifacts(paths: List[Path], backup_dir: Path) -> Dict[Path, Path]:
    """Copies existing model artifacts to backup_dir before retraining."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[Path, Path] = {}
    for p in paths:
        if p.exists():
            dst = backup_dir / p.name
            shutil.copy2(p, dst)
            saved[p] = dst
    return saved


def restore_artifacts(saved_map: Dict[Path, Path], all_paths: List[Path]) -> None:
    """Restores backed-up model artifacts and removes newly created artifacts on rollback."""
    for orig in all_paths:
        bak = saved_map.get(orig)
        if bak and bak.exists():
            orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bak, orig)
        elif orig not in saved_map and orig.exists():
            try:
                orig.unlink()
            except OSError:
                pass
    invalidate_stage3_priors_cache()
    invalidate_stage4_calibrator_cache()
    invalidate_gbdt_hazard_cache()


def evaluate_retrain_gate(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    max_logloss_regression: float = 0.025,
    max_brier_regression: float = 0.015,
    max_rps_regression: float = 0.015,
    max_mae_regression_lo: float = 2.5,
    max_mae_regression_test: float = 6.0,
    max_replay_non_wkt_jump: float = 25.0,
    min_samples_for_gate: int = 5,
) -> Tuple[bool, List[str]]:
    """Checks candidate OOS metrics against baseline metrics and invariant constraints."""
    reasons: List[str] = []
    cand_fmts = candidate.get("formats") or {}
    base_fmts = baseline.get("formats") or {}

    if not cand_fmts:
        return False, ["Candidate OOS evaluation produced zero format metrics."]

    for fmt in ("T20I", "ODI", "TEST"):
        b_f = base_fmts.get(fmt)
        c_f = cand_fmts.get(fmt)
        if b_f and not c_f:
            reasons.append(f"{fmt}: missing candidate metrics while baseline had data.")
            continue
        if not c_f or not b_f:
            continue

        mae_lim = max_mae_regression_test if fmt == "TEST" else max_mae_regression_lo
        for stage_key in ("inn1", "inn2_chase"):
            b_st = b_f.get(stage_key) or {}
            c_st = c_f.get(stage_key) or {}
            for cp, c_cp in c_st.items():
                b_cp = b_st.get(cp)
                if not b_cp or not isinstance(c_cp, dict) or not isinstance(b_cp, dict):
                    continue
                n_cnt = min(int(c_cp.get("n") or 0), int(b_cp.get("n") or 0))
                if n_cnt < min_samples_for_gate:
                    continue
                if c_cp.get("win_ll") is not None and b_cp.get("win_ll") is not None:
                    delta_ll = float(c_cp["win_ll"]) - float(b_cp["win_ll"])
                    if delta_ll > max_logloss_regression:
                        reasons.append(
                            f"{fmt} {stage_key}@{cp}: win_ll regressed +{delta_ll:.4f} > {max_logloss_regression}"
                        )
                if c_cp.get("brier") is not None and b_cp.get("brier") is not None:
                    delta_br = float(c_cp["brier"]) - float(b_cp["brier"])
                    if delta_br > max_brier_regression:
                        reasons.append(
                            f"{fmt} {stage_key}@{cp}: brier regressed +{delta_br:.4f} > {max_brier_regression}"
                        )
                n_sc = min(int(c_cp.get("n_sc") or 0), int(b_cp.get("n_sc") or 0))
                if n_sc >= min_samples_for_gate and c_cp.get("sc_mae") is not None and b_cp.get("sc_mae") is not None:
                    delta_mae = float(c_cp["sc_mae"]) - float(b_cp["sc_mae"])
                    if delta_mae > mae_lim:
                        reasons.append(
                            f"{fmt} {stage_key}@{cp}: sc_mae regressed +{delta_mae:.2f} > {mae_lim}"
                        )

    b_tm = (baseline.get("test_multi_innings") or {}).get("overall") or {}
    c_tm = (candidate.get("test_multi_innings") or {}).get("overall") or {}
    if b_tm and c_tm and min(int(b_tm.get("n") or 0), int(c_tm.get("n") or 0)) >= min_samples_for_gate:
        if c_tm.get("rps") is not None and b_tm.get("rps") is not None:
            delta_rps = float(c_tm["rps"]) - float(b_tm["rps"])
            if delta_rps > max_rps_regression:
                reasons.append(f"TEST multi_inn: rps regressed +{delta_rps:.4f} > {max_rps_regression}")

    replay = candidate.get("replay_nz_ind_2026_t20_1") or {}
    if replay.get("available"):
        jump = float(replay.get("max_non_wkt_jump_pct") or 0.0)
        if jump > max_replay_non_wkt_jump:
            reasons.append(
                f"Replay smoothness violation: max_non_wkt_jump_pct={jump:.2f}% > {max_replay_non_wkt_jump}%"
            )

    return len(reasons) == 0, reasons


def run_auto_retrain_pipeline(
    *,
    cutoff_date: Optional[str] = None,
    rolling_holdout_days: Optional[int] = 120,
    min_date: str = "2012-01-01",
    hazard_min_date: str = "2014-01-01",
    zip_dir: Optional[str] = None,
    skip_download: bool = False,
    rollback_on_fail: bool = True,
) -> Dict[str, Any]:
    """Runs download -> baseline eval -> Stage 3 + GBDT + PIML + Stage 4 training -> OOS gate."""
    zip_root = resolve_cricsheet_zip_dir(zip_dir)
    os.environ["CRICSHEET_ZIP_DIR"] = str(zip_root)

    dl_summary: Dict[str, Any] = {"skipped": True}
    if not skip_download:
        dl_summary = download_cricsheet_archives(zip_root, include_franchise=True)

    eff_cutoff = resolve_cutoff_date(
        zip_root,
        cutoff_date=cutoff_date,
        rolling_holdout_days=rolling_holdout_days,
    )
    baseline_report = run_full_oos_evaluation(split_date=eff_cutoff, save_json=False, zip_dir=str(zip_root))

    with tempfile.TemporaryDirectory(prefix="cricoracle_model_bak_") as tmp_dir:
        backup_map = backup_artifacts(ARTIFACT_PATHS, Path(tmp_dir))
        try:
            s3_eval = run_calibration_and_evaluation(
                split_date=eff_cutoff,
                save_priors=True,
                min_date=min_date,
                zip_dir=str(zip_root),
            )
            invalidate_stage3_priors_cache()

            hazard_summary = train_delivery_hazard_model(
                cutoff_date=eff_cutoff,
                min_date=hazard_min_date,
                zip_dir=str(zip_root),
            )
            invalidate_gbdt_hazard_cache()

            train_stage4_and_save(
                cutoff_date=eff_cutoff,
                min_date=min_date,
                zip_dir=str(zip_root),
            )
            invalidate_stage4_calibrator_cache()

            candidate_report = run_full_oos_evaluation(
                split_date=eff_cutoff,
                save_json=True,
                zip_dir=str(zip_root),
            )
            passed, reasons = evaluate_retrain_gate(baseline_report, candidate_report)
            if not passed and rollback_on_fail:
                restore_artifacts(backup_map, ARTIFACT_PATHS)
        except Exception:
            if rollback_on_fail:
                restore_artifacts(backup_map, ARTIFACT_PATHS)
            raise

    return {
        "status": "promoted" if passed else "rolled_back",
        "gate_passed": passed,
        "gate_reasons": reasons,
        "cutoff_date": eff_cutoff,
        "zip_dir": str(zip_root),
        "download": dl_summary,
        "stage3_formats": list((s3_eval.get("formats") or {}).keys()),
        "delivery_hazard_val_2024_ll": hazard_summary.get("val_2024_logloss"),
        "replay_smoothness": candidate_report.get("replay_nz_ind_2026_t20_1"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated OOS-Gated ML Retraining Pipeline")
    parser.add_argument("--cutoff-date", default="auto", help="YYYY-MM-DD or 'auto' for rolling holdout")
    parser.add_argument("--rolling-holdout-days", type=int, default=120)
    parser.add_argument("--min-date", default="2012-01-01")
    parser.add_argument("--hazard-min-date", default="2014-01-01")
    parser.add_argument("--zip-dir", default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--no-rollback", action="store_true")
    args = parser.parse_args()

    res = run_auto_retrain_pipeline(
        cutoff_date=args.cutoff_date,
        rolling_holdout_days=args.rolling_holdout_days,
        min_date=args.min_date,
        hazard_min_date=args.hazard_min_date,
        zip_dir=args.zip_dir,
        skip_download=args.skip_download,
        rollback_on_fail=not args.no_rollback,
    )
    print(json.dumps(res, indent=2))
    if not res["gate_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
