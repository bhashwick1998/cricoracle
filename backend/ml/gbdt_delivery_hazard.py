"""
GBDT Delivery-by-Delivery Hazard Engine (LightGBM / Survival Analysis)
Loads the real Cricsheet-trained portable LightGBM multinomial hazard model
(`backend/data/piml_models/delivery_hazard_lgb.pkl`, zero scikit-learn dependency)
predicting [dot, one, two, three, four, six, extra, wicket].
"""

import logging
import math
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

logger = logging.getLogger(__name__)

DELIVERY_HAZARD_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "piml_models", "delivery_hazard_lgb.pkl")
)
OUTCOME_KEYS = ["dot", "one", "two", "three", "four", "six", "extra", "wicket"]
PITCH_CODE_MAP = {"flat": 0.0, "balanced": 1.0, "bouncy": 2.0, "green": 3.0, "dusty": 4.0}
FMT_CODE_MAP = {"T20": 0.0, "T20I": 0.0, "ODI": 1.0, "TEST": 2.0}


class GBDTDeliveryHazardModel:
    """Portable Cricsheet-calibrated 8-class LightGBM delivery outcome & wicket hazard predictor."""

    def __init__(self, model_path: Optional[str] = None):
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self._is_trained = False
        self._model_path = model_path or DELIVERY_HAZARD_MODEL_PATH
        self._load_pretrained_artifact()

    def _load_pretrained_artifact(self) -> None:
        if not HAS_LIGHTGBM or not os.path.exists(self._model_path):
            return
        try:
            with open(self._model_path, "rb") as fh:
                payload = pickle.load(fh)
            model_str = payload.get("model_str") if isinstance(payload, dict) else None
            if model_str:
                bst = lgb.Booster(model_str=model_str)
                self.model = bst
                self.metadata = {k: v for k, v in payload.items() if k != "model_str"}
                self._is_trained = True
        except Exception as exc:
            logger.warning("Failed to load delivery_hazard_lgb.pkl: %s", exc)
            self.model = None
            self._is_trained = False

    def _fallback_vector(self, overs_bowled: float, bowler_econ: float, pitch_type: str, fmt_code: int) -> np.ndarray:
        if fmt_code == 2:
            base = np.array([0.66, 0.19, 0.035, 0.008, 0.055, 0.006, 0.021, 0.025], dtype=float)
        elif fmt_code == 1:
            base = np.array([0.46, 0.31, 0.065, 0.010, 0.085, 0.022, 0.024, 0.024], dtype=float)
        else:
            p_map = {
                "flat": [0.33, 0.34, 0.075, 0.005, 0.125, 0.062, 0.028, 0.035],
                "dusty": [0.41, 0.33, 0.065, 0.005, 0.088, 0.032, 0.025, 0.045],
                "green": [0.38, 0.33, 0.065, 0.005, 0.100, 0.048, 0.027, 0.045],
                "bouncy": [0.35, 0.33, 0.070, 0.005, 0.120, 0.058, 0.027, 0.040],
                "balanced": [0.37, 0.34, 0.070, 0.005, 0.108, 0.045, 0.026, 0.036],
            }
            base = np.array(p_map.get(str(pitch_type).lower(), p_map["balanced"]), dtype=float)
        if bowler_econ > 0:
            ratio = max(0.75, min(1.30, bowler_econ / (3.3 if fmt_code == 2 else (5.4 if fmt_code == 1 else 8.0))))
            base[4] *= ratio
            base[5] *= ratio
            base[0] *= (2.0 - ratio) * 0.5 + 0.5
        return base / np.sum(base)

    def predict_probs_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized prediction for an (N, 14) float feature matrix."""
        if self._is_trained and self.model is not None:
            probs = np.asarray(self.model.predict(X), dtype=float)
            if probs.ndim == 1:
                probs = probs.reshape(1, -1)
            row_sums = np.maximum(1e-9, probs.sum(axis=1, keepdims=True))
            return probs / row_sums
        out = np.zeros((len(X), 8), dtype=float)
        for i in range(len(X)):
            out[i] = self._fallback_vector(float(X[i, 3]), float(X[i, 2]), "balanced", int(X[i, 9]))
        return out

    def predict_delivery_probabilities(
        self,
        balls_faced: int,
        control_pct: float = 0.80,
        batter_sr: float = 130.0,
        bowler_econ: float = 7.8,
        overs_bowled: float = 10.0,
        wickets_lost: int = 3,
        consecutive_dots: int = 0,
        pitch_type: str = "flat",
        is_day_night: int = 0,
        fmt: str = "T20",
        rrr_pressure: float = 0.0,
        innings_num: int = 1,
        is_spin: int = 0,
        bat_hand_left: int = 0,
    ) -> Dict[str, float]:
        """Predicts calibrated 8-class outcome probabilities for the next delivery."""
        from backend.engine.cricsheet_pitch_intelligence import canonicalize_pitch_type

        canon_p = canonicalize_pitch_type(pitch_type)
        p_code = PITCH_CODE_MAP.get(canon_p, 1.0)
        fmt_u = str(fmt or "T20").upper()
        fmt_code = 0 if "T20" in fmt_u else (1 if "ODI" in fmt_u else 2)
        std_ov = 20.0 if fmt_code == 0 else (50.0 if fmt_code == 1 else 110.0)
        prog = max(0.0, min(1.0, float(overs_bowled) / std_ov))

        x_vec = np.array([[
            float(max(0, balls_faced)),
            float(batter_sr),
            float(bowler_econ),
            float(max(0.0, overs_bowled)),
            float(prog),
            float(max(0, min(9, wickets_lost))),
            float(max(0, min(6, consecutive_dots))),
            float(p_code),
            float(1 if is_day_night else 0),
            float(fmt_code),
            float(max(1, min(4, innings_num))),
            float(max(-5.0, min(14.0, rrr_pressure))),
            float(1 if is_spin else 0),
            float(1 if bat_hand_left else 0),
        ]], dtype=np.float32)

        if self._is_trained and self.model is not None:
            probs = np.asarray(self.model.predict(x_vec)[0], dtype=float)
            # Subtle residual false-shot adjustment when live commentary signals control loss
            ctrl = float(control_pct)
            if abs(ctrl - 0.80) > 0.03 and len(probs) >= 8:
                wkt_adj = max(0.75, min(1.35, 1.0 + (0.80 - ctrl) * 0.90))
                probs[7] *= wkt_adj
                probs[0] *= max(0.85, 1.0 + (0.80 - ctrl) * 0.25)
                probs = np.maximum(1e-6, probs)
                probs /= float(np.sum(probs))
        else:
            probs = self._fallback_vector(overs_bowled, bowler_econ, canon_p, fmt_code)

        res: Dict[str, float] = {}
        for idx, o in enumerate(OUTCOME_KEYS):
            res[o] = round(float(probs[idx]), 4) if idx < len(probs) else 0.0
        return res


_GBDT_HAZARD_ENGINE: Optional[GBDTDeliveryHazardModel] = None


def invalidate_gbdt_hazard_cache() -> None:
    global _GBDT_HAZARD_ENGINE
    _GBDT_HAZARD_ENGINE = None


def get_gbdt_hazard_engine() -> GBDTDeliveryHazardModel:
    global _GBDT_HAZARD_ENGINE
    if _GBDT_HAZARD_ENGINE is None:
        _GBDT_HAZARD_ENGINE = GBDTDeliveryHazardModel()
    return _GBDT_HAZARD_ENGINE
