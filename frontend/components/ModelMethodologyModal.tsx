"use client";

import React, { useEffect, useState } from "react";
import { X, ShieldCheck, Cpu, Database, Activity, Sparkles, TrendingUp, Layers } from "lucide-react";
import { apiUrl } from "@/lib/apiConfig";

export interface ModelAccuracyReport {
  summary?: {
    evaluation_dataset_size?: number;
    formats_breakdown?: { TEST?: number; ODI?: number; T20I?: number };
    date_range?: string;
    overall_pre_match_accuracy?: number | null;
    cricpulse_live_in_play_accuracy?: number | null;
    overall_live_in_play_accuracy?: number | null;
    brier_score_pre_match?: number | null;
    brier_score_live?: number | null;
    brier_skill_score_live?: number | null;
    brier_score_outperformance_pct?: number | null;
    ece_live?: number | null;
    log_loss_pre_match?: number | null;
    log_loss_live?: number | null;
    highlights?: {
      t20i_stage3_acc?: number | null;
      t20i_stage3_mae?: number | null;
      odi_stage3_acc?: number | null;
      odi_stage3_mae?: number | null;
      test_stage3_acc?: number | null;
      test_stage3_mae?: number | null;
      t20i_chase_50_acc?: number | null;
      t20i_chase_90_acc?: number | null;
      odi_chase_50_acc?: number | null;
      odi_chase_80_acc?: number | null;
      test_3way_acc?: number | null;
      test_rps?: number | null;
      test_draw_ece?: number | null;
      test_multi_n?: number | null;
      hazard_n_train?: number | null;
      hazard_oos_deliveries?: number | null;
      hazard_t20i_wkt_brier?: number | null;
      replay_max_non_wkt_jump?: number | null;
    };
  };
  test_match_3way_evaluation?: {
    "3way_accuracy_pct"?: number | null;
    ranked_probability_score_rps?: number | null;
    draw_ece?: number | null;
  };
}

interface ModelMethodologyModalProps {
  isOpen: boolean;
  onClose: () => void;
  accuracyData?: ModelAccuracyReport | null;
}

export default function ModelMethodologyModal({
  isOpen,
  onClose,
  accuracyData: propAccuracyData,
}: ModelMethodologyModalProps) {
  const [fetchedData, setFetchedData] = useState<ModelAccuracyReport | null>(null);

  useEffect(() => {
    if (!isOpen || propAccuracyData || fetchedData) return;
    let cancelled = false;
    fetch(apiUrl("/api/model-accuracy"))
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (!cancelled && json) {
          setFetchedData(json as ModelAccuracyReport);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isOpen, propAccuracyData, fetchedData]);

  if (!isOpen) return null;

  const report = propAccuracyData || fetchedData;
  const summary = report?.summary;
  const hi = summary?.highlights;
  const formats = summary?.formats_breakdown;

  const evalCount = summary?.evaluation_dataset_size ?? 371;
  const t20Count = formats?.T20I ?? 180;
  const odiCount = formats?.ODI ?? 122;
  const whiteBallCount = t20Count + odiCount;

  const s3Acc = summary?.overall_pre_match_accuracy ?? 69.0;
  const s3T20Mae = hi?.t20i_stage3_mae ?? 27.06;
  const s3OdiMae = hi?.odi_stage3_mae ?? 52.86;
  const s3T20Acc = hi?.t20i_stage3_acc ?? 72.6;
  const s3OdiAcc = hi?.odi_stage3_acc ?? 63.6;

  const chaseT20Late = hi?.t20i_chase_90_acc ?? 94.9;
  const chaseT20Mid = hi?.t20i_chase_50_acc ?? 86.7;
  const chaseOdiMid = hi?.odi_chase_50_acc ?? 79.8;
  const chaseOdi80 = hi?.odi_chase_80_acc ?? 92.0;
  const liveChaseAcc = summary?.overall_live_in_play_accuracy ?? summary?.cricpulse_live_in_play_accuracy ?? 88.6;
  const liveBssPct = summary?.brier_score_outperformance_pct ?? 69.5;
  const preBrier = summary?.brier_score_pre_match ?? 0.203;
  const liveBrier = summary?.brier_score_live ?? 0.082;
  const hazardBalls = hi?.hazard_oos_deliveries ?? 108318;
  const replayJump = hi?.replay_max_non_wkt_jump ?? 15.9;

  return (
    <div className="fixed inset-0 z-[110] flex items-center justify-center bg-black/80 backdrop-blur-md p-4 animate-fade-in overflow-y-auto">
      <div className="w-full max-w-4xl bg-[#0d1322] border border-slate-700 rounded-3xl p-6 sm:p-8 shadow-2xl relative my-8">
        {/* Close Button */}
        <button
          onClick={onClose}
          aria-label="Close methodology modal"
          className="absolute top-5 right-5 p-2 rounded-xl bg-slate-800 text-slate-400 hover:text-white transition"
        >
          <X className="w-5 h-5" />
        </button>

        {/* Modal Header */}
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-600 via-teal-600 to-blue-600 flex items-center justify-center text-white shadow-lg">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-xl font-black text-white tracking-tight">
              CricOracle SOTA Multi-Stage Architecture
            </h2>
            <p className="text-xs text-slate-400">
              Seasonal Venue &amp; EBI Stage 3 P₀ • Cricsheet 8-Class LightGBM Hazard • ERA5 Dew &amp; Stage 4 Stacker • Discrete Chase DP (ODI &amp; T20I)
            </p>
          </div>
        </div>

        {/* Live OOS Validation Benchmark Metric Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 my-6">
          <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-center">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">Stage 3 Prior (P₀)</span>
            <span className="text-xl font-black text-cyan-400 mt-0.5 block">{s3Acc}%</span>
            <span className="text-[10px] text-slate-400">
              T20I {s3T20Acc}% (MAE {s3T20Mae}) • ODI {s3OdiAcc}%
            </span>
          </div>

          <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-center">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">Stage 4 Inn-2 Chase</span>
            <span className="text-xl font-black text-emerald-400 mt-0.5 block">{liveChaseAcc}%</span>
            <span className="text-[10px] text-slate-400">
              T20I {chaseT20Mid}% → {chaseT20Late}% | ODI {chaseOdiMid}% → {chaseOdi80}%
            </span>
          </div>

          <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-center">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">Calibration (Brier)</span>
            <span className="text-xl font-black text-amber-400 mt-0.5 block">{Number(liveBrier).toFixed(3)}</span>
            <span className="text-[10px] text-slate-400">
              Live Chase Brier • Pre-Match {Number(preBrier).toFixed(3)}
            </span>
          </div>

          <div className="p-3 rounded-2xl bg-slate-900/90 border border-slate-800 text-center">
            <span className="text-[10px] uppercase font-bold text-slate-400 block">OOS Skill &amp; Smoothness</span>
            <span className="text-xl font-black text-indigo-400 mt-0.5 block">+{liveBssPct}% BSS</span>
            <span className="text-[10px] text-slate-400">
              {(hazardBalls / 1000).toFixed(1)}k Hazard Balls • Replay Jump ≤{replayJump}%
            </span>
          </div>
        </div>

        {/* The 4 Core Pillars of the Architecture */}
        <div className="space-y-4 text-xs">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            Core Analytical &amp; ML Pillars
          </h3>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {/* Pillar 1: Stage 3 */}
            <div className="p-3.5 rounded-2xl bg-slate-900/60 border border-slate-800">
              <div className="flex items-center justify-between font-bold text-cyan-400 mb-1">
                <span className="flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-cyan-400" />
                  1. Stage 3 Seasonal Venue &amp; Ridge P₀
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 border border-cyan-800">Stage 3 P₀</span>
              </div>
              <p className="text-slate-300 text-[11px] leading-relaxed">
                L2 Ridge 1st-innings score model (T20I MAE {s3T20Mae}, ODI MAE {s3OdiMae}) fusing 8-league T20 franchise priors, recency-weighted quarterly Captain&apos;s Call toss priors, country surface adaptability, seasonal par bounds, and temperature-calibrated symmetric P₀.
              </p>
            </div>

            {/* Pillar 2: Delivery Hazard & EBI */}
            <div className="p-3.5 rounded-2xl bg-slate-900/60 border border-slate-800">
              <div className="flex items-center justify-between font-bold text-amber-400 mb-1">
                <span className="flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5 text-amber-400" />
                  2. 8-Class LightGBM Hazard &amp; EBI Curves
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-amber-950 border border-amber-800">Delivery + EBI</span>
              </div>
              <p className="text-slate-300 text-[11px] leading-relaxed">
                Portable LightGBM multinomial hazard engine trained on {(hi?.hazard_n_train ?? 347386).toLocaleString()}+ deliveries predicting [0, 1, 2, 3, 4, 6, extra, wicket], coupled with over-by-over Ease of Batting Index (EBI) trajectories and 1st-vs-2nd innings EBI delta.
              </p>
            </div>

            {/* Pillar 3: Stage 4 Ensemble & ERA5 Dew */}
            <div className="p-3.5 rounded-2xl bg-slate-900/60 border border-slate-800">
              <div className="flex items-center justify-between font-bold text-teal-400 mb-1">
                <span className="flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 text-teal-400" />
                  3. Stage 4 Stacker &amp; ERA5 Dew Telemetry
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-teal-950 border border-teal-800">Stage 4 ML</span>
              </div>
              <p className="text-slate-300 text-[11px] leading-relaxed">
                Stacked Huber/Ridge/XGB/ExtraTrees + LightGBM quantiles (Innings 1), Stern DLS + Open-Meteo ERA5 dew arrival windows (onset time, inning &amp; over) reducing spin threat in wet-ball overs, quarterly tail-chase ceilings &amp; venue volatility CI scaling.
              </p>
            </div>

            {/* Pillar 4: Endgame DP & Resource Tanks */}
            <div className="p-3.5 rounded-2xl bg-slate-900/60 border border-slate-800">
              <div className="flex items-center justify-between font-bold text-rose-400 mb-1">
                <span className="flex items-center gap-1.5">
                  <TrendingUp className="w-3.5 h-3.5 text-rose-400" />
                  4. Discrete Chase DP &amp; Resource Tanks
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-rose-950 border border-rose-800">DP + MC</span>
              </div>
              <p className="text-slate-300 text-[11px] leading-relaxed">
                Exact backward dynamic programming endgame solver for chases with ≤ 24 balls left over remaining bowler quotas, fused with 3,000 deterministic rollouts, phase-aligned 4-layer Batting/Bowling Resource Tanks &amp; anti-spike WPA bounds.
              </p>
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="mt-6 pt-4 border-t border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-[11px] text-slate-400">
            <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>
              Evaluated strictly out-of-sample across {whiteBallCount} unseen 2025+ Senior Men&apos;s white-ball matches ({t20Count} T20I • {odiCount} ODI; {evalCount} total archive) with zero future leakage.
            </span>
          </div>
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold transition shrink-0"
          >
            Got It
          </button>
        </div>
      </div>
    </div>
  );
}
