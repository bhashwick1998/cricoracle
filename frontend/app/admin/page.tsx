"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import {
  ShieldCheck,
  ArrowLeft,
  Share2,
  Download,
  Lock,
  LogOut,
  RefreshCw,
  Copy,
  Check,
  Activity,
  Send,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  ReferenceLine,
  Tooltip,
} from "recharts";
import { apiUrl } from "@/lib/apiConfig";
import { useAdminAuth, getAdminHeaders } from "@/lib/adminAuth";
import { getTeamMeta, formatDateTime } from "@/lib/teamUtils";
import TeamFlag from "@/components/TeamFlag";

interface AdminDelivery {
  id?: number;
  innings?: number;
  over?: number;
  ball?: number;
  p_team_a_after?: number;
  score_after?: number;
  wickets_after?: number;
  wpa?: number;
}

interface AdminMatchRecord {
  id: string;
  series_name?: string;
  format?: string;
  state?: string;
  scheduled_start?: string;
  team_a_id?: string;
  team_b_id?: string;
  team_a_name?: string;
  team_b_name?: string;
  team_a_short?: string;
  team_b_short?: string;
  venue_id?: string;
  venue_name?: string;
  venue_city?: string;
  p_team_a: number;
  p_team_b: number;
  p_draw?: number;
  p0_pre_match?: number;
  par_score_projected?: number;
  delta_toss_shift?: number;
  last_wpa_swing?: number;
  current_innings?: number;
  current_score?: number;
  current_wickets?: number;
  current_overs?: number;
  current_balls?: number;
  innings_1_team_id?: string;
  innings_1_score?: number;
  innings_1_wickets?: number;
  batting_team_id?: string;
  toss_winner_id?: string;
  toss_decision?: string;
  target_runs?: number;
  match_status_text?: string;
  active_pitch_type?: string;
  ground_pitch_archetype?: string;
  pitch_type?: string;
  pitch_display_name?: string;
  dew_factor?: number;
  dew_intelligence?: {
    status_badge?: string;
    chase_equity_boost_pct?: number;
    dew_factor_calibrated?: number;
  };
  spin_wicket_ratio?: number;
  chase_win_pct?: number;
  cricsheet_toss_factors?: {
    bat_first_win_pct?: number;
    field_first_win_pct?: number;
  };
  team_a_country_pitch_adaptability?: number;
  team_b_country_pitch_adaptability?: number;
  team_a_country_pitch_adaptability_details?: {
    recent_1yr_score?: number;
  };
  team_b_country_pitch_adaptability_details?: {
    recent_1yr_score?: number;
  };
  scenario_score_projections?: AdminScoreProjections;
}

interface AdminVenueRecord {
  spin_wicket_ratio?: number;
  bat_first_win_pct?: number;
  chase_win_pct?: number;
  dew_factor?: number;
  avg_first_innings_score_t20?: number;
  avg_first_innings_score_odi?: number;
}

interface AdminScoreProjections {
  four_stage_progression?: {
    stage_3_xi_toss?: {
      team_a_par?: number;
      team_b_par?: number;
    };
    stage_4_live?: {
      active_team_projected_final?: number;
    };
  };
  stage_3_dual_first_innings?: {
    team_a_par?: number;
    team_b_par?: number;
  };
}

interface AdminMatchBundle {
  match: AdminMatchRecord;
  venue: AdminVenueRecord;
  deliveries: AdminDelivery[];
  score_projections: AdminScoreProjections;
}

function buildWormSeries(match: AdminMatchRecord, deliveries: AdminDelivery[]) {
  const p0A = Number(match.p0_pre_match ?? match.p_team_a ?? 50);
  const p0Draw = match.format === "TEST" ? Number(match.p_draw ?? 14) : 0;
  const p0B = Math.max(0, Math.round((100 - p0Draw - p0A) * 10) / 10);
  const pts = [
    {
      overBall: "0.0",
      p_team_a: p0A,
      p_team_b: p0B,
      p_draw: p0Draw,
      score: 0,
      wickets: 0,
      wpa: 0,
    },
  ];
  const sorted = [...(deliveries || [])].sort((a, b) => {
    const ka = Number(a?.innings || 1) * 10000 + Number(a?.over || 0) * 6 + Number(a?.ball || 0);
    const kb = Number(b?.innings || 1) * 10000 + Number(b?.over || 0) * 6 + Number(b?.ball || 0);
    return ka !== kb ? ka - kb : Number(a?.id || 0) - Number(b?.id || 0);
  });
  for (const d of sorted) {
    const pA = Number(d.p_team_a_after ?? match.p_team_a ?? 50);
    const pD = match.format === "TEST" ? Number(match.p_draw || 0) : 0;
    const pB = Math.max(0, Math.round((100 - pD - pA) * 10) / 10);
    pts.push({
      overBall: `${Number(d.innings || 1) > 1 ? `I${d.innings} ` : ""}${d.over}.${d.ball}`,
      p_team_a: Math.round(pA * 10) / 10,
      p_team_b: pB,
      p_draw: pD,
      score: Number(d.score_after || 0),
      wickets: Number(d.wickets_after || 0),
      wpa: Number(d.wpa || 0),
    });
  }
  return pts;
}

function renderSquareCanvas(drawFn: (ctx: CanvasRenderingContext2D, w: number, h: number) => void): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 1080;
  canvas.height = 1080;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    drawFn(ctx, 1080, 1080);
  }
  return canvas;
}

async function downloadSquarePng(
  filename: string,
  drawFn: (ctx: CanvasRenderingContext2D, w: number, h: number) => void
) {
  const canvas = renderSquareCanvas(drawFn);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) return;

  const isIOS =
    typeof navigator !== "undefined" &&
    (/iPad|iPhone|iPod/.test(navigator.userAgent) ||
      (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.userAgent)));

  if (isIOS && typeof navigator !== "undefined" && "share" in navigator && "canShare" in navigator) {
    try {
      const file = new File([blob], filename, { type: "image/png" });
      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          title: "CricOracle Win Predictor",
          files: [file],
        });
        return;
      }
    } catch {
      // User cancelled or share unavailable; fall through to blob download/open
    }
  }

  const blobUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = blobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  if (isIOS) {
    window.open(blobUrl, "_blank", "noopener,noreferrer");
  }
  setTimeout(() => URL.revokeObjectURL(blobUrl), 60000);
}

function drawFlagBadge(ctx: CanvasRenderingContext2D, code: string, x: number, y: number, w: number, h: number) {
  const c = (code || "").toUpperCase().trim();
  ctx.save();
  roundRect(ctx, x, y, w, h, 4);
  ctx.clip();

  if (c === "IND") {
    ctx.fillStyle = "#FF9933"; ctx.fillRect(x, y, w, h / 3);
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x, y + h / 3, w, h / 3);
    ctx.fillStyle = "#138808"; ctx.fillRect(x, y + (2 * h) / 3, w, h / 3);
    ctx.strokeStyle = "#000080"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(x + w / 2, y + h / 2, h * 0.13, 0, Math.PI * 2); ctx.stroke();
  } else if (c === "NZ" || c === "AUS") {
    ctx.fillStyle = "#012169"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x, y + h * 0.19, w * 0.44, h * 0.12);
    ctx.fillRect(x + w * 0.18, y, w * 0.08, h * 0.5);
    ctx.fillStyle = "#C8102E"; ctx.fillRect(x, y + h * 0.22, w * 0.44, h * 0.06);
    ctx.fillRect(x + w * 0.2, y, w * 0.04, h * 0.5);
    ctx.fillStyle = c === "NZ" ? "#C8102E" : "#FFFFFF";
    [[0.75, 0.28], [0.86, 0.48], [0.64, 0.5], [0.75, 0.75]].forEach(([rx, ry]) => {
      ctx.beginPath(); ctx.arc(x + w * rx, y + h * ry, h * 0.07, 0, Math.PI * 2); ctx.fill();
    });
  } else if (c === "ENG") {
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#CE1124";
    ctx.fillRect(x + w * 0.42, y, w * 0.16, h);
    ctx.fillRect(x, y + h * 0.38, w, h * 0.24);
  } else if (c === "PAK") {
    ctx.fillStyle = "#FFFFFF"; ctx.fillRect(x, y, w * 0.26, h);
    ctx.fillStyle = "#01411C"; ctx.fillRect(x + w * 0.26, y, w * 0.74, h);
    ctx.fillStyle = "#FFFFFF"; ctx.beginPath(); ctx.arc(x + w * 0.62, y + h * 0.5, h * 0.22, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#01411C"; ctx.beginPath(); ctx.arc(x + w * 0.67, y + h * 0.46, h * 0.19, 0, Math.PI * 2); ctx.fill();
  } else if (c === "SA") {
    ctx.fillStyle = "#E03C31"; ctx.fillRect(x, y, w, h * 0.42);
    ctx.fillStyle = "#001489"; ctx.fillRect(x, y + h * 0.58, w, h * 0.42);
    ctx.fillStyle = "#007749"; ctx.fillRect(x, y + h * 0.36, w, h * 0.28);
    ctx.fillStyle = "#000000"; ctx.beginPath(); ctx.moveTo(x, y + h * 0.15); ctx.lineTo(x + w * 0.35, y + h * 0.5); ctx.lineTo(x, y + h * 0.85); ctx.closePath(); ctx.fill();
  } else if (c === "SL") {
    ctx.fillStyle = "#FFBE29"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#00534E"; ctx.fillRect(x + w * 0.08, y + h * 0.12, w * 0.14, h * 0.76);
    ctx.fillStyle = "#EB7400"; ctx.fillRect(x + w * 0.22, y + h * 0.12, w * 0.14, h * 0.76);
    ctx.fillStyle = "#8D153A"; ctx.fillRect(x + w * 0.4, y + h * 0.12, w * 0.52, h * 0.76);
  } else if (c === "BAN") {
    ctx.fillStyle = "#006A4E"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#F42A41"; ctx.beginPath(); ctx.arc(x + w * 0.45, y + h * 0.5, h * 0.28, 0, Math.PI * 2); ctx.fill();
  } else if (c === "AFG") {
    ctx.fillStyle = "#000000"; ctx.fillRect(x, y, w / 3, h);
    ctx.fillStyle = "#D32011"; ctx.fillRect(x + w / 3, y, w / 3, h);
    ctx.fillStyle = "#007A36"; ctx.fillRect(x + (2 * w) / 3, y, w / 3, h);
  } else if (c === "WI") {
    ctx.fillStyle = "#7B0041"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#FCD116"; ctx.beginPath(); ctx.arc(x + w * 0.5, y + h * 0.5, h * 0.24, 0, Math.PI * 2); ctx.fill();
  } else {
    ctx.fillStyle = "#1e293b"; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#38bdf8"; ctx.font = `bold ${Math.round(h * 0.55)}px sans-serif`;
    ctx.textAlign = "center"; ctx.fillText(c.slice(0, 3), x + w / 2, y + h * 0.7); ctx.textAlign = "left";
  }
  ctx.restore();
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = 1;
  roundRect(ctx, x, y, w, h, 4);
  ctx.stroke();
}

async function shareSquareCardToFacebook(
  matchId: string,
  filename: string,
  caption: string,
  drawFn: (ctx: CanvasRenderingContext2D, w: number, h: number) => void
) {
  const canvas = renderSquareCanvas(drawFn);
  const shareUrl = `${window.location.origin}/match/${matchId}`;
  try {
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    if (blob && typeof navigator !== "undefined" && "share" in navigator && "canShare" in navigator) {
      const file = new File([blob], filename, { type: "image/png" });
      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          title: "CricOracle Win Predictor",
          text: caption,
          url: shareUrl,
          files: [file],
        });
        return;
      }
    }
  } catch (err: any) {
    // Do NOT trigger download + popup fallback if the user intentionally cancelled the native share sheet
    if (err?.name === "AbortError") {
      return;
    }
    // Fallback to PNG download + Facebook Sharer dialog for unsupported browsers
  }
  downloadSquarePng(filename, drawFn);
  const fbUrl = `https://www.facebook.com/sharer/sharer.php?u=${encodeURIComponent(shareUrl)}&quote=${encodeURIComponent(caption)}`;
  window.open(fbUrl, "_blank", "noopener,noreferrer,width=640,height=640");
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

export default function AdminFacebookStudioPage() {
  const { isAdmin, loginAdmin, logoutAdmin } = useAdminAuth();
  const [adminUser, setAdminUser] = useState("");
  const [adminPass, setAdminPass] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);

  const [bundles, setBundles] = useState<AdminMatchBundle[]>([]);
  const [loading, setLoading] = useState(true);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [fbStatus, setFbStatus] = useState<{
    configured: boolean;
    auto_publish_enabled: boolean;
    page_id_masked?: string;
  } | null>(null);
  const [publishingKey, setPublishingKey] = useState<string | null>(null);
  const [publishFeedback, setPublishFeedback] = useState<Record<string, { ok: boolean; text: string }>>({});

  useEffect(() => {
    if (!isAdmin) return;
    let active = true;
    (async () => {
      try {
        fetch(apiUrl("/api/admin/facebook/status"), { headers: getAdminHeaders(), cache: "no-store" })
          .then((r) => (r.ok ? r.json() : null))
          .then((j) => {
            if (active && j) setFbStatus(j);
          })
          .catch(() => {});
        const [rLive, rS3] = await Promise.all([
          fetch(apiUrl("/api/matches"), { cache: "no-store" }),
          fetch(apiUrl("/api/matches?state=XI_AND_TOSS_LOCKED"), { cache: "no-store" }).catch(() => null),
        ]);
        const liveArr = rLive.ok ? await rLive.json() : [];
        const s3Arr = rS3 && rS3.ok ? await rS3.json() : [];
        const allMap = new Map<string, AdminMatchRecord>();
        for (const m of [...(Array.isArray(liveArr) ? liveArr : []), ...(Array.isArray(s3Arr) ? s3Arr : [])]) {
          if (m?.id && !allMap.has(m.id)) allMap.set(m.id, m);
        }
        const detailed = await Promise.all(
          Array.from(allMap.values()).map(async (m) => {
            try {
              const dr = await fetch(apiUrl(`/api/matches/${m.id}`), { cache: "no-store" });
              if (dr.ok) {
                const j = await dr.json();
                return {
                  match: { ...m, ...(j.match || {}) },
                  venue: j.venue_historical_profile || j.venue || {},
                  deliveries: j.deliveries || [],
                  score_projections: j.score_projections || m.scenario_score_projections || {},
                };
              }
            } catch {
              // fallback to list item
            }
            return {
              match: m,
              venue: {},
              deliveries: [],
              score_projections: m.scenario_score_projections || {},
            };
          })
        );
        if (active) setBundles(detailed);
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [isAdmin, refreshTick]);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await loginAdmin(adminUser, adminPass);
    if (ok) {
      setLoginError(null);
      setAdminUser("");
      setAdminPass("");
    } else {
      setLoginError("Invalid admin credentials");
    }
  };

  const copyCaption = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const publishToFacebookPage = async (
    matchId: string,
    cardType: "live" | "stage3" | "worm",
    caption: string,
    drawFn: (ctx: CanvasRenderingContext2D, w: number, h: number) => void
  ) => {
    const key = `${cardType}-${matchId}`;
    setPublishingKey(key);
    try {
      const canvas = renderSquareCanvas(drawFn);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("Failed to render PNG");
      const form = new FormData();
      form.append("match_id", matchId);
      form.append("card_type", cardType);
      form.append("caption", caption);
      form.append("image", blob, `cricoracle-${cardType}-${matchId}.png`);
      const resp = await fetch(apiUrl("/api/admin/facebook/publish"), {
        method: "POST",
        headers: getAdminHeaders(),
        body: form,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data?.ok) {
        throw new Error(data?.detail || "Publish failed");
      }
      setPublishFeedback((prev) => ({
        ...prev,
        [key]: { ok: true, text: `Published (${data.post_id || "OK"})` },
      }));
    } catch (err) {
      setPublishFeedback((prev) => ({
        ...prev,
        [key]: { ok: false, text: err instanceof Error ? err.message : "Failed" },
      }));
    } finally {
      setPublishingKey(null);
    }
  };

  if (!isAdmin) {
    return (
      <div className="min-h-screen bg-[#070b14] text-slate-100 flex items-center justify-center p-4">
        <div className="w-full max-w-sm rounded-2xl bg-[#0d1322] border border-slate-800 p-6 shadow-2xl space-y-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Lock className="w-4 h-4 text-amber-400" />
              <h1 className="text-base font-black text-white">CricOracle Admin Login</h1>
            </div>
            <Link href="/" className="text-xs text-cyan-400 hover:text-cyan-300 font-semibold">
              Back
            </Link>
          </div>
          <form onSubmit={handleLogin} className="space-y-3">
            <div>
              <label className="text-[11px] font-semibold text-slate-400 block mb-1">Username</label>
              <input
                type="text"
                value={adminUser}
                onChange={(e) => setAdminUser(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-white text-xs focus:outline-none focus:border-cyan-500"
                autoFocus
              />
            </div>
            <div>
              <label className="text-[11px] font-semibold text-slate-400 block mb-1">Password</label>
              <input
                type="password"
                value={adminPass}
                onChange={(e) => setAdminPass(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-white text-xs focus:outline-none focus:border-cyan-500"
              />
            </div>
            {loginError && <p className="text-xs text-rose-400 font-semibold">{loginError}</p>}
            <button
              type="submit"
              className="w-full py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold transition"
            >
              Sign In
            </button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#090d16]/95 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="p-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 hover:text-white transition"
            >
              <ArrowLeft className="w-4 h-4" />
            </Link>
            <div>
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-amber-400" />
                <h1 className="text-base sm:text-lg font-black text-white">
                  Admin Facebook Studio • Square Match &amp; Worm Post Cards
                </h1>
              </div>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                Branded CricOracle Win Predictor • 1:1 Square PNG Download &amp; Direct Facebook Share
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setRefreshTick((t) => t + 1)}
              className="px-3 py-1.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold flex items-center gap-1.5 transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Refresh</span>
            </button>
            <button
              onClick={logoutAdmin}
              className="px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 text-xs font-semibold flex items-center gap-1"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Logout</span>
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-10">
        <div
          className={`rounded-2xl border px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs ${
            fbStatus?.configured
              ? "bg-emerald-950/35 border-emerald-500/40 text-emerald-200"
              : "bg-amber-950/30 border-amber-500/40 text-amber-200"
          }`}
        >
          <div className="flex items-center gap-2 font-semibold">
            <Send className="w-4 h-4 shrink-0" />
            {fbStatus?.configured ? (
              <span>
                Meta Graph API Connected (Page {fbStatus.page_id_masked}) •{" "}
                {fbStatus.auto_publish_enabled
                  ? "Auto-Publishing Active on Stage 3 Lock & Live Milestones"
                  : "Manual 1-Click Publish Ready"}
              </span>
            ) : (
              <span>
                Meta Graph API Auto-Publisher: Set <code className="px-1 py-0.5 rounded bg-slate-900 text-amber-300">FB_PAGE_ID</code> &amp;{" "}
                <code className="px-1 py-0.5 rounded bg-slate-900 text-amber-300">FB_PAGE_ACCESS_TOKEN</code> on backend for automatic Stage 3 Lock &amp; Live Milestone posting.
              </span>
            )}
          </div>
        </div>
        {loading ? (
          <div className="p-10 rounded-2xl bg-slate-900/60 border border-slate-800 text-center text-sm text-slate-400">
            Loading matches &amp; building Facebook square cards...
          </div>
        ) : bundles.length === 0 ? (
          <div className="p-10 rounded-2xl bg-slate-900/60 border border-slate-800 text-center text-sm text-slate-400">
            No active or Stage-3 locked matches available right now.
          </div>
        ) : (
          bundles.map(({ match, venue, deliveries, score_projections }) => {
            const metaA = getTeamMeta(match.team_a_short || match.team_a_id, match.team_a_name);
            const metaB = getTeamMeta(match.team_b_short || match.team_b_id, match.team_b_name);
            const { dateStr } = formatDateTime(match.scheduled_start || "");
            const pitchType = String(match.active_pitch_type || match.ground_pitch_archetype || match.pitch_type || "flat");
            const pitchDesc = match.pitch_display_name || `${pitchType.charAt(0).toUpperCase() + pitchType.slice(1)} Deck`;
            const dewBadge = match.dew_intelligence?.status_badge || "DRY CONDITIONS";
            const dewPct = Number(match.dew_intelligence?.chase_equity_boost_pct ?? (match.dew_factor || 0.35) * 8.5).toFixed(1);
            const p0A = Number(match.p0_pre_match ?? match.p_team_a ?? 50);
            const p0DrawRaw = match.format === "TEST" ? Number((match as any).stage3_frozen?.p0_draw ?? match.p_draw ?? 0) : 0;
            const p0Draw = match.format === "TEST" ? Math.min(Math.max(0, 100 - p0A), Math.max(0, p0DrawRaw)) : 0;
            const p0B = Math.max(0, Math.round((100 - p0Draw - p0A) * 10) / 10);
            const curInn = Number(match.current_innings || 1);
            let resolvedInn1Team = match.innings_1_team_id;
            if (!resolvedInn1Team && match.toss_winner_id && match.toss_decision) {
              const td = String(match.toss_decision).toLowerCase();
              const tossBat = td === "bat" || td === "batting";
              resolvedInn1Team =
                match.toss_winner_id === match.team_a_id
                  ? tossBat ? match.team_a_id : match.team_b_id
                  : tossBat ? match.team_b_id : match.team_a_id;
            }
            const inn1IsB = (resolvedInn1Team || match.team_a_id) === match.team_b_id;
            const inn1Short = inn1IsB ? metaB.short : metaA.short;
            const batIsB = match.batting_team_id
              ? match.batting_team_id === match.team_b_id
              : curInn === 2
              ? !inn1IsB
              : inn1IsB;
            const batShort = batIsB ? metaB.short : metaA.short;
            const batName = batIsB ? metaB.name : metaA.name;
            const bowlName = batIsB ? metaA.name : metaB.name;
            const s3Dual = score_projections?.four_stage_progression?.stage_3_xi_toss || score_projections?.stage_3_dual_first_innings;
            const s3A = s3Dual?.team_a_par ?? match.par_score_projected ?? 163;
            const s3B = s3Dual?.team_b_par ?? match.par_score_projected ?? 172;
            const firstBatPar = inn1IsB ? s3B : s3A;
            const liveFirstBatProj =
              match.current_innings === 1
                ? (score_projections?.four_stage_progression?.stage_4_live?.active_team_projected_final ?? match.par_score_projected ?? firstBatPar)
                : firstBatPar;
            const spinPct = Math.round(Number(venue?.spin_wicket_ratio ?? match.spin_wicket_ratio ?? 0.45) * 100);
            const pacePct = 100 - spinPct;
            const maxBalls = match.format === "TEST" ? 540 : match.format === "ODI" ? 300 : 120;
            const ballsUsed = Number(match.current_overs || 0) * 6 + Number(match.current_balls || 0);
            const ballsRem = Math.max(0, maxBalls - ballsUsed);
            const ovFloat = Number(match.current_overs || 0) + Number(match.current_balls || 0) / 6;
            const crr = ovFloat > 0 ? (Number(match.current_score || 0) / ovFloat).toFixed(2) : "0.00";
            const needRuns = match.target_runs ? Math.max(0, Number(match.target_runs) - Number(match.current_score || 0)) : null;
            const wormSeries = buildWormSeries(match, deliveries);

            const rawBat1 =
              match.cricsheet_toss_factors?.bat_first_win_pct ??
              venue?.bat_first_win_pct ??
              (venue?.chase_win_pct != null
                ? 1 - Number(venue.chase_win_pct)
                : match.chase_win_pct != null
                ? 1 - Number(match.chase_win_pct)
                : 0.42);
            const bat1Bias = Math.round(Number(rawBat1) * 100);
            const chaseBias = 100 - bat1Bias;
            const dewMultVal = Number(match.dew_intelligence?.dew_factor_calibrated ?? match.dew_factor ?? venue?.dew_factor ?? 0.35);
            const adaptA = Number(match.team_a_country_pitch_adaptability || 75.0);
            const adaptB = Number(match.team_b_country_pitch_adaptability || 75.0);
            const adaptA12m = Math.round(Number(match.team_a_country_pitch_adaptability_details?.recent_1yr_score ?? adaptA));
            const adaptB12m = Math.round(Number(match.team_b_country_pitch_adaptability_details?.recent_1yr_score ?? adaptB));
            const isMatchLive = match.state === "LIVE_BALL_BY_BALL" || match.state === "COMPLETED";

            const scoreSummary =
              match.current_innings === 2 && match.innings_1_score != null
                ? `${inn1Short} ${match.innings_1_score}/${match.innings_1_wickets ?? 0} • ${batShort} ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`
                : `${batShort} ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`;
            const liveProjSnippet = curInn === 1 ? ` • 🔮 ${inn1Short} 1st Bat Live Proj: ~${liveFirstBatProj} runs` : "";
            const wormProjSnippet = curInn === 1 ? ` • ${inn1Short} 1st Bat Live Proj: ~${liveFirstBatProj} runs` : "";
            const locMeta = match.venue_city || match.venue_name || "";
            const liveCaption = `🏏 CricOracle Win Predictor | ${match.series_name} (${match.format})\n${locMeta ? `📍 ${locMeta} (${dateStr}) • ` : ""}⚡ Pitch: ${pitchType.toUpperCase()} (${spinPct}% Spin / ${pacePct}% Pace)\n📊 Live Win Prob: ${metaA.name} ${match.p_team_a}% vs ${metaB.name} ${match.p_team_b}%${liveProjSnippet}\n🎯 ${scoreSummary}${needRuns !== null ? ` • Need ${needRuns} off ${ballsRem} balls (CRR ${crr})` : ` • CRR ${crr}`}\n🔮 Stage 3 Prior P₀: ${metaA.short} ${p0A}% / ${metaB.short} ${p0B}%\n🌐 https://cricoracle.site\n#Cricket #${metaA.short}vs${metaB.short} #CricOracle`;
            const stage3Caption = `🔮 CricOracle Win Predictor | Pre Match Win Probability (${match.format})\n🏏 ${match.series_name}${locMeta ? ` • 📍 ${locMeta}` : ""}\n📊 Stage 3 Pre-Play P₀: ${metaA.name} ${p0A}% vs ${metaB.name} ${p0B}%\n⚡ Pitch(Historical): ${pitchDesc} • Stage 3 1st Inn Par: ${metaA.short} ~${s3A} | ${metaB.short} ~${s3B}\n🌍 Country Adaptability to Pitch Type: ${metaA.short} ${adaptA}% vs ${metaB.short} ${adaptB}%\n🎲 Toss Bias: Bat 1st ${bat1Bias}% | Chase ${chaseBias}% | Dew Mult: ${dewMultVal.toFixed(2)}\n🌐 https://cricoracle.site\n#Cricket #PreMatch #${metaA.short}vs${metaB.short} #CricOracle`;
            const wormCaption = `📈 CricOracle Live Probability Worm | ${metaA.short} vs ${metaB.short} (${match.format})\n🔴 ${metaA.name}: ${match.p_team_a}%  |  🟡 ${metaB.name}: ${match.p_team_b}%\n🏏 ${scoreSummary}${wormProjSnippet}\n⚡ Pitch: ${pitchType.toUpperCase()} • Tracked across ${deliveries.length} deliveries (Prior P₀: ${metaA.short} ${p0A}%)\n🌐 https://cricoracle.site\n#WinProbability #${metaA.short}vs${metaB.short} #CricOracle`;

            const drawLiveCard = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
                const bg = ctx.createLinearGradient(0, 0, w, h);
                bg.addColorStop(0, "#0b132b");
                bg.addColorStop(0.5, "#111c3a");
                bg.addColorStop(1, "#1e1035");
                ctx.fillStyle = bg;
                ctx.fillRect(0, 0, w, h);

                ctx.strokeStyle = "#38bdf8";
                ctx.lineWidth = 3;
                roundRect(ctx, 24, 24, w - 48, h - 48, 32);
                ctx.stroke();

                const bar = ctx.createLinearGradient(48, 28, w - 48, 28);
                bar.addColorStop(0, "#f43f5e");
                bar.addColorStop(0.5, "#fbbf24");
                bar.addColorStop(1, "#22d3ee");
                ctx.fillStyle = bar;
                roundRect(ctx, 48, 28, w - 96, 8, 4);
                ctx.fill();

                // Header
                ctx.fillStyle = "#22d3ee";
                ctx.font = "bold 24px sans-serif";
                ctx.fillText("CRICORACLE WIN PREDICTOR", 56, 82, 420);
                ctx.fillStyle = "#cbd5e1";
                ctx.font = "bold 20px sans-serif";
                const locText = [locMeta, dateStr].filter(Boolean).join(" • ");
                ctx.textAlign = "right";
                ctx.fillText(locText, w - 56, 82, 480);
                ctx.textAlign = "left";

                // Pill badges row (clamped to remaining right margin so pills never overflow card border)
                const drawPill = (x: number, y: number, text: string, bgHex: string, borderHex: string, textHex: string) => {
                  ctx.font = "bold 18px monospace";
                  const maxAvail = Math.max(60, w - 56 - x);
                  const tw = Math.min(ctx.measureText(text).width + 24, maxAvail);
                  ctx.fillStyle = bgHex;
                  roundRect(ctx, x, y, tw, 36, 12);
                  ctx.fill();
                  ctx.strokeStyle = borderHex;
                  ctx.lineWidth = 1.5;
                  ctx.stroke();
                  ctx.fillStyle = textHex;
                  ctx.fillText(text, x + 12, y + 24, Math.max(24, tw - 24));
                  return x + tw + 10;
                };
                let px = 56;
                px = drawPill(px, 104, isMatchLive ? "🔴 LIVE IN-PLAY" : "🔮 PRE-MATCH LOCKED", isMatchLive ? "rgba(225,29,72,0.28)" : "rgba(16,185,129,0.25)", isMatchLive ? "#fb7185" : "#34d399", isMatchLive ? "#fecdd3" : "#a7f3d0");
                px = drawPill(px, 104, String(match.format), "rgba(99,102,241,0.25)", "#818cf8", "#e0e7ff");
                px = drawPill(px, 104, `⚡ PITCH: ${pitchType}`, "rgba(245,158,11,0.22)", "#fbbf24", "#fde68a");
                if (w - 56 - px >= 110) {
                  drawPill(px, 104, `💧 ${dewBadge} (+${dewPct}%)`, "rgba(14,165,233,0.22)", "#38bdf8", "#bae6fd");
                }

                // Series Name
                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 26px sans-serif";
                ctx.fillText(String(match.series_name || ""), 56, 182, w - 112);

                // Win Probabilities Card
                const winBg = ctx.createLinearGradient(56, 206, w - 56, 510);
                winBg.addColorStop(0, "rgba(15,23,42,0.95)");
                winBg.addColorStop(0.5, "rgba(30,27,75,0.75)");
                winBg.addColorStop(1, "rgba(15,23,42,0.95)");
                ctx.fillStyle = winBg;
                roundRect(ctx, 56, 206, w - 112, 304, 24);
                ctx.fill();
                ctx.strokeStyle = "rgba(129,140,248,0.45)";
                ctx.lineWidth = 2;
                ctx.stroke();

                const teamMaxW = w / 2 - 175;
                drawFlagBadge(ctx, metaA.short, 84, 232, 42, 28);
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 32px sans-serif";
                ctx.fillText(`${metaA.name}  ${match.p_team_a}%`, 136, 258, teamMaxW);
                ctx.fillStyle = "#94a3b8";
                ctx.font = "bold 20px monospace";
                ctx.textAlign = "center";
                ctx.fillText("VS", w / 2, 256);
                ctx.textAlign = "right";
                ctx.fillStyle = "#fcd34d";
                ctx.font = "bold 32px sans-serif";
                const teamBLabel = `${metaB.name}  ${match.p_team_b}%`;
                ctx.fillText(teamBLabel, w - 84, 258, teamMaxW);
                const teamBW = Math.min(ctx.measureText(teamBLabel).width, teamMaxW);
                ctx.textAlign = "left";
                drawFlagBadge(ctx, metaB.short, Math.max(w / 2 + 34, w - 84 - teamBW - 52), 232, 42, 28);

                // Stage 3 & Stage 4 side-by-side boxes
                const halfW = (w - 112 - 56 - 20) / 2;
                ctx.fillStyle = "rgba(6,78,59,0.45)";
                roundRect(ctx, 84, 294, halfW, 130, 18);
                ctx.fill();
                ctx.strokeStyle = "rgba(16,185,129,0.45)";
                ctx.stroke();
                ctx.fillStyle = "#6ee7b7";
                ctx.font = "bold 22px monospace";
                ctx.fillText("Stage 3 • Prior P₀", 104, 334, halfW - 40);
                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 22px monospace";
                ctx.fillText(`${metaA.short} ${p0A}% | ${metaB.short} ${p0B}%`, 104, 374, halfW - 40);
                ctx.fillStyle = "#cbd5e1";
                ctx.font = "20px monospace";
                ctx.fillText(`Toss Shift: ${match.delta_toss_shift || 0}%`, 104, 406, halfW - 40);

                const rx = 84 + halfW + 20;
                ctx.fillStyle = "rgba(136,19,55,0.45)";
                roundRect(ctx, rx, 294, halfW, 130, 18);
                ctx.fill();
                ctx.strokeStyle = "rgba(244,63,94,0.45)";
                ctx.stroke();
                ctx.fillStyle = "#fda4af";
                ctx.font = "bold 22px monospace";
                ctx.fillText("Stage 4 • Live (In-Play)", rx + 20, 330, halfW - 40);
                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 25px monospace";
                ctx.fillText(`${metaA.short} ${match.p_team_a}% | ${metaB.short} ${match.p_team_b}%`, rx + 20, 370, halfW - 40);
                if (curInn === 1) {
                  ctx.fillStyle = "#fde047";
                  ctx.font = "bold 19px monospace";
                  ctx.fillText(`${inn1Short} 1st Bat Proj: ~${liveFirstBatProj}`, rx + 20, 404, halfW - 40);
                }

                // Adaptability row
                ctx.fillStyle = "#cffafe";
                ctx.font = "bold 22px monospace";
                ctx.fillText(`${metaA.short} Adapt: ${adaptA}%`, 84, 476, 260);
                ctx.textAlign = "center";
                ctx.fillStyle = "#fcd34d";
                ctx.fillText(`Deck: ${pitchType} (65% 1-Yr)`, w / 2, 476, 330);
                ctx.textAlign = "right";
                ctx.fillStyle = "#cffafe";
                ctx.fillText(`${metaB.short} Adapt: ${adaptB}%`, w - 84, 476, 260);
                ctx.textAlign = "left";

                // Scoreboard Card
                ctx.fillStyle = "rgba(2,6,23,0.88)";
                roundRect(ctx, 56, 534, w - 112, 466, 24);
                ctx.fill();
                ctx.strokeStyle = "rgba(6,182,212,0.35)";
                ctx.stroke();

                const scoreText = match.current_innings === 2 && match.innings_1_score != null
                  ? `${inn1Short} ${match.innings_1_score}/${match.innings_1_wickets ?? 0} • ${batShort} ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`
                  : `${batName}: ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`;
                const rawStatus = String(match.match_status_text || "").trim();
                const isDupScore =
                  !rawStatus ||
                  rawStatus.toLowerCase() === scoreSummary.toLowerCase() ||
                  rawStatus.toLowerCase() === scoreText.toLowerCase() ||
                  (needRuns === null && rawStatus.includes(`${match.current_score}/${match.current_wickets}`));
                const statusLine = isDupScore
                  ? (needRuns !== null ? `${batName} need ${needRuns} runs in ${ballsRem} balls` : `${batName} Batting • Innings ${match.current_innings || 1}`)
                  : rawStatus;
                ctx.fillStyle = "#fda4af";
                ctx.font = "bold 25px sans-serif";
                ctx.fillText(statusLine, 84, 588, w - 168);

                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 30px monospace";
                ctx.fillText(scoreText, 84, 650, w - 168);

                ctx.fillStyle = "#cbd5e1";
                ctx.font = "21px monospace";
                ctx.fillText(`${bowlName} Bowling`, 84, 706, 230);
                ctx.textAlign = "center";
                ctx.fillText(match.target_runs ? `Target: ${match.target_runs} • Need ${needRuns} off ${ballsRem} • CRR: ${crr}` : `CRR: ${crr}`, w / 2, 706, 430);
                ctx.textAlign = "right";
                ctx.fillStyle = "#fcd34d";
                ctx.fillText(`WPA: ${Number(match.last_wpa_swing || 0) >= 0 ? "+" : ""}${Number(match.last_wpa_swing || 0).toFixed(1)}%`, w - 84, 706, 190);
                ctx.textAlign = "left";

                // Red/Draw/Yellow Win Prob Bar + Labels above bar
                const barX = 84, barY = 768, barW = w - 168, barH = 26;
                const liveDrawPct = match.format === "TEST" ? Math.max(0, Number(match.p_draw || 0)) : 0;
                ctx.fillStyle = "#fca5a5";
                ctx.font = "bold 20px monospace";
                ctx.fillText(`${metaA.short} ${match.p_team_a}%`, barX, barY - 12, 240);
                if (liveDrawPct > 0) {
                  ctx.textAlign = "center";
                  ctx.fillStyle = "#cbd5e1";
                  ctx.fillText(`DRAW ${liveDrawPct}%`, barX + barW / 2, barY - 12, 200);
                }
                ctx.textAlign = "right";
                ctx.fillStyle = "#fde047";
                ctx.fillText(`${metaB.short} ${match.p_team_b}%`, barX + barW, barY - 12, 240);
                ctx.textAlign = "left";
                const splitA = Math.max(0, Math.min(barW, (Number(match.p_team_a || 0) / 100) * barW));
                const splitDraw = Math.max(0, Math.min(barW - splitA, (liveDrawPct / 100) * barW));
                const splitB = Math.max(0, barW - splitA - splitDraw);
                ctx.fillStyle = "#1e293b";
                roundRect(ctx, barX, barY, barW, barH, 13);
                ctx.fill();
                ctx.save();
                roundRect(ctx, barX, barY, barW, barH, 13);
                ctx.clip();
                ctx.fillStyle = "#ef4444";
                ctx.fillRect(barX, barY, splitA, barH);
                if (splitDraw > 0) {
                  ctx.fillStyle = "#64748b";
                  ctx.fillRect(barX + splitA, barY, splitDraw, barH);
                }
                ctx.fillStyle = "#facc15";
                ctx.fillRect(barX + splitA + splitDraw, barY, splitB, barH);
                ctx.restore();

                // Venue Pitch Split + Footer
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 23px monospace";
                ctx.fillText(`Venue Pitch Split: ${pitchDesc} • ${spinPct}% Spin / ${pacePct}% Pace`, 84, 846, w - 168);
                ctx.fillStyle = "#94a3b8";
                ctx.font = "bold 20px sans-serif";
                ctx.fillText("CricOracle Win Predictor • cricoracle.site", 84, 960, w - 168);
            };
            const exportLiveCardPng = () => downloadSquarePng(`cricoracle-live-${match.id}.png`, drawLiveCard);

            const drawStage3Card = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
                const bg = ctx.createLinearGradient(0, 0, w, h);
                bg.addColorStop(0, "#052e2b");
                bg.addColorStop(0.5, "#0b172a");
                bg.addColorStop(1, "#17153b");
                ctx.fillStyle = bg;
                ctx.fillRect(0, 0, w, h);

                ctx.strokeStyle = "#10b981";
                ctx.lineWidth = 3;
                roundRect(ctx, 24, 24, w - 48, h - 48, 32);
                ctx.stroke();

                const bar = ctx.createLinearGradient(48, 28, w - 48, 28);
                bar.addColorStop(0, "#34d399");
                bar.addColorStop(0.5, "#22d3ee");
                bar.addColorStop(1, "#fbbf24");
                ctx.fillStyle = bar;
                roundRect(ctx, 48, 28, w - 96, 8, 4);
                ctx.fill();

                // Header
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 24px sans-serif";
                ctx.fillText("CRICORACLE WIN PREDICTOR", 56, 82);
                ctx.fillStyle = "rgba(16,185,129,0.22)";
                roundRect(ctx, w - 336, 52, 280, 38, 10);
                ctx.fill();
                ctx.strokeStyle = "rgba(52,211,153,0.6)";
                ctx.lineWidth = 1.5;
                ctx.stroke();
                ctx.fillStyle = "#a7f3d0";
                ctx.font = "bold 19px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("PRE MATCH PREDICTION", w - 196, 78);
                ctx.textAlign = "left";

                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 32px sans-serif";
                ctx.fillText(`Pre Match Win Probability (${match.format})`, 56, 138, w - 112);

                // Stage 3 Pre-Play P0 Banner
                const p0Bg = ctx.createLinearGradient(56, 166, w - 56, 232);
                p0Bg.addColorStop(0, "rgba(16,185,129,0.22)");
                p0Bg.addColorStop(0.5, "rgba(6,182,212,0.22)");
                p0Bg.addColorStop(1, "rgba(245,158,11,0.22)");
                ctx.fillStyle = p0Bg;
                roundRect(ctx, 56, 166, w - 112, 68, 18);
                ctx.fill();
                ctx.strokeStyle = "rgba(52,211,153,0.5)";
                ctx.stroke();
                ctx.fillStyle = "#a7f3d0";
                ctx.font = "bold 28px monospace";
                ctx.textAlign = "center";
                ctx.fillText(`Stage 3 Pre-Play P₀: ${metaA.short} ${p0A}% vs ${metaB.short} ${p0B}%`, w / 2, 210, w - 148);
                ctx.textAlign = "left";

                // Pitch & Stage 3 1st Inn Par Card
                ctx.fillStyle = "rgba(15,23,42,0.88)";
                roundRect(ctx, 56, 256, w - 112, 130, 22);
                ctx.fill();
                ctx.strokeStyle = "rgba(251,191,36,0.35)";
                ctx.stroke();
                ctx.fillStyle = "#fcd34d";
                ctx.font = "bold 23px sans-serif";
                ctx.fillText(`⚡ PITCH (HISTORICAL): ${pitchType.toUpperCase()}`, 84, 304, 450);
                ctx.fillStyle = "#e2e8f0";
                ctx.font = "22px sans-serif";
                ctx.fillText(pitchDesc, 84, 348, 460);
                ctx.textAlign = "right";
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 20px monospace";
                ctx.fillText("Stage 3 1st Inn Par", w - 84, 302, 380);
                ctx.fillStyle = "#6ee7b7";
                ctx.font = "bold 28px monospace";
                ctx.fillText(`${metaA.short} ~${s3A} • ${metaB.short} ~${s3B}`, w - 84, 348, 400);
                ctx.textAlign = "left";

                // Country Adaptability to Pitch Type Card
                const adaptBg = ctx.createLinearGradient(56, 410, w - 56, 650);
                adaptBg.addColorStop(0, "rgba(15,23,42,0.92)");
                adaptBg.addColorStop(1, "rgba(30,27,75,0.75)");
                ctx.fillStyle = adaptBg;
                roundRect(ctx, 56, 410, w - 112, 240, 24);
                ctx.fill();
                ctx.strokeStyle = "rgba(34,211,238,0.35)";
                ctx.stroke();
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 23px sans-serif";
                ctx.fillText("COUNTRY ADAPTABILITY TO PITCH TYPE", 84, 462, 620);
                ctx.textAlign = "right";
                ctx.fillStyle = "#cbd5e1";
                ctx.font = "22px monospace";
                ctx.fillText("65% 1-Yr Weight", w - 84, 462, 240);
                ctx.textAlign = "left";

                const adaptMaxW = w / 2 - 190;
                drawFlagBadge(ctx, metaA.short, 84, 504, 48, 32);
                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 42px monospace";
                ctx.fillText(`${metaA.short} ${adaptA}%`, 144, 536, adaptMaxW);
                ctx.textAlign = "center";
                ctx.fillStyle = "#94a3b8";
                ctx.font = "bold 26px sans-serif";
                ctx.fillText("vs", w / 2, 534);
                ctx.textAlign = "right";
                ctx.fillStyle = "#fcd34d";
                ctx.font = "bold 42px monospace";
                const adaptBLabel = `${metaB.short} ${adaptB}%`;
                ctx.fillText(adaptBLabel, w - 84, 536, adaptMaxW);
                const adaptBW = Math.min(ctx.measureText(adaptBLabel).width, adaptMaxW);
                ctx.textAlign = "left";
                drawFlagBadge(ctx, metaB.short, Math.max(w / 2 + 30, w - 84 - adaptBW - 60), 504, 48, 32);

                ctx.fillStyle = "#cbd5e1";
                ctx.font = "24px monospace";
                ctx.fillText(`Rolling 12m (${adaptA12m}% vs ${adaptB12m}%) + Prior`, 84, 608, w - 168);

                // Cricsheet Historical Toss Bias Card (3 colored tiles)
                ctx.fillStyle = "rgba(2,6,23,0.88)";
                roundRect(ctx, 56, 676, w - 112, 260, 24);
                ctx.fill();
                ctx.strokeStyle = "rgba(251,191,36,0.35)";
                ctx.stroke();
                ctx.fillStyle = "#fcd34d";
                ctx.font = "bold 24px sans-serif";
                ctx.fillText("CRICSHEET HISTORICAL TOSS BIAS", 84, 728);

                const tileW = (w - 112 - 56 - 32) / 3;
                const drawTile = (x: number, label: string, val: string, bgH: string, brH: string, valH: string) => {
                  ctx.fillStyle = bgH;
                  roundRect(ctx, x, 756, tileW, 144, 18);
                  ctx.fill();
                  ctx.strokeStyle = brH;
                  ctx.stroke();
                  ctx.textAlign = "center";
                  ctx.fillStyle = "#cbd5e1";
                  ctx.font = "22px sans-serif";
                  ctx.fillText(label, x + tileW / 2, 804);
                  ctx.fillStyle = valH;
                  ctx.font = "bold 38px monospace";
                  ctx.fillText(val, x + tileW / 2, 864);
                  ctx.textAlign = "left";
                };
                drawTile(84, "Bat 1st", `${bat1Bias}%`, "rgba(30,27,75,0.65)", "rgba(129,140,248,0.4)", "#ffffff");
                drawTile(84 + tileW + 16, "Chase", `${chaseBias}%`, "rgba(6,78,59,0.65)", "rgba(52,211,153,0.4)", "#6ee7b7");
                drawTile(84 + (tileW + 16) * 2, "Dew Mult", dewMultVal.toFixed(2), "rgba(8,51,68,0.65)", "rgba(34,211,238,0.4)", "#67e8f9");

                ctx.fillStyle = "#94a3b8";
                ctx.font = "bold 20px sans-serif";
                ctx.fillText("CricOracle Win Predictor • cricoracle.site", 56, 1005);
            };
            const exportStage3CardPng = () => downloadSquarePng(`cricoracle-stage3-${match.id}.png`, drawStage3Card);

            const drawWormCard = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
                const bg = ctx.createLinearGradient(0, 0, w, h);
                bg.addColorStop(0, "#111233");
                bg.addColorStop(0.5, "#0b152c");
                bg.addColorStop(1, "#220f2c");
                ctx.fillStyle = bg;
                ctx.fillRect(0, 0, w, h);

                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 3;
                roundRect(ctx, 24, 24, w - 48, h - 48, 32);
                ctx.stroke();

                const bar = ctx.createLinearGradient(48, 28, w - 48, 28);
                bar.addColorStop(0, "#ef4444");
                bar.addColorStop(0.5, "#f59e0b");
                bar.addColorStop(1, "#facc15");
                ctx.fillStyle = bar;
                roundRect(ctx, 48, 28, w - 96, 8, 4);
                ctx.fill();

                ctx.fillStyle = "#67e8f9";
                ctx.font = "bold 24px sans-serif";
                ctx.fillText("CRICORACLE WIN PREDICTOR", 56, 82, 420);
                ctx.textAlign = "right";
                ctx.fillStyle = "#cbd5e1";
                ctx.font = "bold 20px sans-serif";
                ctx.fillText([match.format, locMeta].filter(Boolean).join(" • "), w - 56, 82, 460);
                ctx.textAlign = "left";

                // Team A pill, score, Team B pill
                ctx.fillStyle = "rgba(239,68,68,0.22)";
                roundRect(ctx, 56, 106, 270, 48, 12);
                ctx.fill();
                ctx.strokeStyle = "rgba(248,113,113,0.55)";
                ctx.lineWidth = 1.5;
                ctx.stroke();
                drawFlagBadge(ctx, metaA.short, 72, 118, 36, 24);
                ctx.fillStyle = "#fca5a5";
                ctx.font = "bold 23px monospace";
                ctx.fillText(`${metaA.short} ${match.p_team_a}%`, 118, 138, 192);

                ctx.textAlign = "center";
                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 25px monospace";
                ctx.fillText(`${batShort} ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls})`, w / 2, 138, 380);

                ctx.fillStyle = "rgba(234,179,8,0.22)";
                roundRect(ctx, w - 326, 106, 270, 48, 12);
                ctx.fill();
                ctx.strokeStyle = "rgba(250,204,21,0.55)";
                ctx.stroke();
                drawFlagBadge(ctx, metaB.short, w - 310, 118, 36, 24);
                ctx.fillStyle = "#fde047";
                ctx.font = "bold 23px monospace";
                ctx.textAlign = "right";
                ctx.fillText(`${metaB.short} ${match.p_team_b}%`, w - 72, 138, 192);

                ctx.textAlign = "center";
                if (curInn === 1) {
                  ctx.fillStyle = "#6ee7b7";
                  ctx.font = "bold 24px monospace";
                  ctx.fillText(`${inn1Short} 1st Bat Live Proj: ~${liveFirstBatProj} runs`, w / 2, 192, w - 112);
                } else if (needRuns !== null) {
                  ctx.fillStyle = "#67e8f9";
                  ctx.font = "bold 23px monospace";
                  ctx.fillText(`Target: ${match.target_runs} • Need ${needRuns} off ${ballsRem} balls • CRR: ${crr}`, w / 2, 192, w - 112);
                }
                ctx.textAlign = "left";

                const gx = 96, gy = 230, gw = w - 160, gh = 660;
                ctx.strokeStyle = "#1e293b";
                ctx.lineWidth = 2;
                for (let pct = 0; pct <= 100; pct += 25) {
                  const y = gy + gh - (pct / 100) * gh;
                  ctx.save();
                  if (pct === 50) {
                    ctx.strokeStyle = "#475569";
                    ctx.setLineDash([8, 8]);
                  }
                  ctx.beginPath();
                  ctx.moveTo(gx, y);
                  ctx.lineTo(gx + gw, y);
                  ctx.stroke();
                  ctx.restore();
                  ctx.fillStyle = "#94a3b8";
                  ctx.font = "20px monospace";
                  ctx.fillText(`${pct}%`, 36, y + 6);
                }

                // X-axis overBall ticks
                if (wormSeries.length > 0) {
                  const tickIndices = [0, Math.floor((wormSeries.length - 1) / 2), wormSeries.length - 1];
                  ctx.fillStyle = "#94a3b8";
                  ctx.font = "20px monospace";
                  tickIndices.forEach((idx, i) => {
                    const x = gx + (idx / Math.max(1, wormSeries.length - 1)) * gw;
                    ctx.textAlign = i === 0 ? "left" : i === 1 ? "center" : "right";
                    ctx.fillText(String(wormSeries[idx].overBall || ""), x, gy + gh + 34);
                  });
                  ctx.textAlign = "left";
                }

                const drawSeries = (key: "p_team_a" | "p_team_b", color: string) => {
                  if (wormSeries.length === 0) return;
                  ctx.strokeStyle = color;
                  ctx.lineWidth = 6;
                  ctx.beginPath();
                  wormSeries.forEach((pt, idx) => {
                    const x = gx + (idx / Math.max(1, wormSeries.length - 1)) * gw;
                    const y = gy + gh - (Number(pt[key]) / 100) * gh;
                    if (idx === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                  });
                  ctx.stroke();
                };
                drawSeries("p_team_a", "#ef4444");
                drawSeries("p_team_b", "#facc15");

                // Footer row matching UI
                ctx.strokeStyle = "#1e293b";
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(56, 956);
                ctx.lineTo(w - 56, 956);
                ctx.stroke();

                ctx.fillStyle = "#94a3b8";
                ctx.font = "bold 21px monospace";
                ctx.fillText(`Prior P₀: ${metaA.short} ${p0A}%`, 56, 1000, 250);
                ctx.textAlign = "center";
                ctx.fillText(`${deliveries.length} Deliveries • cricoracle.site`, w / 2, 1000, 420);
                ctx.textAlign = "right";
                ctx.fillText(`Pitch: ${pitchType}`, w - 56, 1000, 230);
                ctx.textAlign = "left";
            };
            const exportWormPng = () => downloadSquarePng(`cricoracle-worm-${match.id}.png`, drawWormCard);

            return (
              <section key={match.id} className="space-y-4">
                <div className="flex items-center justify-between flex-wrap gap-2">
                  <h2 className="text-lg font-black text-white flex items-center gap-2">
                    <TeamFlag code={metaA.short} size="sm" />
                    <span>{metaA.name} vs {metaB.name}</span>
                    <TeamFlag code={metaB.short} size="sm" />
                    <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700">
                      {match.format}
                    </span>
                  </h2>
                  <Link href={`/match/${match.id}`} className="text-xs font-bold text-cyan-400 hover:text-cyan-300">
                    Open Match Page →
                  </Link>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* CARD 1: SQUARE LIVE MATCH FB POST CARD */}
                  <div className="flex flex-col gap-3">
                    <div className="relative min-h-[430px] rounded-3xl bg-gradient-to-br from-[#0b132b] via-[#111c3a] to-[#1e1035] border border-cyan-400/50 p-5 flex flex-col justify-between gap-3 shadow-[0_0_32px_rgba(34,211,238,0.16)] overflow-hidden">
                      <div className="absolute top-0 left-0 right-0 h-1.5 bg-gradient-to-r from-rose-500 via-amber-400 to-cyan-400" />
                      <div className="space-y-2 pt-1">
                        <div className="flex items-center justify-between gap-2 text-[10px] font-black uppercase tracking-wider">
                          <span className="text-cyan-300">CricOracle Win Predictor</span>
                          <span className="text-slate-300">{match.venue_city || match.venue_name} • {dateStr}</span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono font-bold">
                          <span className={`px-2 py-0.5 rounded-full border ${isMatchLive ? "bg-rose-600/30 text-rose-200 border-rose-400/70" : "bg-emerald-600/25 text-emerald-200 border-emerald-400/70"}`}>
                            {isMatchLive ? "🔴 LIVE IN-PLAY" : "🔮 PRE-MATCH XI LOCKED"}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-indigo-500/25 text-indigo-200 border border-indigo-400/60">{match.format}</span>
                          <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-400/60">⚡ PITCH: {pitchType}</span>
                          <span className="px-2 py-0.5 rounded bg-sky-500/20 text-sky-200 border border-sky-400/60">💧 {dewBadge} (+{dewPct}%)</span>
                        </div>
                        <div className="text-xs font-bold text-white truncate">{match.series_name}</div>
                      </div>

                      {/* Win Probabilities */}
                      <div className="p-3 rounded-2xl bg-gradient-to-br from-slate-900/95 via-indigo-950/70 to-slate-900/95 border border-indigo-400/40 space-y-2">
                        <div className="flex items-center justify-between text-xs font-black">
                          <span className="text-cyan-300 flex items-center gap-1.5">
                            <TeamFlag code={metaA.short} size="sm" />
                            <span>{metaA.name}</span>
                            <span className="text-lg text-white font-mono-numbers">{match.p_team_a}%</span>
                          </span>
                          <span className="text-[10px] uppercase tracking-widest text-slate-400 font-mono">vs</span>
                          <span className="text-amber-300 flex items-center gap-1.5">
                            <TeamFlag code={metaB.short} size="sm" />
                            <span>{metaB.name}</span>
                            <span className="text-lg text-white font-mono-numbers">{match.p_team_b}%</span>
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-2 text-[10px] font-mono">
                          <div className="p-2 rounded-xl bg-emerald-950/45 border border-emerald-500/40">
                            <span className="text-emerald-300 font-bold block">Stage 3 • Prior P₀</span>
                            <span className="text-white">{metaA.short} {p0A}% | {metaB.short} {p0B}% • Toss {match.delta_toss_shift || 0}%</span>
                          </div>
                          <div className="p-2 rounded-xl bg-rose-950/45 border border-rose-500/40">
                            <span className="text-rose-300 font-bold block">{isMatchLive ? "Stage 4 • Live (In-Play)" : "Stage 4 • Pre-Play Standby"}</span>
                            <span className="text-white block">{metaA.short} {match.p_team_a}% | {metaB.short} {match.p_team_b}%</span>
                            {isMatchLive && curInn === 1 && (
                              <span className="text-yellow-300 font-bold block">{inn1Short} 1st Bat Proj: ~{liveFirstBatProj}</span>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center justify-between text-[10px] font-mono text-cyan-100 pt-1">
                          <span>{metaA.short} Adapt: {adaptA}%</span>
                          <span className="text-amber-300">Deck: {pitchType} (65% 1-Yr)</span>
                          <span>{metaB.short} Adapt: {adaptB}%</span>
                        </div>
                      </div>

                      {/* Live Scores & Target */}
                      <div className="p-3 rounded-2xl bg-slate-950/85 border border-cyan-500/30 space-y-1.5 text-[11px] font-mono">
                        <div className="text-rose-300 font-bold font-sans text-xs">
                          {(() => {
                            if (!isMatchLive) return "Playing XI & Venue Locked • Awaiting First Ball";
                            const rawSt = String(match.match_status_text || "").trim();
                            if (!rawSt || rawSt.toLowerCase() === scoreSummary.toLowerCase() || (needRuns === null && rawSt.includes(`${match.current_score}/${match.current_wickets}`))) {
                              return needRuns !== null ? `${batName} need ${needRuns} runs in ${ballsRem} balls` : `${batName} Batting • Innings ${match.current_innings || 1}`;
                            }
                            return rawSt;
                          })()}
                        </div>
                        <div className="flex items-center justify-between text-white font-bold">
                          <span>
                            {!isMatchLive
                              ? `Stage 3 1st Inn Par: ${metaA.short} ~${s3A} | ${metaB.short} ~${s3B}`
                              : match.current_innings === 2 && match.innings_1_score != null
                              ? `${inn1Short} ${match.innings_1_score}/${match.innings_1_wickets ?? 0} • ${batShort} ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`
                              : `${batName}: ${match.current_score}/${match.current_wickets} (${match.current_overs}.${match.current_balls} ov)`}
                          </span>
                        </div>
                        <div className="flex items-center justify-between text-[10px] text-slate-300">
                          <span>{isMatchLive ? `${bowlName} Bowling` : "Toss & Pitch Ready"}</span>
                          <span>{isMatchLive ? (match.target_runs ? `Target: ${match.target_runs} • Need ${needRuns} off ${ballsRem} balls • CRR: ${crr}` : `CRR: ${crr}`) : `Deck: ${pitchType.toUpperCase()}`}</span>
                          <span className="text-amber-300">WPA: {Number(match.last_wpa_swing || 0) >= 0 ? "+" : ""}{Number(match.last_wpa_swing || 0).toFixed(1)}%</span>
                        </div>
                        <div className="space-y-1 pt-0.5">
                          <div className="flex items-center justify-between text-[10px] font-mono font-black">
                            <span className="text-red-300">{metaA.short} {match.p_team_a}%</span>
                            {match.format === "TEST" && Number(match.p_draw || 0) > 0 && (
                              <span className="text-slate-300">DRAW {match.p_draw}%</span>
                            )}
                            <span className="text-yellow-300">{metaB.short} {match.p_team_b}%</span>
                          </div>
                          <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden flex">
                            <div className="bg-gradient-to-r from-red-500 to-rose-400 h-full" style={{ width: `${match.p_team_a}%` }} />
                            {match.format === "TEST" && Number(match.p_draw || 0) > 0 && (
                              <div className="bg-slate-500 h-full" style={{ width: `${match.p_draw}%` }} />
                            )}
                            <div className="bg-gradient-to-r from-amber-400 to-yellow-300 h-full" style={{ width: `${match.p_team_b}%` }} />
                          </div>
                        </div>
                        <div className="flex items-center justify-between text-[10px] font-bold pt-0.5">
                          <span className="text-cyan-300">{pitchDesc} • {spinPct}% Spin / {pacePct}% Pace</span>
                          <span className="text-[9px] text-slate-400">cricoracle.site</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => publishToFacebookPage(match.id, "live", liveCaption, drawLiveCard)}
                        disabled={publishingKey === `live-${match.id}`}
                        className="flex-1 py-2 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-bold flex items-center justify-center gap-1.5 transition"
                      >
                        <Send className="w-3.5 h-3.5" />
                        <span>{publishingKey === `live-${match.id}` ? "Publishing..." : "Publish to FB Page"}</span>
                      </button>
                      <button
                        onClick={() => shareSquareCardToFacebook(match.id, `cricoracle-live-${match.id}.png`, liveCaption, drawLiveCard)}
                        className="py-2 px-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-bold flex items-center justify-center gap-1 transition"
                        title="Share via Device / Dialog"
                      >
                        <Share2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={exportLiveCardPng}
                        className="py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold flex items-center gap-1.5 border border-slate-700 transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>PNG</span>
                      </button>
                      <button
                        onClick={() => copyCaption(`live-${match.id}`, liveCaption)}
                        className="py-2 px-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 text-xs border border-slate-800 transition"
                        title="Copy Facebook Caption"
                      >
                        {copiedKey === `live-${match.id}` ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                    {publishFeedback[`live-${match.id}`] && (
                      <div className={`text-[11px] font-mono px-2.5 py-1 rounded-lg ${publishFeedback[`live-${match.id}`].ok ? "bg-emerald-950/60 text-emerald-300" : "bg-rose-950/60 text-rose-300"}`}>
                        {publishFeedback[`live-${match.id}`].text}
                      </div>
                    )}
                    <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-cyan-300">
                        <span>FB Post Summary Text</span>
                        <button
                          onClick={() => copyCaption(`live-${match.id}`, liveCaption)}
                          className="text-emerald-400 hover:text-emerald-300 flex items-center gap-1"
                        >
                          {copiedKey === `live-${match.id}` ? <><Check className="w-3 h-3" /> Copied</> : <><Copy className="w-3 h-3" /> Copy Text</>}
                        </button>
                      </div>
                      <pre className="text-[11px] text-slate-300 whitespace-pre-wrap font-sans leading-relaxed">{liveCaption}</pre>
                    </div>
                  </div>

                  {/* CARD 2: SQUARE STAGE 3 PRE-PLAY PROBABILITIES FB POST CARD */}
                  <div className="flex flex-col gap-3">
                    <div className="relative aspect-square rounded-3xl bg-gradient-to-br from-[#052e2b] via-[#0b172a] to-[#17153b] border border-emerald-400/50 p-5 flex flex-col justify-between shadow-[0_0_32px_rgba(16,185,129,0.16)] overflow-hidden">
                      <div className="absolute top-0 left-0 right-0 h-1.5 bg-gradient-to-r from-emerald-400 via-cyan-400 to-amber-400" />
                      <div className="space-y-2 pt-1">
                        <div className="flex items-center justify-between text-[10px] font-black uppercase tracking-wider">
                          <span className="text-cyan-300">CricOracle Win Predictor</span>
                          <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-200 border border-emerald-400/60">Pre Match Prediction</span>
                        </div>
                        <div className="text-sm font-black text-white">
                          Pre Match Win Probability ({match.format})
                        </div>
                        <div className="px-3 py-2 rounded-xl bg-gradient-to-r from-emerald-500/20 via-cyan-500/20 to-amber-500/20 border border-emerald-400/50 text-xs font-mono text-emerald-200 font-bold flex items-center justify-center gap-1.5 flex-wrap">
                          <span>Stage 3 Pre-Play P₀:</span>
                          <TeamFlag code={metaA.short} size="xs" />
                          <span>{metaA.short} {p0A}%</span>
                          <span>vs</span>
                          <TeamFlag code={metaB.short} size="xs" />
                          <span>{metaB.short} {p0B}%</span>
                        </div>
                        <div className="flex items-center justify-between p-3 rounded-2xl bg-slate-900/85 border border-amber-400/35">
                          <div>
                            <span className="text-xs font-black text-amber-300 block">⚡ Pitch(Historical): {pitchType}</span>
                            <span className="text-xs text-slate-200">{pitchDesc}</span>
                          </div>
                          <div className="text-right font-mono-numbers">
                            <span className="text-[10px] text-cyan-300 block">Stage 3 1st Inn Par</span>
                            <span className="text-sm font-black text-emerald-300">{metaA.short} ~{s3A} • {metaB.short} ~{s3B}</span>
                          </div>
                        </div>
                      </div>

                      <div className="p-4 rounded-2xl bg-gradient-to-br from-slate-900/90 to-indigo-950/70 border border-cyan-400/35 space-y-2">
                        <div className="flex items-center justify-between text-[11px] font-bold">
                          <span className="text-cyan-300 uppercase">Country Adaptability to Pitch Type</span>
                          <span className="text-slate-300 font-mono">65% 1-Yr Weight</span>
                        </div>
                        <div className="flex items-center justify-between text-xl font-black font-mono-numbers text-white">
                          <span className="text-cyan-300 flex items-center gap-2">
                            <TeamFlag code={metaA.short} size="sm" />
                            <span>{metaA.short} {adaptA}%</span>
                          </span>
                          <span className="text-xs text-slate-400">vs</span>
                          <span className="text-amber-300 flex items-center gap-2">
                            <TeamFlag code={metaB.short} size="sm" />
                            <span>{metaB.short} {adaptB}%</span>
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-300 font-mono">
                          Rolling 12m ({adaptA12m}% vs {adaptB12m}%) + Prior
                        </div>
                      </div>

                      <div className="p-4 rounded-2xl bg-slate-950/85 border border-amber-400/35 space-y-2">
                        <span className="text-[11px] font-bold uppercase text-amber-300 block">
                          Cricsheet Historical Toss Bias
                        </span>
                        <div className="grid grid-cols-3 gap-2 font-mono-numbers text-center">
                          <div className="p-2 rounded-xl bg-indigo-950/60 border border-indigo-400/30">
                            <span className="text-[10px] text-slate-300 block">Bat 1st</span>
                            <span className="text-base font-black text-white">{bat1Bias}%</span>
                          </div>
                          <div className="p-2 rounded-xl bg-emerald-950/60 border border-emerald-400/30">
                            <span className="text-[10px] text-slate-300 block">Chase</span>
                            <span className="text-base font-black text-emerald-300">{chaseBias}%</span>
                          </div>
                          <div className="p-2 rounded-xl bg-cyan-950/60 border border-cyan-400/30">
                            <span className="text-[10px] text-slate-300 block">Dew Mult</span>
                            <span className="text-base font-black text-cyan-300">{dewMultVal.toFixed(2)}</span>
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => publishToFacebookPage(match.id, "stage3", stage3Caption, drawStage3Card)}
                        disabled={publishingKey === `stage3-${match.id}`}
                        className="flex-1 py-2 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-bold flex items-center justify-center gap-1.5 transition"
                      >
                        <Send className="w-3.5 h-3.5" />
                        <span>{publishingKey === `stage3-${match.id}` ? "Publishing..." : "Publish to FB Page"}</span>
                      </button>
                      <button
                        onClick={() => shareSquareCardToFacebook(match.id, `cricoracle-stage3-${match.id}.png`, stage3Caption, drawStage3Card)}
                        className="py-2 px-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-bold flex items-center justify-center gap-1 transition"
                        title="Share via Device / Dialog"
                      >
                        <Share2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={exportStage3CardPng}
                        className="py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold flex items-center gap-1.5 border border-slate-700 transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>PNG</span>
                      </button>
                      <button
                        onClick={() => copyCaption(`s3-${match.id}`, stage3Caption)}
                        className="py-2 px-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 text-xs border border-slate-800 transition"
                        title="Copy Stage 3 Caption"
                      >
                        {copiedKey === `s3-${match.id}` ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                    {publishFeedback[`stage3-${match.id}`] && (
                      <div className={`text-[11px] font-mono px-2.5 py-1 rounded-lg ${publishFeedback[`stage3-${match.id}`].ok ? "bg-emerald-950/60 text-emerald-300" : "bg-rose-950/60 text-rose-300"}`}>
                        {publishFeedback[`stage3-${match.id}`].text}
                      </div>
                    )}
                    <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-emerald-300">
                        <span>FB Post Summary Text</span>
                        <button
                          onClick={() => copyCaption(`s3-${match.id}`, stage3Caption)}
                          className="text-emerald-400 hover:text-emerald-300 flex items-center gap-1"
                        >
                          {copiedKey === `s3-${match.id}` ? <><Check className="w-3 h-3" /> Copied</> : <><Copy className="w-3 h-3" /> Copy Text</>}
                        </button>
                      </div>
                      <pre className="text-[11px] text-slate-300 whitespace-pre-wrap font-sans leading-relaxed">{stage3Caption}</pre>
                    </div>
                  </div>

                  {/* CARD 3: SQUARE LIVE PROBABILITY WORM GRAPH FB POST CARD */}
                  <div className="flex flex-col gap-3">
                    <div className="relative aspect-square rounded-3xl bg-gradient-to-br from-[#111233] via-[#0b152c] to-[#220f2c] border border-amber-400/50 p-5 flex flex-col justify-between shadow-[0_0_32px_rgba(250,204,21,0.14)] overflow-hidden">
                      <div className="absolute top-0 left-0 right-0 h-1.5 bg-gradient-to-r from-red-500 via-amber-400 to-yellow-300" />
                      <div className="space-y-1.5 pt-1">
                        <div className="flex items-center justify-between text-[10px] font-black uppercase tracking-wider">
                          <span className="text-cyan-300 flex items-center gap-1">
                            <Activity className="w-3 h-3" />
                            CricOracle Win Predictor
                          </span>
                          <span className="text-slate-300">{[match.format, locMeta].filter(Boolean).join(" • ")}</span>
                        </div>
                        <div className="flex items-center justify-between text-xs font-mono font-black">
                          <span className="px-2 py-0.5 rounded bg-red-500/20 border border-red-400/50 text-red-300 flex items-center gap-1.5">
                            <TeamFlag code={metaA.short} size="xs" />
                            <span>{metaA.short} {match.p_team_a}%</span>
                          </span>
                          <span className="text-white">{batShort} {match.current_score}/{match.current_wickets} ({match.current_overs}.{match.current_balls})</span>
                          <span className="px-2 py-0.5 rounded bg-yellow-500/20 border border-yellow-400/50 text-yellow-300 flex items-center gap-1.5">
                            <TeamFlag code={metaB.short} size="xs" />
                            <span>{metaB.short} {match.p_team_b}%</span>
                          </span>
                        </div>
                        {curInn === 1 ? (
                          <div className="text-[10px] font-mono text-emerald-300 font-bold text-center">
                            {inn1Short} 1st Bat Live Proj: ~{liveFirstBatProj} runs
                          </div>
                        ) : needRuns !== null ? (
                          <div className="text-[10px] font-mono text-cyan-300 font-bold text-center">
                            Target: {match.target_runs} • Need {needRuns} off {ballsRem} balls • CRR: {crr}
                          </div>
                        ) : null}
                      </div>

                      <div className="flex-1 w-full min-h-0 my-2">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={wormSeries} margin={{ top: 8, right: 12, left: -20, bottom: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="overBall" stroke="#64748b" tick={{ fontSize: 9 }} interval="preserveStartEnd" />
                            <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fontSize: 9 }} ticks={[0, 25, 50, 75, 100]} />
                            <Tooltip
                              contentStyle={{ backgroundColor: "#0b1329", borderColor: "#1e293b", borderRadius: "10px", fontSize: "11px" }}
                            />
                            <ReferenceLine y={50} stroke="#475569" strokeDasharray="4 4" />
                            <Line type="monotone" dataKey="p_team_a" name={metaA.short} stroke="#ef4444" strokeWidth={2.5} dot={false} />
                            <Line type="monotone" dataKey="p_team_b" name={metaB.short} stroke="#facc15" strokeWidth={2.5} dot={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>

                      <div className="text-[10px] font-mono text-slate-400 flex items-center justify-between border-t border-slate-800 pt-2">
                        <span>Prior P₀: {metaA.short} {p0A}%</span>
                        <span>{deliveries.length} Deliveries • cricoracle.site</span>
                        <span>Pitch: {pitchType}</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => publishToFacebookPage(match.id, "worm", wormCaption, drawWormCard)}
                        disabled={publishingKey === `worm-${match.id}`}
                        className="flex-1 py-2 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-bold flex items-center justify-center gap-1.5 transition"
                      >
                        <Send className="w-3.5 h-3.5" />
                        <span>{publishingKey === `worm-${match.id}` ? "Publishing..." : "Publish to FB Page"}</span>
                      </button>
                      <button
                        onClick={() => shareSquareCardToFacebook(match.id, `cricoracle-worm-${match.id}.png`, wormCaption, drawWormCard)}
                        className="py-2 px-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-bold flex items-center justify-center gap-1 transition"
                        title="Share via Device / Dialog"
                      >
                        <Share2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={exportWormPng}
                        className="py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold flex items-center gap-1.5 border border-slate-700 transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>PNG</span>
                      </button>
                      <button
                        onClick={() => copyCaption(`worm-${match.id}`, wormCaption)}
                        className="py-2 px-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-300 text-xs border border-slate-800 transition"
                        title="Copy Worm Caption"
                      >
                        {copiedKey === `worm-${match.id}` ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                    {publishFeedback[`worm-${match.id}`] && (
                      <div className={`text-[11px] font-mono px-2.5 py-1 rounded-lg ${publishFeedback[`worm-${match.id}`].ok ? "bg-emerald-950/60 text-emerald-300" : "bg-rose-950/60 text-rose-300"}`}>
                        {publishFeedback[`worm-${match.id}`].text}
                      </div>
                    )}
                    <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-amber-300">
                        <span>FB Post Summary Text</span>
                        <button
                          onClick={() => copyCaption(`worm-${match.id}`, wormCaption)}
                          className="text-emerald-400 hover:text-emerald-300 flex items-center gap-1"
                        >
                          {copiedKey === `worm-${match.id}` ? <><Check className="w-3 h-3" /> Copied</> : <><Copy className="w-3 h-3" /> Copy Text</>}
                        </button>
                      </div>
                      <pre className="text-[11px] text-slate-300 whitespace-pre-wrap font-sans leading-relaxed">{wormCaption}</pre>
                    </div>
                  </div>
                </div>
              </section>
            );
          })
        )}
      </main>
    </div>
  );
}
