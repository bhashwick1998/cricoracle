import { MetadataRoute } from "next";

export const revalidate = 300;

function resolveSiteBaseUrl(): string {
  const raw = (
    process.env.NEXT_PUBLIC_SITE_URL ||
    (process.env.VERCEL_URL ? `https://${process.env.VERCEL_URL}` : "https://cricoracle.site")
  ).trim();
  return raw.replace(/\/+$/, "");
}

function resolveApiBaseUrl(): string {
  const raw = (
    process.env.BACKEND_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "https://cricoracle-backend-xzcw.onrender.com"
  ).trim();
  const withProto = /^https?:\/\//i.test(raw)
    ? raw
    : `${raw.startsWith("localhost") || raw.startsWith("127.0.0.1") ? "http" : "https"}://${raw}`;
  return withProto.replace(/\/+$/, "");
}

async function fetchMatchesByQuery(apiUrl: string, query: string): Promise<any[]> {
  try {
    const res = await fetch(`${apiUrl}/api/matches${query}`, {
      next: { revalidate: 300 },
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return [];
    const data = await res.json();
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

export default async function sitemap(): Promise<MetadataRoute.Sitemap> {
  const baseUrl = resolveSiteBaseUrl();
  const apiUrl = resolveApiBaseUrl();
  const now = new Date();

  const [liveMatches, stage3Matches, upcomingMatches] = await Promise.all([
    fetchMatchesByQuery(apiUrl, ""),
    fetchMatchesByQuery(apiUrl, "?state=XI_AND_TOSS_LOCKED"),
    fetchMatchesByQuery(apiUrl, "?state=SQUAD_ANNOUNCED"),
  ]);

  const seenIds = new Set<string>();
  const matchRoutes: MetadataRoute.Sitemap = [];
  for (const m of [...liveMatches, ...stage3Matches, ...upcomingMatches]) {
    const id = typeof m?.id === "string" ? m.id.trim() : "";
    if (!id || seenIds.has(id) || id.startsWith("m_replay_")) continue;
    seenIds.add(id);

    const state = String(m?.state || "").toUpperCase();
    const isLive = state === "LIVE_BALL_BY_BALL";
    const isStage3 = state === "XI_AND_TOSS_LOCKED";
    matchRoutes.push({
      url: `${baseUrl}/match/${encodeURIComponent(id)}`,
      lastModified: now,
      changeFrequency: isLive ? "always" : isStage3 ? "hourly" : "daily",
      priority: isLive ? 0.9 : isStage3 ? 0.85 : 0.8,
    });
  }

  return [
    {
      url: baseUrl,
      lastModified: now,
      changeFrequency: "always",
      priority: 1.0,
    },
    {
      url: `${baseUrl}/analytics`,
      lastModified: now,
      changeFrequency: "daily",
      priority: 0.9,
    },
    {
      url: `${baseUrl}/privacy`,
      lastModified: now,
      changeFrequency: "monthly",
      priority: 0.4,
    },
    {
      url: `${baseUrl}/terms`,
      lastModified: now,
      changeFrequency: "monthly",
      priority: 0.4,
    },
    ...matchRoutes,
  ];
}
