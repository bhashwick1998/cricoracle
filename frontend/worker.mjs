import openNextHandler, {
  DOQueueHandler,
  DOShardedTagCache,
  BucketCachePurge,
} from "./.open-next/worker.js";

export { DOQueueHandler, DOShardedTagCache, BucketCachePurge };

export function resolveKeepAliveBackendUrl(env) {
  const raw = String(
    env?.BACKEND_URL ||
      env?.NEXT_PUBLIC_API_URL ||
      "https://cricoracle-backend-xzcw.onrender.com"
  ).trim();
  const withProto = /^https?:\/\//i.test(raw) ? raw : `https://${raw}`;
  return withProto.replace(/\/+$/, "");
}

export async function pingRenderHealth(env) {
  const backendUrl = resolveKeepAliveBackendUrl(env);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 45_000);

  try {
    const res = await fetch(`${backendUrl}/health`, {
      method: "GET",
      headers: {
        "User-Agent": "CricOracle-CF-KeepAlive/1.0",
        Accept: "application/json",
      },
      signal: controller.signal,
    });
    if (!res.ok) {
      console.warn(`[keep-alive] Render /health returned HTTP ${res.status}`);
    }
    return res.ok;
  } catch (err) {
    console.warn(`[keep-alive] Render /health ping error: ${String(err)}`);
    return false;
  } finally {
    clearTimeout(timer);
  }
}

const worker = {
  async fetch(request, env, ctx) {
    try {
      const url = new URL(request.url);
      if (url.hostname.toLowerCase() === "www.cricoracle.site") {
        url.hostname = "cricoracle.site";
        return Response.redirect(url.toString(), 301);
      }
    } catch {
      // Fall through to OpenNext handler if URL parsing fails
    }
    return openNextHandler.fetch(request, env, ctx);
  },
  async scheduled(controller, env, ctx) {
    const task = pingRenderHealth(env);
    if (ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(task);
    } else {
      await task;
    }
  },
};

export default worker;
