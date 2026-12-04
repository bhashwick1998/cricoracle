import type { NextConfig } from "next";

// NOTE: No `/api/:path*` rewrite here on purpose.
// Relative `/api/*` requests are handled at runtime by `app/api/[...path]/route.ts`,
// which resolves the backend from BACKEND_URL / NEXT_PUBLIC_API_URL (falling back to
// http://127.0.0.1:8000 for local dev). A build-time rewrite would shadow that route
// and bake the build machine's backend URL into the Cloudflare worker.
const nextConfig: NextConfig = {};

export default nextConfig;
