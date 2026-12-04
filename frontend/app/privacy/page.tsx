import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft, ShieldCheck } from "lucide-react";

export const metadata: Metadata = {
  title: "Privacy Policy",
  description: "Privacy Policy for CricOracle Win Predictor (cricoracle.site).",
};

export default function PrivacyPolicyPage() {
  return (
    <main className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="flex items-center justify-between gap-4">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-xs font-bold text-cyan-400 hover:text-cyan-300 transition"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to CricOracle</span>
        </Link>
        <span className="text-[11px] font-mono text-slate-400">Effective: December 4, 2026</span>
      </div>

      <header className="space-y-3 border-b border-slate-800 pb-6">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/50 border border-cyan-500/30 text-cyan-300 text-xs font-bold">
          <ShieldCheck className="w-3.5 h-3.5" />
          <span>CricOracle Legal &amp; Compliance</span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-black text-white tracking-tight">Privacy Policy</h1>
        <p className="text-sm text-slate-300 leading-relaxed">
          This Privacy Policy explains how <strong>CricOracle Win Predictor</strong> (
          <a href="https://cricoracle.site" className="text-cyan-400 hover:underline">
            https://cricoracle.site
          </a>
          ) handles information when you visit our website or interact with our official social media channels.
        </p>
      </header>

      <section className="space-y-6 text-sm text-slate-300 leading-relaxed">
        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">1. Information We Collect</h2>
          <p>
            CricOracle provides public cricket analytics, pre-match projections, and live win probability telemetry
            without requiring user registration or personal accounts. Standard infrastructure logs (such as IP address,
            browser user-agent, and request timestamps) may be processed temporarily by our hosting providers for
            security, rate limiting, and performance monitoring.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">2. Local Storage &amp; Essential Cookies</h2>
          <p>
            We do not use invasive advertising trackers or sell personal browsing data. Essential browser local
            storage is used solely for administrative session state on restricted operator routes.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">3. Meta / Facebook Graph API Integration</h2>
          <p>
            CricOracle uses the official Meta Graph API exclusively to publish match graphics and statistical summaries
            to the official CricOracle Facebook Page. We do not collect, store, or process private Facebook user data
            from visitors or followers through this integration.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">4. Data Retention &amp; Deletion Requests</h2>
          <p>
            Server telemetry logs are retained only as long as necessary for operational reliability and security. If you
            have any questions about this Privacy Policy or wish to request data deletion, please contact us at{" "}
            <a href="mailto:contact@cricoracle.site" className="text-cyan-400 hover:underline">
              contact@cricoracle.site
            </a>
            .
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">5. Changes to This Policy</h2>
          <p>
            We may update this Privacy Policy periodically to reflect improvements to our platform or regulatory
            requirements. Updates will be posted on this page with an updated effective date.
          </p>
        </div>
      </section>
    </main>
  );
}
