import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft, FileText } from "lucide-react";

export const metadata: Metadata = {
  title: "Terms of Service",
  description: "Terms of Service for CricOracle Win Predictor (cricoracle.site).",
};

export default function TermsOfServicePage() {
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
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-950/50 border border-emerald-500/30 text-emerald-300 text-xs font-bold">
          <FileText className="w-3.5 h-3.5" />
          <span>CricOracle Legal &amp; Compliance</span>
        </div>
        <h1 className="text-2xl sm:text-3xl font-black text-white tracking-tight">Terms of Service</h1>
        <p className="text-sm text-slate-300 leading-relaxed">
          By accessing or using <strong>CricOracle Win Predictor</strong> (
          <a href="https://cricoracle.site" className="text-cyan-400 hover:underline">
            https://cricoracle.site
          </a>
          ), you agree to the following Terms of Service.
        </p>
      </header>

      <section className="space-y-6 text-sm text-slate-300 leading-relaxed">
        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">1. Informational &amp; Analytical Use Only</h2>
          <p>
            All win probabilities, par score projections, pitch profiles, and live telemetry displayed on CricOracle are
            statistical and machine-learning estimates provided strictly for informational and sports-analytics
            purposes. CricOracle does not provide financial, wagering, or gambling advice.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">2. No Guarantee of Accuracy or Availability</h2>
          <p>
            While we strive for real-time accuracy, live cricket feeds and predictive models are subject to upstream
            data delays, weather interruptions, and inherent sports uncertainty. The service is provided &ldquo;as is&rdquo;
            without warranties of any kind.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">3. Acceptable Use</h2>
          <p>
            You agree not to abuse, scrape excessively, attempt unauthorized access to restricted administrative
            endpoints, or disrupt the availability of CricOracle services.
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">4. Intellectual Property</h2>
          <p>
            CricOracle branding, custom visual cards, model outputs, and site design remain the property of CricOracle.
            You may share generated match graphics with attribution to{" "}
            <a href="https://cricoracle.site" className="text-cyan-400 hover:underline">
              cricoracle.site
            </a>
            .
          </p>
        </div>

        <div className="space-y-2">
          <h2 className="text-base font-bold text-white">5. Limitation of Liability &amp; Contact</h2>
          <p>
            CricOracle shall not be liable for any direct or indirect damages arising from reliance on match
            predictions or site availability. For questions regarding these terms, contact{" "}
            <a href="mailto:contact@cricoracle.site" className="text-cyan-400 hover:underline">
              contact@cricoracle.site
            </a>
            .
          </p>
        </div>
      </section>
    </main>
  );
}
