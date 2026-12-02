"use client";

import React from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/Navbar";
import { ExternalLink, BarChart3 } from "lucide-react";

const ANALYTICS_URL = "https://cricket-analytics-ghpv.onrender.com/";

export default function AnalyticsPage() {
  const router = useRouter();

  return (
    <div className="flex-1 flex flex-col min-h-screen bg-[#070b14]">
      <Navbar
        onReset={async () => {}}
        wsConnected={true}
        activeTab="ANALYTICS"
        onSelectTab={(tab) => {
          if (tab === "LIVE") {
            router.push("/");
          }
        }}
      />

      <div className="border-b border-slate-800/80 bg-[#0b101d] px-4 sm:px-6 lg:px-8 py-2 flex items-center justify-between gap-3 text-xs">
        <div className="flex items-center gap-2 text-slate-300 font-semibold">
          <BarChart3 className="w-4 h-4 text-cyan-400" />
          <span>CricOracle Cricket Analytics Hub</span>
        </div>
        <a
          href={ANALYTICS_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 text-cyan-400 hover:text-cyan-300 font-semibold transition"
        >
          <span>Open Directly</span>
          <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </div>

      <main className="flex-1 flex flex-col">
        <iframe
          src={ANALYTICS_URL}
          title="CricOracle Cricket Analytics"
          className="w-full flex-1 min-h-[calc(100vh-6.5rem)] border-0 bg-white"
          loading="eager"
          allowFullScreen
        />
      </main>
    </div>
  );
}
