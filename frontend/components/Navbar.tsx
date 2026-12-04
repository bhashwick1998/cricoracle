"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  Radio,
  RotateCcw,
  Cpu,
  Menu,
  X,
  Lock,
  LogOut,
  ShieldCheck,
  BarChart3
} from "lucide-react";
import { useAdminAuth } from "@/lib/adminAuth";
import ModelMethodologyModal from "@/components/ModelMethodologyModal";

interface NavbarProps {
  onSync?: () => Promise<void>;
  onReset: () => Promise<void>;
  onUrlIngest?: (url: string) => Promise<void>;
  isSyncing?: boolean;
  wsConnected: boolean;
  sandboxMode?: boolean;
  onToggleSandbox?: () => void;
  activeTab: string;
  onSelectTab: (tab: string) => void;
}

export default function Navbar({
  onReset,
  wsConnected,
  activeTab,
  onSelectTab
}: NavbarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { isAdmin, loginAdmin, logoutAdmin } = useAdminAuth();
  const [showAdminModal, setShowAdminModal] = useState(false);
  const [showMethodologyModal, setShowMethodologyModal] = useState(false);
  const [adminUser, setAdminUser] = useState("");
  const [adminPass, setAdminPass] = useState("");
  const [adminError, setAdminError] = useState<string | null>(null);

  const handleAdminSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await loginAdmin(adminUser, adminPass);
    if (ok) {
      setShowAdminModal(false);
      setAdminUser("");
      setAdminPass("");
      setAdminError(null);
    } else {
      setAdminError("Invalid admin credentials");
    }
  };

  const handleSelectTab = (tab: string) => {
    onSelectTab(tab);
    setMobileMenuOpen(false);
  };

  return (
    <>
      <header className="sticky top-0 z-50 border-b border-slate-800/80 bg-[#090d16]/95 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
          {/* Logo & Platform Title */}
          <Link href="/" className="flex items-center gap-2.5 sm:gap-3 group shrink-0">
            <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-xl bg-gradient-to-tr from-cyan-600 via-blue-600 to-indigo-600 p-[1px] shadow-lg shadow-cyan-500/20 group-hover:shadow-cyan-500/40 transition">
              <div className="w-full h-full bg-[#0d1322] rounded-[11px] flex items-center justify-center">
                <Radio className="w-4 h-4 text-cyan-400 animate-pulse" />
              </div>
            </div>
            <div>
              <div className="flex items-center gap-1.5 sm:gap-2">
                <span className="font-black text-base sm:text-lg tracking-tight bg-gradient-to-r from-white via-slate-100 to-cyan-300 bg-clip-text text-transparent">
                  CricOracle
                </span>
                <span className="text-[9px] uppercase font-bold tracking-wider px-1.5 sm:px-2 py-0.5 rounded-full bg-cyan-950/80 text-cyan-400 border border-cyan-800/60">
                  AI Predictor
                </span>
              </div>
              <p className="text-[10px] sm:text-[11px] text-slate-400 font-medium hidden sm:block">
                International Cricket Predictive Intelligence
              </p>
            </div>
          </Link>

          {/* Desktop Navigation Links */}
          <nav className="hidden lg:flex items-center gap-1.5 text-xs font-semibold">
            <button
              onClick={() => handleSelectTab("LIVE")}
              className={`px-3 py-1.5 rounded-xl transition flex items-center gap-1.5 border shadow-sm ${
                activeTab === "LIVE"
                  ? "bg-rose-600/25 text-rose-300 border-rose-600"
                  : "bg-slate-900/60 text-slate-300 hover:text-white border-slate-800"
              }`}
            >
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-rose-500"></span>
              </span>
              Live Matches
            </button>
          </nav>

          {/* Action Toolbar */}
          <div className="flex items-center gap-2 sm:gap-3">
            {/* Always-visible Analytics Link on Top Bar */}
            <a
              href="https://analytics.cricoracle.site/"
              className={`px-2.5 sm:px-3 py-1.5 rounded-xl transition flex items-center gap-1.5 text-xs font-semibold border shadow-sm shrink-0 ${
                activeTab === "ANALYTICS"
                  ? "bg-cyan-600/25 text-cyan-300 border-cyan-500"
                  : "bg-cyan-950/50 hover:bg-cyan-900/60 text-cyan-300 border-cyan-700/60"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Analytics</span>
            </a>
            <button
              onClick={() => setShowMethodologyModal(true)}
              title="View Model Architecture & OOS Accuracy"
              className="hidden sm:flex px-2.5 py-1.5 rounded-xl transition items-center gap-1.5 text-xs font-semibold border border-slate-700/70 bg-slate-900/70 hover:bg-slate-800 text-slate-300 hover:text-white shadow-sm shrink-0"
            >
              <Cpu className="w-3.5 h-3.5 text-cyan-400" />
              <span>Models</span>
            </button>
            {/* Live Telemetry Pulse */}
            <div
              className={`flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-xl text-xs font-semibold border ${
                wsConnected
                  ? "bg-emerald-950/60 text-emerald-300 border-emerald-800/60"
                  : "bg-slate-800/60 text-slate-400 border-slate-700/60"
              }`}
              title={wsConnected ? "Real-time ball-by-ball telemetry active" : "Connecting to telemetry stream..."}
            >
              <span className="relative flex h-2 w-2">
                {wsConnected && (
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                )}
                <span
                  className={`relative inline-flex rounded-full h-2 w-2 ${
                    wsConnected ? "bg-emerald-500" : "bg-slate-500"
                  }`}
                ></span>
              </span>
              <span className="hidden sm:inline">
                {wsConnected ? "Live Telemetry" : "Connecting"}
              </span>
            </div>

            {isAdmin ? (
              <>
                <Link
                  href="/admin"
                  className="px-2.5 sm:px-3 py-1.5 rounded-xl bg-amber-950/60 hover:bg-amber-900/60 text-amber-300 border border-amber-700/60 text-xs font-bold transition flex items-center gap-1.5 shrink-0"
                  title="Open Admin Facebook Square Post Cards & Worm Export"
                >
                  <ShieldCheck className="w-3.5 h-3.5 text-amber-400" />
                  <span>Admin</span>
                </Link>
                <button
                  onClick={onReset}
                  title="Reset matches to benchmark initial state"
                  className="p-2 rounded-xl bg-slate-800/60 hover:bg-slate-700 text-slate-400 hover:text-slate-200 border border-slate-700/50 transition shrink-0"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
                <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-emerald-950/60 border border-emerald-700/60 text-emerald-300 text-[11px] font-bold">
                  <span>Signed In</span>
                  <button
                    onClick={logoutAdmin}
                    title="Logout Admin"
                    className="ml-1 text-slate-400 hover:text-white"
                  >
                    <LogOut className="w-3 h-3" />
                  </button>
                </div>
              </>
            ) : (
              <button
                onClick={() => setShowAdminModal(true)}
                title="Admin Login"
                className="p-2 rounded-xl bg-slate-900/60 hover:bg-slate-800 text-slate-500 hover:text-slate-300 border border-slate-800/60 transition shrink-0"
                aria-label="Admin Login"
              >
                <Lock className="w-3.5 h-3.5" />
              </button>
            )}

            {/* Mobile Hamburger Toggle Button */}
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 text-slate-300 lg:hidden border border-slate-700/60 transition shrink-0"
              aria-label="Toggle navigation menu"
            >
              {mobileMenuOpen ? (
                <X className="w-4 h-4 text-cyan-400" />
              ) : (
                <Menu className="w-4 h-4 text-slate-300" />
              )}
            </button>
          </div>
        </div>

        {/* Mobile Navigation Dropdown Drawer */}
        {mobileMenuOpen && (
          <div className="lg:hidden border-t border-slate-800/90 bg-[#090d16]/98 px-4 py-3 space-y-2 animate-fadeIn shadow-2xl">
            <button
              onClick={() => handleSelectTab("LIVE")}
              className="w-full px-3 py-2.5 rounded-xl transition flex items-center justify-between text-xs font-semibold bg-rose-600/25 text-rose-300 border border-rose-600"
            >
              <div className="flex items-center gap-2">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-rose-500"></span>
                </span>
                <span>Live Matches</span>
              </div>
              <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
            </button>
            <a
              href="https://analytics.cricoracle.site/"
              onClick={() => setMobileMenuOpen(false)}
              className="w-full px-3 py-2.5 rounded-xl transition flex items-center justify-between text-xs font-semibold bg-cyan-600/20 text-cyan-300 border border-cyan-600/60"
            >
              <div className="flex items-center gap-2">
                <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
                <span>Analytics</span>
              </div>
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
            </a>
            <button
              onClick={() => {
                setShowMethodologyModal(true);
                setMobileMenuOpen(false);
              }}
              className="w-full px-3 py-2.5 rounded-xl transition flex items-center justify-between text-xs font-semibold bg-slate-900/80 text-slate-200 border border-slate-700/70"
            >
              <div className="flex items-center gap-2">
                <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                <span>Models &amp; Methodology</span>
              </div>
              <span className="w-1.5 h-1.5 rounded-full bg-slate-400" />
            </button>
            {isAdmin && (
              <>
                <Link
                  href="/admin"
                  onClick={() => setMobileMenuOpen(false)}
                  className="w-full px-3 py-2.5 rounded-xl transition flex items-center justify-between text-xs font-semibold bg-amber-950/60 text-amber-300 border border-amber-700/60"
                >
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="w-3.5 h-3.5 text-amber-400" />
                    <span>Admin • FB Post Cards</span>
                  </div>
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                </Link>
                <button
                  onClick={() => {
                    logoutAdmin();
                    setMobileMenuOpen(false);
                  }}
                  className="w-full px-3 py-2.5 rounded-xl transition flex items-center justify-between text-xs font-semibold bg-rose-950/50 text-rose-300 border border-rose-800/60"
                >
                  <div className="flex items-center gap-2">
                    <LogOut className="w-3.5 h-3.5 text-rose-400" />
                    <span>Sign Out Admin</span>
                  </div>
                  <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                </button>
              </>
            )}
          </div>
        )}
      </header>

      {showAdminModal && (
        <div className="fixed inset-0 z-[100] bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-xs rounded-2xl bg-[#0d1322] border border-slate-700 p-5 shadow-2xl space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-cyan-400" />
                <h3 className="text-sm font-bold text-white">Admin Access</h3>
              </div>
              <button
                onClick={() => {
                  setShowAdminModal(false);
                  setAdminError(null);
                }}
                className="text-slate-400 hover:text-white text-xs"
              >
                ✕
              </button>
            </div>
            <form onSubmit={handleAdminSubmit} className="space-y-3">
              <div>
                <label className="text-[11px] font-semibold text-slate-400 block mb-1">Username</label>
                <input
                  type="text"
                  value={adminUser}
                  onChange={(e) => setAdminUser(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-white text-xs focus:outline-none focus:border-cyan-500"
                  placeholder="Enter username"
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
                  placeholder="Enter password"
                />
              </div>
              {adminError && <p className="text-[11px] text-rose-400 font-semibold">{adminError}</p>}
              <button
                type="submit"
                className="w-full py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold transition"
              >
                Sign In
              </button>
            </form>
          </div>
        </div>
      )}

      <ModelMethodologyModal
        isOpen={showMethodologyModal}
        onClose={() => setShowMethodologyModal(false)}
      />
    </>
  );
}
