"use client";

import { useState, useEffect, useCallback } from "react";
import { apiUrl } from "@/lib/apiConfig";

// Credentials are NEVER embedded in the client bundle. The backend verifies them via
// POST /api/admin/verify and we only persist the user-supplied credential pair locally
// so subsequent admin calls can send the same `X-Admin-Auth: user:pass` header.
const ADMIN_STORAGE_KEY = "cricoracle_admin_session_v2";
const LEGACY_STORAGE_KEY = "cricoracle_admin_session_v1";

function readStoredCredential(): string | null {
  if (typeof window === "undefined") return null;
  try {
    // Drop the legacy hardcoded token format; it no longer carries a usable credential.
    if (window.localStorage.getItem(LEGACY_STORAGE_KEY) !== null) {
      window.localStorage.removeItem(LEGACY_STORAGE_KEY);
    }
    const value = window.localStorage.getItem(ADMIN_STORAGE_KEY);
    return value && value.includes(":") ? value : null;
  } catch {
    return null;
  }
}

export function isAdminAuthenticated(): boolean {
  return readStoredCredential() !== null;
}

export async function loginAdmin(username: string, password: string): Promise<boolean> {
  const user = username.trim();
  if (!user || !password) return false;
  try {
    const res = await fetch(apiUrl("/api/admin/verify"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: user, password }),
      cache: "no-store",
    });
    if (!res.ok) return false;
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem(ADMIN_STORAGE_KEY, `${user}:${password}`);
        window.dispatchEvent(new Event("cricoracle-admin-change"));
      } catch {
        // ignore storage errors
      }
    }
    return true;
  } catch {
    return false;
  }
}

export function logoutAdmin(): void {
  if (typeof window !== "undefined") {
    try {
      window.localStorage.removeItem(ADMIN_STORAGE_KEY);
      window.localStorage.removeItem(LEGACY_STORAGE_KEY);
      window.dispatchEvent(new Event("cricoracle-admin-change"));
    } catch {
      // ignore storage errors
    }
  }
}

export function getAdminHeaders(extra?: Record<string, string>): Record<string, string> {
  const base: Record<string, string> = extra ? { ...extra } : {};
  const credential = readStoredCredential();
  if (credential) {
    base["X-Admin-Auth"] = credential;
  }
  return base;
}

export function useAdminAuth() {
  const [isAdmin, setIsAdmin] = useState<boolean>(false);

  const sync = useCallback(() => {
    setIsAdmin(isAdminAuthenticated());
  }, []);

  useEffect(() => {
    sync();
    window.addEventListener("storage", sync);
    window.addEventListener("cricoracle-admin-change", sync);
    return () => {
      window.removeEventListener("storage", sync);
      window.removeEventListener("cricoracle-admin-change", sync);
    };
  }, [sync]);

  return { isAdmin, loginAdmin, logoutAdmin };
}
