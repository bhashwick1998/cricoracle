"use client";

import { useState, useEffect, useCallback } from "react";

const ADMIN_STORAGE_KEY = "cricoracle_admin_session_v1";
const EXPECTED_USER = "cbw";
const EXPECTED_PASS = "mayon1";
const EXPECTED_TOKEN = "cbw:mayon1:authenticated";

export function isAdminAuthenticated(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(ADMIN_STORAGE_KEY) === EXPECTED_TOKEN;
  } catch {
    return false;
  }
}

export function loginAdmin(username: string, password: string): boolean {
  if (username.trim() === EXPECTED_USER && password === EXPECTED_PASS) {
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem(ADMIN_STORAGE_KEY, EXPECTED_TOKEN);
        window.dispatchEvent(new Event("cricoracle-admin-change"));
      } catch {
        // ignore storage errors
      }
    }
    return true;
  }
  return false;
}

export function logoutAdmin(): void {
  if (typeof window !== "undefined") {
    try {
      window.localStorage.removeItem(ADMIN_STORAGE_KEY);
      window.dispatchEvent(new Event("cricoracle-admin-change"));
    } catch {
      // ignore storage errors
    }
  }
}

export function getAdminHeaders(extra?: Record<string, string>): Record<string, string> {
  const base: Record<string, string> = extra ? { ...extra } : {};
  if (isAdminAuthenticated()) {
    base["X-Admin-Auth"] = `${EXPECTED_USER}:${EXPECTED_PASS}`;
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
