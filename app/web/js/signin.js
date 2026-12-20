// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sign-in of the page: the token of the link, the sign-in page, and the wait while tona-app does not answer.
import { api } from "./api.js";

const $ = (id) => document.getElementById(id);

let pendingToken = ""; // the token of the link while tona-app did not answer; memory only

// signIn sends the token of the link once and removes it from the address bar and the history entry. It answers
// "ok", "out" (no valid session: show the sign-in page), or "down" (tona-app does not answer).
export async function signIn() {
  const token = pendingToken || new URLSearchParams(location.hash.slice(1)).get("token");
  if (token) {
    history.replaceState(null, "", "/" + location.search + (location.hash.startsWith("#/") ? location.hash : ""));
    pendingToken = "";
    try {
      await api.signIn(token);
    } catch (err) {
      if (err.code === "app_unreachable") {
        pendingToken = token; // the link was used up on this page: keep it in memory for the retry
        return "down";
      }
      $("signin-text").textContent = err.message;
      return "out";
    }
  }
  try {
    await api.session();
    return "ok";
  } catch (err) {
    return err.code === "app_unreachable" ? "down" : "out";
  }
}

// showSignedOut replaces the app with the sign-in page, for a session that ended while the page was open.
export function showSignedOut() {
  $("app").hidden = true;
  $("signin-down").hidden = true;
  $("signin-retry").hidden = true;
  $("signin").hidden = false;
}

// waitForApp shows the sign-in page in its "not running" form and reloads once tona-app answers again.
export function waitForApp() {
  $("signin-down").hidden = false;
  $("signin-retry").hidden = false;
  $("signin").hidden = false;
  let timer = 0;
  const poll = async () => {
    const state = await signIn();
    if (state === "down") return;
    clearInterval(timer);
    if (state === "ok") {
      location.reload();
      return;
    }
    $("signin-down").hidden = true;
    $("signin-retry").hidden = true;
  };
  $("signin-retry").addEventListener("click", poll);
  timer = setInterval(poll, 3000);
}
