// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the page does when tona-app stops answering (a restart, a crash): say so in plain words, keep asking until it
// is back, and go to the sign-in page when the session did not survive (token rotated, session expired).
import { api } from "./api.js";

const POLL_MS = 3000;

export class AppLink {
  // onSignedOut runs when the app answers but the session is gone; onBack runs when the app answers again.
  constructor({ banner, retry, onSignedOut, onBack = () => {} }) {
    this.banner = banner;
    this.onSignedOut = onSignedOut;
    this.onBack = onBack;
    this.timer = 0;
    this.down = false;
    retry?.addEventListener("click", () => this.check());
    window.addEventListener("tona:app-unreachable", () => this.markDown());
    window.addEventListener("tona:signed-out", () => this.onSignedOut());
  }

  markDown() {
    if (this.down) return;
    this.down = true;
    this.banner.hidden = false;
    this.schedule();
  }

  schedule() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.check(), POLL_MS);
  }

  async check() {
    clearTimeout(this.timer);
    try {
      await api.session();
    } catch (err) {
      if (err.code === "app_unreachable") {
        this.schedule();
        return;
      }
      if (err.status === 401) {
        this.recover();
        this.onSignedOut();
        return;
      }
      this.schedule();
      return;
    }
    this.recover();
    this.onBack();
  }

  recover() {
    this.down = false;
    this.banner.hidden = true;
  }
}
