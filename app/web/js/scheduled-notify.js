// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Background daemon status, quiet hours, "Pause notifications for 1 hour",
// and browser Web Notification API fallback when tona-agent is not running (#288, #289).
import { scheduledApi } from "./api.js";
import { setModalActive, trapFocusKeydown } from "./dialogs.js";
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class ScheduledNotifyBar {
  constructor({ onOpenView, onNotice }) {
    this.onOpenView = onOpenView;
    this.onNotice = onNotice;
    this.status = null;
    this.notifiedKeys = new Set();
    this.wire();
    onLocaleChange(() => this.status && this.render());
  }

  wire() {
    this.wirePopover();
    const pauseBtn = $("sched-notify-pause");
    const qhToggle = $("sched-qh-enabled");
    const qhStart = $("sched-qh-start");
    const qhEnd = $("sched-qh-end");
    const permBtn = $("sched-notify-perm");
    if (!pauseBtn) {
      return;
    }
    pauseBtn.addEventListener("click", () => this.togglePause());
    const saveQH = () => this.saveQuietHours();
    qhToggle.addEventListener("change", saveQH);
    qhStart.addEventListener("change", saveQH);
    qhEnd.addEventListener("change", saveQH);
    if (permBtn) {
      permBtn.addEventListener("click", () => this.requestBrowserPermission());
    }
  }

  wirePopover() {
    const btn = $("btn-sched-notif");
    const pop = $("sched-notif-pop");
    if (!btn || !pop) {
      return;
    }
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const open = pop.hidden;
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
    });
    pop.addEventListener("click", (ev) => ev.stopPropagation());
    document.addEventListener("click", () => this.closePopover());
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !pop.hidden) {
        ev.preventDefault();
        this.closePopover(true);
      }
    });
  }

  closePopover(restoreFocus = false) {
    const btn = $("btn-sched-notif");
    const pop = $("sched-notif-pop");
    if (pop && !pop.hidden) {
      pop.hidden = true;
      btn?.setAttribute("aria-expanded", "false");
      if (restoreFocus) {
        btn?.focus();
      }
    }
  }

  async refresh() {
    try {
      this.status = await scheduledApi.agentStatus();
      this.render();
    } catch {
      // Ignore transient errors when signed out or starting up.
    }
  }

  render() {
    const bar = $("sched-notify-bar");
    if (!bar || !this.status) {
      return;
    }
    bar.hidden = false;
    const st = this.status;
    const state = $("sched-agent-state");
    if (st.running) {
      state.textContent = st.rss_bytes > 0
        ? t("scheduled.agent_active_mb", { mb: (st.rss_bytes / (1024 * 1024)).toFixed(0) })
        : t("scheduled.agent_active");
    } else {
      state.textContent = t("scheduled.in_app_notifications");
    }
    const paused = Boolean(st.paused_until);
    const pauseBtn = $("sched-notify-pause");
    pauseBtn.textContent = t(paused ? "scheduled.resume_notifications" : "scheduled.pause_1h");
    pauseBtn.setAttribute("aria-pressed", String(paused));

    const qh = st.quiet_hours || { enabled: false, start: "22:00", end: "07:00" };
    $("sched-qh-enabled").checked = Boolean(qh.enabled);
    $("sched-qh-start").value = qh.start || "22:00";
    $("sched-qh-end").value = qh.end || "07:00";

    const permBtn = $("sched-notify-perm");
    if (permBtn) {
      const canBrowser = !st.running && typeof window.Notification === "function";
      permBtn.hidden = !canBrowser || window.Notification.permission !== "default";
    }
  }

  async togglePause() {
    if (!this.status) {
      return;
    }
    try {
      const paused = Boolean(this.status.paused_until);
      this.status = await scheduledApi.updateNotifications(paused ? { resume: true } : { minutes: 60 });
      this.render();
    } catch (err) {
      this.onNotice(err.message);
    }
  }

  async saveQuietHours() {
    try {
      this.status = await scheduledApi.updateNotifications({
        quiet_hours: {
          enabled: $("sched-qh-enabled").checked,
          start: $("sched-qh-start").value || "22:00",
          end: $("sched-qh-end").value || "07:00",
        },
      });
      this.render();
    } catch (err) {
      this.onNotice(err.message);
    }
  }

  async requestBrowserPermission() {
    if (typeof window.Notification !== "function") {
      return;
    }
    try {
      await window.Notification.requestPermission();
      this.render();
    } catch {
      // Ignore permission prompt cancellation.
    }
  }

  collectFreshDue(dueItems) {
    const fresh = [];
    for (const item of dueItems) {
      const key = `${item.id}:${item.due_at || ""}`;
      if (!this.notifiedKeys.has(key)) {
        this.notifiedKeys.add(key);
        fresh.push(item);
      }
    }
    return fresh;
  }

  canBrowserNotify() {
    if (this.status && (this.status.running || this.status.suppressed)) {
      return false;
    }
    return typeof window.Notification === "function" && window.Notification.permission === "granted";
  }

  // Coalesced browser Notification API fallback when tona-agent is not running locally.
  notifyDueFallback(dueItems) {
    if (!dueItems || dueItems.length === 0 || !this.canBrowserNotify()) {
      return;
    }
    const fresh = this.collectFreshDue(dueItems);
    if (fresh.length === 0) {
      return;
    }
    const first = fresh[0];
    const title = fresh.length === 1 ? first.title : t("scheduled.items_due_other", { count: fresh.length });
    const body = fresh.length === 1
      ? (first.when_label || t("scheduled.due_now"))
      : t("scheduled.more_due_summary", { title: first.title, count: fresh.length - 1 });
    const n = new window.Notification(title, { body, tag: "tona-due-fallback" });
    n.onclick = () => {
      window.focus();
      this.onOpenView(first.id);
      n.close();
    };
  }
}

// wireScheduledDrawer manages the "+ New job" slide-over drawer in the List-First Scheduled view.
export function wireScheduledDrawer({ onOpen }) {
  const drawer = $("sched-drawer");
  const backdrop = $("sched-drawer-backdrop");
  const close = () => {
    if (!drawer || drawer.hidden) {
      return;
    }
    drawer.hidden = true;
    if (backdrop) {
      backdrop.hidden = true;
    }
    const err = $("sched-drawer-error");
    if (err) {
      err.textContent = "";
      err.hidden = true;
    }
    setModalActive("sched-drawer", false);
    $("btn-sched-new")?.focus();
  };
  const open = () => {
    if (!drawer) {
      return;
    }
    drawer.hidden = false;
    if (backdrop) {
      backdrop.hidden = false;
    }
    setModalActive("sched-drawer", true);
    onOpen?.();
    const target = !$("sched-drawer-batch")?.hidden ? $("bj-folder") : $("sched-add-title");
    (target || $("btn-sched-drawer-close"))?.focus();
  };
  $("btn-sched-new")?.addEventListener("click", open);
  $("btn-sched-drawer-close")?.addEventListener("click", close);
  backdrop?.addEventListener("click", close);
  document.addEventListener("keydown", (ev) => {
    if (!drawer || drawer.hidden || document.querySelector("dialog[open]")) {
      return;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      close();
    } else if (ev.key === "Tab") {
      trapFocusKeydown(ev, drawer);
    }
  });
  return { open, close };
}
