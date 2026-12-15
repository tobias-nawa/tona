// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Single-screen first-run onboarding overlay: live language preview, theme toggle, and one Continue CTA.
import { api } from "./api.js";
import { setModalActive, trapFocusKeydown } from "./dialogs.js";
import { getLocale, persistLocale, previewLocale, syncLocaleSelects } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export function showOnboarding(i18nState, onDone) {
  const overlay = $("onboarding");
  const langSelect = $("onboard-lang");
  const cta = $("onboard-continue");
  const errEl = $("onboard-error");
  if (!overlay || !i18nState || !i18nState.needs_onboarding) {
    return false;
  }
  syncLocaleSelects();
  overlay.hidden = false;
  setModalActive("onboarding", true);
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }

  const onKeydown = (ev) => {
    if (!overlay.hidden) {
      trapFocusKeydown(ev, overlay);
    }
  };
  document.addEventListener("keydown", onKeydown);

  const onLangChange = () => {
    previewLocale(langSelect.value).catch((err) => {
      if (errEl) {
        errEl.textContent = err?.message || "";
        errEl.hidden = !errEl.textContent;
      }
    });
  };
  langSelect?.addEventListener("change", onLangChange);

  const onContinue = async () => {
    if (cta) {
      cta.disabled = true;
    }
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    try {
      await persistLocale({ locale: getLocale(), onboarded: true });
      overlay.hidden = true;
      setModalActive("onboarding", false);
      document.removeEventListener("keydown", onKeydown);
      langSelect?.removeEventListener("change", onLangChange);
      cta?.removeEventListener("click", onContinue);
      syncLocaleSelects();
      onDone?.();
    } catch (err) {
      if (errEl) {
        errEl.textContent = err?.message || "";
        errEl.hidden = !errEl.textContent;
      }
      if (cta) {
        cta.disabled = false;
      }
    }
  };
  cta?.addEventListener("click", onContinue);
  langSelect?.focus();
  return true;
}
