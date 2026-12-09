// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Single-screen first-run onboarding overlay: live language preview, theme toggle, and one Continue CTA.
import { api } from "./api.js";
import { getLocale, previewLocale, syncLocaleSelects } from "./i18n.js";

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
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }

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
      await api.updateSettings({ locale: getLocale(), onboarded: true });
      overlay.hidden = true;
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
