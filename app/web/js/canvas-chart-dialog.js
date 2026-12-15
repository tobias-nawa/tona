// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chart widget editor fields and "Insert chart into note" dialog helpers (strict CSP, DOM only).
import { canvasApi, notesApi, sourcesApi } from "./api.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const SHEET_EXT = /\.(xlsx|xlsm|ods|csv|tsv)$/i;

export function currentTheme() {
  const explicit = document.documentElement.getAttribute("data-theme");
  if (explicit === "dark" || explicit === "light") {
    return explicit;
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function chartSlug(title) {
  const s = String(title || "chart")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
  return s || "chart";
}

export class ChartDialogHelper {
  constructor() {
    this.sheetsMeta = [];
    this.insertTarget = null;
    this.chat = null;
    this.editorChat = "";
    this.onInserted = null;
    this.sourceSeq = 0;
    this.sheetSeq = 0;
    this.wire();
  }

  cancelPendingLoads() {
    this.sourceSeq += 1;
    this.sheetSeq += 1;
  }

  wire() {
    $("wgt-source").addEventListener("change", () => {
      if ($("wgt-type").value === "chart") {
        this.loadSheets($("wgt-source").value, null, this.editorChat);
      }
    });
    $("wgt-chart-sheet").addEventListener("change", () => this.populateColumns(null));
    $("chart-note-target").addEventListener("change", () => {
      $("chart-note-name-row").hidden = $("chart-note-target").value !== "";
    });
    $("chart-note-cancel").addEventListener("click", () => $("chart-note-dialog").close());
    $("chart-note-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submitInsertNote();
    });
  }

  clearSheets(spec) {
    this.sheetsMeta = [];
    $("wgt-chart-sheet").replaceChildren();
    this.populateColumns(spec);
  }

  async loadSources(editing, chatId = "") {
    const seq = ++this.sourceSeq;
    this.sheetSeq += 1;
    const ownerChat = chatId || "";
    this.editorChat = ownerChat;
    const select = $("wgt-source");
    try {
      const { sources } = await sourcesApi.list("", "", ownerChat);
      if (seq !== this.sourceSeq || $("wgt-type").value !== "chart") {
        return;
      }
      const spec = editing?.content?.chart?.spec || null;
      populateSourceSelect(select, sources, editing, spec);
      this.applySpecDefaults(spec);
      if (select.value) {
        await this.loadSheets(select.value, spec, ownerChat);
      } else {
        this.clearSheets(spec);
      }
    } catch (err) {
      if (seq !== this.sourceSeq || $("wgt-type").value !== "chart") {
        return;
      }
      $("wgt-error").textContent = err.message || String(err);
      $("wgt-error").hidden = false;
    }
  }

  applySpecDefaults(spec) {
    $("wgt-chart-kind").value = spec?.kind || "bar";
    $("wgt-chart-agg").value = spec?.agg || "sum";
    const f = spec?.filters?.[0];
    $("wgt-chart-filter-col").value = f?.column || "";
    $("wgt-chart-filter-vals").value = f ? (f.values?.length ? f.values.join(", ") : f.value || "") : "";
  }

  async loadSheets(sourceId, spec, chatId = this.editorChat) {
    const seq = ++this.sheetSeq;
    if (!sourceId) {
      this.clearSheets(spec);
      return;
    }
    try {
      const res = await sourcesApi.sheets(sourceId, chatId || "");
      if (seq !== this.sheetSeq || $("wgt-type").value !== "chart" || $("wgt-source").value !== sourceId) {
        return;
      }
      $("wgt-error").hidden = true;
      this.sheetsMeta = res.sheets || [];
      const sel = $("wgt-chart-sheet");
      sel.replaceChildren(...this.sheetsMeta.map((sh) => new Option(sh.name, sh.name)));
      if (spec?.sheet && this.sheetsMeta.some((sh) => sh.name === spec.sheet)) {
        sel.value = spec.sheet;
      }
      this.populateColumns(spec);
    } catch (err) {
      if (seq !== this.sheetSeq || $("wgt-type").value !== "chart" || $("wgt-source").value !== sourceId) {
        return;
      }
      $("wgt-error").textContent = err.message || String(err);
      $("wgt-error").hidden = false;
    }
  }

  populateColumns(spec) {
    const name = $("wgt-chart-sheet").value;
    const sh = this.sheetsMeta.find((s) => s.name === name) || this.sheetsMeta[0];
    const headers = sh?.headers || [];
    const xSel = $("wgt-chart-x");
    const ySel = $("wgt-chart-y");
    xSel.replaceChildren(...headers.map((h) => new Option(h, h)));
    ySel.replaceChildren(...headers.map((h) => new Option(h, h)));
    if (spec?.x && headers.includes(spec.x)) {
      xSel.value = spec.x;
    }
    if (spec?.y?.[0] && headers.includes(spec.y[0])) {
      ySel.value = spec.y[0];
    } else if (headers.length > 1) {
      ySel.value = headers[1];
    }
  }

  readSpec(editing) {
    const prev = editing?.content?.chart?.spec || null;
    const source = $("wgt-source").value || prev?.source || "";
    if (!source) {
      throw new Error(t("canvas.chart_choose_spreadsheet_error"));
    }
    const fallback = prev?.source === source ? prev : null;
    const spec = {
      source,
      sheet: $("wgt-chart-sheet").value || fallback?.sheet || "",
      kind: $("wgt-chart-kind").value || "bar",
      x: $("wgt-chart-x").value || fallback?.x || "",
      agg: $("wgt-chart-agg").value || "sum",
      filters: readChartFilters(),
    };
    const yCols = resolveSpecY(fallback);
    if (yCols) {
      spec.y = yCols;
    }
    if (prev?.colors?.length) {
      spec.colors = prev.colors;
    }
    return spec;
  }

  async openInsertNote(chat, widget, onInserted) {
    this.chat = chat;
    this.insertTarget = widget;
    this.onInserted = onInserted;
    $("chart-note-error").hidden = true;
    const sel = $("chart-note-target");
    const opts = [new Option(t("canvas.insert_chart_new_page"), "")];
    try {
      const { tree } = await notesApi.tree();
      collectPaths(tree || [], opts);
    } catch {
      // Allow creating a new note even if listing fails
    }
    sel.replaceChildren(...opts);
    sel.value = "";
    $("chart-note-name").value = widget.title || t("canvas.chart_default_title");
    $("chart-note-name-row").hidden = false;
    $("chart-note-dialog").showModal();
    $("chart-note-name").focus();
  }

  async submitInsertNote() {
    if (!this.chat || !this.insertTarget) {
      return;
    }
    $("chart-note-error").hidden = true;
    const path = $("chart-note-target").value;
    const name = path ? "" : $("chart-note-name").value.trim();
    try {
      const res = await canvasApi.insertChartNote(this.chat, this.insertTarget.id, {
        path,
        name,
        theme: currentTheme(),
      });
      $("chart-note-dialog").close();
      await this.onInserted?.(res);
    } catch (err) {
      $("chart-note-error").textContent = err.message || String(err);
      $("chart-note-error").hidden = false;
    }
  }
}

function populateSourceSelect(select, sources, editing, spec) {
  const sheets = sources.filter((s) => SHEET_EXT.test(s.name));
  const opts = sheets.map((s) => new Option(s.name, s.id));
  if (spec?.source && !opts.some((o) => o.value === spec.source)) {
    const matched = sources.find((s) => s.id === spec.source);
    opts.push(new Option(matched?.name || editing?.content?.chart?.file || spec.source, spec.source));
  }
  select.replaceChildren(new Option(t("canvas.chart_choose_spreadsheet"), ""), ...opts);
  if (spec?.source) {
    select.value = spec.source;
  } else if (!editing && sheets.length === 1) {
    select.value = sheets[0].id;
  }
}

function resolveSpecY(fallback) {
  const yVal = $("wgt-chart-y").value || "";
  if (yVal) {
    return [yVal];
  }
  return fallback?.y?.length ? [...fallback.y] : null;
}

function readChartFilters() {
  const filterCol = $("wgt-chart-filter-col").value.trim();
  const filterVals = $("wgt-chart-filter-vals")
    .value.split(",")
    .map((v) => v.trim())
    .filter(Boolean);
  return filterCol && filterVals.length > 0 ? [{ column: filterCol, op: "in", values: filterVals }] : [];
}

function collectPaths(nodes, out) {
  for (const n of nodes) {
    if (!n.virtual && n.path) {
      out.push(new Option(n.path, n.path));
    }
    if (n.children?.length) {
      collectPaths(n.children, out);
    }
  }
}
