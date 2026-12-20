// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The page text behind the search field of the notes tree: the same index as Ctrl+K, so a typo still finds the page.
import { api } from "./api.js";

const MAX_HITS = 50;

export class BodyFinder {
  constructor(onChange) {
    this.onChange = onChange;
    this.query = "";
    this.found = [];
    this.abort = null;
  }

  // hits answers for the query that was asked last; before the answer arrives (or after an error) it is empty.
  hits(query) {
    return query === this.query ? this.found : [];
  }

  async ask(query) {
    this.abort?.abort();
    if (!query) {
      this.query = "";
      this.found = [];
      return;
    }
    const ac = new AbortController();
    this.abort = ac;
    try {
      const { hits } = await api.search(query, ac.signal, { kinds: "note", limit: MAX_HITS });
      if (ac.signal.aborted) return;
      this.query = query;
      this.found = hits.map((h) => ({ path: h.src, snippet: h.snippet }));
    } catch {
      if (ac.signal.aborted) return;
      this.query = query;
      this.found = [];
    }
    this.onChange();
  }
}
