// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Date fields of the document form: the server accepts only empty or YYYY-MM-DD.

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

// A date input shows only ISO values, so a stored value in another format reads back as empty.
// Leave such a value alone unless the user picked a date.
export function datePatch(doc, values) {
  const out = {};
  for (const [key, value] of Object.entries(values)) {
    const stored = doc[key] || "";
    if (value || !stored || ISO_DATE_RE.test(stored)) out[key] = value;
  }
  return out;
}
