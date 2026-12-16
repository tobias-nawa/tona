// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// append(...nodes) pushes every node onto the call stack, so a long list (a big note, a 2 MiB source) throws
// RangeError. These helpers take the nodes one at a time; tools/gates/webui_safety.py rejects the spread form.

// appendAll adds each node or string of an iterable to parent.
export function appendAll(parent, nodes) {
  for (const n of nodes) {
    parent.append(n);
  }
  return parent;
}

// pushAll adds each item of an iterable to an array.
export function pushAll(target, items) {
  for (const it of items) {
    target.push(it);
  }
  return target;
}
