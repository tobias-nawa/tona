// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Widget edit and clock fire calls of the canvas with their conflict and permanent-failure handling.

// editReloading sends an edit; after a 409 conflict it reloads the widgets so the next edit carries the current rev,
// then rethrows so the caller shows the message.
export async function editReloading(api, chat, widget, reload, body) {
  return reloadOnConflict(() => api.edit(chat, widget.id, body), reload);
}

// reloadOnConflict runs a write and, on a 409, reloads before rethrowing so the dialog can pick up the current rev.
export async function reloadOnConflict(call, reload) {
  try {
    return await call();
  } catch (err) {
    if (err?.status !== 409) throw err;
    await reload();
    throw err;
  }
}

// fireClockOnce posts the clock fire. A 403 or 404 never succeeds on retry, so it reports "permanent" and the
// trigger stops retrying; other failures return false and are retried with backoff.
export async function fireClockOnce(api, chat, widget, act, replaceWidget) {
  let fired = false;
  let permanent = false;
  const ok = await act(async () => {
    const res = await api.fireClock(chat, widget.id).catch((err) => {
      permanent = err?.status === 403 || err?.status === 404;
      throw err;
    });
    if (res?.widget) replaceWidget(res.widget);
    fired = Boolean(res?.fired || res?.widget?.content?.clock?.fired);
  });
  return permanent ? "permanent" : ok && fired;
}
