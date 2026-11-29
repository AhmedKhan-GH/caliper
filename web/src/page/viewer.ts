// The viewer page's logic: the script name and connection state from the
// stream, the <caliper-controls> panel above the grid when the producer
// announces controls and the script has some, and one <caliper-view> plate
// per view in a grid, with linked selection and the details of a selection.
// It uses the elements only through the DOM, so the page bundle does not
// carry a second copy of them.

import type { StreamClient } from '../client/stream.js';
import { PRODUCTS } from '../names.gen.js';
import { kindName, type ViewEntry } from '../protocol/messages.js';

export interface PageParts {
  grid: HTMLElement;
  controls?: HTMLElement;
  script: HTMLElement;
  state: HTMLElement;
  empty: HTMLElement;
  retry?: HTMLButtonElement;
}

/** Fills the page from a client; attach() points a new element at the stream. */
export function mountViewer(client: StreamClient, parts: PageParts, attach: (el: HTMLElement) => void): () => void {
  const plates = new Map<string, HTMLElement>();
  const retry = parts.retry
    ?? (parts.state.querySelector('.retry') as HTMLButtonElement | null)
    ?? (parts.state.parentElement?.querySelector('.retry') as HTMLButtonElement | null);
  const onRetry = () => client.retryNow?.();
  retry?.addEventListener('click', onRetry);
  const setState = () => {
    const s = client.state;
    const reconnecting = s !== 'ended' && !!client.reconnecting;
    const ended = s === 'ended' || (!reconnecting && client.session?.state === 'ended');
    const text = ended ? 'ended' : reconnecting ? 'reconnecting' : s === 'open' ? 'connected' : 'connecting';
    parts.state.dataset.state = text;
    const label = parts.state.querySelector('.text');
    if (label) label.textContent = text;
    if (retry) retry.hidden = !reconnecting;
    parts.empty.textContent = ended ? 'The stream has ended.'
      : reconnecting ? 'Reconnecting to the stream.'
        : s === 'open' ? 'No views yet.'
          : 'Connecting to the stream.';
    parts.empty.hidden = plates.size > 0;
  };
  const setSession = () => {
    const name = client.session?.script ?? '';
    parts.script.textContent = name;
    parts.script.title = name;
    document.title = name ? `${name} · ${PRODUCTS.web.title}` : PRODUCTS.web.title;
    setState();
  };
  const setViews = (views: readonly ViewEntry[]) => {
    const names = new Set(views.map((v) => v.name));
    for (const [name, el] of plates) {
      if (!names.has(name)) {
        el.remove();
        plates.delete(name);
      }
    }
    for (const v of views) {
      if (plates.has(v.name)) continue;
      const el = document.createElement('caliper-view');
      el.setAttribute('view', v.name);
      const kind = kindName(v.kind);
      if (kind) el.setAttribute('kind', kind);
      el.setAttribute('height', '340');
      el.setAttribute('link', '');
      el.setAttribute('details', '');
      attach(el);
      plates.set(v.name, el);
      parts.grid.append(el);
    }
    setState();
  };
  const setControls = () => {
    if (!parts.controls) return;
    const c = client.controls;
    const any = !!c && (c.run.state !== 'none' || c.params.length > 0 || c.actions.length > 0);
    parts.controls.hidden = !(client.controlAccess?.().shown && any);
  };
  if (parts.controls) attach(parts.controls);
  const off = client.listen({
    onStatus: () => { setState(); setControls(); }, onSession: setSession, onViews: setViews, onControls: setControls,
  });
  client.connect();
  setSession();
  setViews(client.views);
  setControls();
  return () => {
    off();
    retry?.removeEventListener('click', onRetry);
  };
}
