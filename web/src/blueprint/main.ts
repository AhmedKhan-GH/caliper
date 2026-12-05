// The blueprint page's entry, served by Caliper API at
// /v0/blueprint?token=<token>&instrument=<id>: it reads the token and the
// instrument's id from its own address and draws that saved instrument. The
// token of Open in Browser's link is a launch code, which session.ts exchanges
// for the browser session before the page starts.

import { BlueprintPage, type PageCredentials } from './page.js';
import { exchangeLinkToken, holdSession } from './session.js';

const params = new URLSearchParams(location.search);
const byId = (id: string) => document.getElementById(id) as HTMLElement;
const base = new URL(location.href);
const link = params.get('token') ?? '';
// Filled by the exchange before start(); the page exists at once, as a test expects.
const credentials: PageCredentials = { token: '', assetToken: '', origin: 'viewer' };
const parts = { title: byId('title'), area: byId('area'), canvas: byId('canvas') as HTMLCanvasElement,
  overlay: byId('overlay') as HTMLCanvasElement, status: byId('status'), list: byId('list'),
  banner: byId('banner'), lock: byId('lock') as HTMLButtonElement };
const page = new BlueprintPage(parts, base, credentials, params.get('instrument') ?? '');
(window as unknown as { caliperBlueprint: BlueprintPage }).caliperBlueprint = page;

void exchangeLinkToken(base, link).then((exchange) => {
  if ('refused' in exchange) {
    parts.status.textContent = exchange.refused;
    return;
  }
  Object.assign(credentials, exchange.credentials);
  if (credentials.origin === 'ui') holdSession(base, credentials);
  page.start();
});
