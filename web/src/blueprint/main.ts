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
const credentials: PageCredentials = { token: '', assetToken: '', origin: 'viewer', audio: false };
const parts = { drawing: byId('drawing'), notice: byId('notice'), heading: byId('heading'), detail: byId('detail'),
  reload: byId('reload') as HTMLButtonElement, status: byId('status'), list: byId('list') };
const page = new BlueprintPage(parts, base, credentials, params.get('instrument') ?? '');
Object.assign(window, { caliperBlueprint: {
  debugState: () => page.debugState(),
  refresh: () => page.refresh(),
  stop: () => page.stop(),
  setLayoutLocked: (locked: boolean) => page.setLayoutLocked(locked),
  closePanel: (id: string) => page.closePanel(id),
  closeControl: (id: string) => page.closeControl(id),
} });
Object.defineProperty(window, 'caliperStats', { get: () => page.stats });

addEventListener('pagehide', (event) => {
  if (!event.persisted) page.dispose();
});

void exchangeLinkToken(base, link).then((exchanged) => {
  Object.assign(credentials, exchanged);
  if (credentials.origin === 'ui') holdSession(base, credentials);
  page.start();
});
