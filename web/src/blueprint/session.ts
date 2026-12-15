// The browser session of Open in Browser (Caliper API, src/host/api/api_server.h,
// THE BROWSER SESSION). The link's token is a single-use launch code: the page
// exchanges it once at POST /v0/session for the session token, which stays in
// this page's memory and never goes into an address or into storage, and an
// asset token for the addresses of the views' files. The read-only preview's
// link carries the viewer token instead, for which /v0/session answers the
// origin viewer and nothing else, and the page then reads with it as before.

import { HTTP_API_PREFIX } from '../versions.gen.js';
import type { PageCredentials } from './page.js';


const sessionUrl = (base: URL) => new URL(`/${HTTP_API_PREFIX}/session`, base);

/**
 * Exchanges the link's token. A launch code gives the session's credentials.
 * Any other answer keeps the token as the viewer's: the viewer token's
 * {"origin": "viewer"}, an app without the route, and a refused token, whose
 * reads the app then refuses too, so that the page shows Access refused.
 */
export async function exchangeLinkToken(base: URL, link: string): Promise<PageCredentials> {
  const viewer: PageCredentials = { token: link, assetToken: link, origin: 'viewer', audio: false };
  if (!link) return viewer;
  let res: Response;
  try {
    res = await fetch(sessionUrl(base), { method: 'POST', headers: { 'Authorization': `Bearer ${link}` }, cache: 'no-store' });
  } catch {
    return viewer;
  }
  if (res.status !== 200) return viewer;
  const body = (await res.json()) as { token?: string; asset_token?: string; audio?: boolean };
  const audio = body.audio === true;
  if (!body.token || !body.asset_token) return { ...viewer, audio };
  return { token: body.token, assetToken: body.asset_token, origin: 'ui', audio };
}

/**
 * After the exchange: the used code leaves the page's address, and the
 * session ends when the page unloads for good, a reload included (a page that
 * the browser keeps in its back-forward cache keeps it). A page that vanishes
 * without that keeps the app's session until the app opens a new link, takes
 * the page back or quits.
 */
export function holdSession(base: URL, credentials: PageCredentials): void {
  const address = new URL(location.href);
  address.searchParams.delete('token');
  history.replaceState(history.state, '', address.href);
  addEventListener('pagehide', (event: PageTransitionEvent) => {
    if (event.persisted) return;
    void fetch(sessionUrl(base), {
      method: 'DELETE', keepalive: true, headers: { 'Authorization': `Bearer ${credentials.token}` },
    }).catch(() => undefined);
  });
}
