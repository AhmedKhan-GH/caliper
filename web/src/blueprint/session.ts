// The browser session of Open in Browser (Caliper API, src/host/api/api_server.h,
// THE BROWSER SESSION). The link's token is a single-use launch code: the page
// exchanges it once at POST /v0/session for the session token, which stays in
// this page's memory and never goes into an address or into storage, and an
// asset token for the addresses of the views' files. The read-only preview's
// link carries the viewer token instead, for which /v0/session answers the
// origin viewer and nothing else, and the page then reads with it as before.

import { HTTP_API_PREFIX } from '../versions.gen.js';
import type { PageCredentials } from './page.js';

/** The result of the exchange: the page's credentials, or why it has none. */
export type Exchange = { credentials: PageCredentials } | { refused: string };

const sessionUrl = (base: URL) => new URL(`/${HTTP_API_PREFIX}/session`, base);

/**
 * Exchanges the link's token. A launch code gives the session's credentials;
 * a used or expired code is refused; any other answer (the viewer token's
 * {"origin": "viewer"}, an app without the route) keeps the token as the viewer's.
 */
export async function exchangeLinkToken(base: URL, link: string): Promise<Exchange> {
  const viewer: Exchange = { credentials: { token: link, assetToken: link, origin: 'viewer' } };
  if (!link) return viewer;
  let res: Response;
  try {
    res = await fetch(sessionUrl(base), { method: 'POST', headers: { 'Authorization': `Bearer ${link}` }, cache: 'no-store' });
  } catch {
    return viewer;
  }
  if (res.status === 401) {
    return { refused: 'This link was used or has expired. Open the page again from Caliper App.' };
  }
  if (res.status !== 200) return viewer;
  const body = (await res.json()) as { token?: string; asset_token?: string };
  if (!body.token || !body.asset_token) return viewer;
  return { credentials: { token: body.token, assetToken: body.asset_token, origin: 'ui' } };
}

/**
 * After the exchange: the used code leaves the page's address, and the
 * session ends when the page closes. A page that vanishes without closing
 * keeps the app's session until the app takes the page back, opens a new
 * link or quits.
 */
export function holdSession(base: URL, credentials: PageCredentials): void {
  const address = new URL(location.href);
  address.searchParams.delete('token');
  history.replaceState(history.state, '', address.href);
  addEventListener('pagehide', () => {
    void fetch(sessionUrl(base), {
      method: 'DELETE', keepalive: true, headers: { 'Authorization': `Bearer ${credentials.token}` },
    }).catch(() => undefined);
  });
}
