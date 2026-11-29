"""Links the docs header to the Caliper site, and puts a "Documentation" link to the docs home at the top of the sidebar.

The logo already follows `extra.homepage`, which points at the Caliper site. The header title becomes the product name
alone, linked to the same site. "Documentation" leaves the header and opens the sidebar instead, in the text face, as
the way back to the docs home from any page.
"""
from __future__ import annotations

import re

# The header topic as the theme writes it: the product name (possibly inside the wordmark span), then "Documentation".
_TOPIC = re.compile(
    r'(<div class="md-header__topic">\s*<span class="md-ellipsis">\s*)'
    r'((?:<span class="sb-wordmark">)?Caliper(?:</span>)?)'
    r"\s*Documentation"
    r"(\s*</span>)"
)

# The first list in the primary sidebar, after its drawer title.
_SIDEBAR_LIST = re.compile(r'(<nav class="md-nav md-nav--primary"[\s\S]*?<ul class="md-nav__list" data-md-scrollfix>)')

# The drawer title (shown when the sidebar opens as a drawer on narrow screens) repeats the site name.
_DRAWER_TITLE = re.compile(r"(</a>\s*)Caliper Documentation(\s*</label>)")

_ROOT_ITEM = (
    '<li class="md-nav__item sb-docs-root" '
    'style="margin-bottom:.6rem;padding-bottom:.6rem;border-bottom:1px solid var(--md-default-fg-color--lightest)">'
    '<a class="md-nav__link" href="{href}"><span class="md-ellipsis">Documentation</span></a></li>'
)


def on_post_page(output: str, page, config) -> str:  # noqa: ARG001 - MkDocs hook signature
    site_home = config.extra.get("homepage", "")
    docs_home = config.site_url or "/"
    if site_home:
        output = _TOPIC.sub(
            lambda m: m.group(1) + f'<a class="sb-title-link" href="{site_home}">{m.group(2)}</a>' + m.group(3),
            output,
            count=1,
        )
    output = _DRAWER_TITLE.sub(lambda m: m.group(1) + "Caliper" + m.group(2), output, count=1)
    return _SIDEBAR_LIST.sub(lambda m: m.group(1) + _ROOT_ITEM.format(href=docs_home), output, count=1)
