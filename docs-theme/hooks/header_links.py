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

# The sidebar title repeats the site name above "Documentation". It is removed, so "Documentation" is the first line
# of the sidebar and the way back to the docs home; on narrow screens the drawer keeps only its logo and close button.
_DRAWER_TITLE = re.compile(r"(</a>\s*)Caliper Documentation(\s*</label>)")

# On wide screens Material shows the empty drawer title as a gap above the list; hide it there.
_HIDE_DESKTOP_TITLE = "<style>@media screen and (min-width: 76.25em) { .md-nav--primary > .md-nav__title { display: none; } }</style>"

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
    output = _DRAWER_TITLE.sub(lambda m: m.group(1) + m.group(2), output, count=1)
    output = output.replace("</head>", _HIDE_DESKTOP_TITLE + "</head>", 1)
    return _SIDEBAR_LIST.sub(lambda m: m.group(1) + _ROOT_ITEM.format(href=docs_home), output, count=1)
