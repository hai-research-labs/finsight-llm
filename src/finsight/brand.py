"""The product's name and addresses, in one place.

They are settings (product_name, site_url, repo_url in finsight.config), so a new name or
address is one change there. The pages write {{product}}, {{logo}}, {{product_id}},
{{site_url}}, {{repo_url}} and {{repo}}, and render() fills them in when the app starts.
The Python package, the FINSIGHT_ settings, the container image and the published model
keep the project's first name, which visitors do not see.
"""

from __future__ import annotations

import re
from html import escape

from finsight import __version__
from finsight.config import Settings


def product_id(settings: Settings) -> str:
    """The name as an identifier, for MCP clients: "finWren" -> "finwren"."""
    return re.sub(r"[^a-z0-9]+", "-", settings.product_name.lower()).strip("-")


def logo(name: str) -> str:
    """The name with its second part in the accent colour: fin<span>Wren</span>."""
    parts = re.fullmatch(r"(.[^A-Z]*)([A-Z].*)", name)
    return f"{escape(parts[1])}<span>{escape(parts[2])}</span>" if parts else escape(name)


def label(settings: Settings) -> str:
    """ "Staging 0.5.6" beside the name; nothing on the site itself."""
    if not settings.site_label:
        return ""
    return f'<span class="label">{escape(settings.site_label)} {__version__}</span>'


def render(page: str, settings: Settings) -> str:
    values = {
        "product": escape(settings.product_name),
        "logo": logo(settings.product_name) + label(settings),
        "product_id": product_id(settings),
        "site_url": escape(settings.site_url),
        "repo_url": escape(settings.repo_url),
        "experiments_url": escape(settings.experiments_url),
        "repo": escape(settings.repo_url.removeprefix("https://github.com/")),
    }
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    return page
