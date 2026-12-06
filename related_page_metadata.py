"""Read display metadata from public AU SFB HTML pages."""

from functools import lru_cache
from html.parser import HTMLParser
from time import monotonic

import httpx

from metadata_router import is_approved_source_url, normalize_url


_MAX_HTML_BYTES = 256 * 1024
_FETCH_TIMEOUT = 1.5


class _PageHead(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.meta = {}
        self.in_title = False
        self.complete = False

    def handle_starttag(self, tag, attrs):
        if self.complete:
            return
        if tag == "body":
            self.complete = True
        elif tag == "title":
            self.in_title = True
        elif tag == "meta":
            attributes = dict(attrs)
            name = (attributes.get("name") or attributes.get("property") or "").strip().lower()
            content = " ".join((attributes.get("content") or "").split())
            if name in {"description", "og:description", "og:title"} and content:
                self.meta.setdefault(name, content)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag == "head":
            self.complete = True

    def handle_data(self, data):
        if self.in_title and not self.complete:
            self.title_parts.append(data)

    def values(self):
        title = " ".join("".join(self.title_parts).split())
        return title or self.meta.get("og:title", ""), self.meta.get(
            "description", self.meta.get("og:description", "")
        )


@lru_cache(maxsize=1024)
def _cached_head(url, cache_window):
    try:
        deadline = monotonic() + _FETCH_TIMEOUT
        # Fetch the approved URL only. Redirects are never followed.
        with httpx.stream("GET", url, follow_redirects=False, timeout=_FETCH_TIMEOUT,
                          headers={"Accept": "text/html"}, trust_env=False) as response:
            media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
            if response.status_code != 200 or media_type not in {"text/html", "application/xhtml+xml"}:
                return "", ""
            head = _PageHead()
            size = 0
            for chunk in response.iter_text():
                remaining = _MAX_HTML_BYTES - size
                head.feed(chunk[:remaining])
                size += len(chunk)
                if head.complete:
                    return head.values()
                if size >= _MAX_HTML_BYTES or monotonic() >= deadline:
                    break
            return head.values()
    except (httpx.HTTPError, ValueError):
        return "", ""


def fetch_page_head(url):
    if not is_approved_source_url(url):
        return "", ""
    return _cached_head(normalize_url(url), int(monotonic() // 300))
