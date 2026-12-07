"""Read display metadata from public AU SFB HTML pages."""

from functools import lru_cache
from html.parser import HTMLParser
from time import monotonic

import httpx
import re
from urllib.parse import urljoin, urlsplit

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


class _ApplicationLinks(HTMLParser):
    def __init__(self, url):
        super().__init__(convert_charrefs=True)
        self.url = url
        self.anchor = None
        self.links = []
        self.in_main = False

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main = True
        if tag == "a":
            attributes = dict(attrs)
            self.anchor = (attributes.get("href") or "", [attributes.get("aria-label") or ""])

    def handle_data(self, data):
        if self.anchor is not None:
            self.anchor[1].append(data)

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False
        if tag != "a" or self.anchor is None:
            return
        href, parts = self.anchor
        self.anchor = None
        label = " ".join(" ".join(parts).split())
        if not href or href.startswith("#") or "\\" in href or any(ord(c) < 33 for c in href):
            return
        if not re.search(r"\b(?:apply now|apply online|open (?:an? |your )?account|open (?:a )?(?:fixed deposit|fd)|start (?:your )?application|video banking)\b", label, re.I):
            return
        url = urljoin(self.url, href)
        try:
            parts = urlsplit(url)
            host = parts.hostname or ""
            if (parts.scheme != "https" or parts.port not in (None, 443) or parts.username
                    or parts.password or not (is_approved_source_url(url) or host.endswith(".au.bank.in"))):
                return
        except ValueError:
            return
        if normalize_url(url) == normalize_url(self.url):
            return
        score = 4 * self.in_main + 2 * host.endswith(".au.bank.in") + 2 * bool(re.search(r"apply|open", label, re.I))
        self.links.append((score, url))


@lru_cache(maxsize=128)
def _cached_application_link(url, cache_window):
    deadline = monotonic() + _FETCH_TIMEOUT
    try:
        for _ in range(3):
            with httpx.stream("GET", url, follow_redirects=False, timeout=_FETCH_TIMEOUT,
                              headers={"Accept": "text/html"}, trust_env=False) as response:
                if response.is_redirect:
                    next_url = urljoin(url, response.headers.get("location", ""))
                    if not is_approved_source_url(next_url) or next_url == url or monotonic() >= deadline:
                        return None
                    url = next_url
                    continue
                media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                if response.status_code != 200 or media_type not in {"text/html", "application/xhtml+xml"}:
                    return None
                parser = _ApplicationLinks(url)
                size = 0
                for chunk in response.iter_text():
                    parser.feed(chunk[:_MAX_HTML_BYTES - size])
                    size += len(chunk)
                    if size >= _MAX_HTML_BYTES or monotonic() >= deadline:
                        break
                return max(parser.links, key=lambda item: item[0])[1] if parser.links else None
    except (httpx.HTTPError, ValueError):
        return None
    return None


def fetch_application_link(url):
    if not is_approved_source_url(url):
        return None
    return _cached_application_link(normalize_url(url), int(monotonic() // 300))
