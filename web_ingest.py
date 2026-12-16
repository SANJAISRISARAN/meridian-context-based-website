"""Fetch readable text from public web pages for Meridian's document library."""
from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from rag.ingest import IngestError, make_document

MAX_PAGE_BYTES = 5 * 1024 * 1024
BLOCKED_TAGS = {"script", "style", "noscript", "template", "svg", "canvas"}
BLOCK_TAGS = {"address", "article", "br", "dd", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "p", "pre", "section", "td", "th", "tr"}


def _validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise IngestError("Enter a complete public http:// or https:// URL.")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror as exc:
        raise IngestError("The URL host could not be resolved.") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise IngestError("For safety, local and private network URLs are not allowed.")
    return url.strip()


class _SafeRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _ReadableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in BLOCKED_TAGS:
            self._skip_depth += 1
        if tag == "title" and not self._skip_depth:
            self._in_title = True
        if tag in BLOCK_TAGS and not self._skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        if tag in BLOCKED_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if tag in BLOCK_TAGS and not self._skip_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        if self._in_title:
            self.title += text + " "
        else:
            self.parts.append(text + " ")


def fetch_webpage(url: str):
    """Fetch a public HTML page and return it as a Document."""
    url = _validate_public_url(url)
    request = Request(url, headers={"User-Agent": "Meridian/1.0 (web analysis; educational app)", "Accept": "text/html,application/xhtml+xml"})
    try:
        with build_opener(_SafeRedirects()).open(request, timeout=20) as response:
            content_type = response.headers.get_content_type()
            if content_type not in {"text/html", "application/xhtml+xml"}:
                raise IngestError("That link does not point to an HTML webpage.")
            if int(response.headers.get("Content-Length") or 0) > MAX_PAGE_BYTES:
                raise IngestError("The webpage is larger than the 5 MB limit.")
            chunks, total = [], 0
            while chunk := response.read(256 * 1024):
                total += len(chunk)
                if total > MAX_PAGE_BYTES:
                    raise IngestError("The webpage is larger than the 5 MB limit.")
                chunks.append(chunk)
            charset = response.headers.get_content_charset() or "utf-8"
    except IngestError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise IngestError("The webpage could not be fetched right now.") from exc

    parser = _ReadableHTML()
    try:
        parser.feed(b"".join(chunks).decode(charset, errors="replace"))
    except (UnicodeError, ValueError) as exc:
        raise IngestError("The webpage text could not be decoded.") from exc
    text = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
    if len(text) < 40:
        raise IngestError("No readable text was found on that webpage.")
    title = re.sub(r"\s+", " ", parser.title).strip()
    name = (title or urlparse(url).netloc or "webpage")[:120]
    return make_document(name, "url", [(None, f"# {name}\n\nSource: {url}\n\n{text}")])
