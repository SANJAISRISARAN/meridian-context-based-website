"""Search and download openly licensed images from Wikimedia Commons."""
from __future__ import annotations

import mimetypes
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API_URL = "https://commons.wikimedia.org/w/api.php"
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


class ImageSearchError(RuntimeError):
    """Raised when the remote image service cannot be reached or parsed."""


def _request_json(params: dict) -> dict:
    query = urlencode({**params, "format": "json", "origin": "*"})
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": "Meridian/1.0 (image search; educational app)"})
    try:
        with urlopen(request, timeout=15) as response:
            import json

            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise ImageSearchError("Wikimedia Commons could not be reached right now.") from exc


def _clean_html(value: str) -> str:
    return re.sub(r"<[^>]+>", "", value or "").strip()


def search_images(query: str, limit: int = 12) -> list[dict]:
    """Return image results with thumbnails, originals, source pages and licences."""
    query = query.strip()
    if not query:
        return []
    data = _request_json({
        "action": "query", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6, "gsrlimit": max(1, min(limit, 30)), "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata", "iiurlwidth": 640,
        "iiextmetadatafilter": "Artist|LicenseShortName|UsageTerms|ImageDescription",
    })
    results = []
    for page in (data.get("query", {}).get("pages", {}) or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        if not mime.startswith("image/") or not info.get("url"):
            continue
        metadata = info.get("extmetadata") or {}
        results.append({
            "title": page.get("title", "").removeprefix("File:"),
            "thumbnail_url": info.get("thumburl") or info["url"], "download_url": info["url"],
            "source_url": info.get("descriptionurl") or "https://commons.wikimedia.org/wiki/" + page.get("title", "").replace(" ", "_"),
            "mime": mime, "size": info.get("size"),
            "artist": _clean_html((metadata.get("Artist") or {}).get("value", "")),
            "license": _clean_html((metadata.get("LicenseShortName") or metadata.get("UsageTerms") or {}).get("value", "")),
        })
    return results


def download_image(url: str) -> tuple[bytes, str, str]:
    """Download one image with a bounded size; returns bytes, MIME type and filename."""
    request = Request(url, headers={"User-Agent": "Meridian/1.0 (image download; educational app)"})
    try:
        with urlopen(request, timeout=30) as response:
            if int(response.headers.get("Content-Length") or 0) > MAX_DOWNLOAD_BYTES:
                raise ImageSearchError("This image is larger than the 25 MB download limit.")
            chunks, total = [], 0
            while chunk := response.read(1024 * 256):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ImageSearchError("This image is larger than the 25 MB download limit.")
                chunks.append(chunk)
            mime = response.headers.get_content_type() or "image/jpeg"
    except ImageSearchError:
        raise
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ImageSearchError("The image could not be downloaded right now.") from exc
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", url.rsplit("/", 1)[-1].split("?", 1)[0] or "meridian-image")
    if "." not in filename:
        filename += mimetypes.guess_extension(mime) or ".jpg"
    return b"".join(chunks), mime, filename
