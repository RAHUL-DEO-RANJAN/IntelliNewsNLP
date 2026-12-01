"""Low-rate collection from configured publisher section pages."""

from __future__ import annotations

import json
import ipaddress
import re
import socket
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

USER_AGENT = "IntelliNewsLocal/1.0 (personal reading tool)"
REQUEST_TIMEOUT = (6, 15)
MIN_ARTICLE_CHARS = 350
_host_locks: dict[str, threading.Lock] = {}
_host_locks_guard = threading.Lock()
_robots_cache: dict[str, tuple[float, RobotFileParser | None]] = {}
_robots_lock = threading.Lock()
_last_request: dict[str, float] = {}


def _host_lock(host: str) -> threading.Lock:
    with _host_locks_guard:
        return _host_locks.setdefault(host, threading.Lock())


def _robots_for(url: str) -> RobotFileParser | None:
    parts = urlparse(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    now = time.time()
    with _robots_lock:
        cached = _robots_cache.get(origin)
        if cached and cached[0] > now:
            return cached[1]
    parser = RobotFileParser()
    try:
        response = requests.get(urljoin(origin, "/robots.txt"), headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
        if response.status_code in (401, 403):
            parser.parse(["User-agent: *", "Disallow: /"])
        elif response.status_code == 404:
            parser.parse(["User-agent: *", "Allow: /"])
        elif response.ok:
            parser.parse(response.text.splitlines())
        else:
            parser.parse(["User-agent: *", "Disallow: /"])
        value: RobotFileParser | None = parser
    except requests.RequestException:
        # Fail closed when robots.txt cannot be checked.
        value = None
    with _robots_lock:
        _robots_cache[origin] = (now + 3600, value)
    return value


def _allowed(url: str) -> bool:
    if not _is_public_https(url):
        return False
    parser = _robots_for(url)
    return bool(parser and parser.can_fetch(USER_AGENT, url))


def _get(url: str) -> requests.Response:
    if not _is_public_https(url):
        raise ValueError("Only public HTTPS pages can be fetched")
    host = urlparse(url).netloc.lower()
    lock = _host_lock(host)
    with lock:
        wait = 1.0 - (time.time() - _last_request.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )
        _last_request[host] = time.time()
    response.raise_for_status()
    if not _is_public_https(response.url):
        raise ValueError("The publisher redirected to a non-public address")
    if len(response.content) > 8_000_000:
        raise ValueError("Page exceeded the 8 MB limit")
    return response


def _is_public_https(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return False
    try:
        addresses = {ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)}
        return bool(addresses) and all(address.is_global for address in addresses)
    except (OSError, ValueError):
        return False


def _plain(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _same_site(candidate: str, base: str) -> bool:
    left = (urlparse(candidate).hostname or "").lower().removeprefix("www.")
    right = (urlparse(base).hostname or "").lower().removeprefix("www.")
    return bool(left and left == right)


def _candidate_links(listing_html: str, listing_url: str, maximum: int) -> list[tuple[str, str]]:
    soup = BeautifulSoup(listing_html, "html.parser")
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    ignored = re.compile(r"(privacy|cookie|contact|login|sign.?in|subscribe|newsletter|video|podcast|author|tag/|category/|#)", re.I)
    for anchor in soup.select("a[href]"):
        title = _plain(anchor.get_text(" ", strip=True) or anchor.get("title", ""))
        href = urljoin(listing_url, anchor.get("href", ""))
        parts = urlparse(href)
        if parts.scheme not in ("http", "https") or not _same_site(href, listing_url):
            continue
        clean_url = parts._replace(query="", fragment="").geturl().rstrip("/")
        path_parts = [part for part in parts.path.split("/") if part]
        if len(title) < 24 or len(path_parts) < 2 or ignored.search(clean_url):
            continue
        if clean_url in seen or clean_url == listing_url.rstrip("/"):
            continue
        seen.add(clean_url)
        found.append((clean_url, title))
        if len(found) >= maximum:
            break
    return found


def _published_date(soup: BeautifulSoup) -> str:
    selectors = [
        'meta[property="article:published_time"]',
        'meta[name="pubdate"]',
        'meta[name="date"]',
        'meta[itemprop="datePublished"]',
        'time[datetime]',
    ]
    for selector in selectors:
        node = soup.select_one(selector)
        if not node:
            continue
        value = node.get("content") or node.get("datetime") or node.get_text(" ", strip=True)
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return parsed.date().isoformat()
        except ValueError:
            try:
                return parsedate_to_datetime(value).date().isoformat()
            except (TypeError, ValueError, OverflowError):
                continue
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.string or script.get_text())
        except (json.JSONDecodeError, TypeError):
            continue
        pending = data if isinstance(data, list) else [data]
        while pending:
            item = pending.pop()
            if isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, dict):
                value = item.get("datePublished")
                if value:
                    try:
                        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date().isoformat()
                    except ValueError:
                        pass
                pending.extend(value for value in item.values() if isinstance(value, (dict, list)))
    # Most publisher pages provide one of the metadata fields above. Avoid
    # guessing a date from the download time when they do not.
    return ""


def _article_body(soup: BeautifulSoup) -> str:
    for node in soup.select("script, style, nav, footer, header, aside, form, noscript, iframe, svg"):
        node.decompose()
    best = ""
    for selector in (
        "article [itemprop='articleBody']",
        "[itemprop='articleBody']",
        "article",
        "main",
        "[class*='article-body']",
        "[class*='story-body']",
        "[class*='article__body']",
        "[class*='story__body']",
    ):
        for node in soup.select(selector):
            paragraphs = [_plain(p.get_text(" ", strip=True)) for p in node.select("p")]
            text = "\n\n".join(p for p in paragraphs if len(p) >= 45)
            if len(text) > len(best):
                best = text
    if best:
        return best
    paragraphs = [_plain(p.get_text(" ", strip=True)) for p in soup.select("p")]
    return "\n\n".join(p for p in paragraphs if len(p) >= 45)


def scrape_publisher(publisher: dict, target_date: str, limit: int) -> dict:
    """Fetch a publisher section page and accessible story pages on that host."""
    listing_url = publisher["url"]
    if not _allowed(listing_url):
        return {"publisher": publisher["name"], "items": [], "status": "robots.txt disallows access or could not be checked"}
    try:
        listing = _get(listing_url)
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else "HTTP"
        return {"publisher": publisher["name"], "items": [], "status": f"listing page returned {code}"}
    except Exception as exc:
        return {"publisher": publisher["name"], "items": [], "status": type(exc).__name__}
    if not _same_site(listing.url, listing_url):
        return {"publisher": publisher["name"], "items": [], "status": "section redirected to another site"}

    # Listings contain navigation and related-story links as well as the main feed.
    # Scan beyond the requested result count so those links don't hide feed stories.
    links = _candidate_links(listing.text, listing.url, min(max(limit * 8, 30), 80))
    items = []
    checked = 0
    skipped = {"robots": 0, "fetch": 0, "date": 0, "paywall": 0}
    brief_text = 0
    for url, listing_title in links:
        if len(items) >= limit:
            break
        checked += 1
        if not _allowed(url):
            skipped["robots"] += 1
            continue
        try:
            response = _get(url)
        except requests.HTTPError:
            skipped["fetch"] += 1
            continue
        except Exception:
            skipped["fetch"] += 1
            continue
        if not _same_site(response.url, listing_url):
            continue
        content_type = response.headers.get("content-type", "").lower()
        if "html" not in content_type:
            continue
        page = BeautifulSoup(response.content, "html.parser")
        title_node = page.select_one('meta[property="og:title"]') or page.select_one("h1")
        title = _plain(title_node.get("content", "") if title_node.name == "meta" else title_node.get_text(" ", strip=True)) if title_node else listing_title
        published = _published_date(page)
        if not published or published != target_date:
            skipped["date"] += 1
            continue
        body = _article_body(page)
        if len(body) < MIN_ARTICLE_CHARS:
            # Keep the headline and whatever preview text was extractable. Some
            # publishers expose a useful headline but little body text to bots.
            brief_text += 1
        if re.search(r"(subscribe to continue reading|subscribe to read|unlock this article|sign in to continue reading)", body[:1200], re.I):
            skipped["paywall"] += 1
            continue
        canonical = page.select_one('link[rel="canonical"]')
        canonical_url = urljoin(response.url, canonical.get("href")) if canonical and canonical.get("href") else response.url
        if urlparse(canonical_url).scheme not in ("https", "http") or not _same_site(canonical_url, listing_url):
            canonical_url = response.url
        items.append({
            "publisher": publisher["name"],
            "country": publisher.get("country", ""),
            "region": publisher.get("region", ""),
            "category": publisher.get("category", ""),
            "title": title,
            "date": published,
            "url": canonical_url,
            "text": body,
        })
    skipped_summary = ", ".join(f"{count} {reason}" for reason, count in skipped.items() if count)
    status = f"checked {checked}/{len(links)} candidate links; found {len(items)} stories"
    if brief_text:
        status += f" ({brief_text} with brief or unavailable article text)"
    if skipped_summary:
        status += f"; skipped: {skipped_summary}"
    if not items:
        status += f"; no accessible stories matched {target_date}"
    return {"publisher": publisher["name"], "items": items, "status": status}
