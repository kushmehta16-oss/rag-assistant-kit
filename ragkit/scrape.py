"""Website scraping: a polite, same-site crawler that turns pages into clean markdown-ish text.

- Respects robots.txt and waits `delay` seconds between requests.
- Starts from the sitemap when one exists, otherwise follows links breadth-first.
- Stays on the start URL's host and path prefix; skips non-HTML files.
- Strips navigation, headers, footers, scripts and cookie banners, keeps headings (as '#')
  so the chunker can keep section context.
"""
import re
import time
import urllib.robotparser
from collections import deque
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

UA = "ragkit-crawler/0.1 (+https://github.com/kushmehta16-oss/rag-assistant-kit)"
SKIP_EXT = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4", ".mp3", ".css", ".js", ".ico", ".xml")
NOISE = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg"]
NOISE_HINTS = ("cookie", "consent", "banner", "breadcrumb", "sidebar", "menu", "newsletter", "share", "headerlink")


@dataclass
class Page:
    url: str
    title: str
    text: str


def html_to_text(html: str):
    """Return (title, text). Headings become '#' lines; lists become '- ' lines."""
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    for tag in soup(NOISE):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is None:
            continue
        marker = " ".join(tag.get("class", []) + [tag.get("id", "") or ""]).lower()
        if any(h in marker for h in NOISE_HINTS):
            tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "dt", "dd", "pre", "blockquote"]):
        if el.find_parent(["li", "td", "th"]) and el.name in ("p",):
            continue
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            lines.append("")
            lines.append("#" * int(el.name[1]) + " " + txt)
        elif el.name == "li":
            lines.append("- " + txt)
        else:
            # Text that starts with '#' (code comments, "#1 ranked") must not become a heading.
            lines.append(" " + txt if txt.startswith("#") else txt)
            lines.append("")
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return title, text.strip()


def _normalise(url):
    url, _ = urldefrag(url)
    p = urlparse(url)
    return p._replace(query="" if p.query.startswith("utm_") else p.query).geturl().rstrip("/") or url


def _sitemap_urls(session, base, timeout):
    try:
        r = session.get(urljoin(base, "/sitemap.xml"), timeout=timeout)
        if r.ok and "<urlset" in r.text:
            return [u.strip() for u in re.findall(r"<loc>(.*?)</loc>", r.text, flags=re.S)]
    except requests.RequestException:
        pass
    return []


def crawl(start_url: str, max_pages: int = 50, delay: float = 1.0, timeout: float = 15.0,
          use_sitemap: bool = True, min_words: int = 40):
    """Yield Page objects for up to `max_pages` pages under start_url."""
    start = urlparse(start_url)
    prefix = start.path.rstrip("/")
    session = requests.Session()
    session.headers["User-Agent"] = UA

    robots = urllib.robotparser.RobotFileParser()
    robots.set_url(f"{start.scheme}://{start.netloc}/robots.txt")
    try:
        robots.read()
    except Exception:
        robots = None

    def allowed(url):
        p = urlparse(url)
        return (p.netloc == start.netloc and p.path.startswith(prefix)
                and not p.path.lower().endswith(SKIP_EXT)
                and (robots is None or robots.can_fetch(UA, url)))

    queue = deque([_normalise(start_url)])
    if use_sitemap:
        queue.extend(_normalise(u) for u in _sitemap_urls(session, start_url, timeout) if allowed(u))
    seen, fetched = set(), 0
    while queue and fetched < max_pages:
        url = queue.popleft()
        if url in seen or not allowed(url):
            continue
        seen.add(url)
        try:
            r = session.get(url, timeout=timeout)
        except requests.RequestException:
            continue
        fetched += 1
        ctype = r.headers.get("content-type", "")
        if r.ok and "text/html" in ctype:
            if "charset" not in ctype.lower():
                r.encoding = r.apparent_encoding  # avoid mojibake when the server omits the charset
            final_url = _normalise(r.url)  # after redirects: the right base for relative links
            seen.add(final_url)
            title, text = html_to_text(r.text)
            if len(text.split()) >= min_words:
                yield Page(url=final_url, title=title or final_url, text=text)
            for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
                nxt = _normalise(urljoin(r.url, a["href"]))
                if nxt not in seen and allowed(nxt):
                    queue.append(nxt)
        time.sleep(delay)
