"""Real web search provider for Ollamaps V3 Chat & Cloud Settings."""

from __future__ import annotations

import urllib.parse
import urllib.request
from typing import Any, Dict, List

from bs4 import BeautifulSoup


class WebSearchProvider:
    """Performs live web searches via DuckDuckGo HTML endpoint."""

    ENDPOINT = "https://html.duckduckgo.com/html/"

    def search(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        clean = (query or "").strip()
        if not clean:
            return {"ok": False, "error": "Empty search query.", "results": []}

        data = urllib.parse.urlencode({"q": clean}).encode("utf-8")
        req = urllib.request.Request(
            self.ENDPOINT,
            data=data,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            soup = BeautifulSoup(html, "html.parser")
            results: List[Dict[str, str]] = []
            for res_div in soup.select(".result"):
                a = res_div.select_one("a.result__a")
                snip = res_div.select_one(".result__snippet")
                if not a:
                    continue
                title = a.get_text(" ", strip=True)
                href = a.get("href", "").strip()
                if "uddg=" in href:
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                    href = parsed.get("uddg", [href])[0]
                snippet = snip.get_text(" ", strip=True) if snip else ""
                results.append({"title": title, "url": href, "snippet": snippet})
                if len(results) >= max_results:
                    break
            return {"ok": True, "query": clean, "results": results}
        except Exception as exc:
            return {"ok": False, "query": clean, "error": str(exc), "results": []}
