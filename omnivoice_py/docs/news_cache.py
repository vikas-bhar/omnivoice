"""Daily news cache with offline briefings and optional Drive mirroring.

Storage is a single ``news_cache.json``::

    {"topics": {"cricket": 3}, "articles": [{"topic": ..., "title": ...,
     "link": ..., "fetched_at": <epoch>, "expires_at": <epoch>}]}

Topics are frequency counters for what the user searches; articles are
TTL-scored RSS items. Expired entries are pruned on write and on read. When a
Drive mirror directory is supplied the cache file is copied there after every
save, giving cross-device sync without any third-party library.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
REQUEST_TIMEOUT_SECONDS = 3
MAX_ARTICLES_PER_TOPIC = 5


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


class DailyNewsCache:
    """Track search interest and cache area news with a spoken briefing.

    Args:
        cache_dir: Directory for ``news_cache.json`` (created if missing).
        drive_mirror_dir: Optional directory receiving a copy of the cache file
            after every save.
    """

    def __init__(self, cache_dir: Path, drive_mirror_dir: Path | None = None):
        self.cache_dir = Path(cache_dir)
        self.drive_mirror_dir = (
            Path(drive_mirror_dir) if drive_mirror_dir is not None else None
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.cache_dir / "news_cache.json"
        self._data: dict = self._load()

    # -- persistence ------------------------------------------------------
    def _empty(self) -> dict:
        return {"topics": {}, "articles": []}

    def _load(self) -> dict:
        if not self.path.exists():
            return self._empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._empty()
        if not isinstance(raw, dict):
            return self._empty()

        topics = raw.get("topics")
        articles = raw.get("articles")
        return {
            "topics": {
                str(topic): _as_int(count)
                for topic, count in topics.items()
                if isinstance(topic, str)
            }
            if isinstance(topics, dict)
            else {},
            "articles": [
                article
                for article in articles
                if isinstance(article, dict)
            ]
            if isinstance(articles, list)
            else [],
        }

    def _mirror(self) -> None:
        if self.drive_mirror_dir is None:
            return
        try:
            self.drive_mirror_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.path, self.drive_mirror_dir / self.path.name)
        except OSError:
            # Mirror is best-effort; the local cache is the source of truth.
            pass

    def _save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
        self._mirror()

    # -- interest tracking ------------------------------------------------
    def track_search_topic(self, topic: str) -> None:
        """Increment the search frequency counter for `topic`."""
        topic = (topic or "").strip()
        if not topic:
            return
        self._data["topics"][topic] = _as_int(
            self._data["topics"].get(topic)
        ) + 1
        self._save()

    def get_top_interests(self, limit: int = 3) -> list[str]:
        """Return the highest-frequency topics, most used first."""
        if limit <= 0:
            return []
        ranked = sorted(
            self._data["topics"].items(),
            key=lambda item: (-_as_int(item[1]), item[0]),
        )
        return [str(topic) for topic, _count in ranked[:limit]]

    # -- fetching ----------------------------------------------------------
    def _fetch_google_news(self, query: str) -> list[dict]:
        """Fetch RSS items for one query. Returns [] on any failure."""
        url = GOOGLE_NEWS_RSS.format(query=urllib.parse.quote(query))
        try:
            with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                raw = response.read()
            root = ET.fromstring(raw)
        except Exception:
            return []

        items: list[dict] = []
        for node in root.iter("item"):
            title = (node.findtext("title") or "").strip()
            if not title:
                continue
            link = (node.findtext("link") or node.findtext("guid") or "").strip()
            items.append({"title": title, "link": link})
        return items

    def _prune(self, now: int) -> bool:
        """Drop expired articles. Returns True when anything was removed."""
        before = len(self._data["articles"])
        self._data["articles"] = [
            article
            for article in self._data["articles"]
            if _as_int(article.get("expires_at")) > now
        ]
        removed = len(self._data["articles"]) != before
        if removed:
            self._save()
        return removed

    def _cap_articles(self) -> None:
        """Keep only the newest few articles per topic."""
        capped: dict[str, list[dict]] = {}
        ordered = sorted(
            self._data["articles"],
            key=lambda article: _as_int(article.get("fetched_at")),
            reverse=True,
        )
        for article in ordered:
            topic = str(article.get("topic") or "")
            bucket = capped.setdefault(topic, [])
            if len(bucket) >= MAX_ARTICLES_PER_TOPIC:
                continue
            bucket.append(article)
        self._data["articles"] = [
            article for topic in capped for article in capped[topic]
        ]

    def fetch_area_news(
        self,
        area_name: str,
        extra_topics: list[str] | None = None,
        ttl_hours: int = 24,
    ) -> list[dict]:
        """Refresh the cache from Google News RSS.

        Queries the area, the extra topics and the most-tracked interests.
        Failures (offline, blocked, malformed) are swallowed so callers see an
        empty list rather than an exception. Returns the newly fetched
        articles.
        """
        now = int(time.time())
        queries: list[str] = []
        for candidate in [area_name, *(extra_topics or []), *self.get_top_interests(10)]:
            name = (candidate or "").strip()
            if name and name not in queries:
                queries.append(name)

        fresh: list[dict] = []
        for query in queries:
            for item in self._fetch_google_news(query):
                fresh.append(
                    {
                        "topic": query,
                        "title": item.get("title", ""),
                        "link": item.get("link", ""),
                        "fetched_at": now,
                        "expires_at": now + ttl_hours * 3600,
                    }
                )

        self._prune(now)
        if fresh:
            self._data["articles"].extend(fresh)
            self._cap_articles()
            self._save()
        return fresh

    # -- offline briefing --------------------------------------------------
    def get_offline_briefing(self, max_items: int = 5) -> str:
        """A spoken-ready summary of non-expired cached articles."""
        now = int(time.time())
        self._prune(now)

        articles = sorted(
            self._data["articles"],
            key=lambda article: _as_int(article.get("fetched_at")),
            reverse=True,
        )[: max(0, max_items)]

        lines = ["Your daily briefing."]
        for article in articles:
            title = str(article.get("title") or "").strip()
            if not title:
                continue
            topic = str(article.get("topic") or "News").strip() or "News"
            lines.append(f"{topic}: {title}")

        if len(lines) == 1:
            return (
                "No cached news right now. Connect to the internet "
                "and ask for a briefing."
            )
        return " ".join(lines)