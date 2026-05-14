"""
News API integration for entity enrichment.
Provides news headlines and sentiment about entities.

Fallback to simulated data when API key is not configured.
"""
from __future__ import annotations

import functools
import json
import time
from typing import Any

import httpx
import structlog

from core.config import settings

log = structlog.get_logger(__name__)

BASE_URL = "https://newsapi.org/v2"
REQUEST_TIMEOUT = 8.0
MAX_RETRIES = 3


class NewsAPIClient:
    """
    Async-capable News API client.
    Falls back to simulated data when API key is not configured.
    """

    def __init__(self):
        self._api_key = settings.news_api_key
        self._demo_mode = not bool(self._api_key)
        if self._demo_mode:
            log.warning("NewsAPI running in DEMO mode — no API key configured")
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create async HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def search_news(self, query: str, entity_type: str = "person") -> list[dict[str, Any]]:
        """
        Search news articles for an entity.
        Returns list of articles with headlines, sources, and sentiment.

        Args:
            query: Search query (entity name)
            entity_type: Type of entity ('person', 'company', 'country')

        Returns:
            List of news articles with metadata
        """
        if self._demo_mode:
            return self._simulate(query, entity_type)

        params: dict[str, Any] = {
            "q": query,
            "sortBy": "relevancy",
            "pageSize": 10,
            "apiKey": self._api_key,
        }

        client = await self._get_client()

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = await client.get(
                    f"{BASE_URL}/everything",
                    params=params,
                )
                resp.raise_for_status()
                data = resp.json()
                articles = data.get("articles", [])

                return [
                    {
                        "title": article.get("title", ""),
                        "source": article.get("source", {}).get("name", "Unknown"),
                        "author": article.get("author", ""),
                        "published_at": article.get("publishedAt", ""),
                        "url": article.get("url", ""),
                        "description": article.get("description", ""),
                        "content": article.get("content", ""),
                    }
                    for article in articles
                ]

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:  # Rate limited
                    log.warning("NewsAPI rate limited, backing off", attempt=attempt)
                    time.sleep(2 ** attempt)
                else:
                    log.warning(
                        "NewsAPI HTTP error",
                        status=exc.response.status_code,
                        query=query,
                    )
                    return []
            except Exception as exc:
                log.warning("NewsAPI request failed", error=str(exc), attempt=attempt)
                if attempt == MAX_RETRIES:
                    return []
                time.sleep(1)

        return []

    @staticmethod
    @functools.lru_cache(maxsize=1024)
    def _simulate(query: str, entity_type: str) -> list[dict[str, Any]]:
        """Deterministic simulation for testing without API keys."""
        import hashlib
        seed = int(hashlib.md5(query.encode()).hexdigest(), 16)

        # Simulated news sources
        sources = [
            "Reuters", "Bloomberg", "Financial Times", "Wall Street Journal",
            "BBC", "CNN", "Al Jazeera", "NPR", "AP News", "CNBC"
        ]

        # Simulated headlines based on entity type
        base_headlines = [
            f"{query} makes major business announcement",
            f"Analysis: {query} faces new regulatory scrutiny",
            f"Update: {query} announces strategic partnership",
            f"Exclusive: {query} explores new market opportunities",
            f"Report: {query} financial performance under review",
        ]

        # Add entity-type specific headlines
        if entity_type == "person":
            base_headlines.extend([
                f"{query} quoted in interview on economic outlook",
                f"Profile: {query} industry leader spotlight",
            ])
        elif entity_type == "company":
            base_headlines.extend([
                f"{query} reports quarterly earnings beat expectations",
                f"{query} stock moves on trading volume spike",
            ])
        elif entity_type == "country":
            base_headlines.extend([
                f"{query} economic policy changes announced",
                f"Global markets react to {query} decision",
            ])

        # Generate articles
        articles = []
        num_articles = (seed % 5) + 1  # 1-5 articles

        for i in range(num_articles):
            source = sources[seed % len(sources)]
            headline = base_headlines[(seed + i) % len(base_headlines)]

            # Simulated sentiment (positive/negative/neutral)
            sentiment_score = ((seed + i * 7) % 11) - 5  # -5 to 5
            if sentiment_score > 2:
                sentiment = "positive"
            elif sentiment_score < -2:
                sentiment = "negative"
            else:
                sentiment = "neutral"

            articles.append({
                "title": headline,
                "source": source,
                "author": f"Staff Writer {seed % 100:02d}",
                "published_at": f"2024-{((seed + i * 3) % 11) + 1:02d}-{((seed + i * 5) % 28) + 1:02d}T10:00:00Z",
                "url": f"https://example.com/news/{query.lower().replace(' ', '-')}-{seed + i}.html",
                "description": f"Latest coverage on {query} including analysis and background information.",
                "content": f"Full article content about {query} and related developments...",
                "sentiment": sentiment,
                "relevance_score": 80 + (seed % 20),
            })

        return articles

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


# Singleton
news_api = NewsAPIClient()
