"""Async rate limiter with per-domain tracking."""

import asyncio
import time
from collections import defaultdict
from urllib.parse import urlparse

from config import (
    RATE_LIMIT_PER_DOMAIN,
    RATE_LIMIT_GLOBAL_CONCURRENT,
    RATE_LIMIT_DDG_SEARCH,
    BACKOFF_INITIAL,
    BACKOFF_MULTIPLIER,
    BACKOFF_MAX,
)


class RateLimiter:
    """
    Async rate limiter with per-domain tracking and global concurrency limits.
    """

    def __init__(
        self,
        per_domain_delay: float = RATE_LIMIT_PER_DOMAIN,
        max_concurrent: int = RATE_LIMIT_GLOBAL_CONCURRENT,
        search_delay: float = RATE_LIMIT_DDG_SEARCH,
    ):
        self.per_domain_delay = per_domain_delay
        self.max_concurrent = max_concurrent
        self.search_delay = search_delay

        # Track last request time per domain
        self._domain_last_request: dict[str, float] = defaultdict(float)
        self._domain_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

        # Global concurrency semaphore
        self._global_semaphore = asyncio.Semaphore(max_concurrent)

        # Search rate limiting
        self._last_search_time: float = 0
        self._search_lock = asyncio.Lock()

        # Backoff tracking per domain
        self._backoff_state: dict[str, dict] = defaultdict(
            lambda: {"delay": BACKOFF_INITIAL, "failures": 0}
        )

    @staticmethod
    def _extract_domain(url: str) -> str:
        """Extract domain from URL."""
        parsed = urlparse(url)
        return parsed.netloc.lower()

    async def acquire_for_url(self, url: str) -> None:
        """
        Acquire rate limit permission for a URL.

        This method:
        1. Acquires the global concurrency semaphore
        2. Waits for per-domain rate limit
        3. Applies any backoff delays

        Usage:
            async with rate_limiter.acquire_for_url(url):
                # make request
        """
        domain = self._extract_domain(url)

        # Wait for global concurrency slot
        await self._global_semaphore.acquire()

        try:
            # Get domain-specific lock
            domain_lock = self._domain_locks[domain]
            async with domain_lock:
                # Calculate required delay
                now = time.monotonic()
                last_request = self._domain_last_request[domain]
                elapsed = now - last_request

                # Include any backoff delay
                backoff = self._backoff_state[domain]
                required_delay = self.per_domain_delay

                if backoff["failures"] > 0:
                    required_delay = min(backoff["delay"], BACKOFF_MAX)

                if elapsed < required_delay:
                    wait_time = required_delay - elapsed
                    await asyncio.sleep(wait_time)

                # Update last request time
                self._domain_last_request[domain] = time.monotonic()

        finally:
            self._global_semaphore.release()

    async def acquire_for_search(self) -> None:
        """Acquire rate limit permission for a search operation."""
        async with self._search_lock:
            now = time.monotonic()
            elapsed = now - self._last_search_time

            if elapsed < self.search_delay:
                wait_time = self.search_delay - elapsed
                await asyncio.sleep(wait_time)

            self._last_search_time = time.monotonic()

    def record_success(self, url: str) -> None:
        """Record a successful request, resetting backoff."""
        domain = self._extract_domain(url)
        self._backoff_state[domain] = {
            "delay": BACKOFF_INITIAL,
            "failures": 0,
        }

    def record_rate_limit_error(self, url: str) -> float:
        """
        Record a rate limit error (429/503), increasing backoff.

        Returns the current backoff delay.
        """
        domain = self._extract_domain(url)
        backoff = self._backoff_state[domain]

        backoff["failures"] += 1
        backoff["delay"] = min(
            backoff["delay"] * BACKOFF_MULTIPLIER,
            BACKOFF_MAX,
        )

        return backoff["delay"]

    def get_backoff_delay(self, url: str) -> float:
        """Get the current backoff delay for a URL's domain."""
        domain = self._extract_domain(url)
        return self._backoff_state[domain]["delay"]

    async def wait_with_backoff(self, url: str) -> None:
        """Wait for the current backoff period for a URL's domain."""
        delay = self.get_backoff_delay(url)
        await asyncio.sleep(delay)

    def get_stats(self) -> dict:
        """Get rate limiter statistics."""
        return {
            "domains_tracked": len(self._domain_last_request),
            "domains_with_backoff": sum(
                1 for b in self._backoff_state.values() if b["failures"] > 0
            ),
            "global_semaphore_available": self._global_semaphore._value,
        }


class RateLimitContext:
    """
    Context manager for rate-limited operations.

    Usage:
        rate_limiter = RateLimiter()

        async with RateLimitContext(rate_limiter, url):
            response = await fetch(url)
    """

    def __init__(self, rate_limiter: RateLimiter, url: str):
        self.rate_limiter = rate_limiter
        self.url = url
        self._acquired = False

    async def __aenter__(self):
        await self.rate_limiter.acquire_for_url(self.url)
        self._acquired = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.rate_limiter.record_success(self.url)
        return False

    def record_error(self):
        """Call this when a rate limit error occurs."""
        return self.rate_limiter.record_rate_limit_error(self.url)


# Global rate limiter instance
_global_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    """Get the global rate limiter instance."""
    global _global_rate_limiter
    if _global_rate_limiter is None:
        _global_rate_limiter = RateLimiter()
    return _global_rate_limiter


def reset_rate_limiter() -> None:
    """Reset the global rate limiter (useful for testing)."""
    global _global_rate_limiter
    _global_rate_limiter = None
