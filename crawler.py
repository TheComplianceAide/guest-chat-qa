"""Playwright-based web crawler for fetching and rendering pages."""

import asyncio
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from playwright.async_api import async_playwright, Browser, Page, Error as PlaywrightError

from config import (
    PAGE_LOAD_TIMEOUT,
    WAIT_FOR_NETWORK_IDLE,
    get_random_user_agent,
)
from rate_limiter import get_rate_limiter, RateLimitContext


@dataclass
class CrawlResult:
    """Result of crawling a page."""
    url: str
    final_url: str  # After redirects
    status_code: int
    html_content: str
    page_title: str
    meta_description: Optional[str]
    scripts: list[str]  # Script src URLs
    inline_scripts: list[str]  # Inline script content
    error: Optional[str] = None
    is_accessible: bool = True

    @property
    def full_content(self) -> str:
        """Get all content for signature matching."""
        parts = [self.html_content]
        parts.extend(self.inline_scripts)
        return "\n".join(parts)


class Crawler:
    """Playwright-based web crawler with rate limiting."""

    def __init__(self, headless: bool = True):
        self.headless = headless
        self.rate_limiter = get_rate_limiter()
        self._browser: Optional[Browser] = None
        self._playwright = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()

    async def start(self):
        """Start the browser."""
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
        )

    async def stop(self):
        """Stop the browser."""
        if self._browser:
            await self._browser.close()
            self._browser = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    async def crawl(
        self,
        url: str,
        wait_for_network: bool = WAIT_FOR_NETWORK_IDLE,
        timeout: int = PAGE_LOAD_TIMEOUT,
        respect_robots: bool = False,
    ) -> CrawlResult:
        """
        Crawl a single URL and extract content.

        Args:
            url: URL to crawl
            wait_for_network: Wait for network to be idle
            timeout: Page load timeout in milliseconds
            respect_robots: Check robots.txt before crawling

        Returns:
            CrawlResult with page content and metadata
        """
        if not self._browser:
            await self.start()

        # Check robots.txt if requested
        if respect_robots:
            allowed = await self._check_robots(url)
            if not allowed:
                return CrawlResult(
                    url=url,
                    final_url=url,
                    status_code=0,
                    html_content="",
                    page_title="",
                    meta_description=None,
                    scripts=[],
                    inline_scripts=[],
                    error="Blocked by robots.txt",
                    is_accessible=False,
                )

        # Apply rate limiting
        async with RateLimitContext(self.rate_limiter, url):
            return await self._do_crawl(url, wait_for_network, timeout)

    async def _do_crawl(
        self,
        url: str,
        wait_for_network: bool,
        timeout: int,
    ) -> CrawlResult:
        """Internal crawl implementation."""
        context = await self._browser.new_context(
            user_agent=get_random_user_agent(),
            viewport={"width": 1920, "height": 1080},
        )

        page = await context.new_page()

        try:
            # Navigate to the page
            response = await page.goto(
                url,
                timeout=timeout,
                wait_until="networkidle" if wait_for_network else "domcontentloaded",
            )

            status_code = response.status if response else 0
            final_url = page.url

            # Handle rate limit responses
            if status_code in (429, 503):
                delay = self.rate_limiter.record_rate_limit_error(url)
                return CrawlResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html_content="",
                    page_title="",
                    meta_description=None,
                    scripts=[],
                    inline_scripts=[],
                    error=f"Rate limited (will retry with {delay}s backoff)",
                    is_accessible=False,
                )

            # Get page content
            html_content = await page.content()

            # Extract title
            page_title = await page.title()

            # Extract meta description
            meta_description = await self._get_meta_description(page)

            # Extract scripts
            scripts, inline_scripts = await self._extract_scripts(page)

            return CrawlResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                html_content=html_content,
                page_title=page_title,
                meta_description=meta_description,
                scripts=scripts,
                inline_scripts=inline_scripts,
            )

        except PlaywrightError as e:
            error_msg = str(e)
            # Check if it's a timeout
            if "timeout" in error_msg.lower():
                error_msg = "Page load timeout"
            return CrawlResult(
                url=url,
                final_url=url,
                status_code=0,
                html_content="",
                page_title="",
                meta_description=None,
                scripts=[],
                inline_scripts=[],
                error=error_msg,
                is_accessible=False,
            )

        except Exception as e:
            return CrawlResult(
                url=url,
                final_url=url,
                status_code=0,
                html_content="",
                page_title="",
                meta_description=None,
                scripts=[],
                inline_scripts=[],
                error=str(e),
                is_accessible=False,
            )

        finally:
            await context.close()

    async def _get_meta_description(self, page: Page) -> Optional[str]:
        """Extract meta description from page."""
        try:
            meta = await page.query_selector('meta[name="description"]')
            if meta:
                return await meta.get_attribute("content")

            # Try og:description as fallback
            og_meta = await page.query_selector('meta[property="og:description"]')
            if og_meta:
                return await og_meta.get_attribute("content")

        except Exception:
            pass
        return None

    async def _extract_scripts(self, page: Page) -> tuple[list[str], list[str]]:
        """Extract script URLs and inline script content."""
        scripts = []
        inline_scripts = []

        try:
            script_elements = await page.query_selector_all("script")

            for script in script_elements:
                src = await script.get_attribute("src")
                if src:
                    scripts.append(src)
                else:
                    # Inline script
                    content = await script.inner_text()
                    if content.strip():
                        inline_scripts.append(content)

        except Exception:
            pass

        return scripts, inline_scripts

    async def _check_robots(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt."""
        try:
            parsed = urlparse(url)
            robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

            context = await self._browser.new_context()
            page = await context.new_page()

            try:
                response = await page.goto(robots_url, timeout=5000)
                if response and response.status == 200:
                    content = await page.content()
                    # Simple check - look for Disallow: /
                    # A proper implementation would use robotparser
                    if "Disallow: /" in content and "Allow:" not in content:
                        return False
            finally:
                await context.close()

        except Exception:
            # If we can't fetch robots.txt, assume allowed
            pass

        return True

    async def crawl_batch(
        self,
        urls: list[str],
        max_concurrent: int = 3,
        **kwargs,
    ) -> list[CrawlResult]:
        """
        Crawl multiple URLs with limited concurrency.

        Args:
            urls: List of URLs to crawl
            max_concurrent: Max concurrent crawls
            **kwargs: Additional arguments for crawl()

        Returns:
            List of CrawlResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def crawl_with_semaphore(url: str) -> CrawlResult:
            async with semaphore:
                return await self.crawl(url, **kwargs)

        tasks = [crawl_with_semaphore(url) for url in urls]
        return await asyncio.gather(*tasks)


async def run_crawler_test():
    """Test crawler functionality."""
    test_urls = [
        "https://example.com",
        "https://www.intercom.com",
    ]

    async with Crawler() as crawler:
        for url in test_urls:
            print(f"\nCrawling: {url}")
            result = await crawler.crawl(url)

            print(f"  Status: {result.status_code}")
            print(f"  Title: {result.page_title}")
            print(f"  Description: {result.meta_description}")
            print(f"  Scripts: {len(result.scripts)}")
            print(f"  Inline scripts: {len(result.inline_scripts)}")
            if result.error:
                print(f"  Error: {result.error}")


if __name__ == "__main__":
    asyncio.run(run_crawler_test())
