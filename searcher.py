"""DuckDuckGo search integration for chatbot discovery."""

import asyncio
import hashlib
import random
from dataclasses import dataclass
from typing import Optional

from ddgs import DDGS

from config import SEARCH_QUERIES, get_random_user_agent
from database import Database, SearchHistory
from rate_limiter import get_rate_limiter
from url_filter import URLFilter


# Diverse query categories for continuous discovery
QUERY_CATEGORIES = {
    # Direct chatbot product searches
    "product": [
        '"{product}" AI chat',
        '"{product}" chatbot demo',
        '"{product}" try free',
        '"{product}" online assistant',
    ],
    # Industry-specific chatbots
    "industry": [
        '"{industry}" AI chatbot',
        '"{industry}" virtual assistant online',
        '"{industry}" chat support AI',
    ],
    # Use-case specific
    "usecase": [
        '"chat with AI about {topic}"',
        '"AI assistant for {topic}"',
        '"ask AI" {topic}',
        '"{topic}" AI helper online',
    ],
    # Platform/framework based
    "platform": [
        'site:*.{tld} "chat with" AI',
        'site:*.{tld} AI assistant -blog -article -news',
        'site:*.{tld} "powered by" chatbot',
    ],
    # Direct interaction indicators
    "interactive": [
        '"try our AI" chat',
        '"talk to" AI assistant -article',
        '"chat now" artificial intelligence',
        '"start chatting" AI -news -blog',
        '"free AI chat" -review -comparison',
    ],
    # LLM-specific
    "llm_powered": [
        '"built with GPT" chat -github -tutorial',
        '"Claude powered" assistant',
        '"Gemini" chatbot demo',
        '"Llama" AI chat interface',
        '"Mistral" chat assistant',
    ],
    # Startup/product hunt style
    "startup": [
        '"AI chatbot" "try it" -review',
        'AI assistant "sign up free"',
        '"chat with our AI"',
        '"meet our AI assistant"',
    ],
}

# Product names that might have chatbots
PRODUCTS = [
    "customer support", "sales assistant", "help desk", "knowledge base",
    "documentation", "coding assistant", "writing assistant", "research",
    "legal assistant", "medical advisor", "tutor", "language learning",
    "financial advisor", "travel planner", "recipe", "fitness coach",
    "mental health", "career coach", "interview prep", "study buddy",
]

# Industries with AI chatbot adoption
INDUSTRIES = [
    "healthcare", "finance", "education", "ecommerce", "real estate",
    "legal", "insurance", "travel", "hospitality", "retail", "tech support",
    "hr recruitment", "marketing", "consulting", "government", "nonprofit",
]

# Topic areas for use-case queries
TOPICS = [
    "programming", "math", "science", "history", "writing", "cooking",
    "fitness", "meditation", "languages", "music", "art", "photography",
    "business", "investing", "career", "relationships", "parenting", "pets",
    "gaming", "movies", "books", "trivia", "puzzles", "homework",
]

# TLDs likely to have chatbot products
TLDS = [
    "ai", "io", "app", "chat", "bot", "co", "dev", "tech", "com",
]

# Regional variations
REGIONS = [
    "wt-wt",  # No region (worldwide)
    "us-en", "uk-en", "ca-en", "au-en", "in-en",
]

# Exclusion terms to add to queries
EXCLUSIONS = [
    "-site:reddit.com",
    "-site:youtube.com",
    "-site:medium.com",
    "-site:linkedin.com",
    "-site:twitter.com",
    "-site:facebook.com",
    "-site:github.com",
    "-\"how to build\"",
    "-tutorial",
    "-\"what is\"",
]


@dataclass
class SearchResult:
    """Represents a search result."""
    title: str
    url: str
    body: str


class Searcher:
    """DuckDuckGo search handler with intelligent query diversification."""

    def __init__(self, database: Optional[Database] = None):
        self.db = database or Database()
        self.rate_limiter = get_rate_limiter()
        self.url_filter = URLFilter()
        self._used_queries: set[str] = set()
        self._query_pool: list[str] = []
        self._current_category_idx = 0
        self._categories = list(QUERY_CATEGORIES.keys())

    def _normalize_query(self, query: str) -> str:
        """Normalize query for deduplication."""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()[:12]

    def _is_query_used(self, query: str) -> bool:
        """Check if query has been used (in session or in DB)."""
        normalized = self._normalize_query(query)
        if normalized in self._used_queries:
            return True
        # Also check database history
        history = self.db.get_search_history(limit=200)
        for h in history:
            if self._normalize_query(h.query) == normalized:
                return True
        return False

    def _mark_query_used(self, query: str):
        """Mark query as used."""
        self._used_queries.add(self._normalize_query(query))

    def _generate_diverse_query(self, round_num: int, attempt: int) -> str:
        """
        Generate a diverse query using rotation through categories.

        Uses different category each round, and varies parameters within category.
        """
        # Rotate through categories based on round
        category_name = self._categories[(round_num + attempt) % len(self._categories)]
        templates = QUERY_CATEGORIES[category_name]
        template = templates[(round_num * 3 + attempt) % len(templates)]

        # Fill in template variables
        query = template

        if "{product}" in query:
            product = PRODUCTS[(round_num * 7 + attempt * 3) % len(PRODUCTS)]
            query = query.replace("{product}", product)

        if "{industry}" in query:
            industry = INDUSTRIES[(round_num * 5 + attempt * 2) % len(INDUSTRIES)]
            query = query.replace("{industry}", industry)

        if "{topic}" in query:
            topic = TOPICS[(round_num * 11 + attempt * 4) % len(TOPICS)]
            query = query.replace("{topic}", topic)

        if "{tld}" in query:
            tld = TLDS[(round_num * 2 + attempt) % len(TLDS)]
            query = query.replace("{tld}", tld)

        # Add some exclusions to reduce noise (not all, to keep query reasonable)
        if random.random() > 0.5:
            exclusions = random.sample(EXCLUSIONS, min(3, len(EXCLUSIONS)))
            query = f"{query} {' '.join(exclusions)}"

        return query

    def _generate_fallback_query(self, round_num: int) -> str:
        """Generate a query from base queries when category queries are exhausted."""
        base_queries = SEARCH_QUERIES.copy()

        # Add variations
        variations = [
            f"{base_queries[round_num % len(base_queries)]} -blog -news",
            f'"interactive AI" {PRODUCTS[round_num % len(PRODUCTS)]}',
            f'"chat interface" {INDUSTRIES[round_num % len(INDUSTRIES)]} AI',
            f'AI chatbot {TOPICS[round_num % len(TOPICS)]} demo',
        ]

        return variations[round_num % len(variations)]

    async def search(
        self,
        query: str,
        max_results: int = 20,
    ) -> list[SearchResult]:
        """
        Perform a DuckDuckGo search with rate limiting.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            List of SearchResult objects
        """
        await self.rate_limiter.acquire_for_search()

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self._do_search,
            query,
            max_results,
        )

        self.db.add_search_history(query, len(results))
        self._mark_query_used(query)

        return results

    def _do_search(self, query: str, max_results: int) -> list[SearchResult]:
        """Synchronous search operation (runs in thread pool)."""
        for backend in ("yahoo", "duckduckgo", "auto"):
            try:
                with DDGS() as ddgs:
                    raw_results = list(ddgs.text(
                        query,
                        max_results=max_results,
                        backend=backend,
                    ))
            except Exception:
                continue
            results = []
            for r in raw_results:
                url = (r.get("href") or r.get("link") or "").strip()
                if not url.startswith(("http://", "https://")):
                    continue
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=url,
                    body=r.get("body", ""),
                ))
            if results:
                return results
        return []

    async def search_multiple(
        self,
        queries: Optional[list[str]] = None,
        max_results_per_query: int = 10,
    ) -> list[SearchResult]:
        """
        Run multiple search queries and aggregate results.

        Args:
            queries: List of search queries (defaults to SEARCH_QUERIES)
            max_results_per_query: Max results per query

        Returns:
            Combined list of unique SearchResult objects
        """
        if queries is None:
            queries = SEARCH_QUERIES

        all_results = []
        seen_urls = set()

        for query in queries:
            print(f"Searching: {query}")
            results = await self.search(query, max_results_per_query)

            for result in results:
                if result.url not in seen_urls:
                    seen_urls.add(result.url)
                    all_results.append(result)

            print(f"  Found {len(results)} results ({len(all_results)} total unique)")

        return all_results

    async def search_for_chatbots(
        self,
        max_results_per_query: int = 10,
        skip_known: bool = True,
    ) -> list[SearchResult]:
        """
        Search for chatbots using predefined queries.

        Args:
            max_results_per_query: Max results per query
            skip_known: Skip URLs already in the database

        Returns:
            List of SearchResult objects for new URLs
        """
        results = await self.search_multiple(
            max_results_per_query=max_results_per_query
        )

        if skip_known:
            new_results = []
            for result in results:
                if not self.db.url_exists(result.url):
                    new_results.append(result)
            print(f"Filtered to {len(new_results)} new URLs "
                  f"({len(results) - len(new_results)} already known)")
            return new_results

        return results

    async def search_for_chatbots_continuous(
        self,
        max_new_urls: int = 20,
        round_num: int = 1,
    ) -> list[SearchResult]:
        """
        Search for chatbots with intelligent query diversification.

        This method generates diverse queries using category rotation and
        parameter variation to continuously find new URLs.

        Args:
            max_new_urls: Target number of new (not in DB) URLs to find
            round_num: Current discovery round (affects query selection)

        Returns:
            List of SearchResult objects for new URLs only
        """
        new_results = []
        seen_urls = set()
        queries_tried = 0
        max_queries = 8  # Try more queries per round
        consecutive_failures = 0
        url_to_result: dict[str, SearchResult] = {}

        # Reset URL filter for this discovery round
        self.url_filter.reset_session()

        # Select region for this round (rotate through regions)
        region = REGIONS[round_num % len(REGIONS)]

        while len(new_results) < max_new_urls and queries_tried < max_queries:
            queries_tried += 1

            # Generate a diverse query
            query = self._generate_diverse_query(round_num, queries_tried)

            # Skip if we've used this query before
            attempts = 0
            while self._is_query_used(query) and attempts < 5:
                attempts += 1
                query = self._generate_diverse_query(round_num + attempts * 10, queries_tried + attempts)

            # If still duplicate, try fallback
            if self._is_query_used(query):
                query = self._generate_fallback_query(round_num + queries_tried)
                if self._is_query_used(query):
                    continue

            print(f"  Query {queries_tried}: {query[:80]}{'...' if len(query) > 80 else ''}")

            results = await self.search_with_region(query, max_results=30, region=region)

            # Collect candidate URLs for filtering
            candidate_urls = []
            for result in results:
                # Skip if we've seen this URL in this round
                if result.url in seen_urls:
                    continue
                seen_urls.add(result.url)

                # Skip if already in database
                if self.db.url_exists(result.url):
                    continue

                candidate_urls.append(result.url)
                url_to_result[result.url] = result

            # Filter and prioritize URLs
            scored_urls = self.url_filter.filter_and_prioritize(candidate_urls)

            new_in_batch = 0
            for scored in scored_urls:
                if len(new_results) >= max_new_urls:
                    break

                result = url_to_result[scored.url]
                new_results.append(result)
                new_in_batch += 1

            if new_in_batch == 0:
                consecutive_failures += 1
            else:
                consecutive_failures = 0

            filtered_count = len(candidate_urls) - len(scored_urls)
            filter_msg = f" ({filtered_count} filtered)" if filtered_count > 0 else ""
            print(f"    Found {new_in_batch} new URLs ({len(new_results)} total){filter_msg}")

            # If we're getting no results consistently, break early
            if consecutive_failures >= 3:
                print(f"    No new results in {consecutive_failures} queries, trying different approach")
                break

        # Sort final results by score (highest priority first)
        new_results.sort(
            key=lambda r: self.url_filter.score_url(r.url).score, reverse=True
        )

        return new_results

    async def search_with_region(
        self,
        query: str,
        max_results: int = 20,
        region: str = "wt-wt",
    ) -> list[SearchResult]:
        """
        Perform a DuckDuckGo search with a specific region.

        Args:
            query: Search query string
            max_results: Maximum number of results to return
            region: DuckDuckGo region code

        Returns:
            List of SearchResult objects
        """
        await self.rate_limiter.acquire_for_search()

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            self._do_search_with_region,
            query,
            max_results,
            region,
        )

        self.db.add_search_history(query, len(results))
        self._mark_query_used(query)
        return results

    def _do_search_with_region(
        self, query: str, max_results: int, region: str
    ) -> list[SearchResult]:
        """Synchronous search with region (runs in thread pool)."""
        try:
            with DDGS() as ddgs:
                raw_results = list(ddgs.text(
                    query,
                    max_results=max_results,
                    region=region,
                ))

            results = []
            for r in raw_results:
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", r.get("link", "")),
                    body=r.get("body", ""),
                ))

            return results

        except Exception as e:
            print(f"    Search error: {e}")
            return []

    def get_search_history(self, limit: int = 50) -> list[SearchHistory]:
        """Get recent search history from database."""
        return self.db.get_search_history(limit)


async def run_search_test():
    """Test search functionality."""
    searcher = Searcher()

    print("Testing diverse query generation...")
    for round_num in range(1, 6):
        for attempt in range(1, 4):
            query = searcher._generate_diverse_query(round_num, attempt)
            print(f"  Round {round_num}, Attempt {attempt}: {query[:70]}...")

    print("\nTesting single search...")
    results = await searcher.search('"AI chatbot"', max_results=5)

    print(f"\nFound {len(results)} results:")
    for r in results:
        print(f"  - {r.title}")
        print(f"    {r.url}")
        print(f"    {r.body[:100]}...")
        print()


if __name__ == "__main__":
    asyncio.run(run_search_test())
