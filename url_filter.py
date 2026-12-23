"""URL filtering and prioritization for chatbot discovery."""

from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlparse

from config import URL_FILTER_MAX_PER_DOMAIN, URL_FILTER_MIN_SCORE


# Domains to always block (never crawl)
BLOCKED_DOMAINS = {
    # Reference/Dictionary sites
    "dictionary.com",
    "merriam-webster.com",
    "thesaurus.com",
    "wikipedia.org",
    "wikihow.com",
    "britannica.com",
    "oxfordlearnersdictionaries.com",
    "cambridge.org",
    "collinsdictionary.com",
    # News sites
    "cnn.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "wsj.com",
    "reuters.com",
    "theguardian.com",
    "washingtonpost.com",
    "foxnews.com",
    "nbcnews.com",
    "abcnews.go.com",
    "cbsnews.com",
    "usatoday.com",
    "forbes.com",
    "bloomberg.com",
    "businessinsider.com",
    "cnbc.com",
    # Tech news (articles, not products)
    "techcrunch.com",
    "venturebeat.com",
    "wired.com",
    "zdnet.com",
    "cnet.com",
    "theverge.com",
    "engadget.com",
    "arstechnica.com",
    "thenextweb.com",
    "mashable.com",
    "gizmodo.com",
    # Social media
    "linkedin.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "pinterest.com",
    "snapchat.com",
    "threads.net",
    # Forums/Q&A
    "quora.com",
    "stackoverflow.com",
    "stackexchange.com",
    "reddit.com",
    "answers.com",
    # Review/Comparison sites
    "g2.com",
    "capterra.com",
    "softwareadvice.com",
    "producthunt.com",
    "trustpilot.com",
    "glassdoor.com",
    "yelp.com",
    "trustradius.com",
    "getapp.com",
    # Developer platforms (articles, not chatbots)
    "medium.com",
    "dev.to",
    "hackernoon.com",
    "towardsdatascience.com",
    "github.com",
    "gitlab.com",
    "bitbucket.org",
    "sourceforge.net",
    "npmjs.com",
    "pypi.org",
    # Video/Media
    "youtube.com",
    "vimeo.com",
    "dailymotion.com",
    "twitch.tv",
    # Job sites
    "indeed.com",
    "monster.com",
    "ziprecruiter.com",
    "careerbuilder.com",
    "dice.com",
    "hired.com",
    "angel.co",
    "wellfound.com",
    # Academic/Research
    "arxiv.org",
    "scholar.google.com",
    "researchgate.net",
    "academia.edu",
    # E-commerce (unlikely to be chatbots we want)
    "amazon.com",
    "ebay.com",
    "walmart.com",
    "etsy.com",
    "aliexpress.com",
    # App stores
    "apps.apple.com",
    "play.google.com",
    # Other low-value
    "slideshare.net",
    "scribd.com",
    "issuu.com",
    "archive.org",
    "web.archive.org",
}

# High-value TLDs (score boost)
HIGH_VALUE_TLDS = {
    ".ai": 15,
    ".chat": 20,
    ".bot": 20,
    ".app": 10,
    ".io": 5,
    ".dev": 3,
}

# High-value domain keywords (score boost)
DOMAIN_KEYWORDS = {
    "chat": 15,
    "ai": 10,
    "bot": 15,
    "assistant": 12,
    "gpt": 12,
    "llm": 10,
    "copilot": 10,
    "claude": 10,
    "gemini": 8,
    "mistral": 8,
    "openai": 8,
    "anthropic": 8,
}

# Path patterns with positive scores
POSITIVE_PATH_PATTERNS = {
    "/chat": 20,
    "/assistant": 15,
    "/demo": 12,
    "/try": 12,
    "/ai": 10,
    "/bot": 15,
    "/playground": 15,
    "/ask": 12,
    "/talk": 12,
    "/converse": 10,
    "/interact": 8,
    "/agent": 10,
    "/copilot": 12,
}

# Path patterns with negative scores
NEGATIVE_PATH_PATTERNS = {
    "/blog": -20,
    "/news": -20,
    "/article": -20,
    "/articles": -20,
    "/about": -5,
    "/about-us": -5,
    "/careers": -25,
    "/jobs": -25,
    "/job": -25,
    "/privacy": -15,
    "/terms": -15,
    "/legal": -15,
    "/press": -15,
    "/media": -10,
    "/investor": -20,
    "/investors": -20,
    "/support/article": -20,
    "/help/article": -20,
    "/docs": -5,
    "/documentation": -5,
    "/pricing": -3,
    "/contact": -5,
    "/team": -10,
    "/login": -10,
    "/signup": -5,
    "/register": -5,
    "/wiki": -15,
    "/forum": -15,
    "/community": -10,
    "/search": -10,
    "/tag": -15,
    "/tags": -15,
    "/category": -15,
    "/categories": -15,
    "/author": -20,
}


@dataclass
class ScoredURL:
    """A URL with its priority score and metadata."""

    url: str
    score: int
    domain: str
    reasons: list[str] = field(default_factory=list)


class URLFilter:
    """
    Filters and prioritizes URLs for chatbot discovery.

    Maintains session-level state to track per-domain counts.
    """

    def __init__(
        self,
        blocked_domains: set[str] | None = None,
        max_per_domain: int | None = None,
        min_score: int | None = None,
    ):
        self.blocked_domains = blocked_domains or BLOCKED_DOMAINS
        self.max_per_domain = (
            max_per_domain if max_per_domain is not None else URL_FILTER_MAX_PER_DOMAIN
        )
        self.min_score = min_score if min_score is not None else URL_FILTER_MIN_SCORE
        self._domain_counts: dict[str, int] = defaultdict(int)

    def reset_session(self):
        """Reset per-domain counts for a new session."""
        self._domain_counts.clear()

    def extract_domain(self, url: str) -> str:
        """Extract the domain from a URL, removing www prefix."""
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        # Remove www prefix
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc

    def is_blocked(self, url: str) -> bool:
        """Check if URL's domain is in the blocklist."""
        domain = self.extract_domain(url)
        for blocked in self.blocked_domains:
            if domain == blocked or domain.endswith("." + blocked):
                return True
        return False

    def score_url(self, url: str) -> ScoredURL:
        """Calculate a priority score for a URL."""
        score = 50  # Base score
        reasons = []
        domain = self.extract_domain(url)
        parsed = urlparse(url)
        path = parsed.path.lower()

        # TLD scoring
        for tld, points in HIGH_VALUE_TLDS.items():
            if domain.endswith(tld):
                score += points
                reasons.append(f"tld:{tld}=+{points}")
                break

        # Domain keyword scoring
        for keyword, points in DOMAIN_KEYWORDS.items():
            if keyword in domain:
                score += points
                reasons.append(f"domain:{keyword}=+{points}")

        # Positive path scoring
        for pattern, points in POSITIVE_PATH_PATTERNS.items():
            if pattern in path:
                score += points
                reasons.append(f"path:{pattern}=+{points}")

        # Negative path scoring
        for pattern, points in NEGATIVE_PATH_PATTERNS.items():
            if pattern in path:
                score += points  # points are already negative
                reasons.append(f"path:{pattern}={points}")

        return ScoredURL(url=url, score=score, domain=domain, reasons=reasons)

    def filter_and_prioritize(
        self,
        urls: list[str],
        increment_counts: bool = True,
    ) -> list[ScoredURL]:
        """
        Filter and sort URLs by priority score.

        Args:
            urls: List of URLs to process
            increment_counts: Whether to update per-domain counts

        Returns:
            Sorted list of ScoredURL objects (highest priority first)
        """
        results = []

        for url in urls:
            # Skip blocked domains
            if self.is_blocked(url):
                continue

            scored = self.score_url(url)

            # Skip if below minimum score
            if scored.score < self.min_score:
                continue

            # Check per-domain limit
            if self._domain_counts[scored.domain] >= self.max_per_domain:
                continue

            results.append(scored)

            if increment_counts:
                self._domain_counts[scored.domain] += 1

        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)

        return results

    def get_domain_counts(self) -> dict[str, int]:
        """Get current per-domain URL counts."""
        return dict(self._domain_counts)

    def get_stats(self) -> dict:
        """Get filtering statistics."""
        return {
            "domains_seen": len(self._domain_counts),
            "total_urls_accepted": sum(self._domain_counts.values()),
            "domains_at_limit": sum(
                1
                for count in self._domain_counts.values()
                if count >= self.max_per_domain
            ),
        }
