"""Chatbot detection via HTML/JS signature matching and structural analysis."""

from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from crawler import CrawlResult
from database import Chatbot, Database
from signatures import (
    SignatureMatch,
    DetectionSignals,
    detect_signatures,
    detect_signals,
    calculate_chatbot_score,
    get_chatbot_type,
    get_primary_provider,
    EMBEDDED_WIDGET_SIGNATURES,
)
from config import CONSUMER_CHATBOT_SEEDS


# Minimum confidence threshold for chatbot detection
MIN_CONFIDENCE_THRESHOLD = 0.45

# URLs that are commonly false positives
FALSE_POSITIVE_DOMAINS = {
    "medium.com",
    "dev.to",
    "hackernoon.com",
    "towardsdatascience.com",
    "techcrunch.com",
    "venturebeat.com",
    "theverge.com",
    "wired.com",
    "zdnet.com",
    "cnet.com",
    "producthunt.com",
    "g2.com",
    "capterra.com",
    "softwareadvice.com",
}


@dataclass
class DetectionResult:
    """Result of chatbot detection on a page."""
    url: str
    is_chatbot: bool
    chatbot_type: str  # 'consumer', 'embedded', 'custom', 'unknown'
    provider: Optional[str]
    confidence: float
    matches: list[SignatureMatch]
    signals: Optional[DetectionSignals]
    page_title: Optional[str]
    description: Optional[str]
    metadata: dict


class Detector:
    """Chatbot detection engine with multi-signal analysis."""

    def __init__(self, database: Optional[Database] = None, *, seed: bool = True):
        self.db = database or Database()
        if seed:
            self._seed_consumer_chatbots()

    def _seed_consumer_chatbots(self):
        """Pre-populate database with known consumer chatbots."""
        for seed in CONSUMER_CHATBOT_SEEDS:
            if not self.db.url_exists(seed["url"]):
                chatbot = Chatbot(
                    name=seed["name"],
                    url=seed["url"],
                    type="consumer",
                    provider=seed["provider"],
                    is_accessible=None,
                )
                self.db.add_chatbot(chatbot)

    def _is_false_positive_domain(self, url: str) -> bool:
        """Check if URL is from a known false positive domain."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            # Check exact match or subdomain
            for fp_domain in FALSE_POSITIVE_DOMAINS:
                if domain == fp_domain or domain.endswith("." + fp_domain):
                    return True
            return False
        except Exception:
            return False

    def detect(self, crawl_result: CrawlResult) -> DetectionResult:
        """
        Analyze a crawl result for chatbot signatures using multi-signal analysis.

        Detection uses:
        1. Structural signals (chat input, message containers, send buttons)
        2. JavaScript patterns (streaming, WebSocket, API calls)
        3. Embedded widget detection
        4. API endpoint indicators
        5. Negative signal penalties (blog, article, tutorial detection)

        Args:
            crawl_result: CrawlResult from crawler

        Returns:
            DetectionResult with detection details
        """
        # Check if it's a known consumer chatbot
        consumer_match = self._check_consumer_chatbot(crawl_result.final_url)
        if consumer_match:
            return DetectionResult(
                url=crawl_result.final_url,
                is_chatbot=True,
                chatbot_type="consumer",
                provider=consumer_match["provider"],
                confidence=1.0,
                matches=[],
                signals=None,
                page_title=crawl_result.page_title,
                description=crawl_result.meta_description,
                metadata={"seed_name": consumer_match["name"]},
            )

        # Check for false positive domains
        if self._is_false_positive_domain(crawl_result.final_url):
            return DetectionResult(
                url=crawl_result.final_url,
                is_chatbot=False,
                chatbot_type="none",
                provider=None,
                confidence=0.0,
                matches=[],
                signals=None,
                page_title=crawl_result.page_title,
                description=crawl_result.meta_description,
                metadata={"reason": "false_positive_domain"},
            )

        # Get full content for analysis
        content = crawl_result.full_content

        # Detect structural signals
        signals = detect_signals(content)

        # Run signature detection
        matches = detect_signatures(content)

        # Also check script sources for embedded widgets
        script_matches = self._check_script_sources(crawl_result.scripts)
        matches.extend(script_matches)

        # Update signals if we found a widget in scripts
        if script_matches:
            signals.has_chat_widget = True

        # Calculate confidence score using multi-signal approach
        confidence = calculate_chatbot_score(matches, signals)

        # Determine if it's a chatbot based on confidence threshold
        is_chatbot = confidence >= MIN_CONFIDENCE_THRESHOLD

        # If we have an embedded widget, always mark as chatbot
        if signals.has_chat_widget:
            is_chatbot = True
            confidence = max(confidence, 0.85)

        # Determine type and provider
        chatbot_type = get_chatbot_type(matches) if is_chatbot else "none"
        provider = get_primary_provider(matches) if is_chatbot else None

        return DetectionResult(
            url=crawl_result.final_url,
            is_chatbot=is_chatbot,
            chatbot_type=chatbot_type,
            provider=provider,
            confidence=confidence,
            matches=matches,
            signals=signals,
            page_title=crawl_result.page_title,
            description=crawl_result.meta_description,
            metadata={
                "scripts_count": len(crawl_result.scripts),
                "inline_scripts_count": len(crawl_result.inline_scripts),
                "has_chat_input": signals.has_chat_input,
                "has_message_container": signals.has_message_container,
                "has_send_button": signals.has_send_button,
                "has_streaming_js": signals.has_streaming_js,
                "has_chat_api": signals.has_chat_api,
                "negative_signals": signals.negative_signals,
            },
        )

    def _check_consumer_chatbot(self, url: str) -> Optional[dict]:
        """Check if URL matches a known consumer chatbot."""
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        for seed in CONSUMER_CHATBOT_SEEDS:
            seed_parsed = urlparse(seed["url"])
            seed_domain = seed_parsed.netloc.lower()

            # Match domain (including subdomains)
            if domain == seed_domain or domain.endswith("." + seed_domain):
                return seed

        return None

    def _check_script_sources(self, scripts: list[str]) -> list[SignatureMatch]:
        """Check script URLs for chatbot signatures."""
        matches = []

        # Build pattern map from signatures
        script_patterns = {}
        for provider, data in EMBEDDED_WIDGET_SIGNATURES.items():
            # Extract URL-like patterns
            patterns = []
            for p in data["patterns"]:
                # Convert regex to simple substring for URL matching
                # Extract the domain/path part
                clean = p.replace(r"\.", ".").replace(r"\/", "/")
                clean = clean.replace("\\", "").replace("*", "")
                if "." in clean and len(clean) > 5:
                    patterns.append(clean.lower())
            if patterns:
                script_patterns[provider] = patterns

        for script_url in scripts:
            script_lower = script_url.lower()
            for provider, patterns in script_patterns.items():
                for pattern in patterns:
                    if pattern in script_lower:
                        matches.append(SignatureMatch(
                            provider=provider,
                            pattern=f"script:{pattern}",
                            confidence=0.95,
                            signal_type="embedded",
                            context=script_url[:200],
                        ))
                        break

        return matches

    def save_detection(self, detection: DetectionResult, *, name: Optional[str] = None) -> int:
        """Save detection result to database."""
        chatbot = Chatbot(
            name=name,
            url=detection.url,
            type=detection.chatbot_type,
            provider=detection.provider,
            detected_patterns=[
                {
                    "provider": m.provider,
                    "pattern": m.pattern,
                    "confidence": m.confidence,
                    "signal_type": m.signal_type,
                }
                for m in detection.matches
            ],
            page_title=detection.page_title,
            description=detection.description,
            is_accessible=None,
            metadata=detection.metadata,
        )
        return self.db.add_chatbot(chatbot)

    def get_stats(self) -> dict:
        """Get detection statistics from database."""
        return self.db.get_stats()


def analyze_url_quick(url: str, html_content: str) -> DetectionResult:
    """
    Quick analysis without full crawling.

    Useful for analyzing content that's already been fetched.
    """
    from crawler import CrawlResult

    # Create a minimal CrawlResult
    crawl_result = CrawlResult(
        url=url,
        final_url=url,
        status_code=200,
        html_content=html_content,
        page_title="",
        meta_description=None,
        scripts=[],
        inline_scripts=[html_content],
    )

    detector = Detector()
    return detector.detect(crawl_result)


async def run_detector_test():
    """Test detector functionality."""
    from crawler import Crawler

    test_urls = [
        "https://chat.openai.com",
        "https://claude.ai",
    ]

    detector = Detector()

    async with Crawler() as crawler:
        for url in test_urls:
            print(f"\nAnalyzing: {url}")
            crawl_result = await crawler.crawl(url)

            if crawl_result.error:
                print(f"  Crawl error: {crawl_result.error}")
                continue

            detection = detector.detect(crawl_result)

            print(f"  Is chatbot: {detection.is_chatbot}")
            print(f"  Type: {detection.chatbot_type}")
            print(f"  Provider: {detection.provider}")
            print(f"  Confidence: {detection.confidence:.2f}")
            print(f"  Matches: {len(detection.matches)}")

            if detection.signals:
                print(f"  Signals:")
                print(f"    - Chat input: {detection.signals.has_chat_input}")
                print(f"    - Message container: {detection.signals.has_message_container}")
                print(f"    - Chat widget: {detection.signals.has_chat_widget}")
                print(f"    - Streaming JS: {detection.signals.has_streaming_js}")
                print(f"    - Negative signals: {detection.signals.negative_signals}")

            for match in detection.matches[:5]:
                print(f"    - {match.provider}: {match.pattern[:50]} "
                      f"(conf: {match.confidence:.2f}, type: {match.signal_type})")


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_detector_test())
