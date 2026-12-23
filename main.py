#!/usr/bin/env python3
"""CLI entry point for the Guest Chat QA."""

import argparse
import asyncio
import signal
import sys
from pathlib import Path

from config import CONSUMER_CHATBOT_SEEDS
from crawler import Crawler
from database import Database, Chatbot
from detector import Detector
from searcher import Searcher


# Global flag for graceful shutdown
_shutdown_requested = False


def request_shutdown(signum, frame):
    """Signal handler for graceful shutdown."""
    global _shutdown_requested
    if _shutdown_requested:
        print("\n\nForce quit requested. Exiting immediately...")
        sys.exit(1)
    _shutdown_requested = True
    print("\n\nShutdown requested. Finishing current operation and saving...")
    print("(Press Ctrl+C again to force quit)")


def is_shutdown_requested():
    """Check if shutdown was requested."""
    return _shutdown_requested


async def cmd_discover(args):
    """Run full chatbot discovery with continuous search until target is reached."""
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)

    db = Database()
    searcher = Searcher(db)
    detector = Detector(db)

    target_new_chatbots = args.max_results
    chatbots_found = 0
    urls_processed = 0
    round_num = 0
    consecutive_empty_rounds = 0
    max_empty_rounds = 5  # Stop after this many consecutive empty rounds

    print("=" * 60)
    print("Guest Chat QA - Continuous Discovery Mode")
    print("=" * 60)

    # Show existing database state
    existing_chatbots = db.get_chatbot_count()
    scanned_urls = db.get_scanned_url_count()
    print(f"\nExisting database: {existing_chatbots} chatbots found, {scanned_urls} URLs scanned")
    print(f"Target: Find {target_new_chatbots} NEW chatbots this session")
    print("Press Ctrl+C to stop gracefully (all data will be saved)")

    async with Crawler(headless=not args.visible) as crawler:
        # Main discovery loop
        while chatbots_found < target_new_chatbots and not is_shutdown_requested():
            round_num += 1
            print(f"\n{'=' * 60}")
            print(f"Round {round_num} | Found: {chatbots_found}/{target_new_chatbots} | Processed: {urls_processed}")
            print("=" * 60)

            # Search for new URLs
            print(f"\n[Searching] Looking for new chatbot URLs...")
            search_results = await searcher.search_for_chatbots_continuous(
                max_new_urls=min(20, target_new_chatbots - chatbots_found + 10),
                round_num=round_num,
            )

            if not search_results:
                consecutive_empty_rounds += 1
                print(f"No new URLs found in this round ({consecutive_empty_rounds}/{max_empty_rounds}). Trying different queries...")
                if consecutive_empty_rounds >= max_empty_rounds:
                    print("\nExhausted search variations. Stopping.")
                    break
                continue

            # Reset empty round counter on successful search
            consecutive_empty_rounds = 0
            print(f"Found {len(search_results)} new URLs to analyze")

            # Process each URL
            for result in search_results:
                if is_shutdown_requested():
                    break

                if chatbots_found >= target_new_chatbots:
                    break

                urls_processed += 1
                print(f"\n  [{urls_processed}] {result.url}")

                # Check if already in database (double-check)
                if db.url_exists(result.url):
                    print(f"    - Already in database, skipping")
                    continue

                # Crawl the page
                crawl_result = await crawler.crawl(
                    result.url,
                    respect_robots=args.respect_robots,
                )

                if crawl_result.error:
                    print(f"    Error: {crawl_result.error}")
                    db.add_scanned_url(result.url, 'error', crawl_result.error)
                    continue

                # Detect chatbot
                detection = detector.detect(crawl_result)

                if detection.is_chatbot:
                    chatbots_found += 1
                    detector.save_detection(detection)
                    print(f"    ✓ Chatbot #{chatbots_found}: {detection.chatbot_type} "
                          f"({detection.provider or 'unknown provider'}) "
                          f"[conf: {detection.confidence:.0%}]")
                else:
                    reason = ""
                    if detection.signals and detection.signals.negative_signals:
                        reason = f" (detected: {', '.join(detection.signals.negative_signals[:2])})"
                    print(f"    - No chatbot detected{reason} [conf: {detection.confidence:.0%}]")
                    db.add_scanned_url(crawl_result.final_url, 'none')

    # Summary
    print(f"\n{'=' * 60}")
    if is_shutdown_requested():
        print("Discovery stopped by user.")
    else:
        print("Discovery complete!")
    print("=" * 60)
    print(f"\n  New chatbots found this session: {chatbots_found}")
    print(f"  Total URLs processed: {urls_processed}")
    print_stats(db)


async def cmd_search(args):
    """Search only mode (no crawling)."""
    db = Database()
    searcher = Searcher(db)

    print("=" * 60)
    print("Guest Chat QA - Search Mode")
    print("=" * 60)

    query = args.query
    max_results = args.max_results

    print(f"\nSearching: {query}")
    results = await searcher.search(query, max_results)

    print(f"\nFound {len(results)} results:\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result.title}")
        print(f"   {result.url}")
        print(f"   {result.body[:150]}...")
        print()


async def cmd_check(args):
    """Check a specific URL for chatbot presence."""
    db = Database()
    detector = Detector(db)

    print("=" * 60)
    print("Guest Chat QA - URL Check")
    print("=" * 60)

    url = args.url
    print(f"\nChecking: {url}")

    async with Crawler(headless=not args.visible) as crawler:
        crawl_result = await crawler.crawl(url)

        if crawl_result.error:
            print(f"\n✗ Error: {crawl_result.error}")
            return

        print(f"\nPage loaded successfully:")
        print(f"  Title: {crawl_result.page_title}")
        print(f"  Final URL: {crawl_result.final_url}")
        print(f"  Status: {crawl_result.status_code}")
        print(f"  Scripts: {len(crawl_result.scripts)}")

        detection = detector.detect(crawl_result)

        print(f"\nDetection results:")
        print(f"  Is chatbot: {'Yes' if detection.is_chatbot else 'No'}")
        print(f"  Type: {detection.chatbot_type}")
        print(f"  Provider: {detection.provider or 'N/A'}")
        print(f"  Confidence: {detection.confidence:.0%}")

        if detection.signals:
            print(f"\nStructural signals:")
            print(f"  Chat input: {'✓' if detection.signals.has_chat_input else '✗'}")
            print(f"  Message container: {'✓' if detection.signals.has_message_container else '✗'}")
            print(f"  Send button: {'✓' if detection.signals.has_send_button else '✗'}")
            print(f"  Chat widget: {'✓' if detection.signals.has_chat_widget else '✗'}")
            print(f"  Streaming JS: {'✓' if detection.signals.has_streaming_js else '✗'}")
            print(f"  Chat API: {'✓' if detection.signals.has_chat_api else '✗'}")
            print(f"  LLM reference: {'✓' if detection.signals.has_llm_reference else '✗'}")
            if detection.signals.negative_signals:
                print(f"  Negative signals: {', '.join(detection.signals.negative_signals)}")

        if detection.matches:
            print(f"\nMatched signatures ({len(detection.matches)}):")
            for match in detection.matches:
                print(f"  - [{match.signal_type}] {match.provider}: {match.pattern[:60]}")

        # Save to database
        if detection.is_chatbot or args.save:
            detector.save_detection(detection)
            print(f"\n✓ Saved to database")


def cmd_export(args):
    """Export chatbots to JSON."""
    db = Database()

    output_path = args.output
    print(f"Exporting to: {output_path}")

    count = db.export_to_json(output_path)
    print(f"✓ Exported {count} chatbots")


def cmd_stats(args):
    """Show database statistics."""
    db = Database()
    print_stats(db)


def cmd_list(args):
    """List chatbots in database."""
    db = Database()

    chatbots = db.get_all_chatbots(
        type_filter=args.type,
        accessible_only=args.accessible,
    )

    print("=" * 60)
    print(f"Chatbots ({len(chatbots)} total)")
    print("=" * 60)

    for bot in chatbots[:args.limit]:
        print(f"\n{bot.name or 'Unnamed'}")
        print(f"  URL: {bot.url}")
        print(f"  Type: {bot.type}")
        print(f"  Provider: {bot.provider or 'N/A'}")
        print(f"  Guest reply: {bot.guest_status}")
        if bot.page_title:
            print(f"  Title: {bot.page_title[:60]}")

    if len(chatbots) > args.limit:
        print(f"\n... and {len(chatbots) - args.limit} more")


def print_stats(db: Database):
    """Print database statistics."""
    stats = db.get_stats()

    print("\n" + "=" * 40)
    print("Database Statistics")
    print("=" * 40)
    print(f"Chatbots found: {stats['total_chatbots']}")
    print(f"  Verified guest replies: {stats['accessible_count']}")
    print(f"URLs scanned (no chatbot): {stats['total_scanned_urls']}")
    if stats['scanned_by_type']:
        for t, count in stats['scanned_by_type'].items():
            label = "errors" if t == "error" else "no chatbot"
            print(f"  {label}: {count}")
    print(f"Total searches: {stats['total_searches']}")

    if stats['by_type']:
        print("\nChatbots by type:")
        for t, count in stats['by_type'].items():
            print(f"  {t}: {count}")

    if stats['by_provider']:
        print("\nTop providers:")
        for p, count in list(stats['by_provider'].items())[:5]:
            print(f"  {p}: {count}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Guest Chat QA - Test signed-out chat and review reply evidence"
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    qa = subparsers.add_parser("verify-local", help="Test the bundled signed-out support chat in Chromium")
    qa.add_argument("--model", type=Path, required=True, help="Local Qwen2.5 0.5B Instruct Q4_K_M GGUF")
    qa.add_argument("--out", type=Path, default=Path("guest-runs"), help="Parent directory for new runs")
    qa.add_argument("--record", action="store_true", help="Record the browser and slow typing for playback")
    qa.add_argument("--visible", action="store_true", help="Show the local browser during the test")

    sample = subparsers.add_parser(
        "compare-ten", help="Run the fixed ten-product guest UI comparison (live, sends one question where available)"
    )
    sample.add_argument("--out", type=Path, default=Path("guest-runs") / "comparison",
                        help="New evidence directory. Existing results are never overwritten.")
    sample.add_argument("--visible", action="store_true",
                        help="Use the regular Chromium window for the guest UI comparison")

    serve = subparsers.add_parser(
        "serve", help="Run the live off-the-land LLM chat UI on this machine"
    )
    serve.add_argument("--port", type=int, default=8618, help="Port (default: 8618)")

    # discover command
    discover_parser = subparsers.add_parser(
        "discover", help="Run continuous chatbot discovery"
    )
    discover_parser.add_argument(
        "--max-results", type=int, default=50,
        help="Target number of NEW chatbots to find (default: 50). "
             "Discovery continues until this many new chatbots are found or Ctrl+C is pressed."
    )
    discover_parser.add_argument(
        "--respect-robots", action="store_true",
        help="Check robots.txt before crawling"
    )
    discover_parser.add_argument(
        "--visible", action="store_true",
        help="Show browser window (not headless)"
    )

    # search command
    search_parser = subparsers.add_parser(
        "search", help="Search only (no crawling)"
    )
    search_parser.add_argument(
        "--query", "-q", required=True,
        help="Search query"
    )
    search_parser.add_argument(
        "--max-results", type=int, default=20,
        help="Max results (default: 20)"
    )

    # check command
    check_parser = subparsers.add_parser(
        "check", help="Check a specific URL"
    )
    check_parser.add_argument(
        "url", help="URL to check"
    )
    check_parser.add_argument(
        "--save", action="store_true",
        help="Save to database even if not a chatbot"
    )
    check_parser.add_argument(
        "--visible", action="store_true",
        help="Show browser window (not headless)"
    )

    # export command
    export_parser = subparsers.add_parser(
        "export", help="Export to JSON"
    )
    export_parser.add_argument(
        "--output", "-o", default="chatbots.json",
        help="Output file path (default: chatbots.json)"
    )

    # stats command
    subparsers.add_parser("stats", help="Show database statistics")

    # list command
    list_parser = subparsers.add_parser(
        "list", help="List chatbots in database"
    )
    list_parser.add_argument(
        "--type", choices=["consumer", "embedded", "custom"],
        help="Filter by type"
    )
    list_parser.add_argument(
        "--accessible", action="store_true",
        help="Only show chats with a verified guest reply"
    )
    list_parser.add_argument(
        "--limit", type=int, default=20,
        help="Max entries to show (default: 20)"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Run the appropriate command
    if args.command == "verify-local":
        from guest_qa.run import command
        sys.exit(asyncio.run(command(args)))
    elif args.command == "compare-ten":
        from guest_qa.sample import command
        sys.exit(asyncio.run(command(args)))
    elif args.command == "serve":
        import uvicorn
        from llm_live.server import app
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
    elif args.command == "discover":
        asyncio.run(cmd_discover(args))
    elif args.command == "search":
        asyncio.run(cmd_search(args))
    elif args.command == "check":
        asyncio.run(cmd_check(args))
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "list":
        cmd_list(args)


if __name__ == "__main__":
    main()
