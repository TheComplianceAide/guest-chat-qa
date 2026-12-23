"""Configuration settings for the chatbot finder."""

import random

# User agents for rotation
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
]

# Rate limiting settings
RATE_LIMIT_PER_DOMAIN = 3.0  # seconds between requests to same domain
RATE_LIMIT_GLOBAL_CONCURRENT = 5  # max concurrent requests
RATE_LIMIT_DDG_SEARCH = 5.0  # seconds between DuckDuckGo searches

# Backoff settings for rate limit errors
BACKOFF_INITIAL = 2.0  # seconds
BACKOFF_MULTIPLIER = 2.0
BACKOFF_MAX = 16.0  # seconds

# Crawler settings
PAGE_LOAD_TIMEOUT = 30000  # milliseconds
WAIT_FOR_NETWORK_IDLE = True

# Database
DATABASE_PATH = "chatbots.db"

# URL Filtering settings
URL_FILTER_MAX_PER_DOMAIN = 2  # Max URLs per domain per discovery session
URL_FILTER_MIN_SCORE = 30  # Minimum score for a URL to be processed

# Search queries (DuckDuckGo dorks) - diverse starting queries
SEARCH_QUERIES = [
    # Direct product/demo searches
    '"try our AI" chat -blog -tutorial',
    '"chat with AI" demo -reddit -youtube -medium',
    '"AI assistant" "try it free" -comparison -review',
    'site:*.ai chatbot "start chatting"',
    'site:*.io "AI chat" -github -documentation',

    # Powered-by searches (likely actual products)
    '"powered by GPT-4" chat -article -news',
    '"built with Claude" assistant -tutorial',
    '"uses GPT" chatbot demo',

    # Interactive indicators
    '"ask me anything" AI assistant',
    '"talk to" AI chatbot online',
    '"chat now" artificial intelligence -comparison',

    # Domain-specific (likely products, not articles)
    'site:*.chat AI assistant',
    'site:*.bot "chat with"',
    'site:*.app AI chatbot',
]

# Consumer chatbot seeds (well-known AI chatbots)
CONSUMER_CHATBOT_SEEDS = [
    {"name": "ChatGPT", "url": "https://chat.openai.com", "provider": "openai"},
    {"name": "Claude", "url": "https://claude.ai", "provider": "anthropic"},
    {"name": "Gemini", "url": "https://gemini.google.com", "provider": "google"},
    {"name": "Perplexity", "url": "https://www.perplexity.ai", "provider": "perplexity"},
    {"name": "Poe", "url": "https://poe.com", "provider": "quora"},
    {"name": "Character.AI", "url": "https://character.ai", "provider": "character.ai"},
    {"name": "Pi", "url": "https://pi.ai", "provider": "inflection"},
    {"name": "Mistral Chat", "url": "https://chat.mistral.ai", "provider": "mistral"},
    {"name": "HuggingChat", "url": "https://huggingface.co/chat", "provider": "huggingface"},
    {"name": "You.com", "url": "https://you.com", "provider": "you.com"},
    {"name": "Copilot", "url": "https://copilot.microsoft.com", "provider": "microsoft"},
    {"name": "Meta AI", "url": "https://www.meta.ai", "provider": "meta"},
]


def get_random_user_agent() -> str:
    """Return a random user agent string."""
    return random.choice(USER_AGENTS)
