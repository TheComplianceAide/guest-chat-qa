"""Chatbot detection signatures and patterns.

This module provides comprehensive fingerprinting for detecting actual AI chatbots
versus pages that merely mention AI. Detection uses multiple signal types:

1. Interactive UI Elements - Required structural elements for a chat interface
2. Chat JavaScript Patterns - JS code patterns unique to chat implementations
3. Embedded Widget Signatures - Known third-party chat widget scripts
4. API Endpoint Patterns - Backend chat API indicators
5. Negative Signals - Patterns indicating non-chatbot pages (blogs, articles)
"""

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SignatureMatch:
    """Represents a matched signature."""
    provider: str
    pattern: str
    confidence: float  # 0.0 to 1.0
    signal_type: str = "unknown"  # ui, js, embedded, api, content
    context: Optional[str] = None


@dataclass
class DetectionSignals:
    """Aggregated detection signals for scoring."""
    has_chat_input: bool = False
    has_message_container: bool = False
    has_send_button: bool = False
    has_chat_widget: bool = False
    has_streaming_js: bool = False
    has_chat_api: bool = False
    has_llm_reference: bool = False
    negative_signals: list[str] = field(default_factory=list)


# =============================================================================
# INTERACTIVE UI SIGNATURES (Strong signals - actual chat interface elements)
# =============================================================================

INTERACTIVE_UI_SIGNATURES = {
    "chat_input": {
        "patterns": [
            # Text input specifically for chat/messages
            r'<input[^>]*(?:placeholder|aria-label)="[^"]*(?:message|chat|ask|type here|send a message)[^"]*"[^>]*>',
            r'<textarea[^>]*(?:placeholder|aria-label)="[^"]*(?:message|chat|ask|type your|send)[^"]*"[^>]*>',
            r'<input[^>]*id="[^"]*(?:chat[-_]?input|message[-_]?input|user[-_]?input|prompt[-_]?input)[^"]*"',
            r'<textarea[^>]*id="[^"]*(?:chat|message|prompt|user)[-_]?(?:input|text|box)[^"]*"',
            # React/Vue style
            r'data-testid="[^"]*(?:chat|message|prompt)[-_]?input[^"]*"',
            r'class="[^"]*(?:chat|message|prompt)[-_]input[^"]*"',
        ],
        "confidence": 0.7,
        "signal_type": "ui",
        "required": True,  # This is a strong positive signal
    },
    "message_display": {
        "patterns": [
            # Message containers/lists
            r'class="[^"]*(?:message[-_]?list|chat[-_]?messages|conversation[-_]?container)[^"]*"',
            r'class="[^"]*(?:assistant[-_]?message|bot[-_]?message|ai[-_]?response)[^"]*"',
            r'class="[^"]*(?:user[-_]?message|human[-_]?message)[^"]*"',
            r'role="(?:log|feed)"[^>]*(?:chat|message|conversation)',
            r'data-testid="[^"]*(?:message|chat)[-_]?(?:list|container|area)[^"]*"',
            # Common chat UI patterns
            r'<div[^>]*class="[^"]*(?:messages|chat-log|conversation)[^"]*"[^>]*>',
        ],
        "confidence": 0.6,
        "signal_type": "ui",
    },
    "send_button": {
        "patterns": [
            r'<button[^>]*(?:aria-label|title)="[^"]*(?:send|submit|chat)[^"]*"',
            r'<button[^>]*class="[^"]*send[-_]?(?:button|btn|message)[^"]*"',
            r'<button[^>]*id="[^"]*send[-_]?(?:button|btn|message)[^"]*"',
            r'type="submit"[^>]*(?:chat|message|send)',
        ],
        "confidence": 0.5,
        "signal_type": "ui",
    },
    "chat_container": {
        "patterns": [
            r'id="[^"]*(?:chat[-_]?(?:container|widget|box|window|interface)|chatbot)[^"]*"',
            r'class="[^"]*(?:chat[-_]?(?:container|widget|box|window|interface)|chatbot[-_]?ui)[^"]*"',
            r'data-chat-widget',
            r'<chat-widget',
            r'<chat-interface',
            r'<ai-chat',
        ],
        "confidence": 0.5,
        "signal_type": "ui",
    },
}


# =============================================================================
# CHAT JAVASCRIPT PATTERNS (Code patterns indicating chat functionality)
# =============================================================================

CHAT_JS_SIGNATURES = {
    "streaming_response": {
        "patterns": [
            # Server-sent events / streaming
            r'EventSource\s*\([^)]*(?:chat|stream|completions)',
            r'text/event-stream',
            r'onmessage.*(?:chunk|delta|stream)',
            r'ReadableStream.*(?:chat|response)',
            # Streaming text display
            r'(?:typewriter|typing)(?:Effect|Animation)',
            r'streamText|textStream|streamResponse',
        ],
        "confidence": 0.75,
        "signal_type": "js",
    },
    "chat_websocket": {
        "patterns": [
            r'WebSocket\s*\([^)]*(?:chat|message|ws)',
            r'socket\.(?:on|emit)\s*\([^)]*["\'](?:message|chat|response)',
            r'io\s*\([^)]*\).*(?:chat|message)',
        ],
        "confidence": 0.7,
        "signal_type": "js",
    },
    "chat_api_call": {
        "patterns": [
            r'fetch\s*\([^)]*["\'](?:[^"\']*)?/(?:api/)?(?:chat|completions|generate|ask|query)["\']',
            r'axios\.[a-z]+\s*\([^)]*["\'](?:[^"\']*)?/(?:api/)?(?:chat|message|ask)["\']',
            r'\.post\s*\([^)]*["\'][^"\']*(?:chat|completions|generate)["\']',
        ],
        "confidence": 0.7,
        "signal_type": "js",
    },
    "message_state": {
        "patterns": [
            # React/Vue state patterns for chat
            r'useState.*(?:messages|conversation|chatHistory)',
            r'setMessages|addMessage|appendMessage',
            r'messages\s*:\s*\[\]|chatHistory\s*:\s*\[\]',
            r'(?:push|concat)\s*\(\s*\{[^}]*role\s*:\s*["\'](?:user|assistant|system)',
        ],
        "confidence": 0.65,
        "signal_type": "js",
    },
    "llm_sdk": {
        "patterns": [
            # LLM client libraries
            r'OpenAI\s*\(',
            r'Anthropic\s*\(',
            r'import.*(?:openai|anthropic|cohere)',
            r'from\s+["\'](?:openai|anthropic|langchain|llama)',
            r'createCompletion|createChatCompletion',
            r'chat\.completions\.create',
        ],
        "confidence": 0.8,
        "signal_type": "js",
    },
}


# =============================================================================
# EMBEDDED WIDGET SIGNATURES (Third-party chat widgets)
# =============================================================================

EMBEDDED_WIDGET_SIGNATURES = {
    "intercom": {
        "patterns": [
            r"window\.Intercom\s*\(",
            r"intercomSettings",
            r"widget\.intercom\.io",
            r"api\.intercom\.io",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "drift": {
        "patterns": [
            r"drift\.load\s*\(",
            r"js\.driftt\.com",
            r"drift\s*\(\s*['\"]",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "zendesk": {
        "patterns": [
            r"zE\s*\(\s*['\"]webWidget",
            r"static\.zdassets\.com",
            r"zendesk\.com/embeddable",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "crisp": {
        "patterns": [
            r"\$crisp\s*=",
            r"CRISP_WEBSITE_ID",
            r"client\.crisp\.chat",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "tidio": {
        "patterns": [
            r"tidioChatCode",
            r"code\.tidio\.co",
            r"tidio\.chat",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "hubspot_chat": {
        "patterns": [
            r"HubSpotConversations\.widget",
            r"js\.hs-scripts\.com",
        ],
        "confidence": 0.85,
        "signal_type": "embedded",
    },
    "freshchat": {
        "patterns": [
            r"fcWidget\.init",
            r"wchat\.freshchat\.com",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "tawk": {
        "patterns": [
            r"Tawk_API\s*=",
            r"embed\.tawk\.to",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "livechat": {
        "patterns": [
            r"__lc\s*=\s*\{",
            r"cdn\.livechatinc\.com",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "botpress": {
        "patterns": [
            r"cdn\.botpress\.cloud",
            r"botpress\.cloud/webchat",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "voiceflow": {
        "patterns": [
            r"cdn\.voiceflow\.com",
            r"voiceflow-widget",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "chatbase": {
        "patterns": [
            r"chatbase\.co/embed",
            r"chatbase\.co/chatbot",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "ada": {
        "patterns": [
            r"ada\.support",
            r"ada-embed",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "kommunicate": {
        "patterns": [
            r"widget\.kommunicate\.io",
            r"Kommunicate\s*\.",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
    "customgpt": {
        "patterns": [
            r"customgpt\.ai/embed",
            r"customgpt-widget",
        ],
        "confidence": 0.9,
        "signal_type": "embedded",
    },
}


# =============================================================================
# AI PROVIDER SIGNATURES (Only match in context of actual chat functionality)
# =============================================================================

AI_PROVIDER_SIGNATURES = {
    "openai_api": {
        "patterns": [
            r"api\.openai\.com",
            r"sk-[a-zA-Z0-9]{32,}",  # OpenAI API key pattern (shouldn't be exposed, but indicates integration)
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "anthropic_api": {
        "patterns": [
            r"api\.anthropic\.com",
            r"anthropic-version",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "azure_openai": {
        "patterns": [
            r"openai\.azure\.com",
            r"azure.*openai",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "google_ai": {
        "patterns": [
            r"generativelanguage\.googleapis\.com",
            r"aiplatform\.googleapis\.com",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "huggingface_inference": {
        "patterns": [
            r"api-inference\.huggingface\.co",
            r"inference\.huggingface\.co",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "replicate_api": {
        "patterns": [
            r"api\.replicate\.com",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
    "together_api": {
        "patterns": [
            r"api\.together\.xyz",
        ],
        "confidence": 0.85,
        "signal_type": "api",
    },
}


# =============================================================================
# CONTENT INDICATORS (Lower confidence - need corroboration)
# =============================================================================

CONTENT_INDICATORS = {
    "powered_by_llm": {
        "patterns": [
            r"powered\s+by\s+(?:GPT|Claude|Gemini|Llama|Mistral)",
            r"built\s+(?:with|on)\s+(?:GPT|Claude|OpenAI|Anthropic)",
            r"using\s+(?:GPT-?4|Claude|Gemini)",
        ],
        "confidence": 0.4,  # Low - could be marketing copy
        "signal_type": "content",
    },
    "ai_chat_indicator": {
        "patterns": [
            r"chat\s+with\s+(?:our\s+)?AI",
            r"AI\s+(?:powered\s+)?(?:assistant|chatbot|helper)",
            r"talk\s+to\s+(?:our\s+)?AI",
            r"ask\s+(?:our\s+)?AI",
        ],
        "confidence": 0.35,  # Low - could be marketing
        "signal_type": "content",
    },
}


# =============================================================================
# NEGATIVE SIGNALS (Indicates NOT a chatbot - reduce confidence)
# =============================================================================

NEGATIVE_PATTERNS = {
    "blog_article": {
        "patterns": [
            r'<article[^>]*class="[^"]*(?:post|blog|article|entry)[^"]*"',
            r'class="[^"]*(?:blog[-_]?post|article[-_]?content|post[-_]?body)[^"]*"',
            r'<meta[^>]*property="og:type"[^>]*content="article"',
            r'<time[^>]*datetime=',  # Publication date (common in articles)
            r'class="[^"]*(?:author[-_]?bio|byline|author[-_]?info)[^"]*"',
        ],
        "weight": -0.4,
    },
    "news_site": {
        "patterns": [
            r'class="[^"]*(?:news[-_]?article|headline|breaking[-_]?news)[^"]*"',
            r'<meta[^>]*name="(?:news_keywords|article:section)"',
        ],
        "weight": -0.4,
    },
    "documentation": {
        "patterns": [
            r'class="[^"]*(?:docs?[-_]?content|api[-_]?docs?|documentation)[^"]*"',
            r'<code[^>]*>.*(?:import|from|class|def|function).*</code>',
            r'```(?:python|javascript|typescript|bash)',
        ],
        "weight": -0.3,
    },
    "product_listing": {
        "patterns": [
            r'class="[^"]*(?:product[-_]?card|product[-_]?grid|shop[-_]?item)[^"]*"',
            r'(?:add[-_]?to[-_]?cart|buy[-_]?now)[-_]?(?:btn|button)',
        ],
        "weight": -0.3,
    },
    "forum_discussion": {
        "patterns": [
            r'class="[^"]*(?:forum[-_]?post|thread[-_]?reply|comment[-_]?section)[^"]*"',
            r'<meta[^>]*property="og:type"[^>]*content="(?:forum|discussion)"',
        ],
        "weight": -0.3,
    },
    "review_comparison": {
        "patterns": [
            r"(?:top|best)\s+\d+\s+(?:AI\s+)?chatbots?",
            r"chatbot\s+(?:review|comparison|alternatives)",
            r"(?:vs|versus|compared\s+to)",
        ],
        "weight": -0.4,
    },
    "tutorial_guide": {
        "patterns": [
            r"how\s+to\s+(?:build|create|make)\s+(?:a\s+)?(?:AI\s+)?chatbot",
            r"(?:step[-\s]?by[-\s]?step|tutorial|guide)\s+.*chatbot",
            r"(?:building|creating)\s+(?:your\s+)?(?:own\s+)?(?:AI\s+)?chatbot",
        ],
        "weight": -0.5,
    },
}


# Compile all patterns for performance
def compile_patterns():
    """Compile all regex patterns for performance."""
    compiled = {}

    all_positive = {
        **INTERACTIVE_UI_SIGNATURES,
        **CHAT_JS_SIGNATURES,
        **EMBEDDED_WIDGET_SIGNATURES,
        **AI_PROVIDER_SIGNATURES,
        **CONTENT_INDICATORS,
    }

    for provider, data in all_positive.items():
        compiled[provider] = {
            "patterns": [re.compile(p, re.IGNORECASE) for p in data["patterns"]],
            "confidence": data["confidence"],
            "signal_type": data["signal_type"],
        }

    return compiled


def compile_negative_patterns():
    """Compile negative signal patterns."""
    compiled = {}
    for name, data in NEGATIVE_PATTERNS.items():
        compiled[name] = {
            "patterns": [re.compile(p, re.IGNORECASE) for p in data["patterns"]],
            "weight": data["weight"],
        }
    return compiled


COMPILED_SIGNATURES = compile_patterns()
COMPILED_NEGATIVE = compile_negative_patterns()


def detect_signals(content: str) -> DetectionSignals:
    """
    Detect structural signals in page content.

    Returns a DetectionSignals object with boolean flags for key indicators.
    """
    signals = DetectionSignals()
    content_lower = content.lower()

    # Check for interactive UI elements
    for pattern in INTERACTIVE_UI_SIGNATURES["chat_input"]["patterns"]:
        if re.search(pattern, content, re.IGNORECASE):
            signals.has_chat_input = True
            break

    for pattern in INTERACTIVE_UI_SIGNATURES["message_display"]["patterns"]:
        if re.search(pattern, content, re.IGNORECASE):
            signals.has_message_container = True
            break

    for pattern in INTERACTIVE_UI_SIGNATURES["send_button"]["patterns"]:
        if re.search(pattern, content, re.IGNORECASE):
            signals.has_send_button = True
            break

    # Check for embedded widgets
    for provider, data in EMBEDDED_WIDGET_SIGNATURES.items():
        for pattern in data["patterns"]:
            if re.search(pattern, content, re.IGNORECASE):
                signals.has_chat_widget = True
                break
        if signals.has_chat_widget:
            break

    # Check for streaming JS
    for pattern in CHAT_JS_SIGNATURES["streaming_response"]["patterns"]:
        if re.search(pattern, content, re.IGNORECASE):
            signals.has_streaming_js = True
            break

    # Check for chat API calls
    for pattern in CHAT_JS_SIGNATURES["chat_api_call"]["patterns"]:
        if re.search(pattern, content, re.IGNORECASE):
            signals.has_chat_api = True
            break

    # Check for LLM references (but only in code/config context)
    for provider, data in AI_PROVIDER_SIGNATURES.items():
        for pattern in data["patterns"]:
            if re.search(pattern, content, re.IGNORECASE):
                signals.has_llm_reference = True
                break
        if signals.has_llm_reference:
            break

    # Detect negative signals
    for name, data in COMPILED_NEGATIVE.items():
        for pattern in data["patterns"]:
            if pattern.search(content):
                signals.negative_signals.append(name)
                break

    return signals


def detect_signatures(content: str) -> list[SignatureMatch]:
    """
    Detect chatbot signatures in page content.

    Args:
        content: HTML/JS content to analyze

    Returns:
        List of SignatureMatch objects for detected patterns
    """
    matches = []

    for provider, data in COMPILED_SIGNATURES.items():
        for pattern in data["patterns"]:
            match = pattern.search(content)
            if match:
                # Extract context around match
                start = max(0, match.start() - 50)
                end = min(len(content), match.end() + 50)
                context = content[start:end].strip()

                matches.append(SignatureMatch(
                    provider=provider,
                    pattern=pattern.pattern,
                    confidence=data["confidence"],
                    signal_type=data["signal_type"],
                    context=context[:200],
                ))
                break  # Only count each provider once

    return matches


def calculate_chatbot_score(matches: list[SignatureMatch], signals: DetectionSignals) -> float:
    """
    Calculate overall chatbot confidence score using signals and matches.

    The scoring prioritizes structural signals (UI elements, widgets) over
    content mentions, and applies penalties for negative signals.
    """
    score = 0.0

    # Strong positive signals
    if signals.has_chat_widget:
        score += 0.85  # Embedded widget is very strong signal
    if signals.has_chat_input and signals.has_message_container:
        score += 0.7  # Both input and message display
    elif signals.has_chat_input:
        score += 0.4  # Input alone
    elif signals.has_message_container:
        score += 0.3  # Message display alone

    if signals.has_streaming_js:
        score += 0.3
    if signals.has_chat_api:
        score += 0.25
    if signals.has_llm_reference:
        score += 0.2

    # Add contribution from individual matches (diminishing returns)
    match_contrib = 0.0
    for match in matches:
        if match.signal_type in ("embedded", "api"):
            match_contrib += match.confidence * 0.3
        elif match.signal_type in ("ui", "js"):
            match_contrib += match.confidence * 0.2
        else:
            match_contrib += match.confidence * 0.1
    score += min(match_contrib, 0.4)  # Cap contribution from matches

    # Apply negative signal penalties
    for neg_signal in signals.negative_signals:
        weight = NEGATIVE_PATTERNS.get(neg_signal, {}).get("weight", -0.2)
        score += weight

    return max(0.0, min(1.0, score))


def get_chatbot_type(matches: list[SignatureMatch]) -> str:
    """
    Determine the overall chatbot type from matches.

    Returns: 'consumer', 'embedded', 'custom', or 'unknown'
    """
    if not matches:
        return "unknown"

    # Check for embedded widgets first
    embedded_match = next(
        (m for m in matches if m.signal_type == "embedded"),
        None
    )
    if embedded_match:
        return "embedded"

    # Check for API integrations (custom implementations)
    api_match = next(
        (m for m in matches if m.signal_type == "api"),
        None
    )
    if api_match:
        return "custom"

    # Check for JS chat implementations
    js_match = next(
        (m for m in matches if m.signal_type == "js"),
        None
    )
    if js_match:
        return "custom"

    # Default based on highest confidence
    best_match = max(matches, key=lambda m: m.confidence)
    if best_match.signal_type in ("ui", "content"):
        return "custom"

    return "unknown"


def get_primary_provider(matches: list[SignatureMatch]) -> Optional[str]:
    """Get the primary provider from matches based on confidence and type."""
    if not matches:
        return None

    # Prioritize embedded widgets and API providers
    priority_matches = [
        m for m in matches
        if m.signal_type in ("embedded", "api")
    ]
    if priority_matches:
        return max(priority_matches, key=lambda m: m.confidence).provider

    # Fall back to highest confidence match
    high_confidence = [m for m in matches if m.confidence >= 0.5]
    if high_confidence:
        return max(high_confidence, key=lambda m: m.confidence).provider

    return max(matches, key=lambda m: m.confidence).provider
