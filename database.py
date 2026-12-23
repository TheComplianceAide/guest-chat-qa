"""SQLite database operations for chatbot storage."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, urlunparse

from config import DATABASE_PATH


def normalize_url(url: str) -> str:
    """
    Normalize a URL to avoid duplicates.

    - Removes trailing slashes
    - Lowercases the domain
    - Removes default ports
    - Removes fragment identifiers
    """
    if not url:
        return url

    parsed = urlparse(url)

    # Lowercase the domain
    netloc = parsed.netloc.lower()

    # Remove default ports
    if netloc.endswith(":80") and parsed.scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and parsed.scheme == "https":
        netloc = netloc[:-4]

    # Normalize path - remove trailing slash unless it's just "/"
    path = parsed.path
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Rebuild without fragment
    normalized = urlunparse((
        parsed.scheme.lower(),
        netloc,
        path,
        parsed.params,
        parsed.query,
        "",  # Remove fragment
    ))

    return normalized


@dataclass
class Chatbot:
    """Represents a discovered chatbot."""
    id: Optional[int] = None
    name: Optional[str] = None
    url: str = ""
    type: str = "unknown"  # 'consumer' | 'embedded' | 'custom'
    provider: Optional[str] = None
    detected_patterns: Optional[list] = None
    page_title: Optional[str] = None
    description: Optional[str] = None
    discovered_at: Optional[str] = None
    last_checked: Optional[str] = None
    is_accessible: Optional[bool] = None
    guest_status: str = "untested"
    guest_evidence: Optional[dict] = None
    metadata: Optional[dict] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON export."""
        d = asdict(self)
        # Parse JSON fields if they're strings
        if isinstance(d.get("detected_patterns"), str):
            try:
                d["detected_patterns"] = json.loads(d["detected_patterns"])
            except (json.JSONDecodeError, TypeError):
                pass
        if isinstance(d.get("metadata"), str):
            try:
                d["metadata"] = json.loads(d["metadata"])
            except (json.JSONDecodeError, TypeError):
                pass
        return d


@dataclass
class SearchHistory:
    """Represents a search query history entry."""
    id: Optional[int] = None
    query: str = ""
    results_count: int = 0
    searched_at: Optional[str] = None


class Database:
    """SQLite database handler for chatbot storage."""

    def __init__(self, db_path: str = DATABASE_PATH):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Create chatbots table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chatbots (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    url TEXT UNIQUE,
                    type TEXT,
                    provider TEXT,
                    detected_patterns TEXT,
                    page_title TEXT,
                    description TEXT,
                    discovered_at TIMESTAMP,
                    last_checked TIMESTAMP,
                    is_accessible BOOLEAN,
                    metadata TEXT
                )
            """)

            # Older releases set is_accessible=True on detection. Preserve the
            # legacy column on disk but only report access backed by a QA result.
            if "guest_result" not in {r["name"] for r in cursor.execute("PRAGMA table_info(chatbots)")}:
                cursor.execute("ALTER TABLE chatbots ADD COLUMN guest_result TEXT")

            # Create scanned_urls table for non-chatbot URLs
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS scanned_urls (
                    id INTEGER PRIMARY KEY,
                    url TEXT UNIQUE,
                    scanned_at TIMESTAMP,
                    result_type TEXT,
                    error_message TEXT
                )
            """)

            # Create search history table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS search_history (
                    id INTEGER PRIMARY KEY,
                    query TEXT,
                    results_count INTEGER,
                    searched_at TIMESTAMP
                )
            """)

            # Create indexes for faster lookups
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_chatbots_url ON chatbots(url)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_chatbots_type ON chatbots(type)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_chatbots_provider ON chatbots(provider)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_scanned_urls_url ON scanned_urls(url)
            """)

            # Run migration for existing databases
            self._migrate_non_chatbots(cursor)

    def _migrate_non_chatbots(self, cursor):
        """Migrate non-chatbot entries from chatbots to scanned_urls table."""
        # Check if there are any rows to migrate
        cursor.execute("""
            SELECT COUNT(*) as count FROM chatbots
            WHERE type IN ('none', 'unknown')
        """)
        count = cursor.fetchone()["count"]

        if count == 0:
            return

        # Migrate rows with type='none' or 'unknown' to scanned_urls
        cursor.execute("""
            INSERT OR IGNORE INTO scanned_urls (url, scanned_at, result_type, error_message)
            SELECT
                url,
                COALESCE(last_checked, discovered_at),
                CASE
                    WHEN is_accessible = 0 THEN 'error'
                    ELSE 'none'
                END,
                CASE
                    WHEN is_accessible = 0 THEN
                        json_extract(metadata, '$.error')
                    ELSE NULL
                END
            FROM chatbots
            WHERE type IN ('none', 'unknown')
        """)

        # Delete migrated rows from chatbots
        cursor.execute("""
            DELETE FROM chatbots
            WHERE type IN ('none', 'unknown')
        """)

        print(f"Migrated {count} non-chatbot URLs to scanned_urls table")

    def add_scanned_url(self, url: str, result_type: str, error_message: str = None) -> int:
        """
        Record a visited URL that is not a chatbot.

        Args:
            url: The URL that was scanned
            result_type: 'none' (no chatbot found) or 'error' (crawl failed)
            error_message: Optional error message if result_type is 'error'

        Returns the row ID.
        """
        normalized_url = normalize_url(url)
        now = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO scanned_urls (url, scanned_at, result_type, error_message)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    scanned_at = excluded.scanned_at,
                    result_type = excluded.result_type,
                    error_message = excluded.error_message
            """, (normalized_url, now, result_type, error_message))

            cursor.execute("SELECT id FROM scanned_urls WHERE url = ?", (normalized_url,))
            row = cursor.fetchone()
            return row["id"] if row else -1

    def is_url_scanned(self, url: str) -> bool:
        """Check if a URL exists in the scanned_urls table."""
        normalized_url = normalize_url(url)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM scanned_urls WHERE url = ?", (normalized_url,))
            return cursor.fetchone() is not None

    def add_chatbot(self, chatbot: Chatbot) -> int:
        """
        Add or update a chatbot entry.

        Returns the chatbot ID.
        """
        now = datetime.now(timezone.utc).isoformat()
        if chatbot.discovered_at is None:
            chatbot.discovered_at = now
        chatbot.last_checked = now

        # Normalize URL to avoid duplicates
        normalized_url = normalize_url(chatbot.url)

        # Serialize list/dict fields to JSON
        detected_patterns = (
            json.dumps(chatbot.detected_patterns)
            if chatbot.detected_patterns else None
        )
        metadata = (
            json.dumps(chatbot.metadata)
            if chatbot.metadata else None
        )

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Try to insert, update on conflict
            cursor.execute("""
                INSERT INTO chatbots (
                    name, url, type, provider, detected_patterns,
                    page_title, description, discovered_at, last_checked,
                    is_accessible, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    name = COALESCE(excluded.name, name),
                    type = excluded.type,
                    provider = COALESCE(excluded.provider, provider),
                    detected_patterns = excluded.detected_patterns,
                    page_title = COALESCE(excluded.page_title, page_title),
                    description = COALESCE(excluded.description, description),
                    last_checked = excluded.last_checked,
                    is_accessible = COALESCE(excluded.is_accessible, is_accessible),
                    metadata = COALESCE(excluded.metadata, metadata)
            """, (
                chatbot.name, normalized_url, chatbot.type, chatbot.provider,
                detected_patterns, chatbot.page_title, chatbot.description,
                chatbot.discovered_at, chatbot.last_checked,
                chatbot.is_accessible, metadata
            ))

            # Get the ID of the inserted/updated row
            cursor.execute("SELECT id FROM chatbots WHERE url = ?", (normalized_url,))
            row = cursor.fetchone()
            return row["id"] if row else -1

    def record_local_test(self, bot_id: int, evidence: dict) -> None:
        """Keep the latest signed-out result with its transcript, independent of detection."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT url FROM chatbots WHERE id=?", (bot_id,)).fetchone()
            if not row or urlparse(row["url"]).hostname != "127.0.0.1" or row["url"] != evidence["url"]:
                raise ValueError("Result and local chat do not match")
            if evidence["status"] == "verified" and not (
                evidence["guest"] and evidence["turns"] and
                all(t["relevant"] and t["reply"] for t in evidence["turns"])
            ):
                raise ValueError("Missing guest reply evidence")
            conn.execute("UPDATE chatbots SET guest_result=? WHERE id=?",
                         (json.dumps(evidence, ensure_ascii=False), bot_id))

    def get_chatbot(self, url: str) -> Optional[Chatbot]:
        """Get a chatbot by URL."""
        normalized_url = normalize_url(url)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM chatbots WHERE url = ?", (normalized_url,))
            row = cursor.fetchone()
            if row:
                return self._row_to_chatbot(row)
            return None

    def get_chatbot_by_id(self, chatbot_id: int) -> Optional[Chatbot]:
        """Get a chatbot by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM chatbots WHERE id = ?", (chatbot_id,))
            row = cursor.fetchone()
            if row:
                return self._row_to_chatbot(row)
            return None

    def get_all_chatbots(
        self,
        type_filter: Optional[str] = None,
        provider_filter: Optional[str] = None,
        accessible_only: bool = False,
    ) -> list[Chatbot]:
        """Get all chatbots with optional filters."""
        query = "SELECT * FROM chatbots WHERE 1=1"
        params = []

        if type_filter:
            query += " AND type = ?"
            params.append(type_filter)

        if provider_filter:
            query += " AND provider = ?"
            params.append(provider_filter)

        if accessible_only:
            query += " AND json_extract(guest_result, '$.status') = 'verified'"

        query += " ORDER BY discovered_at DESC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [self._row_to_chatbot(row) for row in rows]

    def url_exists(self, url: str) -> bool:
        """Check if a URL already exists in either chatbots or scanned_urls table."""
        normalized_url = normalize_url(url)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Check chatbots table
            cursor.execute("SELECT 1 FROM chatbots WHERE url = ?", (normalized_url,))
            if cursor.fetchone() is not None:
                return True
            # Check scanned_urls table
            cursor.execute("SELECT 1 FROM scanned_urls WHERE url = ?", (normalized_url,))
            return cursor.fetchone() is not None

    def get_unchecked_urls(self, hours: int = 24) -> list[str]:
        """Get URLs that haven't been checked in the specified hours."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT url FROM chatbots
                WHERE last_checked < datetime('now', ? || ' hours')
                   OR last_checked IS NULL
            """, (f"-{hours}",))
            return [row["url"] for row in cursor.fetchall()]

    def _row_to_chatbot(self, row: sqlite3.Row) -> Chatbot:
        """Convert a database row to a Chatbot object."""
        detected_patterns = None
        if row["detected_patterns"]:
            try:
                detected_patterns = json.loads(row["detected_patterns"])
            except json.JSONDecodeError:
                detected_patterns = []

        metadata = None
        if row["metadata"]:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}

        evidence = json.loads(row["guest_result"]) if row["guest_result"] else None
        status = evidence["status"] if evidence else "untested"
        return Chatbot(
            id=row["id"],
            name=row["name"],
            url=row["url"],
            type=row["type"],
            provider=row["provider"],
            detected_patterns=detected_patterns,
            page_title=row["page_title"],
            description=row["description"],
            discovered_at=row["discovered_at"],
            last_checked=row["last_checked"],
            is_accessible={"verified": True, "signup_required": False}.get(status),
            guest_status=status,
            guest_evidence=evidence,
            metadata=metadata,
        )

    def add_search_history(self, query: str, results_count: int) -> int:
        """Record a search query in history."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO search_history (query, results_count, searched_at)
                VALUES (?, ?, ?)
            """, (query, results_count, datetime.now(timezone.utc).isoformat()))
            return cursor.lastrowid

    def get_search_history(self, limit: int = 100) -> list[SearchHistory]:
        """Get recent search history."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM search_history
                ORDER BY searched_at DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            return [
                SearchHistory(
                    id=row["id"],
                    query=row["query"],
                    results_count=row["results_count"],
                    searched_at=row["searched_at"],
                )
                for row in rows
            ]

    def get_chatbot_count(self) -> int:
        """
        Get count of chatbots in database.

        Returns:
            Number of chatbots (all entries are real chatbots now)
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM chatbots")
            return cursor.fetchone()["count"]

    def get_scanned_url_count(self) -> int:
        """
        Get count of scanned URLs (non-chatbots) in database.

        Returns:
            Number of scanned URLs
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM scanned_urls")
            return cursor.fetchone()["count"]

    def get_stats(self) -> dict:
        """Get database statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Chatbot stats
            cursor.execute("SELECT COUNT(*) as total FROM chatbots")
            total_chatbots = cursor.fetchone()["total"]

            cursor.execute("""
                SELECT type, COUNT(*) as count
                FROM chatbots
                GROUP BY type
            """)
            by_type = {row["type"]: row["count"] for row in cursor.fetchall()}

            cursor.execute("""
                SELECT provider, COUNT(*) as count
                FROM chatbots
                WHERE provider IS NOT NULL
                GROUP BY provider
                ORDER BY count DESC
                LIMIT 10
            """)
            by_provider = {row["provider"]: row["count"] for row in cursor.fetchall()}

            cursor.execute("""
                SELECT COUNT(*) as count
                FROM chatbots
                WHERE json_extract(guest_result, '$.status') = 'verified'
            """)
            accessible = cursor.fetchone()["count"]

            # Scanned URLs stats
            cursor.execute("SELECT COUNT(*) as total FROM scanned_urls")
            total_scanned = cursor.fetchone()["total"]

            cursor.execute("""
                SELECT result_type, COUNT(*) as count
                FROM scanned_urls
                GROUP BY result_type
            """)
            scanned_by_type = {row["result_type"]: row["count"] for row in cursor.fetchall()}

            cursor.execute("SELECT COUNT(*) as count FROM search_history")
            searches = cursor.fetchone()["count"]

            return {
                "total_chatbots": total_chatbots,
                "by_type": by_type,
                "by_provider": by_provider,
                "accessible_count": accessible,
                "total_scanned_urls": total_scanned,
                "scanned_by_type": scanned_by_type,
                "total_searches": searches,
            }

    def export_to_json(self, output_path: str) -> int:
        """
        Export all chatbots to a JSON file.

        Returns the number of exported entries.
        """
        chatbots = self.get_all_chatbots()
        data = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "count": len(chatbots),
            "chatbots": [c.to_dict() for c in chatbots],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return len(chatbots)

    def clear_all(self):
        """Clear all data from the database (use with caution)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM chatbots")
            cursor.execute("DELETE FROM scanned_urls")
            cursor.execute("DELETE FROM search_history")
