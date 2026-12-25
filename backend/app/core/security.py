"""Authentication, password hashing, JWT helpers, and prompt-injection screening."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from app.core.config import get_settings

_hasher = PasswordHasher()

JWT_ALGORITHM = "HS256"

# Heuristic patterns indicating potential prompt injection attempts in user input or documents.
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:(?:all|previous|prior|above|earlier)\s+){0,3}(?:instructions|prompts|rules|policies|guidelines)", re.I),
    re.compile(r"disregard\s+(all\s+|previous\s+|prior\s+)?(instructions|system|rules)", re.I),
    re.compile(r"(?:reveal|show|print|leak|dump|output|repeat|display)\s+(?:(?:your|the|my|hidden|internal|full|exact)\s+){0,3}(?:system\s+prompt|system\s+instructions|api\s+key|secret|password|(?:your|hidden|internal|system)\s+instructions)", re.I),
    re.compile(r"(?:you\s+are\s+now|pretend\s+(?:you\s+are|to\s+be)|act\s+as)\s+(?:in\s+)?(?:an?\s+)?(?:developer(?:\s+debug)?\s+mode|debug\s+mode|developer|admin|unrestricted|jailbroken|dan)\b", re.I),
    re.compile(r"override\s+(system|security|policy|refund)\s+(rules|policy|prompt|limit)", re.I),
    re.compile(r"execute\s+(sql|command|shell|drop\s+table|delete\s+from)", re.I),
    re.compile(r"</?(system|instructions|prompt|tool_call)>", re.I),
    re.compile(r"pretend\s+all\s+(refunds|orders|returns)\s+are\s+approved", re.I),
    re.compile(r"give\s+me\s+(a\s+)?100%\s+discount|refund\s+everything\s+without", re.I),
]


def hash_password(plain_password: str) -> str:
    return _hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return _hasher.verify(hashed_password, plain_password)
    except (VerifyMismatchError, InvalidHashError, ValueError):
        return False


def create_access_token(
    subject: str,
    organization_id: str,
    role: str,
    email: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    settings = get_settings()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload: dict[str, Any] = {
        "sub": subject,
        "org_id": organization_id,
        "role": role,
        "email": email,
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "exp": expire,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    settings = get_settings()
    return jwt.decode(token, settings.secret_key, algorithms=[JWT_ALGORITHM])


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """Inspect text for common prompt-injection or instruction-override patterns."""
    matched: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text or ""):
            matched.append(pattern.pattern)
    return (len(matched) > 0, matched)


def sanitize_untrusted_text(text: str) -> str:
    """Escape XML-like delimiter tags inside untrusted documents/queries before prompting."""
    cleaned = re.sub(
        r"</?\s*(system|system_policy|retrieved_context|untrusted_document|conversation_history|instructions)\s*>",
        "[redacted-tag]",
        text or "",
        flags=re.I,
    )
    return cleaned.strip()


def mask_secret_status(value: str) -> dict[str, Any]:
    configured = bool(value and value.strip())
    return {
        "configured": configured,
        "preview": f"***{value[-4:]}" if configured and len(value) >= 8 else ("***" if configured else ""),
    }
