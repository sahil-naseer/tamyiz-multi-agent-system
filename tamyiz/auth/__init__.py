"""Authentication, authorization, and security utilities for Tamyiz."""

from .security import (
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthorizationError,
    Permission,
    RateLimitExceededError,
    Role,
    SSRFBlockedError,
    SlidingWindowRateLimiter,
    TokenService,
    detect_prompt_injection,
    hash_password,
    validate_safe_external_url,
    verify_password,
    wrap_untrusted_content,
)

__all__ = [
    "AuthenticatedPrincipal",
    "AuthenticationError",
    "AuthorizationError",
    "Permission",
    "RateLimitExceededError",
    "Role",
    "SSRFBlockedError",
    "SlidingWindowRateLimiter",
    "TokenService",
    "detect_prompt_injection",
    "hash_password",
    "validate_safe_external_url",
    "verify_password",
    "wrap_untrusted_content",
]

