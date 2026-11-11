"""Database and multi-tenant persistence layer for Tamyiz."""

from .database import PlatformDatabase, TenantAccessDeniedError

__all__ = ["PlatformDatabase", "TenantAccessDeniedError"]

