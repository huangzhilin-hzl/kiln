"""Read-only W&B-style visualization observatory for Kiln."""
from __future__ import annotations

from .api import create_dashboard_app, create_dashboard_router, mount_dashboard

__all__ = [
    "create_dashboard_app",
    "create_dashboard_router",
    "mount_dashboard",
]
