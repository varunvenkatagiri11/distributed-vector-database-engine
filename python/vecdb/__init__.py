"""Python client for the Distributed Vector Database Engine.

PURPOSE
    The package users import: `from vecdb import Client`. It re-exports the
    public API and records the package version (keep in step with
    python/pyproject.toml).
"""

from .client import Client

__all__ = ["Client"]
__version__ = "0.1.0"
