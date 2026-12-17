"""
SurfaceOS Enterprise Plugin Discovery Bridge
============================================

Zero-leak discovery bridge connecting the public `surfaceos` Open-Core SDK
to the private `surfaceos-enterprise` (`surfaceos_pro`) extension package
when installed in licensed environments.

No proprietary or held-back algorithms exist in this file or repository.
"""

from __future__ import annotations

import importlib
from importlib import metadata
from typing import Any, Dict, Optional


class EnterpriseFeatureError(RuntimeError):
    """Raised when an Enterprise-only operator is requested without `surfaceos-enterprise`."""


_ENTERPRISE_MODULE: Optional[Any] = None
_PROBED: bool = False


def load_enterprise() -> Optional[Any]:
    """Attempt to discover and load `surfaceos_pro` via entrypoints or import."""
    global _ENTERPRISE_MODULE, _PROBED
    if _PROBED:
        return _ENTERPRISE_MODULE
    _PROBED = True

    try:
        eps = metadata.entry_points()
        group = (
            eps.select(group="surfaceos.plugins")
            if hasattr(eps, "select")
            else eps.get("surfaceos.plugins", [])
        )
        for ep in group:
            loader = ep.load()
            _ENTERPRISE_MODULE = loader() if callable(loader) else loader
            return _ENTERPRISE_MODULE
    except Exception:
        pass

    try:
        _ENTERPRISE_MODULE = importlib.import_module("surfaceos_pro")
    except ImportError:
        _ENTERPRISE_MODULE = None
    return _ENTERPRISE_MODULE


def reset_enterprise_probe() -> None:
    """Reset cached plugin discovery (used after dynamic sys.path updates in tests)."""
    global _ENTERPRISE_MODULE, _PROBED
    _ENTERPRISE_MODULE = None
    _PROBED = False


def has_enterprise() -> bool:
    """Return `True` if `surfaceos-enterprise` (`surfaceos_pro`) is installed."""
    return load_enterprise() is not None


def require_enterprise(feature_name: str = "SurfaceOS-Enterprise") -> Any:
    """Return the loaded `surfaceos_pro` module or raise `EnterpriseFeatureError`."""
    mod = load_enterprise()
    if mod is None:
        raise EnterpriseFeatureError(
            f"'{feature_name}' belongs to the proprietary SurfaceOS-Enterprise tier "
            "(Primorial Systems). Install `surfaceos-enterprise` in authorized "
            "environments or request evaluation / licensing at https://primorialsystems.com/#contact"
        )
    return mod


def enterprise_status() -> Dict[str, Any]:
    mod = load_enterprise()
    if mod is None:
        return {
            "enterprise_installed": False,
            "tier": "Open-Core (Apache-2.0)",
            "upgrade_url": "https://primorialsystems.com/#sdk",
        }
    return {
        "enterprise_installed": True,
        "tier": "SurfaceOS-Enterprise",
        "version": getattr(mod, "__version__", "unknown"),
        "capabilities": list(getattr(mod, "ENTERPRISE_CAPABILITIES", ())),
    }
