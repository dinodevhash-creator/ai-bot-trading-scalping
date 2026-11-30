"""Strict scalping risk management, correlation exposure guard, dynamic risk scaling, and circuit breakers."""

from scalping_ai.risk.correlation import ActivePosition, CorrelationExposureGuard
from scalping_ai.risk.manager import RiskCheckResult, RiskManager, RiskState

__all__ = [
    "ActivePosition",
    "CorrelationExposureGuard",
    "RiskCheckResult",
    "RiskManager",
    "RiskState",
]
