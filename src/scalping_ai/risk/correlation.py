"""Portfolio correlation & directional currency/asset-group exposure guard for multi-pair scalping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActivePosition:
    symbol: str
    direction: int  # +1 BUY, -1 SELL


# Directional exposure buckets mapped for a BUY (+1) position; SELL (-1) flips all signs.
# Example: BUY EURUSD -> short USD (-1) & long EUR (+1); SELL USDJPY -> short USD (-1) & long JPY (+1).
_SYMBOL_EXPOSURES: dict[str, dict[str, int]] = {
    "XAUUSD": {"USD": -1, "GOLD": 1},
    "EURUSD": {"USD": -1, "EUR": 1},
    "GBPUSD": {"USD": -1, "GBP": 1},
    "USDJPY": {"USD": 1, "JPY": -1},
    "US30": {"US_EQUITIES": 1},
    "NAS100": {"US_EQUITIES": 1},
    "BTCUSD": {"CRYPTO": 1},
}


def get_directional_buckets(canonical_symbol: str, direction: int) -> set[str]:
    """Return signed exposure keys such as 'USD:-1', 'US_EQUITIES:+1' for a symbol + direction."""
    sym = canonical_symbol.upper()
    sign = 1 if direction >= 0 else -1
    mapping = _SYMBOL_EXPOSURES.get(sym)
    if mapping is None:
        if len(sym) == 6 and sym.isalpha():
            mapping = {sym[:3]: 1, sym[3:]: -1}
        else:
            mapping = {sym: 1}

    return {f"{factor}:{'+' if (coef * sign) > 0 else '-'}" for factor, coef in mapping.items()}


class CorrelationExposureGuard:
    """Prevents stacking correlated directional risk across Gold, Forex Majors, and US Indices."""

    def __init__(self, max_correlated_positions: int = 2) -> None:
        self.max_correlated_positions = max(1, max_correlated_positions)

    def check_new_position(
        self,
        candidate_symbol: str,
        candidate_direction: int,
        open_positions: list[ActivePosition],
    ) -> tuple[bool, str]:
        if not open_positions:
            return True, "ok"

        bucket_counts: dict[str, int] = {}
        for pos in open_positions:
            for bucket in get_directional_buckets(pos.symbol, pos.direction):
                bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

        cand_buckets = get_directional_buckets(candidate_symbol, candidate_direction)
        for bucket in sorted(cand_buckets):
            projected = bucket_counts.get(bucket, 0) + 1
            if projected > self.max_correlated_positions:
                return (
                    False,
                    f"correlation_exposure_limit:{bucket}({projected}>{self.max_correlated_positions})",
                )

        return True, "ok"
