"""Broker-specific execution cost, symbol suffix, and contract calculations for Exness & Headway."""

from __future__ import annotations

from dataclasses import dataclass

from scalping_ai.config import BrokerCostSpec, BrokerProfileConfig, InstrumentSpec


@dataclass(frozen=True)
class TradeCostBreakdown:
    """Complete round-turn trading friction for a single scalping trade."""

    spread_pips: float
    slippage_pips: float
    commission_usd_per_lot: float
    commission_equiv_pips: float
    total_cost_pips: float
    total_cost_price: float


class BrokerAdapter:
    """Translates canonical symbols/orders into Exness or Headway MT5 rules and exact costs."""

    def __init__(
        self,
        profile: BrokerProfileConfig,
        instruments: dict[str, InstrumentSpec],
    ) -> None:
        self.profile = profile
        self.instruments = instruments
        self._reverse_symbol_map: dict[str, str] = {
            broker_sym.upper(): canon.upper()
            for canon, broker_sym in profile.symbol_map.items()
        }

    def to_broker_symbol(self, canonical_symbol: str) -> str:
        key = canonical_symbol.upper()
        return self.profile.symbol_map.get(key, key)

    def to_canonical_symbol(self, broker_symbol: str) -> str:
        raw = broker_symbol.upper()
        if raw in self._reverse_symbol_map:
            return self._reverse_symbol_map[raw]
        # Fallback: strip common Exness/Headway suffixes ('m', 'c', '.c', '.raw')
        for suffix in (".RAW", ".PRO", ".C", "M", "C"):
            if raw.endswith(suffix) and raw[: -len(suffix)] in self.instruments:
                return raw[: -len(suffix)]
        if raw in {"USTEC", "USTECM", "USTECC", "NDX100"}:
            return "NAS100"
        return raw

    def get_instrument(self, symbol: str) -> InstrumentSpec:
        canon = self.to_canonical_symbol(symbol)
        if canon not in self.instruments:
            raise KeyError(
                f"Unknown instrument '{symbol}' (canonical='{canon}'). "
                f"Known: {sorted(self.instruments)}"
            )
        return self.instruments[canon]

    def get_cost_spec(self, symbol: str) -> BrokerCostSpec:
        canon = self.to_canonical_symbol(symbol)
        if canon in self.profile.costs:
            return self.profile.costs[canon]
        return BrokerCostSpec(
            typical_spread_pips=1.5,
            max_allowed_spread_pips=3.0,
            commission_round_turn_usd=0.0,
            slippage_pips=0.25,
        )

    def estimate_round_turn_cost(
        self,
        symbol: str,
        price: float,
        observed_spread_price: float | None = None,
    ) -> TradeCostBreakdown:
        """Compute realistic round-turn friction (spread + 2x slippage + commission) in pips & price."""
        inst = self.get_instrument(symbol)
        cost = self.get_cost_spec(symbol)

        if observed_spread_price is not None and observed_spread_price >= 0:
            spread_pips = observed_spread_price / inst.pip_size
        else:
            spread_pips = cost.typical_spread_pips

        # Round-turn slippage (entry + exit)
        slippage_pips = cost.slippage_pips * 2.0

        # Commission scaled by contract_multiplier (0.01 for Cent accounts)
        comm_per_lot = cost.commission_round_turn_usd * self.profile.contract_multiplier
        pip_val = inst.pip_value_usd(price=price, contract_multiplier=self.profile.contract_multiplier)
        comm_equiv_pips = comm_per_lot / pip_val if pip_val > 0 else 0.0

        total_cost_pips = spread_pips + slippage_pips + comm_equiv_pips
        total_cost_price = total_cost_pips * inst.pip_size

        return TradeCostBreakdown(
            spread_pips=spread_pips,
            slippage_pips=slippage_pips,
            commission_usd_per_lot=comm_per_lot,
            commission_equiv_pips=comm_equiv_pips,
            total_cost_pips=total_cost_pips,
            total_cost_price=total_cost_price,
        )

    def check_spread_acceptable(
        self,
        symbol: str,
        spread_price: float,
        atr_price: float | None = None,
    ) -> tuple[bool, str]:
        """Validate live/bar spread against broker max spread and spread-to-ATR efficiency cap."""
        inst = self.get_instrument(symbol)
        cost = self.get_cost_spec(symbol)
        spread_pips = spread_price / inst.pip_size
        hard_limit = min(cost.max_allowed_spread_pips, inst.max_spread_pips_scalp)

        if spread_pips > hard_limit:
            return (
                False,
                f"spread_too_wide:{spread_pips:.2f}pips>{hard_limit:.2f}pips({self.profile.profile_name})",
            )

        if atr_price is not None and atr_price > 0:
            ratio = spread_price / atr_price
            if ratio > inst.max_spread_to_atr_ratio:
                return (
                    False,
                    f"spread_to_atr_high:{ratio:.2f}>{inst.max_spread_to_atr_ratio:.2f}",
                )

        return True, "ok"

    def calculate_pnl_usd(
        self,
        symbol: str,
        direction: int,
        entry_price: float,
        exit_price: float,
        lots: float,
    ) -> tuple[float, float, float]:
        """Return (gross_pnl_usd, commission_usd, net_pnl_usd) in account currency units."""
        inst = self.get_instrument(symbol)
        cost = self.get_cost_spec(symbol)
        pips_delta = ((exit_price - entry_price) * direction) / inst.pip_size
        pip_val = inst.pip_value_usd(
            price=exit_price,
            contract_multiplier=self.profile.contract_multiplier,
        )
        gross_pnl = pips_delta * pip_val * lots
        commission = cost.commission_round_turn_usd * self.profile.contract_multiplier * lots
        net_pnl = gross_pnl - commission
        return gross_pnl, commission, net_pnl
