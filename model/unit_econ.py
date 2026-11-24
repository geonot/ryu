"""Cabinet — per-machine unit economics and break-even solver.

Run:  python3 model/unit_econ.py
      python3 model/unit_econ.py --sweep

Every assumption is a field you can override on a Scenario. Numbers are
deliberately conservative; replace COGS and ASP with real distributor quotes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Scenario:
    name: str
    units_per_month: float        # vends / machine / month
    avg_price: float              # blended retail ASP after any discounting
    cogs_pct: float               # landed wholesale incl. excise, % of ASP
    venue_share_pct: float        # % of gross paid to venue
    shrink_pct: float             # % of units lost to theft/damage/expiry
    payment_pct: float            # card acquiring %, of gross
    payment_fixed: float          # per-transaction fee, USD
    visits_per_month: float       # restock route visits
    minutes_per_visit: float      # service + handling at the machine
    labor_rate: float             # fully loaded route labour, USD/hr
    vehicle_cost: float           # fuel + insurance + maintenance allocation
    capex: float                  # machine, lock, telemetry, install
    life_months: int              # depreciation life / expected placement tenure
    software: float               # telemetry SIM + platform, USD/month
    rent: float = 0.0             # floor fee if venue charges flat rent


def pnl(s: Scenario) -> dict[str, float]:
    gross = s.units_per_month * s.avg_price
    cogs = gross * s.cogs_pct
    venue = gross * s.venue_share_pct
    payments = gross * s.payment_pct + s.units_per_month * s.payment_fixed
    shrink = gross * s.cogs_pct * s.shrink_pct
    labour = s.visits_per_month * (s.minutes_per_visit / 60.0) * s.labor_rate
    depreciation = s.capex / s.life_months
    fixed = labour + s.vehicle_cost + depreciation + s.software + s.rent
    net = gross - cogs - venue - payments - shrink - fixed
    cash_flow = net + depreciation
    payback = s.capex / cash_flow if cash_flow > 0 else float("inf")
    return {
        "gross": gross,
        "cogs": cogs,
        "venue": venue,
        "payments": payments,
        "shrink": shrink,
        "fixed": fixed,
        "net": net,
        "net_margin": net / gross if gross else 0.0,
        "gm_per_unit": (gross - cogs - venue - payments - shrink) / s.units_per_month
        if s.units_per_month
        else 0.0,
        "cash_flow": cash_flow,
        "payback_months": payback,
    }


def breakeven_units(s: Scenario) -> float:
    """Units/month where net == 0. Variable cost is linear in units."""
    unit_gm = (
        s.avg_price
        * (1 - s.venue_share_pct - s.payment_pct - s.shrink_pct * s.cogs_pct)
        - s.avg_price * s.cogs_pct
        - s.payment_fixed
    )
    if unit_gm <= 0:
        return float("inf")
    fixed = (
        s.visits_per_month * (s.minutes_per_visit / 60.0) * s.labor_rate
        + s.vehicle_cost
        + s.capex / s.life_months
        + s.software
        + s.rent
    )
    return fixed / unit_gm


def daily(u: float) -> float:
    return u / 30.4


SCENARIOS = [
    Scenario("Dive bar, 2am trade", 160, 18.00, 0.57, 0.15, 0.030, 0.035, 0.10, 4.3, 45, 28, 45, 8500, 36, 15),
    Scenario("Dive bar, retrofit used", 160, 18.00, 0.57, 0.15, 0.030, 0.035, 0.10, 4.3, 45, 28, 45, 3000, 30, 15),
    Scenario("Cocktail lounge", 110, 22.00, 0.55, 0.12, 0.015, 0.035, 0.10, 4.3, 45, 28, 45, 9500, 42, 15),
    Scenario("Casino floor bar", 420, 19.00, 0.56, 0.20, 0.020, 0.030, 0.10, 8.6, 55, 30, 45, 12000, 42, 15),
    Scenario("Dispensary lobby", 210, 21.00, 0.56, 0.10, 0.010, 0.030, 0.10, 4.3, 50, 28, 45, 9000, 42, 15),
    Scenario("C-store, clerk-gated", 380, 14.00, 0.62, 0.25, 0.010, 0.035, 0.10, 6.0, 50, 28, 45, 7000, 36, 15),
    Scenario("Members club", 45, 20.00, 0.57, 0.10, 0.005, 0.035, 0.10, 2.2, 35, 28, 45, 8500, 36, 15),
]


def report(scenarios: list[Scenario]) -> None:
    hdr = f"{'placement':<26}{'u/day':>7}{'gross':>9}{'net':>9}{'margin':>8}{'GM/u':>8}{'payback':>9}{'BE u/mo':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in sorted(scenarios, key=lambda x: x.capex / pnl(x)["cash_flow"] if pnl(x)["cash_flow"] > 0 else 1e9):
        p = pnl(s)
        pb = p["payback_months"]
        print(
            f"{s.name:<26}{daily(s.units_per_month):>7.1f}{p['gross']:>9,.0f}{p['net']:>9,.0f}"
            f"{p['net_margin']:>7.0%}{p['gm_per_unit']:>8.2f}"
            f"{(f'{pb:.1f}mo' if pb != float('inf') else 'never'):>9}{breakeven_units(s):>9,.0f}"
        )


def sweep() -> None:
    base = SCENARIOS[0]
    print(f"\nSensitivity on '{base.name}' (capex {base.capex:,.0f})\n")
    for label, s in [
        ("units 120/mo", replace(base, units_per_month=120)),
        ("units 160/mo", base),
        ("units 220/mo", replace(base, units_per_month=220)),
        ("units 300/mo", replace(base, units_per_month=300)),
    ]:
        p = pnl(s)
        print(f"  {label:<16} net/mo {p['net']:>8,.0f}   payback {p['payback_months']:>5.1f}mo")

    print("\n  ASP sensitivity at 160 units/mo:")
    for price in (15.0, 18.0, 21.0, 24.0):
        p = pnl(replace(base, avg_price=price))
        print(f"    ${price:>5.2f}  gross {p['gross']:>7,.0f}  net {p['net']:>7,.0f}  payback {p['payback_months']:>5.1f}mo")

    print("\n  Route density: 6 machines in one nightlife district, one route run")
    dense = replace(
        base,
        visits_per_month=8.6,      # 2 runs/week across the cluster
        minutes_per_visit=6.0,     # parked, walk 100m, service 1 machine
    )
    print(f"    per-machine labour {dense.visits_per_month * dense.minutes_per_visit / 60 * dense.labor_rate:>6,.0f}/mo"
          f"  net {pnl(dense)['net']:>7,.0f}/mo  payback {pnl(dense)['payback_months']:.1f}mo")
    print(f"    isolated machine labour {base.visits_per_month * base.minutes_per_visit / 60 * base.labor_rate:>6,.0f}/mo"
          f"  net {pnl(base)['net']:>7,.0f}/mo  payback {pnl(base)['payback_months']:.1f}mo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    report(SCENARIOS)
    if a.sweep:
        sweep()
