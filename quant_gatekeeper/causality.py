"""Static AST and runtime lookahead / causality verifiers for backtest code and fills."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from quant_gatekeeper.contracts import BiTemporalRecord, Side

_SHIFT_CALLS = {"shift", "roll"}
_NAIVE_ALWAYS = {"utcnow", "utcfromtimestamp", "today"}
_TZ_KEYWORDS = {"tz", "tzinfo"}


@dataclass(frozen=True, order=True)
class CausalityFinding:
    """One lookahead or causality violation; `location` is `'file:line'` or `'fill[i]'`."""

    location: str
    rule: str
    detail: str


@dataclass(frozen=True)
class SimulatedFill:
    """A fill emitted by a backtest simulator for runtime causality checks."""

    decision_time_utc: datetime
    signal_bar_close_utc: datetime
    fill_time_utc: datetime
    side: Side
    fill_price: float
    bid_at_fill: float
    ask_at_fill: float


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _is_negative(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return True  # shift(-1) and shift(-horizon) both peek forward
    return isinstance(node, ast.Constant) and isinstance(node.value, int | float) and node.value < 0


def _check_call(node: ast.Call, where: str) -> list[CausalityFinding]:
    name = _call_name(node.func)
    keywords = {kw.arg for kw in node.keywords if kw.arg}
    if name in _SHIFT_CALLS:
        shift_args = node.args[:1] if name == "shift" else node.args[1:2]
        shift_args += [kw.value for kw in node.keywords if kw.arg in {"periods", "n", "shift"}]
        if any(_is_negative(arg) for arg in shift_args):
            return [CausalityFinding(where, "NEGATIVE_SHIFT_LOOKAHEAD", f"{name}() with a negative offset")]
    naive = name in _NAIVE_ALWAYS
    naive |= name == "now" and not node.args and not keywords & _TZ_KEYWORDS
    naive |= name == "fromtimestamp" and len(node.args) < 2 and not keywords & _TZ_KEYWORDS
    naive |= name == "datetime" and len(node.args) >= 3 and len(node.args) < 8 and "tzinfo" not in keywords
    if naive:
        return [CausalityFinding(where, "NAIVE_TIMESTAMP", f"{name}() builds a naive datetime")]
    return []


def _identifiers(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.add(sub.id.lower())
        elif isinstance(sub, ast.Attribute):
            found.add(sub.attr.lower())
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            found.add(sub.value.lower())
    return found


def _check_pnl_assignment(
    node: ast.Assign | ast.AnnAssign | ast.AugAssign,
    where: str,
) -> list[CausalityFinding]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if node.value is None or not any("pnl" in ident for t in targets for ident in _identifiers(t)):
        return []
    used = _identifiers(node.value)
    uses_mid = any("mid" in ident for ident in used)
    uses_touch = any("bid" in ident or "ask" in ident for ident in used)
    if uses_mid and not uses_touch:
        return [CausalityFinding(where, "MID_PRICE_PNL", "P&L computed from mid prices only")]
    return []


def scan_source_for_lookahead(source: str, filename: str = "<source>") -> tuple[CausalityFinding, ...]:
    """Static AST scan for negative shift/roll peeks, naive datetimes, and mid-only P&L."""
    findings: list[CausalityFinding] = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        where = f"{filename}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Call):
            findings.extend(_check_call(node, where))
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            findings.extend(_check_pnl_assignment(node, where))
    return tuple(sorted(findings))


def _is_naive(ts: datetime) -> bool:
    return ts.tzinfo is None or ts.utcoffset() is None


def _fill_findings(fill: SimulatedFill, where: str) -> list[CausalityFinding]:
    times = (fill.decision_time_utc, fill.signal_bar_close_utc, fill.fill_time_utc)
    if any(_is_naive(ts) for ts in times):
        return [CausalityFinding(where, "NAIVE_TIMESTAMP", "fill carries a naive timestamp")]
    found: list[CausalityFinding] = []
    if fill.decision_time_utc < fill.signal_bar_close_utc:
        found.append(CausalityFinding(where, "DECISION_BEFORE_BAR_CLOSE", "signal used an unclosed bar"))
    if fill.fill_time_utc <= fill.signal_bar_close_utc:
        found.append(CausalityFinding(where, "SAME_BAR_CLOSE_FILL", "filled at/before the signal bar close"))
    if fill.fill_time_utc < fill.decision_time_utc:
        found.append(CausalityFinding(where, "FILL_BEFORE_DECISION", "fill precedes its decision"))
    crosses = fill.fill_price >= fill.ask_at_fill if fill.side == Side.BUY else fill.fill_price <= fill.bid_at_fill
    if not crosses:
        found.append(CausalityFinding(where, "NON_TRADABLE_FILL_PRICE", "fill inside the bid/ask (mid illusion)"))
    return found


def check_simulated_fills(fills: Sequence[SimulatedFill]) -> tuple[CausalityFinding, ...]:
    """Runtime audit for same-bar fills, fills before decisions, and inside-spread crossing fills."""
    findings: list[CausalityFinding] = []
    for i, fill in enumerate(fills):
        findings.extend(_fill_findings(fill, f"fill[{i}]"))
    return tuple(sorted(findings))


def check_inputs_knowable(
    records: Iterable[BiTemporalRecord],
    decision_time_utc: datetime,
) -> tuple[CausalityFinding, ...]:
    """Verify every bi-temporal input satisfies `known_time_utc <= decision_time_utc`."""
    return tuple(
        CausalityFinding(f"record[{i}]", "INPUT_KNOWN_AFTER_DECISION", f"known {r.known_time_utc.isoformat()}")
        for i, r in enumerate(records)
        if not r.is_knowable_at(decision_time_utc)
    )
