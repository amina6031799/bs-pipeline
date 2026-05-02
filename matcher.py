"""
matcher.py

Reconcile parsed transactions against the firm's invoice ledger.

A match is a (Transaction, Invoice) pair with a confidence score in [0, 1]
combining three signals:
    * BIN equality            (weight 0.50)
    * amount-magnitude match  (weight 0.35, tolerant of partial/over payments)
    * date proximity          (weight 0.15, exponential decay)

Output: every Transaction is annotated with the best-scoring Invoice (or None
if no candidate exceeds `MIN_THRESHOLD`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

from parser import Transaction


@dataclass
class Invoice:
    invoice_id: str
    counterparty_bin: str
    counterparty_name: str
    issue_date: date
    expected_amount: float
    direction: str            # 'incoming' or 'outgoing'


@dataclass
class Match:
    tx_id: str
    invoice_id: Optional[str]
    score: float
    bin_match: bool
    amount_score: float
    date_score: float


# Tuneable; the default threshold is reported in the paper.
DEFAULT_MIN_THRESHOLD = 0.55
DATE_WINDOW_DAYS = 21
AMOUNT_TOLERANCE_RATIO = 0.30          # accept partial/over payments within ±30%
W_BIN, W_AMOUNT, W_DATE = 0.50, 0.35, 0.15


def load_invoices(path: Path) -> list[Invoice]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Invoice(
        invoice_id=r["invoice_id"],
        counterparty_bin=r["counterparty_bin"],
        counterparty_name=r["counterparty_name"],
        issue_date=date.fromisoformat(r["issue_date"]),
        expected_amount=float(r["expected_amount"]),
        direction=r["direction"],
    ) for r in raw]


def amount_score(tx_amount_abs: float, inv_amount: float) -> float:
    if inv_amount <= 0:
        return 0.0
    ratio = tx_amount_abs / inv_amount
    if 0.97 <= ratio <= 1.03:
        return 1.0
    if 1 - AMOUNT_TOLERANCE_RATIO <= ratio <= 1 + AMOUNT_TOLERANCE_RATIO:
        # Linear falloff outside the ±3% sweet spot
        diff = abs(1 - ratio)
        return max(0.0, 1.0 - (diff / AMOUNT_TOLERANCE_RATIO))
    return 0.0


def date_score(tx_date: date, inv_date: date) -> float:
    delta = abs((tx_date - inv_date).days)
    if delta > DATE_WINDOW_DAYS:
        return 0.0
    # Exponential decay; 0d → 1.0, 7d → 0.5, 21d → ~0.13
    return math.exp(-delta / 10.0)


def match_one(tx: Transaction, invoices: list[Invoice]) -> Match:
    best = Match(tx_id=tx.tx_id, invoice_id=None, score=0.0,
                 bin_match=False, amount_score=0.0, date_score=0.0)

    expected_direction = "incoming" if tx.amount > 0 else "outgoing"
    tx_amount_abs = abs(tx.amount)

    for inv in invoices:
        if inv.direction != expected_direction:
            continue
        bin_eq = bool(tx.extracted_bin and tx.extracted_bin == inv.counterparty_bin)
        a = amount_score(tx_amount_abs, inv.expected_amount)
        d = date_score(tx.posted_date, inv.issue_date)
        # Without amount or date proximity, do not propose a link even if BIN matches.
        if a == 0.0 or d == 0.0:
            continue
        score = W_BIN * (1.0 if bin_eq else 0.0) + W_AMOUNT * a + W_DATE * d
        if score > best.score:
            best = Match(
                tx_id=tx.tx_id,
                invoice_id=inv.invoice_id,
                score=score,
                bin_match=bin_eq,
                amount_score=a,
                date_score=d,
            )
    return best


def match_all(txs: list[Transaction], invoices: list[Invoice],
              threshold: float = DEFAULT_MIN_THRESHOLD) -> list[Match]:
    matches = []
    for tx in txs:
        m = match_one(tx, invoices)
        if m.score < threshold:
            m = Match(tx_id=tx.tx_id, invoice_id=None, score=m.score,
                      bin_match=m.bin_match, amount_score=m.amount_score,
                      date_score=m.date_score)
        matches.append(m)
    return matches
