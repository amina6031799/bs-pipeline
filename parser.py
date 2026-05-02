"""
parser.py

Format-specific parsers for the three synthetic bank formats, plus a regex-based
normaliser that extracts BIN/IIN, KNP, KBe and a clean counterparty hint from
the free-text purpose. All parsers emit a unified Transaction record, so the
downstream matcher and classifier are agnostic to the source format.

The public surface:
    parse_statement(path: Path, bank: str) -> list[Transaction]
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import openpyxl


@dataclass
class Transaction:
    tx_id: str
    posted_date: date
    amount: float                       # signed; +credit, -debit
    raw_purpose: str
    counterparty_name_raw: str
    knp: Optional[str]
    kbe: Optional[str]
    extracted_bin: Optional[str] = None
    source_bank: str = ""
    source_firm: str = ""

    def direction(self) -> str:
        return "credit" if self.amount > 0 else "debit"


# ---------------------------------------------------------------------------
# Regex normalisers
# ---------------------------------------------------------------------------
# A KZ BIN/IIN is exactly 12 digits.  We accept the common Russian/Kazakh
# spellings ("БИН", "ИИН", "BIN", "IIN", "БИН/ИИН") with optional separators.
BIN_RE = re.compile(
    r"(?:Б\s*И\s*Н|И\s*И\s*Н|BIN|IIN|БИН/ИИН)[^\d]{0,5}(\d{12})\b",
    flags=re.IGNORECASE,
)
# Fallback: bare 12-digit number anywhere in the text (slightly riskier — used
# only when no labelled BIN/IIN was found).
BARE_12_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
# KNP is a 3-digit code; KBe is 2-digit. Used by BankC where they're concatenated.
KNP_KBE_RE = re.compile(r"^\s*(\d{3})\s*/\s*(\d{2})\s*$")


def extract_bin(purpose: str) -> Optional[str]:
    m = BIN_RE.search(purpose)
    if m:
        return m.group(1)
    # Fallback only if a single bare 12-digit token exists (avoid grabbing tx ids etc.)
    bare = BARE_12_RE.findall(purpose)
    if len(bare) == 1:
        return bare[0]
    return None


# ---------------------------------------------------------------------------
# BankA — fixed-width / "PDF-printout" parser
# ---------------------------------------------------------------------------
_BANKA_HEADER_RE = re.compile(r"^Date\s+Doc\s+Amount\s+D/C\s+KNP\s+KBe\s+Purpose\s*$")
_BANKA_DASH_RE = re.compile(r"^-{5,}\s*$")
# Whitespace-tolerant row regex: date, doc, amount (with comma thousand-sep),
# D or C, KNP (3 digits), KBe (2 digits), purpose (free-form, includes spaces)
_BANKA_ROW_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})\s+"
    r"(?P<doc>\S+)\s+"
    r"(?P<amount>[\d,]+\.\d{2})\s+"
    r"(?P<flag>[DC])\s+"
    r"(?P<knp>\d{3})\s+"
    r"(?P<kbe>\d{2})\s+"
    r"(?P<purpose>.+?)\s*$"
)


def _parse_amount(s: str) -> float:
    s = s.replace(",", "").strip()
    if not s:
        return 0.0
    return float(s)


def parse_bankA(path: Path) -> list[Transaction]:
    rows: list[Transaction] = []
    in_table = False
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if _BANKA_HEADER_RE.match(line):
                in_table = True
                continue
            if not in_table:
                continue
            if _BANKA_DASH_RE.match(line):
                continue
            m = _BANKA_ROW_RE.match(line)
            if not m:
                continue
            magnitude = _parse_amount(m["amount"])
            amount = magnitude if m["flag"] == "C" else -magnitude
            purpose = m["purpose"].strip()
            try:
                posted = date.fromisoformat(m["date"])
            except ValueError:
                continue
            rows.append(Transaction(
                tx_id=m["doc"],
                posted_date=posted,
                amount=amount,
                raw_purpose=purpose,
                counterparty_name_raw="",
                knp=m["knp"],
                kbe=m["kbe"],
                extracted_bin=extract_bin(purpose),
                source_bank="BankA",
            ))
    return rows


# ---------------------------------------------------------------------------
# BankB — XLSX, header at row 5
# ---------------------------------------------------------------------------
def parse_bankB(path: Path) -> list[Transaction]:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows: list[Transaction] = []
    # Find header row — assumed to start with 'Дата'
    header_row = None
    for r in range(1, 12):
        if ws.cell(row=r, column=1).value == "Дата":
            header_row = r
            break
    if header_row is None:
        return rows
    for r in range(header_row + 1, ws.max_row + 1):
        date_cell = ws.cell(row=r, column=1).value
        if not date_cell:
            continue
        tx_id = str(ws.cell(row=r, column=2).value or "").strip()
        debit = ws.cell(row=r, column=3).value or 0.0
        credit = ws.cell(row=r, column=4).value or 0.0
        knp = str(ws.cell(row=r, column=5).value or "").strip() or None
        kbe = str(ws.cell(row=r, column=6).value or "").strip() or None
        cp_name = str(ws.cell(row=r, column=7).value or "").strip()
        purpose = str(ws.cell(row=r, column=8).value or "").strip()
        try:
            amount = float(credit) - float(debit)
        except (TypeError, ValueError):
            continue
        try:
            posted = date.fromisoformat(str(date_cell))
        except ValueError:
            continue
        # Combine purpose with name for downstream BIN extraction
        combined = f"{purpose} {cp_name}".strip()
        rows.append(Transaction(
            tx_id=tx_id,
            posted_date=posted,
            amount=amount,
            raw_purpose=purpose,
            counterparty_name_raw=cp_name,
            knp=knp,
            kbe=kbe,
            extracted_bin=extract_bin(combined),
            source_bank="BankB",
        ))
    return rows


# ---------------------------------------------------------------------------
# BankC — semicolon CSV, concatenated description
# ---------------------------------------------------------------------------
def parse_bankC(path: Path) -> list[Transaction]:
    rows: list[Transaction] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = None
        for raw in reader:
            if not raw or not raw[0]:
                continue
            if raw[0].startswith("#"):
                continue
            if header is None:
                header = raw
                continue
            if len(raw) < 5:
                continue
            try:
                posted = date.fromisoformat(raw[0])
            except ValueError:
                continue
            tx_id = raw[1]
            try:
                amount = float(raw[2])
            except ValueError:
                continue
            knp_kbe = raw[3]
            knp, kbe = None, None
            m = KNP_KBE_RE.match(knp_kbe)
            if m:
                knp, kbe = m.group(1), m.group(2)
            description = raw[4]
            # Description format: "<counterparty_name> || <purpose>"
            if " || " in description:
                cp_name, purpose = description.split(" || ", 1)
            else:
                cp_name, purpose = "", description
            rows.append(Transaction(
                tx_id=tx_id,
                posted_date=posted,
                amount=amount,
                raw_purpose=purpose,
                counterparty_name_raw=cp_name,
                knp=knp,
                kbe=kbe,
                extracted_bin=extract_bin(description),
                source_bank="BankC",
            ))
    return rows


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
PARSERS = {"BankA": parse_bankA, "BankB": parse_bankB, "BankC": parse_bankC}


def parse_statement(path: Path, bank: str, firm: str = "") -> list[Transaction]:
    if bank not in PARSERS:
        raise ValueError(f"Unknown bank format: {bank}")
    txs = PARSERS[bank](path)
    for t in txs:
        t.source_firm = firm
    return txs


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: parser.py <path> <BankA|BankB|BankC>")
        sys.exit(2)
    path = Path(sys.argv[1])
    bank = sys.argv[2]
    txs = parse_statement(path, bank)
    print(f"Parsed {len(txs)} transactions from {path.name}")
    for t in txs[:5]:
        print(f"  {t.posted_date} {t.tx_id} {t.amount:>14.2f} BIN={t.extracted_bin} KNP={t.knp} :: {t.raw_purpose[:60]}")
