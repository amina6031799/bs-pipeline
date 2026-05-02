"""
generate_synthetic_data.py

Generate synthetic bank statements for three anonymised firms (companyA/B/C)
exported in three different bank formats (BankA/B/C). Each (firm, bank) pair
produces one statement file plus per-transaction ground-truth labels and an
invoice-ledger ground-truth for the firm.

All data is fully synthetic. BINs/IINs are random 12-digit strings; counterparty
names are placeholders (companyA_supplier_001 etc.); amounts and dates are
sampled to roughly match KZ small-business profiles.

Outputs to ./data/:
  - {firm}_{bank}.{ext}              statement in that bank's format
  - {firm}_invoices.json             invoice ledger for the firm
  - {firm}_{bank}_ground_truth.json  per-transaction labels
  - dataset_index.json               index of all generated files
"""
from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Optional

import openpyxl

SEED = 42
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

FIRMS = ["companyA", "companyB", "companyC"]
BANKS = ["BankA", "BankB", "BankC"]

FIRM_PROFILES = {
    "companyA": {
        "tax_regime": "910",
        "monthly_revenue_range": (1_500_000, 3_500_000),
        "employees": 3,
        "n_customers": 18,
        "n_suppliers": 10,
    },
    "companyB": {
        "tax_regime": "100_300",
        "monthly_revenue_range": (8_000_000, 15_000_000),
        "employees": 12,
        "n_customers": 35,
        "n_suppliers": 22,
    },
    "companyC": {
        "tax_regime": "910",
        "monthly_revenue_range": (500_000, 1_200_000),
        "employees": 1,
        "n_customers": 9,
        "n_suppliers": 5,
    },
}

PERIOD_START = date(2026, 1, 1)
PERIOD_MONTHS = 6

# KNP (KZ payment-purpose code) — semantic categories
KNP_REVENUE_GOODS = "710"
KNP_REVENUE_SERVICES = "859"
KNP_EXPENSE_GOODS = "119"
KNP_EXPENSE_SERVICES = "121"
KNP_SALARY = "851"
KNP_TAX = "911"
KNP_SOCIAL = "916"
KNP_BANK_FEE = "990"
KNP_REFUND = "344"          # возврат денежных средств
KNP_INTERNAL = "542"        # перевод между собственными счетами
KNP_POS = "812"             # эквайринг / поступления по POS-терминалу
KNP_LOAN = "631"            # выплата процентов по кредиту


@dataclass
class Counterparty:
    bin: str
    name: str
    role: str            # 'customer' or 'supplier' or 'employee' or 'tax' or 'bank'
    is_vat_payer: bool   # affects FNO 300 mapping


@dataclass
class Invoice:
    invoice_id: str
    counterparty_bin: str
    counterparty_name: str
    issue_date: str       # ISO
    expected_amount: float
    direction: str        # 'incoming' (we receive money) or 'outgoing' (we pay)


@dataclass
class TxLabel:
    tx_id: str
    true_bin: Optional[str]
    true_invoice_id: Optional[str]
    true_fno_category: str
    true_amount: float
    true_date: str
    true_direction: str   # 'credit' / 'debit'


@dataclass
class StatementRow:
    """Internal canonical row before format-specific rendering."""
    tx_id: str
    posted_date: str
    amount: float          # signed: + credit, - debit
    raw_purpose: str
    knp: str
    kbe: str
    counterparty_name_raw: str


# ---------------------------------------------------------------------------
# Utility generators
# ---------------------------------------------------------------------------
def make_rng(firm: str) -> random.Random:
    return random.Random(SEED + sum(ord(c) for c in firm))


def gen_bin(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(12))


def gen_iin(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(12))


def gen_invoice_id(rng: random.Random, prefix: str = "INV") -> str:
    return f"{prefix}-{rng.randint(10000, 99999)}"


def add_days(d: date, n: int) -> date:
    return d + timedelta(days=n)


# ---------------------------------------------------------------------------
# Counterparty + invoice generation
# ---------------------------------------------------------------------------
def build_counterparties(firm: str, profile: dict, rng: random.Random) -> dict[str, list[Counterparty]]:
    customers = [
        Counterparty(
            bin=gen_bin(rng),
            name=f"{firm}_customer_{i:03d}",
            role="customer",
            is_vat_payer=rng.random() < 0.55,
        )
        for i in range(profile["n_customers"])
    ]
    suppliers = [
        Counterparty(
            bin=gen_bin(rng),
            name=f"{firm}_supplier_{i:03d}",
            role="supplier",
            is_vat_payer=rng.random() < 0.45,
        )
        for i in range(profile["n_suppliers"])
    ]
    employees = [
        Counterparty(
            bin=gen_iin(rng),
            name=f"{firm}_employee_{i:03d}",
            role="employee",
            is_vat_payer=False,
        )
        for i in range(profile["employees"])
    ]
    tax_authority = Counterparty(
        bin="940140000582",  # placeholder synthetic BIN, not real
        name="state_revenue_committee",
        role="tax",
        is_vat_payer=False,
    )
    bank = Counterparty(
        bin="000000000000",
        name="bank_internal",
        role="bank",
        is_vat_payer=False,
    )
    return {
        "customers": customers,
        "suppliers": suppliers,
        "employees": employees,
        "tax": [tax_authority],
        "bank": [bank],
    }


def build_invoices(firm: str, profile: dict, parties: dict, rng: random.Random) -> list[Invoice]:
    rev_lo, rev_hi = profile["monthly_revenue_range"]
    invoices: list[Invoice] = []
    for month in range(PERIOD_MONTHS):
        n_in = rng.randint(8, 20) if firm != "companyC" else rng.randint(4, 10)
        n_out = rng.randint(6, 15) if firm != "companyC" else rng.randint(3, 7)
        for _ in range(n_in):
            cust = rng.choice(parties["customers"])
            amount = round(rng.uniform(rev_lo / max(n_in, 1), rev_hi / max(n_in, 1)), -2)
            d = add_days(PERIOD_START, month * 30 + rng.randint(0, 27))
            invoices.append(Invoice(
                invoice_id=gen_invoice_id(rng, prefix="INV"),
                counterparty_bin=cust.bin,
                counterparty_name=cust.name,
                issue_date=d.isoformat(),
                expected_amount=amount,
                direction="incoming",
            ))
        for _ in range(n_out):
            sup = rng.choice(parties["suppliers"])
            amount = round(rng.uniform(50_000, 800_000), -2)
            d = add_days(PERIOD_START, month * 30 + rng.randint(0, 27))
            invoices.append(Invoice(
                invoice_id=gen_invoice_id(rng, prefix="BILL"),
                counterparty_bin=sup.bin,
                counterparty_name=sup.name,
                issue_date=d.isoformat(),
                expected_amount=amount,
                direction="outgoing",
            ))
    return invoices


# ---------------------------------------------------------------------------
# Purpose-text templates (with realistic noise)
# ---------------------------------------------------------------------------
def render_purpose_incoming(inv: Invoice, rng: random.Random) -> str:
    bin_field = ""
    bin_present = rng.random() > 0.18  # 82% have BIN in purpose
    if bin_present:
        if rng.random() < 0.05:
            # injected typo: drop one digit
            bin_field = f", БИН {inv.counterparty_bin[:-1]}"
        else:
            bin_field = f", БИН {inv.counterparty_bin}"

    template = rng.choice([
        "Оплата по счёту №{iid} от {dt}{bin}, {name}",
        "Поступление по сч. {iid} от {dt}{bin}, плательщик {name}",
        "Зачисление по дог. {iid} от {dt}{bin}",
        "Оплата сч {iid} {dt}{bin} {name}",
    ])
    return template.format(iid=inv.invoice_id, dt=inv.issue_date, bin=bin_field, name=inv.counterparty_name)


def render_purpose_outgoing(inv: Invoice, rng: random.Random) -> str:
    bin_present = rng.random() > 0.10
    bin_field = f", БИН {inv.counterparty_bin}" if bin_present else ""
    template = rng.choice([
        "Оплата по счёту-фактуре №{iid} от {dt}{bin}, получатель {name}",
        "Перечисление по дог. {iid} от {dt}{bin}, {name}",
        "Оплата за товары/услуги по сч.{iid}{bin}",
    ])
    return template.format(iid=inv.invoice_id, dt=inv.issue_date, bin=bin_field, name=inv.counterparty_name)


def render_purpose_salary(emp: Counterparty, period_label: str, rng: random.Random) -> str:
    iin_present = rng.random() > 0.05
    iin_field = f", ИИН {emp.bin}" if iin_present else ""
    template = rng.choice([
        "Перечисление з/п за {p}{iin}, {name}",
        "Заработная плата сотруднику {name} за {p}{iin}",
        "Выплата заработной платы за период {p}{iin} - {name}",
    ])
    return template.format(p=period_label, iin=iin_field, name=emp.name)


def render_purpose_tax(category: str, period_label: str, rng: random.Random) -> str:
    return rng.choice([
        f"Уплата налога {category} за {period_label} в бюджет",
        f"Перечисление {category} за период {period_label}",
        f"Налоги: {category}, {period_label}",
    ])


def render_purpose_bank_fee(rng: random.Random) -> str:
    return rng.choice([
        "Комиссия банка за перевод",
        "Комиссия за расчётно-кассовое обслуживание",
        "Удержание комиссии по тарифу банка",
    ])


# ---------------------------------------------------------------------------
# Build the canonical statement: one StatementRow per real-world transaction
# ---------------------------------------------------------------------------
def build_statement(firm: str, parties: dict, invoices: list[Invoice], profile: dict,
                    rng: random.Random) -> tuple[list[StatementRow], list[TxLabel]]:
    rows: list[StatementRow] = []
    labels: list[TxLabel] = []
    tx_counter = 0

    def next_tx_id() -> str:
        nonlocal tx_counter
        tx_counter += 1
        return f"{firm}-tx-{tx_counter:05d}"

    # 1. Payments matching invoices (mostly full, some partial / over)
    for inv in invoices:
        # 8% chance the invoice is unpaid this period
        if rng.random() < 0.08:
            continue
        pay_date = add_days(date.fromisoformat(inv.issue_date), rng.randint(0, 21))
        # 10% partial, 5% overpaid, rest full
        r = rng.random()
        if r < 0.10:
            paid = round(inv.expected_amount * rng.uniform(0.4, 0.85), -2)
        elif r < 0.15:
            paid = round(inv.expected_amount * rng.uniform(1.02, 1.10), -2)
        else:
            paid = inv.expected_amount

        if inv.direction == "incoming":
            purpose = render_purpose_incoming(inv, rng)
            knp = KNP_REVENUE_GOODS if rng.random() < 0.6 else KNP_REVENUE_SERVICES
            kbe = "17"
            fno_cat = "910_revenue" if profile["tax_regime"] == "910" else "100_revenue"
            signed = +paid
        else:
            purpose = render_purpose_outgoing(inv, rng)
            knp = KNP_EXPENSE_GOODS if rng.random() < 0.55 else KNP_EXPENSE_SERVICES
            kbe = "17"
            cust_party = next((c for c in parties["suppliers"] if c.bin == inv.counterparty_bin), None)
            if cust_party and cust_party.is_vat_payer and profile["tax_regime"] == "100_300":
                fno_cat = "300_vat_in"
            elif knp == KNP_EXPENSE_GOODS:
                fno_cat = "910_expense_goods" if profile["tax_regime"] == "910" else "100_expense_goods"
            else:
                fno_cat = "910_expense_services" if profile["tax_regime"] == "910" else "100_expense_services"
            signed = -paid

        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_date.isoformat(), amount=signed,
            raw_purpose=purpose, knp=knp, kbe=kbe,
            counterparty_name_raw=inv.counterparty_name,
        ))
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=inv.counterparty_bin, true_invoice_id=inv.invoice_id,
            true_fno_category=fno_cat, true_amount=signed, true_date=pay_date.isoformat(),
            true_direction="credit" if signed > 0 else "debit",
        ))

    # 2. Salary payments — monthly per employee
    for month in range(PERIOD_MONTHS):
        period_label = f"{month + 1:02d}.2026"
        pay_day = add_days(PERIOD_START, month * 30 + 25)
        for emp in parties["employees"]:
            gross = rng.choice([180_000, 220_000, 280_000, 320_000, 400_000])
            net = round(gross * 0.81, -2)
            purpose = render_purpose_salary(emp, period_label, rng)
            tx_id = next_tx_id()
            rows.append(StatementRow(
                tx_id=tx_id, posted_date=pay_day.isoformat(), amount=-net,
                raw_purpose=purpose, knp=KNP_SALARY, kbe="19",
                counterparty_name_raw=emp.name,
            ))
            labels.append(TxLabel(
                tx_id=tx_id, true_bin=emp.bin, true_invoice_id=None,
                true_fno_category="200_salary", true_amount=-net,
                true_date=pay_day.isoformat(), true_direction="debit",
            ))

    # 3. Tax payments — monthly bundle
    tax_authority = parties["tax"][0]
    for month in range(PERIOD_MONTHS):
        period_label = f"{month + 1:02d}.2026"
        pay_day = add_days(PERIOD_START, month * 30 + 23)
        for cat, label in [
            ("ИПН", "tax_payment"), ("ОПВ", "tax_payment"),
            ("СО", "tax_payment"), ("ВОСМС", "tax_payment"),
        ]:
            amt = round(rng.uniform(40_000, 250_000), -2)
            purpose = render_purpose_tax(cat, period_label, rng)
            tx_id = next_tx_id()
            rows.append(StatementRow(
                tx_id=tx_id, posted_date=pay_day.isoformat(), amount=-amt,
                raw_purpose=purpose, knp=KNP_TAX if cat == "ИПН" else KNP_SOCIAL, kbe="11",
                counterparty_name_raw=tax_authority.name,
            ))
            labels.append(TxLabel(
                tx_id=tx_id, true_bin=tax_authority.bin, true_invoice_id=None,
                true_fno_category="tax_payment", true_amount=-amt,
                true_date=pay_day.isoformat(), true_direction="debit",
            ))

    # 4. Bank fees
    for month in range(PERIOD_MONTHS):
        for _ in range(rng.randint(2, 5)):
            pay_day = add_days(PERIOD_START, month * 30 + rng.randint(0, 27))
            amt = round(rng.uniform(500, 8_000), -2)
            tx_id = next_tx_id()
            rows.append(StatementRow(
                tx_id=tx_id, posted_date=pay_day.isoformat(), amount=-amt,
                raw_purpose=render_purpose_bank_fee(rng), knp=KNP_BANK_FEE, kbe="17",
                counterparty_name_raw="bank_internal",
            ))
            labels.append(TxLabel(
                tx_id=tx_id, true_bin="000000000000", true_invoice_id=None,
                true_fno_category="bank_fee", true_amount=-amt,
                true_date=pay_day.isoformat(), true_direction="debit",
            ))

    # 5. Customer refunds (we paid customer back for cancelled order)
    n_cust_refunds = rng.randint(2, 6) if firm != "companyC" else rng.randint(0, 2)
    for _ in range(n_cust_refunds):
        cust = rng.choice(parties["customers"])
        amt = round(rng.uniform(40_000, 400_000), -2)
        pay_day = add_days(PERIOD_START, rng.randint(0, PERIOD_MONTHS * 30 - 1))
        bin_field = f", БИН {cust.bin}" if rng.random() > 0.15 else ""
        purpose = rng.choice([
            f"Возврат денежных средств по сч.{gen_invoice_id(rng)}{bin_field}, {cust.name}",
            f"Возврат предоплаты по дог.{gen_invoice_id(rng)}{bin_field}, отмена заказа",
            f"Возврат покупателю{bin_field}, {cust.name}",
        ])
        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_day.isoformat(), amount=-amt,
            raw_purpose=purpose, knp=KNP_REFUND, kbe="17",
            counterparty_name_raw=cust.name,
        ))
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=cust.bin, true_invoice_id=None,
            true_fno_category="refund_out", true_amount=-amt,
            true_date=pay_day.isoformat(), true_direction="debit",
        ))

    # 6. Supplier refunds (supplier returned overpayment)
    n_sup_refunds = rng.randint(1, 4)
    for _ in range(n_sup_refunds):
        sup = rng.choice(parties["suppliers"])
        amt = round(rng.uniform(20_000, 200_000), -2)
        pay_day = add_days(PERIOD_START, rng.randint(0, PERIOD_MONTHS * 30 - 1))
        bin_field = f", БИН {sup.bin}" if rng.random() > 0.10 else ""
        purpose = rng.choice([
            f"Возврат от поставщика{bin_field}, {sup.name}",
            f"Возврат излишне перечисленных средств{bin_field}",
            f"Возврат предоплаты поставщиком{bin_field}, корректировка по сч.{gen_invoice_id(rng)}",
        ])
        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_day.isoformat(), amount=+amt,
            raw_purpose=purpose, knp=KNP_REFUND, kbe="17",
            counterparty_name_raw=sup.name,
        ))
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=sup.bin, true_invoice_id=None,
            true_fno_category="refund_in", true_amount=+amt,
            true_date=pay_day.isoformat(), true_direction="credit",
        ))

    # 7. Tax overpayment refunds (rare)
    if rng.random() < 0.7:  # 70% of firms got at least one refund
        n_tax_refunds = rng.randint(1, 2)
        for _ in range(n_tax_refunds):
            amt = round(rng.uniform(15_000, 80_000), -2)
            pay_day = add_days(PERIOD_START, rng.randint(60, PERIOD_MONTHS * 30 - 1))
            cat = rng.choice(["ИПН", "НДС", "ОПВ", "СН"])
            purpose = rng.choice([
                f"Возврат излишне уплаченного налога {cat} согласно письму КГД",
                f"Возврат переплаты по {cat} из бюджета",
            ])
            tx_id = next_tx_id()
            rows.append(StatementRow(
                tx_id=tx_id, posted_date=pay_day.isoformat(), amount=+amt,
                raw_purpose=purpose, knp=KNP_REFUND, kbe="11",
                counterparty_name_raw=parties["tax"][0].name,
            ))
            labels.append(TxLabel(
                tx_id=tx_id, true_bin=parties["tax"][0].bin, true_invoice_id=None,
                true_fno_category="tax_refund", true_amount=+amt,
                true_date=pay_day.isoformat(), true_direction="credit",
            ))

    # 8. Internal transfers (own-account moves) — typically pairs (out, in) within 1 day
    own_account = "KZ" + "".join(str(rng.randint(0, 9)) for _ in range(18))
    n_transfers = rng.randint(2, 5) * PERIOD_MONTHS // 3
    for _ in range(n_transfers):
        amt = round(rng.uniform(100_000, 1_500_000), -2)
        pay_day = add_days(PERIOD_START, rng.randint(0, PERIOD_MONTHS * 30 - 2))
        sign = rng.choice([+1, -1])
        purpose = rng.choice([
            f"Перевод между собственными счетами на {own_account}",
            f"Внутренний перевод между счетами организации, IBAN {own_account}",
            f"Пополнение собственного счёта {own_account}",
        ])
        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_day.isoformat(), amount=sign * amt,
            raw_purpose=purpose, knp=KNP_INTERNAL, kbe="17",
            counterparty_name_raw="own_account",
        ))
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=None, true_invoice_id=None,
            true_fno_category="internal_transfer", true_amount=sign * amt,
            true_date=pay_day.isoformat(), true_direction="credit" if sign > 0 else "debit",
        ))

    # 9. POS acquiring settlements (daily for retail companyA only)
    if firm == "companyA":
        for day_off in range(0, PERIOD_MONTHS * 30, rng.choice([1, 1, 2])):
            pay_day = add_days(PERIOD_START, day_off)
            gross = round(rng.uniform(35_000, 280_000), -2)
            fee = round(gross * 0.012, -1)  # ~1.2% acquiring fee
            net = gross - fee
            purpose = (f"Расчёт по эквайрингу за {pay_day.isoformat()}, "
                       f"выручка {gross:,.0f}, комиссия {fee:,.0f}")
            tx_id = next_tx_id()
            rows.append(StatementRow(
                tx_id=tx_id, posted_date=pay_day.isoformat(), amount=+net,
                raw_purpose=purpose, knp=KNP_POS, kbe="17",
                counterparty_name_raw="bank_acquiring",
            ))
            labels.append(TxLabel(
                tx_id=tx_id, true_bin=None, true_invoice_id=None,
                true_fno_category="pos_settlement", true_amount=+net,
                true_date=pay_day.isoformat(), true_direction="credit",
            ))

    # 10. Loan interest (monthly for companyB only — they have an LLP credit line)
    if firm == "companyB":
        for month in range(PERIOD_MONTHS):
            pay_day = add_days(PERIOD_START, month * 30 + 5)
            principal = round(rng.uniform(180_000, 350_000), -2)
            interest = round(rng.uniform(45_000, 90_000), -2)
            for amt, kind in [(principal, "погашение основного долга"),
                              (interest, "уплата процентов")]:
                purpose = (f"Ежемесячный платёж по кредитному договору КД-2025-0042: "
                           f"{kind} за {month + 1:02d}.2026")
                tx_id = next_tx_id()
                rows.append(StatementRow(
                    tx_id=tx_id, posted_date=pay_day.isoformat(), amount=-amt,
                    raw_purpose=purpose, knp=KNP_LOAN, kbe="17",
                    counterparty_name_raw="creditor_bank",
                ))
                labels.append(TxLabel(
                    tx_id=tx_id, true_bin=None, true_invoice_id=None,
                    true_fno_category="loan_payment", true_amount=-amt,
                    true_date=pay_day.isoformat(), true_direction="debit",
                ))

    # 11. Multi-BIN purposes — third-party intermediated payment (~3 per firm)
    for _ in range(rng.randint(2, 4)):
        cust = rng.choice(parties["customers"])
        third_party_bin = gen_bin(rng)
        amt = round(rng.uniform(80_000, 600_000), -2)
        pay_day = add_days(PERIOD_START, rng.randint(0, PERIOD_MONTHS * 30 - 1))
        purpose = (f"Оплата по сч.{gen_invoice_id(rng)} от {pay_day.isoformat()}, "
                   f"плательщик ИИН {third_party_bin} (агент), "
                   f"в пользу {cust.name}, БИН получателя {cust.bin}")
        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_day.isoformat(), amount=+amt,
            raw_purpose=purpose, knp=KNP_REVENUE_SERVICES, kbe="17",
            counterparty_name_raw=cust.name,
        ))
        # Note: ground truth says the *real* counterparty is the customer,
        # not the agent. The regex extractor will likely grab the first BIN
        # (the agent), which becomes a structural FN for our extractor.
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=cust.bin, true_invoice_id=None,
            true_fno_category="910_revenue" if profile["tax_regime"] == "910" else "100_revenue",
            true_amount=+amt, true_date=pay_day.isoformat(), true_direction="credit",
        ))

    # 12. Generic noise — unidentifiable / ambiguous (kept from earlier version)
    for _ in range(rng.randint(4, 9)):
        pay_day = add_days(PERIOD_START, rng.randint(0, PERIOD_MONTHS * 30 - 1))
        amt = round(rng.uniform(10_000, 200_000), -2)
        sign = rng.choice([+1, -1])
        if rng.random() < 0.5:
            purpose = rng.choice([
                "Зачисление средств",
                "Корректировка остатка",
                "Прочие операции по счёту",
            ])
            true_bin = None
        else:
            wrong_bin = gen_bin(rng)
            purpose = f"Поступление по контракту, БИН {wrong_bin}"
            true_bin = None
        tx_id = next_tx_id()
        rows.append(StatementRow(
            tx_id=tx_id, posted_date=pay_day.isoformat(), amount=sign * amt,
            raw_purpose=purpose, knp="000", kbe="17",
            counterparty_name_raw="unknown",
        ))
        labels.append(TxLabel(
            tx_id=tx_id, true_bin=true_bin, true_invoice_id=None,
            true_fno_category="other", true_amount=sign * amt,
            true_date=pay_day.isoformat(), true_direction="credit" if sign > 0 else "debit",
        ))

    # 13. KNP-code corruption — ~7% of rows arrive with KNP missing
    # (rendered "000") and ~3% with a plausibly-wrong KNP. This breaks the
    # otherwise-circular link between the generator's KNP labels and the
    # rule-based classifier, forcing the classifier to depend on the sign
    # of the amount, the counterparty role, and purpose-text cues.
    knp_pool = [KNP_REVENUE_GOODS, KNP_REVENUE_SERVICES,
                KNP_EXPENSE_GOODS, KNP_EXPENSE_SERVICES,
                KNP_SALARY, KNP_TAX, KNP_SOCIAL, KNP_BANK_FEE,
                KNP_REFUND, KNP_INTERNAL, KNP_POS, KNP_LOAN]
    for r in rows:
        roll = rng.random()
        if roll < 0.07:
            r.knp = "000"
        elif roll < 0.10:
            wrong_pool = [k for k in knp_pool if k != r.knp]
            r.knp = rng.choice(wrong_pool)

    # Sort by date for realism
    paired = sorted(zip(rows, labels), key=lambda x: x[0].posted_date)
    rows = [p[0] for p in paired]
    labels = [p[1] for p in paired]
    return rows, labels


# ---------------------------------------------------------------------------
# Bank-format renderers
# ---------------------------------------------------------------------------
def render_bankA(firm: str, rows: list[StatementRow], path: Path) -> None:
    """BankA — fixed-width PDF-style printout. Single Amount column with a
    D/C flag (debit or credit) — common in real KZ bank PDF exports.

    Injects modest OCR-style noise on a small fraction of rows to mimic
    the kinds of corruption observed when scanned PDFs are processed by
    Tesseract (`smith2007tesseract`).
    """
    rng = random.Random(SEED + 7777 + sum(ord(c) for c in firm))
    lines = []
    lines.append("=" * 120)
    lines.append(f"  BANK A  --  Statement printout for account holder: {firm}")
    lines.append(f"  Period: {PERIOD_START.isoformat()} -- {add_days(PERIOD_START, PERIOD_MONTHS * 30 - 1).isoformat()}")
    lines.append(f"  Currency: KZT")
    lines.append("=" * 120)
    lines.append("Date        Doc                          Amount  D/C  KNP  KBe  Purpose")
    lines.append("-" * 120)
    for r in rows:
        amt = f"{abs(r.amount):,.2f}"
        flag = "C" if r.amount > 0 else "D"
        purpose = r.raw_purpose
        date_str = r.posted_date

        # OCR noise type 1: 'O' for '0' inside BIN/IIN tokens in the purpose
        # (~3% of rows that contain a BIN string)
        if "БИН " in purpose or "ИИН " in purpose:
            if rng.random() < 0.03:
                # Find the 12-digit token after the label and corrupt one digit
                purpose = re.sub(
                    r"((?:БИН|ИИН)\s+)(\d{12})",
                    lambda m: m.group(1) + m.group(2)[:5] + "O" + m.group(2)[6:],
                    purpose, count=1,
                )

        # OCR noise type 2: year-digit OCR confusion 2->Z, 0->O (~3% of rows)
        # — always corrupts because every row's year starts with "20"; the
        # downstream date parser fails and the row is skipped, mirroring the
        # behaviour of a strict pipeline reading a noisy scanned PDF.
        if rng.random() < 0.03:
            date_str = "2" + rng.choice(["O", "Z", "8"]) + date_str[2:]

        # OCR noise type 3: rare layout collapse where the D/C flag is glued
        # onto the amount (~3% of rows) — regex no longer matches, skipped.
        if rng.random() < 0.03:
            line = (
                f"{date_str:<12}{r.tx_id:<25}{amt:>14}{flag}    {r.knp:>3}  "
                f"{r.kbe:>3}  {purpose}"
            )
        else:
            line = (
                f"{date_str:<12}{r.tx_id:<25}{amt:>14}  {flag:>3}  {r.knp:>3}  "
                f"{r.kbe:>3}  {purpose}"
            )
        lines.append(line)
    lines.append("-" * 120)
    lines.append(f"  END OF STATEMENT  --  total rows: {len(rows)}")
    path.write_text("\n".join(lines), encoding="utf-8")


def render_bankB(firm: str, rows: list[StatementRow], path: Path) -> None:
    """BankB — XLSX with multi-row header (real Halyk-style)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "statement"
    ws["A1"] = f"Bank B export -- {firm}"
    ws["A2"] = f"Period: {PERIOD_START} to {add_days(PERIOD_START, PERIOD_MONTHS * 30 - 1)}"
    ws["A3"] = "Currency: KZT"
    headers = ["Дата", "Документ", "Дебет", "Кредит", "КНП", "КБе", "Контрагент", "Назначение платежа"]
    for col, h in enumerate(headers, start=1):
        ws.cell(row=5, column=col, value=h)
    for i, r in enumerate(rows, start=6):
        ws.cell(row=i, column=1, value=r.posted_date)
        ws.cell(row=i, column=2, value=r.tx_id)
        ws.cell(row=i, column=3, value=-r.amount if r.amount < 0 else None)
        ws.cell(row=i, column=4, value=r.amount if r.amount > 0 else None)
        ws.cell(row=i, column=5, value=r.knp)
        ws.cell(row=i, column=6, value=r.kbe)
        ws.cell(row=i, column=7, value=r.counterparty_name_raw)
        ws.cell(row=i, column=8, value=r.raw_purpose)
    wb.save(path)


def render_bankC(firm: str, rows: list[StatementRow], path: Path) -> None:
    """BankC — semicolon-delimited CSV, single concatenated description column."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([f"# BankC export {firm}"])
        w.writerow(["date", "doc_id", "amount", "knp_kbe", "description"])
        for r in rows:
            knp_kbe = f"{r.knp}/{r.kbe}"
            description = f"{r.counterparty_name_raw} || {r.raw_purpose}"
            w.writerow([r.posted_date, r.tx_id, f"{r.amount:.2f}", knp_kbe, description])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    index = {"firms": {}, "files": []}
    for firm in FIRMS:
        profile = FIRM_PROFILES[firm]
        rng = make_rng(firm)
        parties = build_counterparties(firm, profile, rng)
        invoices = build_invoices(firm, profile, parties, rng)
        rows, labels = build_statement(firm, parties, invoices, profile, rng)

        # Save invoices ground truth
        inv_path = DATA_DIR / f"{firm}_invoices.json"
        inv_path.write_text(json.dumps([asdict(i) for i in invoices], ensure_ascii=False, indent=2),
                            encoding="utf-8")

        # Render and save in 3 bank formats (same canonical rows, different files)
        bank_files = {}
        ext = {"BankA": "txt", "BankB": "xlsx", "BankC": "csv"}
        for bank in BANKS:
            stmt_path = DATA_DIR / f"{firm}_{bank}.{ext[bank]}"
            if bank == "BankA":
                render_bankA(firm, rows, stmt_path)
            elif bank == "BankB":
                render_bankB(firm, rows, stmt_path)
            elif bank == "BankC":
                render_bankC(firm, rows, stmt_path)
            bank_files[bank] = stmt_path.name

            label_path = DATA_DIR / f"{firm}_{bank}_ground_truth.json"
            label_path.write_text(json.dumps([asdict(l) for l in labels], ensure_ascii=False, indent=2),
                                  encoding="utf-8")
            index["files"].append({
                "firm": firm, "bank": bank,
                "statement": stmt_path.name,
                "ground_truth": label_path.name,
                "n_transactions": len(rows),
            })

        index["firms"][firm] = {
            "tax_regime": profile["tax_regime"],
            "n_invoices": len(invoices),
            "n_transactions": len(rows),
            "bank_files": bank_files,
            "invoice_ground_truth": inv_path.name,
        }

    (DATA_DIR / "dataset_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(index['files'])} statement files in {DATA_DIR}")
    for firm, info in index["firms"].items():
        print(f"  {firm}: {info['n_transactions']} transactions, {info['n_invoices']} invoices, regime {info['tax_regime']}")


if __name__ == "__main__":
    main()
