"""
classifier.py

Rule-based classification of normalised transactions into the FNO-relevant
category that drives downstream tax-form line generation. The output label
space matches what `generate_synthetic_data.py` writes as ground truth:

    910_revenue              -- simplified-regime revenue line
    910_expense_goods        -- simplified-regime expense (goods)
    910_expense_services     -- simplified-regime expense (services)
    100_revenue              -- general-regime revenue
    100_expense_goods
    100_expense_services
    300_vat_in               -- VAT-bearing inbound (FNO 300)
    200_salary               -- payroll (FNO 200)
    tax_payment              -- transfers to state revenue committee
    bank_fee                 -- bank service charges
    other                    -- noise / unidentifiable

For every transaction we use:
    * KNP code (most informative when present and reliable)
    * sign of the amount (credit vs debit)
    * presence/format of BIN/IIN
    * counterparty role hint (firm tax regime determines which form)
"""
from __future__ import annotations

from typing import Optional

from parser import Transaction


# KNP semantic groups (mirror the constants in the data generator)
REVENUE_KNPS = {"710", "859"}
EXPENSE_GOODS_KNPS = {"119"}
EXPENSE_SERVICES_KNPS = {"121"}
SALARY_KNPS = {"851"}
TAX_KNPS = {"911", "916"}
BANK_FEE_KNPS = {"990"}
REFUND_KNPS = {"344"}
INTERNAL_KNPS = {"542"}
POS_KNPS = {"812"}
LOAN_KNPS = {"631"}

# Soft text cues used as a tiebreaker when KNP is missing or uninformative.
# Each cue list is searched against the lower-cased purpose string.
TAX_REFUND_CUES = ("излишне уплаченного налога", "переплаты по", "из бюджета")
REFUND_CUES = ("возврат денежных средств", "возврат предоплаты",
               "возврат от поставщика", "возврат покупателю",
               "возврат излишне перечисленных")
SALARY_CUES = ("заработная плат", "з/п", "перечисление з/п",
               "выплата заработной", "сотрудник")
TAX_CUES = ("уплата налога", "уплата ипн", "уплата опв", "уплата со",
            "уплата восмс", "перечисление ипн", "перечисление опв",
            "перечисление со", "перечисление восмс", "налоги:", "в бюджет")
BANK_FEE_CUES = ("комиссия банка", "расчётно-кассовое", "тарифу банка",
                 "удержание комиссии")
INTERNAL_CUES = ("между собственными счетами", "внутренний перевод",
                 "пополнение собственного", "iban kz")
POS_CUES = ("эквайринг", "расчёт по эквайрингу", "выручка")
LOAN_CUES = ("кредитному договору", "погашение основного долга",
             "уплата процентов")


def classify(tx: Transaction, firm_tax_regime: str,
             vat_bins: Optional[set[str]] = None) -> str:
    knp = tx.knp or ""
    purpose_low = (tx.raw_purpose or "").lower()
    vat_bins = vat_bins or set()

    if knp in BANK_FEE_KNPS:
        return "bank_fee"
    if knp in SALARY_KNPS:
        return "200_salary"
    if knp in INTERNAL_KNPS:
        return "internal_transfer"
    if knp in POS_KNPS:
        return "pos_settlement"
    if knp in LOAN_KNPS:
        return "loan_payment"

    if knp in REFUND_KNPS:
        # Distinguish tax refund from counterparty refund using purpose cues
        if any(c in purpose_low for c in TAX_REFUND_CUES):
            return "tax_refund"
        return "refund_in" if tx.amount > 0 else "refund_out"

    if knp in TAX_KNPS:
        return "tax_payment"

    if knp in REVENUE_KNPS and tx.amount > 0:
        return "910_revenue" if firm_tax_regime == "910" else "100_revenue"

    if knp in EXPENSE_GOODS_KNPS and tx.amount < 0:
        if firm_tax_regime == "100_300" and tx.extracted_bin in vat_bins:
            return "300_vat_in"
        return "910_expense_goods" if firm_tax_regime == "910" else "100_expense_goods"

    if knp in EXPENSE_SERVICES_KNPS and tx.amount < 0:
        if firm_tax_regime == "100_300" and tx.extracted_bin in vat_bins:
            return "300_vat_in"
        return "910_expense_services" if firm_tax_regime == "910" else "100_expense_services"

    # KNP missing or unknown — fall back to text cues. The order below is the
    # priority cascade: more specific (refunds, taxes, salary) before the
    # generic revenue/expense inference based on amount sign.
    if any(c in purpose_low for c in TAX_REFUND_CUES):
        return "tax_refund"
    if any(c in purpose_low for c in REFUND_CUES):
        return "refund_in" if tx.amount > 0 else "refund_out"
    if any(c in purpose_low for c in SALARY_CUES) and tx.amount < 0:
        return "200_salary"
    if any(c in purpose_low for c in TAX_CUES) and tx.amount < 0:
        return "tax_payment"
    if any(c in purpose_low for c in BANK_FEE_CUES):
        return "bank_fee"
    if any(c in purpose_low for c in INTERNAL_CUES):
        return "internal_transfer"
    if any(c in purpose_low for c in POS_CUES) and tx.amount > 0:
        return "pos_settlement"
    if any(c in purpose_low for c in LOAN_CUES) and tx.amount < 0:
        return "loan_payment"

    return "other"


def classify_all(txs: list[Transaction], firm_tax_regime: str,
                 vat_bins: Optional[set[str]] = None) -> list[str]:
    return [classify(t, firm_tax_regime, vat_bins) for t in txs]
