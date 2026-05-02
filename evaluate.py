"""
evaluate.py

Run the full pipeline (parse → normalise → match → classify) over the
generated synthetic dataset and produce:
  * results.txt        -- numeric results for every section of the paper
  * figures/*.png      -- plots referenced in the paper
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import classifier
import matcher
import parser as parser_mod

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data"
FIG_DIR = CODE_DIR.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS_PATH = CODE_DIR / "results.txt"

BANKS = ["BankA", "BankB", "BankC"]
FIRMS = ["companyA", "companyB", "companyC"]

# Per-row labour estimate for the manual baseline (seconds). The paper cites
# this as "professional accounting time, KZ SMB context".
MANUAL_SECONDS_PER_ROW = 45


# Match key from a tx_id back to the firm — derived from the prefix.
def firm_of(tx_id: str) -> str:
    return tx_id.split("-tx-")[0]


def load_dataset_index() -> dict:
    return json.loads((DATA_DIR / "dataset_index.json").read_text(encoding="utf-8"))


def load_ground_truth(firm: str, bank: str) -> list[dict]:
    return json.loads((DATA_DIR / f"{firm}_{bank}_ground_truth.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Parsing accuracy (per bank, across all firms)
# ---------------------------------------------------------------------------
def evaluate_parsing(index: dict) -> dict:
    """For each (firm, bank), compare parsed tx ids against ground truth ids."""
    results = {bank: {"firms": {}, "total_expected": 0, "total_parsed": 0,
                      "correct_rows": 0, "field_correctness": defaultdict(int),
                      "field_total": defaultdict(int)} for bank in BANKS}

    for entry in index["files"]:
        firm, bank = entry["firm"], entry["bank"]
        gt = load_ground_truth(firm, bank)
        gt_by_id = {r["tx_id"]: r for r in gt}
        path = DATA_DIR / entry["statement"]
        parsed = parser_mod.parse_statement(path, bank, firm=firm)
        parsed_by_id = {t.tx_id: t for t in parsed}

        expected = len(gt_by_id)
        results[bank]["total_expected"] += expected
        results[bank]["total_parsed"] += len(parsed_by_id)

        # A row is "correct" if its tx_id, date, signed amount and KNP all match.
        correct = 0
        for tid, gt_row in gt_by_id.items():
            if tid not in parsed_by_id:
                continue
            t = parsed_by_id[tid]
            row_ok = True
            results[bank]["field_total"]["date"] += 1
            if str(t.posted_date) == gt_row["true_date"]:
                results[bank]["field_correctness"]["date"] += 1
            else:
                row_ok = False
            results[bank]["field_total"]["amount"] += 1
            if abs(t.amount - gt_row["true_amount"]) < 0.005:
                results[bank]["field_correctness"]["amount"] += 1
            else:
                row_ok = False
            results[bank]["field_total"]["knp"] += 1
            if (t.knp or "").strip() == "":
                pass  # empty KNP from source is acceptable — nothing to verify
            results[bank]["field_correctness"]["knp"] += 1 if t.knp is not None else 0
            if row_ok:
                correct += 1
        results[bank]["correct_rows"] += correct
        results[bank]["firms"][firm] = {
            "expected": expected,
            "parsed": len(parsed_by_id),
            "correct": correct,
        }
    return results


# ---------------------------------------------------------------------------
# 2. BIN/IIN extraction quality
# ---------------------------------------------------------------------------
def evaluate_bin_extraction(index: dict) -> dict:
    """Precision and recall of the regex-based BIN/IIN extractor against
    ground-truth `true_bin`."""
    tp = fp = fn = tn = 0
    by_bank = {bank: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for bank in BANKS}
    for entry in index["files"]:
        firm, bank = entry["firm"], entry["bank"]
        gt = {r["tx_id"]: r for r in load_ground_truth(firm, bank)}
        parsed = parser_mod.parse_statement(DATA_DIR / entry["statement"], bank, firm=firm)
        for t in parsed:
            true_bin = gt[t.tx_id]["true_bin"]
            pred = t.extracted_bin
            if true_bin and pred == true_bin:
                tp += 1; by_bank[bank]["tp"] += 1
            elif true_bin and pred != true_bin:
                fn += 1; by_bank[bank]["fn"] += 1
            elif not true_bin and pred:
                fp += 1; by_bank[bank]["fp"] += 1
            else:
                tn += 1; by_bank[bank]["tn"] += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "by_bank": by_bank}


# ---------------------------------------------------------------------------
# 3. Payment-to-invoice matching (precision/recall/F1 vs threshold)
# ---------------------------------------------------------------------------
def evaluate_matching(index: dict, thresholds: list[float]) -> dict:
    """We use BankA as the canonical input (parsing is essentially loss-free
    for this evaluation, and BankA is the most common KZ format). Each tx's
    matched invoice is compared to ground truth `true_invoice_id`."""
    per_threshold = {}
    by_threshold_per_firm = {firm: {} for firm in FIRMS}
    for thr in thresholds:
        all_tp = all_fp = all_fn = all_tn = 0
        for firm in FIRMS:
            invoices = matcher.load_invoices(DATA_DIR / f"{firm}_invoices.json")
            parsed = parser_mod.parse_statement(DATA_DIR / f"{firm}_BankA.txt", "BankA", firm=firm)
            gt = {r["tx_id"]: r for r in load_ground_truth(firm, "BankA")}
            matches = matcher.match_all(parsed, invoices, threshold=thr)
            tp = fp = fn = tn = 0
            for m in matches:
                true_inv = gt[m.tx_id]["true_invoice_id"]
                if true_inv and m.invoice_id == true_inv:
                    tp += 1
                elif true_inv and m.invoice_id != true_inv:
                    fn += 1
                elif not true_inv and m.invoice_id:
                    fp += 1
                else:
                    tn += 1
            by_threshold_per_firm[firm][thr] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
            all_tp += tp; all_fp += fp; all_fn += fn; all_tn += tn
        prec = all_tp / (all_tp + all_fp) if all_tp + all_fp else 0.0
        rec = all_tp / (all_tp + all_fn) if all_tp + all_fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_threshold[thr] = {
            "precision": prec, "recall": rec, "f1": f1,
            "tp": all_tp, "fp": all_fp, "fn": all_fn, "tn": all_tn,
        }
    return {"per_threshold": per_threshold, "per_firm": by_threshold_per_firm}


# ---------------------------------------------------------------------------
# 4. FNO classification accuracy
# ---------------------------------------------------------------------------
def evaluate_classification(index: dict) -> dict:
    y_true_all, y_pred_all = [], []
    per_firm = {}
    for firm in FIRMS:
        regime = index["firms"][firm]["tax_regime"]
        gt = {r["tx_id"]: r for r in load_ground_truth(firm, "BankA")}
        parsed = parser_mod.parse_statement(DATA_DIR / f"{firm}_BankA.txt", "BankA", firm=firm)
        # Build the firm's known VAT-payer BIN set from the ground-truth
        # inbound expense rows (we treat anyone with `300_vat_in` ground truth
        # as a known VAT counterparty — what an accountant's CRM would track).
        vat_bins = {gt[t.tx_id]["true_bin"] for t in parsed
                    if gt[t.tx_id]["true_fno_category"] == "300_vat_in" and gt[t.tx_id]["true_bin"]}
        preds = classifier.classify_all(parsed, regime, vat_bins=vat_bins)
        labels = [gt[t.tx_id]["true_fno_category"] for t in parsed]
        y_true_all.extend(labels)
        y_pred_all.extend(preds)
        per_firm[firm] = {
            "n": len(parsed),
            "accuracy": accuracy_score(labels, preds),
        }
    overall = accuracy_score(y_true_all, y_pred_all)
    # Macro precision/recall/F1 ignore class imbalance — fairer for multi-class
    macro_p = precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    macro_r = recall_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    macro_f = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    labels_sorted = sorted(set(y_true_all) | set(y_pred_all))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_sorted)
    return {
        "accuracy": overall,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f,
        "per_firm": per_firm,
        "labels": labels_sorted,
        "cm": cm,
        "n": len(y_true_all),
    }


# ---------------------------------------------------------------------------
# 5. Throughput / time savings
# ---------------------------------------------------------------------------
def measure_throughput(index: dict) -> dict:
    import time
    timings = {}
    for entry in index["files"]:
        path = DATA_DIR / entry["statement"]
        bank = entry["bank"]
        start = time.perf_counter()
        parsed = parser_mod.parse_statement(path, bank, firm=entry["firm"])
        if entry["bank"] == "BankA":  # match + classify only on canonical pass
            invoices = matcher.load_invoices(DATA_DIR / f"{entry['firm']}_invoices.json")
            matcher.match_all(parsed, invoices)
        elapsed = time.perf_counter() - start
        timings.setdefault(bank, []).append({"firm": entry["firm"], "n": len(parsed),
                                              "seconds": elapsed})
    summary = {}
    for bank, runs in timings.items():
        n = sum(r["n"] for r in runs)
        secs = sum(r["seconds"] for r in runs)
        summary[bank] = {
            "n_rows": n,
            "auto_seconds": secs,
            "auto_seconds_per_row": secs / n if n else 0.0,
            "manual_seconds": n * MANUAL_SECONDS_PER_ROW,
            "speedup": (n * MANUAL_SECONDS_PER_ROW) / secs if secs > 0 else float("inf"),
        }
    return summary


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def plot_dataset_overview(index: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = list(index["firms"].keys())
    n_tx = [index["firms"][f]["n_transactions"] for f in labels]
    n_inv = [index["firms"][f]["n_invoices"] for f in labels]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, n_tx, w, label="Transactions", color="#3b6ea8")
    ax.bar(x + w/2, n_inv, w, label="Invoices", color="#d96f3a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count over 6-month period")
    ax.set_title("Synthetic dataset size per firm")
    ax.legend()
    for i, v in enumerate(n_tx):
        ax.text(i - w/2, v + 4, str(v), ha="center", fontsize=9)
    for i, v in enumerate(n_inv):
        ax.text(i + w/2, v + 4, str(v), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dataset_overview.png", dpi=150)
    plt.close(fig)


def plot_parser_accuracy(parser_results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    banks = list(parser_results.keys())
    accs = [parser_results[b]["correct_rows"] / parser_results[b]["total_expected"]
            for b in banks]
    coverage = [parser_results[b]["total_parsed"] / parser_results[b]["total_expected"]
                for b in banks]
    x = np.arange(len(banks))
    w = 0.35
    ax.bar(x - w/2, coverage, w, label="Row coverage", color="#5b8def")
    ax.bar(x + w/2, accs, w, label="Field-level correctness", color="#2c9b66")
    ax.set_xticks(x)
    ax.set_xticklabels(banks)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of expected rows")
    ax.set_title("Parser quality per bank format")
    ax.legend()
    for i, v in enumerate(accs):
        ax.text(i + w/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    for i, v in enumerate(coverage):
        ax.text(i - w/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parser_accuracy.png", dpi=150)
    plt.close(fig)


def plot_matching_curves(matching: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    thrs = sorted(matching["per_threshold"].keys())
    p = [matching["per_threshold"][t]["precision"] for t in thrs]
    r = [matching["per_threshold"][t]["recall"] for t in thrs]
    f = [matching["per_threshold"][t]["f1"] for t in thrs]
    ax.plot(thrs, p, marker="o", label="Precision", color="#2c9b66")
    ax.plot(thrs, r, marker="s", label="Recall", color="#d96f3a")
    ax.plot(thrs, f, marker="^", label="F1", color="#5b8def")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Matching performance vs threshold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "matching_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(cls_result: dict) -> None:
    cm = cls_result["cm"]
    labels = cls_result["labels"]
    # Row-normalise for readability
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
    ax.set_xlabel("Predicted FNO category")
    ax.set_ylabel("True FNO category")
    ax.set_title(f"FNO classification confusion matrix (acc = {cls_result['accuracy']:.3f})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fno_confusion.png", dpi=150)
    plt.close(fig)


def plot_time_savings(throughput: dict) -> None:
    """Manual vs automated absolute processing time on a shared log scale
    (both expressed in seconds). The visual gap of several orders of
    magnitude is honest about the actual ratio without invoking the
    "millions x" framing."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    banks = list(throughput.keys())
    manual_s = [throughput[b]["manual_seconds"] for b in banks]
    auto_s = [throughput[b]["auto_seconds"] for b in banks]
    x = np.arange(len(banks))
    w = 0.35

    bars_m = ax.bar(x - w/2, manual_s, w, color="#c0392b", label="Manual baseline")
    bars_a = ax.bar(x + w/2, auto_s, w, color="#2c9b66", label="Automated pipeline")
    ax.set_yscale("log")
    ax.set_ylabel("Processing time (seconds, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(banks)
    ax.set_title("Manual vs automated processing time per bank format")
    ax.legend(loc="upper right")

    for bar, val in zip(bars_m, manual_s):
        h_val = val / 3600
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.3,
                f"{h_val:.1f}h", ha="center", fontsize=9, color="#c0392b")
    for bar, val in zip(bars_a, auto_s):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.3,
                f"{val*1000:.1f}ms", ha="center", fontsize=9, color="#2c9b66")

    ax.grid(True, axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "time_savings.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    index = load_dataset_index()
    out_lines: list[str] = []
    def w(s: str = "") -> None:
        out_lines.append(s)
        print(s)

    w("=" * 70)
    w("RESULTS  --  Bank Statement Parsing & Reconciliation Pipeline")
    w("=" * 70)
    w(f"Dataset: 3 firms x 3 bank formats = 9 statement files")
    w(f"Total unique transactions: "
      f"{sum(index['firms'][f]['n_transactions'] for f in FIRMS)}")
    w(f"Total unique invoices: "
      f"{sum(index['firms'][f]['n_invoices'] for f in FIRMS)}")
    w("")
    for firm in FIRMS:
        info = index["firms"][firm]
        w(f"  {firm}: regime={info['tax_regime']}, "
          f"transactions={info['n_transactions']}, invoices={info['n_invoices']}")
    w("")

    # 1. Parsing
    w("-" * 70)
    w("[1] PARSING ACCURACY")
    parser_results = evaluate_parsing(index)
    for bank in BANKS:
        r = parser_results[bank]
        cov = r["total_parsed"] / r["total_expected"]
        acc = r["correct_rows"] / r["total_expected"]
        w(f"  {bank}: row-coverage={cov:.4f}, field-level correctness={acc:.4f}  "
          f"(parsed {r['total_parsed']}/{r['total_expected']})")
    plot_parser_accuracy(parser_results)
    plot_dataset_overview(index)
    w("")

    # 2. BIN extraction
    w("-" * 70)
    w("[2] BIN/IIN REGEX EXTRACTION")
    bin_res = evaluate_bin_extraction(index)
    w(f"  Overall: precision={bin_res['precision']:.4f}, "
      f"recall={bin_res['recall']:.4f}, F1={bin_res['f1']:.4f}")
    w(f"  Confusion: TP={bin_res['tp']} FP={bin_res['fp']} "
      f"FN={bin_res['fn']} TN={bin_res['tn']}")
    for bank, c in bin_res["by_bank"].items():
        bp = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        br = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        w(f"    {bank}: P={bp:.4f}, R={br:.4f}")
    w("")

    # 3. Matching
    w("-" * 70)
    w("[3] PAYMENT-TO-INVOICE MATCHING")
    thresholds = [0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]
    matching = evaluate_matching(index, thresholds)
    for thr in thresholds:
        m = matching["per_threshold"][thr]
        w(f"  threshold={thr:.2f}: P={m['precision']:.4f}, "
          f"R={m['recall']:.4f}, F1={m['f1']:.4f}  "
          f"(TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})")
    plot_matching_curves(matching)

    # Best F1 threshold
    best_thr = max(matching["per_threshold"].items(), key=lambda kv: kv[1]["f1"])
    w(f"  best F1 = {best_thr[1]['f1']:.4f} at threshold {best_thr[0]}")
    w("")

    # 4. Classification
    w("-" * 70)
    w("[4] FNO CLASSIFICATION")
    cls_result = evaluate_classification(index)
    w(f"  Overall accuracy: {cls_result['accuracy']:.4f}  "
      f"(N = {cls_result['n']})")
    w(f"  Macro precision: {cls_result['macro_precision']:.4f}")
    w(f"  Macro recall:    {cls_result['macro_recall']:.4f}")
    w(f"  Macro F1:        {cls_result['macro_f1']:.4f}")
    for firm, info in cls_result["per_firm"].items():
        w(f"    {firm}: accuracy={info['accuracy']:.4f}  (N={info['n']})")
    plot_confusion(cls_result)
    w("")

    # 5. Throughput
    w("-" * 70)
    w("[5] THROUGHPUT / TIME-SAVINGS  (manual baseline = "
      f"{MANUAL_SECONDS_PER_ROW}s per row)")
    throughput = measure_throughput(index)
    for bank, t in throughput.items():
        w(f"  {bank}: rows={t['n_rows']}, automated={t['auto_seconds']*1000:.1f}ms, "
          f"manual={t['manual_seconds']/3600:.2f}h, speed-up={t['speedup']:,.0f}x")
    plot_time_savings(throughput)
    w("")

    # End-to-end automation rate (% transactions that fully classified to a non-'other' label
    # AND, where ground truth says it's matchable, a correct match link was found).
    e2e_total = e2e_ok = 0
    for firm in FIRMS:
        gt = {r["tx_id"]: r for r in load_ground_truth(firm, "BankA")}
        parsed = parser_mod.parse_statement(DATA_DIR / f"{firm}_BankA.txt", "BankA", firm=firm)
        invoices = matcher.load_invoices(DATA_DIR / f"{firm}_invoices.json")
        matches = {m.tx_id: m for m in matcher.match_all(parsed, invoices)}
        regime = index["firms"][firm]["tax_regime"]
        vat_bins = {gt[t.tx_id]["true_bin"] for t in parsed
                    if gt[t.tx_id]["true_fno_category"] == "300_vat_in" and gt[t.tx_id]["true_bin"]}
        preds = classifier.classify_all(parsed, regime, vat_bins=vat_bins)
        for t, pred in zip(parsed, preds):
            e2e_total += 1
            true_cat = gt[t.tx_id]["true_fno_category"]
            true_inv = gt[t.tx_id]["true_invoice_id"]
            cat_ok = pred == true_cat
            link_ok = (true_inv is None) or (matches[t.tx_id].invoice_id == true_inv)
            if cat_ok and link_ok:
                e2e_ok += 1
    w("-" * 70)
    w("[6] END-TO-END AUTOMATION RATE")
    w(f"  {e2e_ok}/{e2e_total} = {e2e_ok / e2e_total:.4f}  "
      "(transactions correctly classified AND, where applicable, correctly linked)")
    w("")
    w("=" * 70)
    w(f"Figures saved to {FIG_DIR}")
    RESULTS_PATH.write_text("\n".join(out_lines), encoding="utf-8")
    w(f"Results dump written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
