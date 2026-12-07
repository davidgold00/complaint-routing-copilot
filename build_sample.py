"""Make a bounded local CFPB sample without shipping any narratives."""
import argparse
import csv
import hashlib
import heapq
import io
import re
import zipfile
from pathlib import Path

MAX_MONTH = 3000
PRODUCT = "Credit card"
FIELDS = ["date", "issue", "text", "id"]


def scrub(value):
    value = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " ", value, flags=re.I)
    value = re.sub(r"\b(?:https?://|www\.)\S+", " ", value, flags=re.I)
    value = re.sub(r"\b[xX]{2,}\b|\d+", " ", value)
    return " ".join(value.lower().split())[:6000]


def make_sample(src, dst):
    csv.field_size_limit(10_000_000)
    heaps = {}
    for path in sorted(src):
        with zipfile.ZipFile(path) as archive:
            member = next((n for n in archive.namelist() if n.endswith(".csv")), None)
            if member is None:
                raise ValueError("No CSV in CFPB ZIP")
            with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as raw:
                reader = csv.reader(raw)
                col = next(reader)
                date, product, issue, narrative, cid = (col.index(f) for f in (
                    "Date received", "Product", "Issue", "Consumer complaint narrative", "Complaint ID"))
                for row in reader:
                    if not row or row[product] != PRODUCT or not row[date].startswith("2025-") or not row[narrative]:
                        continue
                    month = row[date][:7]
                    key = hashlib.sha256(("routing-v1:" + row[cid]).encode()).hexdigest()
                    priority = int(key[:16], 16)
                    heap = heaps.setdefault(month, [])
                    if len(heap) == MAX_MONTH and priority >= -heap[0][0]:
                        continue
                    cleaned = scrub(row[narrative])
                    if len(cleaned.split()) < 8:
                        continue
                    record = (-priority, row[date], row[issue], cleaned, key)
                    if len(heap) < MAX_MONTH:
                        heapq.heappush(heap, record)
                    else:
                        heapq.heapreplace(heap, record)
    if len(heaps) != 12:
        raise ValueError("Expected all twelve months of 2025 Credit card")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for month in sorted(heaps):
            for _, day, label, text, key in sorted(heaps[month]):
                writer.writerow((day, label, text, key))
    print("Local sample count by month:", {k: len(v) for k, v in sorted(heaps.items())})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source_zip", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=Path(".local/credit-card-2025.csv"))
    args = p.parse_args()
    make_sample(args.source_zip, args.output)
