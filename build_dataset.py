"""Build the real-NVD severity dataset from yearly NVD JSON feeds (fkie-cad mirror).

Label rule (documented for the paper):
  * Only CVSS v3.x metrics are used (v3.1 preferred over v3.0).
  * If NVD's own (type == Primary, source nvd@nist.gov) assessment exists, it is used.
  * Otherwise the CNA (type == Secondary / other source) assessment is used.
  * Records whose NVD and CNA severities both exist and differ are flagged (conflict).
  * Rejected records, non-English or very short descriptions and severity NONE are dropped.
  * Exact duplicate descriptions are dropped (first occurrence by publication date kept).
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, lzma, sys, csv, re, collections

DATA = os.path.join(HERE, "nvd_feeds")
OUT = os.path.join(HERE, "nvd_severity.csv")
YEARS = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
MIN_WORDS = 12

METRIC_KEYS = ["attackVector", "attackComplexity", "privilegesRequired",
               "userInteraction", "scope", "confidentialityImpact",
               "integrityImpact", "availabilityImpact"]


def pick(metrics):
    """Return (chosen_metric, nvd_metric, cna_metric) for CVSS v3.x."""
    cands = []
    for key in ("cvssMetricV31", "cvssMetricV30"):
        for m in metrics.get(key, []) or []:
            cands.append(m)
    if not cands:
        return None, None, None
    # prefer 3.1 over 3.0, NVD over CNA
    def ver(m):
        return m["cvssData"].get("version", "3.0")
    nvd = [m for m in cands if m.get("source") == "nvd@nist.gov"]
    cna = [m for m in cands if m.get("source") != "nvd@nist.gov"]
    nvd.sort(key=lambda m: ver(m), reverse=True)
    cna.sort(key=lambda m: ver(m), reverse=True)
    nvd_m = nvd[0] if nvd else None
    cna_m = cna[0] if cna else None
    return (nvd_m or cna_m), nvd_m, cna_m


seen = set()
rows = []
stats = collections.Counter()
for y in YEARS:
    with lzma.open(f"{DATA}/CVE-{y}.json.xz") as f:
        d = json.load(f)
    items = d["cve_items"]
    # sort so earliest published is kept on duplicates
    items.sort(key=lambda r: r.get("published", ""))
    for r in items:
        stats["records_total"] += 1
        desc = next((x["value"] for x in r.get("descriptions", []) if x.get("lang") == "en"), None)
        if not desc:
            stats["drop_no_english"] += 1
            continue
        if desc.strip().startswith("** REJECT **") or r.get("vulnStatus") == "Rejected":
            stats["drop_rejected"] += 1
            continue
        chosen, nvd_m, cna_m = pick(r.get("metrics", {}) or {})
        if chosen is None:
            stats["drop_no_cvss3"] += 1
            continue
        sev = chosen["cvssData"].get("baseSeverity")
        if sev not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            stats["drop_sev_none"] += 1
            continue
        if len(desc.split()) < MIN_WORDS:
            stats["drop_short"] += 1
            continue
        key = re.sub(r"\s+", " ", desc.strip().lower())
        if key in seen:
            stats["drop_duplicate"] += 1
            continue
        seen.add(key)
        src = "NVD" if chosen is nvd_m else "CNA"
        nvd_sev = nvd_m["cvssData"]["baseSeverity"] if nvd_m else ""
        cna_sev = cna_m["cvssData"]["baseSeverity"] if cna_m else ""
        conflict = int(bool(nvd_sev and cna_sev and nvd_sev != cna_sev))
        cd = chosen["cvssData"]
        row = {
            "id": r["id"],
            "year": int(r["published"][:4]),
            "published": r["published"],
            "description": desc.replace("\n", " ").strip(),
            "severity": sev,
            "score": cd.get("baseScore"),
            "version": cd.get("version"),
            "label_source": src,
            "nvd_severity": nvd_sev,
            "cna_severity": cna_sev,
            "conflict": conflict,
            "vector": cd.get("vectorString"),
        }
        for k in METRIC_KEYS:
            row[k] = cd.get(k, "")
        rows.append(row)
        stats["kept"] += 1

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(json.dumps(stats, indent=1))
