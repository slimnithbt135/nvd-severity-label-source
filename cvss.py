"""CVSS v3.x base score from the eight base metrics (FIRST specification, v3.1 round-up)."""
import math

AV = {"NETWORK": 0.85, "ADJACENT_NETWORK": 0.62, "LOCAL": 0.55, "PHYSICAL": 0.2}
AC = {"LOW": 0.77, "HIGH": 0.44}
UI = {"NONE": 0.85, "REQUIRED": 0.62}
CIA = {"HIGH": 0.56, "LOW": 0.22, "NONE": 0.0}


def roundup(x):
    i = int(round(x * 100000))
    if i % 10000 == 0:
        return i / 100000.0
    return (math.floor(i / 10000) + 1) / 10.0


def base_score(av, ac, pr, ui, s, c, i, a):
    changed = (s == "CHANGED")
    pr_w = {"NONE": 0.85, "LOW": 0.68 if changed else 0.62, "HIGH": 0.5 if changed else 0.27}[pr]
    iss = 1 - (1 - CIA[c]) * (1 - CIA[i]) * (1 - CIA[a])
    if changed:
        impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15
    else:
        impact = 6.42 * iss
    expl = 8.22 * AV[av] * AC[ac] * pr_w * UI[ui]
    if impact <= 0:
        return 0.0
    if changed:
        return roundup(min(1.08 * (impact + expl), 10))
    return roundup(min(impact + expl, 10))


def severity(score):
    if score == 0:
        return "NONE"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"
