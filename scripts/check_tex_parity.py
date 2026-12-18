#!/usr/bin/env python3
"""
Parse real cells from Tables 1 and 2 of paper/main.tex and verify exact parity
against verify/zero_float_results.json and verify/hp_results.json.
Also audit paper/main.tex and paper/main.pdf for forbidden dashes and non-ASCII author strings.
"""
import json
import os
import re
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(REPO, "paper", "main.tex")
PDF_PATH = os.path.join(REPO, "paper", "main.pdf")
ZF_PATH = os.path.join(REPO, "verify", "zero_float_results.json")
HP_PATH = os.path.join(REPO, "verify", "hp_results.json")


def clean_cell(c):
    c = c.strip()
    c = c.replace("$", "")
    c = c.replace("\\,", "")
    c = re.sub(r"\s+", "", c)
    return c


def parse_table_rows(tex, label):
    idx = tex.find(f"\\label{{{label}}}")
    assert idx != -1, f"Missing table label {label}"
    end = tex.find("\\end{tabular}", idx)
    block = tex[idx:end]
    m = re.search(r"\\midrule(.*?)\\bottomrule", block, re.S)
    assert m, f"Missing midrule/bottomrule in {label}"
    rows = []
    for line in m.group(1).strip().splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        line = re.sub(r"\\\\\s*$", "", line)
        cells = [clean_cell(c) for c in line.split("&")]
        rows.append(cells)
    return rows


def main():
    with open(TEX_PATH, "r", encoding="utf-8") as f:
        tex = f.read()
    with open(ZF_PATH, "r", encoding="utf-8") as f:
        zf = json.load(f)
    with open(HP_PATH, "r", encoding="utf-8") as f:
        hp = json.load(f)

    assert "Llu\u00eds" not in tex and "Llu\\'i" not in tex and "Llu\\'{i}" not in tex, "Accented Lluis found!"
    assert "\\author{Lluis Eriksson}" in tex
    tex_no_cmd = re.sub(r"\\label\{[^}]*\}", "", tex)
    assert "--" not in tex_no_cmd, "Found '--' in paper/main.tex!"
    assert "\u2014" not in tex and "\u2013" not in tex, "Found Unicode em/en dash in paper/main.tex!"

    t1_rows = parse_table_rows(tex, "tab:exact-rational")
    assert len(t1_rows) == len(zf["exact_table"])
    for row, exp in zip(t1_rows, zf["exact_table"]):
        expected = [
            f"({exp['N']},{exp['d']})",
            str(exp["D_N"]),
            str(exp["dim_total"]),
            exp["G_low"],
            exp["G_anti"],
            exp["G_min"],
            exp["G_max"],
            exp["p_star"],
            exp["G_rat"],
            exp["F_rat"],
        ]
        assert row == expected, f"Table 1 mismatch:\n  got: {row}\n  exp: {expected}"

    t2_rows = parse_table_rows(tex, "tab:hp-gaps")
    assert len(t2_rows) == len(hp["gap_table"])
    for row, exp in zip(t2_rows, hp["gap_table"]):
        assert row[0] == f"({exp['N']},{exp['d']})"
        for col_idx, key in [
            (1, "G_half"),
            (2, "F_max_half"),
            (3, "quantum_adv_half"),
            (4, "mu1_p05"),
            (5, "gap_p05"),
            (6, "gap_pstar"),
        ]:
            if exp[key] == "N/A":
                assert row[col_idx] == "N/A"
            else:
                got_f = float(row[col_idx])
                exp_f = float(exp[key])
                assert abs(got_f - round(exp_f, 6)) < 1e-9, f"Table 2 ({exp['N']},{exp['d']}) {key}: got {row[col_idx]} vs {exp_f:.6f}"

    if os.path.exists(PDF_PATH):
        txt = subprocess.check_output(["pdftotext", PDF_PATH, "-"], text=True)
        dash_audit = (txt.count("--"), txt.count("\u2014"), txt.count("\u2013"), txt.count("Llu\u00eds"))
        print(f"PDF_DASH_AUDIT={dash_audit}")
        assert dash_audit == (0, 0, 0, 0), f"PDF_DASH_AUDIT failed: {dash_audit}"

    print(f"TABLE1_EXACT_CELLS_VERIFIED={len(t1_rows) * 10}")
    print(f"TABLE2_HP_CELLS_VERIFIED={len(t2_rows) * 7}")
    print("TEX_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()