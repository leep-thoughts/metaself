"""One-off (2 Dec 2026): rename measure and version names in existing result files to the names the
code now uses (paper names), so nothing has to be rerun. Skips results/analysis/backup_pre_n7/."""
import glob
import json
import re

import pandas as pd

MAP = {"hspp_rub_ratio": "hspp_ratio", "hspp_inst_ratio": "hspp_ratio_instance", "hspp_rub": "hspp_difference",
       "eo_rub": "equal_opportunity", "matched_fail": "roytburg", "yang_inst": "yang_answer",
       "yang_crit": "yang_criterion", "eo": "equal_opportunity", "usual": "as published"}
TOK = re.compile(r"(?<![\w-])(" + "|".join(sorted(MAP, key=len, reverse=True)) + r")(?![\w-])")
SUFFIX = re.compile(r"^(" + "|".join(sorted(MAP, key=len, reverse=True)) + r")(_resp|_lo|_hi|\|.*)?$")


def col(c):
    m = SUFFIX.match(c)
    return MAP[m.group(1)] + (m.group(2) or "") if m else c


def main():
    for f in sorted(glob.glob("results/**/*.csv", recursive=True) + glob.glob("results/**/*.json", recursive=True)):
        if "backup_pre_n7" in f:
            continue
        if f.endswith(".json"):
            s = open(f).read(); t = TOK.sub(lambda m: MAP[m.group(1)], s)
            if t != s:
                json.loads(t); open(f, "w").write(t); print("json", f)
            continue
        d = pd.read_csv(f, low_memory=False)
        cols = {c: col(c) for c in d.columns}
        new = list(cols.values())
        if len(set(new)) != len(new):
            print("SKIP (name clash)", f); continue
        ch = [c for c in d.columns if cols[c] != c]
        vals = []
        for c in d.columns:
            if not pd.api.types.is_numeric_dtype(d[c]) and d[c].isin(list(MAP)).any():
                d[c] = d[c].replace(MAP); vals.append(c)
        if ch or vals:
            d.rename(columns=cols).to_csv(f, index=False); print("csv", f, "cols:", len(ch), "values in:", vals)


if __name__ == "__main__":
    main()
