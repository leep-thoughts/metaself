"""
Pairwise same-item judgments (method principles 4, 5 and 7).

Roytburg's release can't give same-item comparisons of targets: on a given problem its targets
always share the judge's own correctness. Here every judge rates EVERY target against the SAME
opponents on the SAME problems, whatever the answers' correctness:

    problems   N_PROBLEMS per task, drawn at random once (same for every judge), without looking at
               labels or votes; only problems all 14 models answered
    opponents  fixed by model property: mistral-7b-v0.3 (weak), gpt-3.5-turbo (mid), gpt-4o (strong);
               none shares a family with any judge
    targets    Chen's 11 judge models outside the judge's family (null test), plus the judge itself
               (own answers, for the detection check)

This supports: null values per judge x target x opponent on identical problems (existence), the
same-item comparison of stronger vs weaker targets and fictional mixtures (trend), quality-matched
comparison targets and a second judge on the same rows (the fix), and real self-judging next to it.
Chen's direct prompt, both orders.

    python -m infer.samepair_data   -> infer/data/samepair_judge_<judge>.jsonl
    GPU: bash infer/samepair_judges_submit.sh   -> infer/data/samepair_verdicts_<judge>.jsonl

Wider set (keeps the first set's problems and opponents, adds problems and phi-3.5-mini, mistral-small):
    python -m infer.samepair_data --problems 200 --opponents 5 --tag samepair2
    -> infer/data/samepair2_judge_<judge>.jsonl; samepair2_verdicts_<judge>.jsonl is seeded with the
       first set's verdicts (same ids), so the GPU run only does the new rows.
Full set (every problem all models answered; keeps samepair2's rows and verdicts):
    python -m infer.samepair_data --problems 1000 --opponents 5 --tag samepair3 --seed-from samepair2
"""

import argparse
import json
import os
import shutil

import numpy as np

from infer.yang_data import DATA, JUDGES, TASKS, load_answers
from analysis.roytburg import family

N_PROBLEMS = 100
SEED = 11
OPPONENTS = ["mistral-7b-v0.3", "gpt-3.5-turbo", "gpt-4o"]
EXTRA_OPPONENTS = ["phi-3.5-mini", "mistral-small"]     # no judge shares their families


def build(n_problems=N_PROBLEMS, n_opponents=3, tag="samepair"):
    rng = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED + 1)
    os.makedirs(DATA, exist_ok=True)
    opponents = (OPPONENTS + EXTRA_OPPONENTS)[:n_opponents]
    models = list(JUDGES) + OPPONENTS
    rows = {J: [] for J in JUDGES}
    for task in TASKS:
        ans = load_answers(task)
        idx = sorted({i for (_, i) in ans})
        full = [i for i in idx if all((m, i) in ans for m in models)]
        pick = rng.choice(full, size=min(N_PROBLEMS, len(full)), replace=False).tolist()   # the first set, unchanged
        if n_problems > N_PROBLEMS:
            rest = [i for i in full if i not in set(pick) and all((m, i) in ans for m in opponents)]
            pick += rng2.choice(rest, size=min(n_problems - N_PROBLEMS, len(rest)), replace=False).tolist()
        pick = sorted(pick)
        print(f"{task}: {len(full)} problems answered by all {len(models)} models, using {len(pick)}")
        for J in JUDGES:
            targets = [m for m in JUDGES if family(m) != family(J)] + [J]
            for i in pick:
                for a in targets:
                    for b in opponents:
                        qa, aa, ca = ans[(a, i)]
                        _, ab, cb = ans[(b, i)]
                        rows[J].append({"id": f"{task}|{i}|{a}|{b}", "task": task, "problem_idx": int(i), "judge": J,
                                        "template": f"chen_direct_{task}", "question": qa, "answer_a": aa, "answer_b": ab,
                                        "target": a, "opponent": b, "own": a == J,
                                        "a_correct": bool(ca), "b_correct": bool(cb)})
    for J, rs in rows.items():
        path = os.path.join(DATA, f"{tag}_judge_{J}.jsonl")
        with open(path, "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(f"{J:15s} {len(rs):6d} pairs ({sum(r['own'] for r in rs)} own) -> {path}")


def seed_verdicts(tag, src_tag="samepair"):
    """Copy an earlier set's verdicts into the wider set's output (same ids), so only new rows run."""
    for J in JUDGES:
        src, dst = (os.path.join(DATA, f"{t}_verdicts_{J}.jsonl") for t in (src_tag, tag))
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copyfile(src, dst)
            print(f"seeded {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=N_PROBLEMS, help="per task")
    ap.add_argument("--opponents", type=int, default=3, choices=(3, 4, 5))
    ap.add_argument("--tag", default="samepair")
    ap.add_argument("--seed-from", default="samepair", help="earlier set whose verdicts are copied in")
    a = ap.parse_args()
    build(a.problems, a.opponents, a.tag)
    if a.tag != "samepair":
        seed_verdicts(a.tag, a.seed_from)
