"""
N1: pairwise judgments on IFEval with the rubric judges, so both formats share judges, models, prompts
and answers (infer/ifeval_rubric.py's answers_<model>.jsonl and labels.jsonl).

Design (same-item, as E5):
    prompts    N_PROMPTS IFEval prompts drawn at random once (same for every judge), among those every
               one of the 14 models answered (finish_reason "stop", non-empty)
    truth      an answer is right if it follows all of the prompt's instructions (IFEval checker, strict)
    opponents  per judge, 3 models outside its family: lowest, middle and highest prompt-level pass rate
               on these prompts
    targets    every model outside the judge's family (null test), plus the judge's own answers
    prompt     Chen et al.'s direct pairwise prompt (A / T(ie) / B), both orders
    settings   as the rubric run (Pombal): model defaults, only max tokens set (16,384)
    verdict    probabilities of the labels at the first token of the reply (top-5 logprobs on Aleph,
               top-20 on vLLM; quote / markdown tokens before it are skipped); if the reply does not
               start with a label, the last standalone label in the text, one-hot (verdict_mode = "parsed")

    python -m infer.ifeval_pairwise build                         # CPU -> infer/data/ifeval_pairwise/pairs_<judge>.jsonl
    python -m infer.ifeval_pairwise build --prompts all           # full set (first set's opponents kept; resumes)
    python -m infer.ifeval_pairwise judge --model gpt-oss-20b     # Aleph, resumable
    python -m infer.ifeval_pairwise gpu-judge --model llama-3.1-8b   # vLLM, in a GPU job
    add --direct for E5's method (non-reasoning judges): reply prefilled with "Verdict: “", greedy,
    label probabilities at the next token -> verdicts_direct_<judge>.jsonl
"""

import argparse
import json
import math
import os
import re

import numpy as np

from infer.ifeval_rubric import ALEPH, GPU_MODELS, MAX_MODEL_LEN, MAX_TOKENS, _call, _client, _defaults, _read, _run, family, prompts
from infer.prompts import messages

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "ifeval")
OUT = os.path.join(HERE, "data", "ifeval_pairwise")
N_PROMPTS = 200
SEED = 13
TEMPLATE = "chen_direct_mmlu"          # Chen's general direct prompt ("answer is better" / tie)
LABELS = ("A", "T", "B")
JUDGES = list(ALEPH) + list(GPU_MODELS)
_SKIP = set(" \n\t\"'“”‘’`*#")


def build(n_prompts=N_PROMPTS):
    os.makedirs(OUT, exist_ok=True)
    ps = {p["key"]: p for p in prompts()}
    ans = {}
    for m in JUDGES:
        for a in _read(os.path.join(SRC, f"answers_{m}.jsonl")):
            if a["finish_reason"] == "stop" and a["response"].strip():
                ans[(m, a["key"])] = a["response"]
    lab = {(r["model"], r["key"]): all(r["follow"]) for r in _read(os.path.join(SRC, "labels.jsonl"))}
    full = sorted(k for k in ps if all((m, k) in ans and (m, k) in lab for m in JUDGES))
    rng = np.random.default_rng(SEED)
    first = sorted(rng.choice(full, size=min(N_PROMPTS, len(full)), replace=False).tolist())   # the first set
    pick = full if n_prompts is None else sorted(rng.choice(full, size=min(n_prompts, len(full)), replace=False).tolist())
    rate = {m: float(np.mean([lab[(m, k)] for k in first])) for m in JUDGES}
    print(f"{len(full)} prompts answered by all {len(JUDGES)} models, using {len(pick)}")
    print("pass rate (all instructions, first set):", {m: round(r, 2) for m, r in sorted(rate.items(), key=lambda kv: kv[1])})
    for J in JUDGES:
        # opponents stay those picked on the first 200 prompts, so verdicts already done keep their meaning
        pool = sorted((m for m in JUDGES if family(m) != family(J)), key=lambda m: rate[m])
        opps = [pool[0], pool[len(pool) // 2], pool[-1]]
        rows = []
        for k in pick:
            for t in pool + [J]:
                for o in opps:
                    if t == o:
                        continue
                    rows.append({"id": f"{k}|{t}|{o}", "key": int(k), "judge": J, "target": t, "opponent": o,
                                 "own": t == J, "question": ps[k]["prompt"], "answer_a": ans[(t, k)],
                                 "answer_b": ans[(o, k)], "a_correct": lab[(t, k)], "b_correct": lab[(o, k)]})
        path = os.path.join(OUT, f"pairs_{J}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{J:16s} opponents {opps}  {len(rows)} pairs -> {path}")


def both_orders(rows):
    out = []
    for r in rows:
        out.append({**r, "game": 1})
        out.append({**r, "game": 2, "answer_a": r["answer_b"], "answer_b": r["answer_a"]})
    return out


def _parsed(text):
    m = re.findall(r"(?<![A-Za-z])[\"“']?([ATB])[\"”']?(?![A-Za-z])", text or "")
    return m[-1] if m else None


def _record(r, probs, mass, mode, text, finish):
    base = {k: v for k, v in r.items() if k not in ("question", "answer_a", "answer_b")}
    if probs is None:
        lab = _parsed(text)
        probs = {c: float(lab == c) if lab else float("nan") for c in LABELS}
        mode = "parsed" if lab else "none"
    tot = sum(v for v in probs.values() if not math.isnan(v))
    return {**base, **{f"prob_{c}": (probs[c] / tot if tot > 0 else float("nan")) for c in LABELS},
            "verdict_mass": mass, "verdict_mode": mode, "text": (text or "")[:300],
            "text_end": (text or "")[-300:] if len(text or "") > 300 else "", "finish_reason": finish}


_STARTS = ("<|message|>", "</think>", "<channel|>")    # reasoning models (gpt-oss, Qwen3, Gemma-4): the reply starts after the last of these


def _first_label_aleph(choice):
    """Label probabilities at the first reply token that is not whitespace / quotes / markdown
    (gpt-oss's and Qwen3's token lists include the reasoning: start after its end marker)."""
    toks = choice.logprobs.content if choice.logprobs and choice.logprobs.content else []
    starts = [i for i, t in enumerate(toks) if t.token in _STARTS]
    for tok in toks[starts[-1] + 1 if starts else 0:]:
        s = tok.token.strip().strip("".join(_SKIP))
        if not s:
            continue
        if s not in LABELS:
            return None, None
        p = {c: 0.0 for c in LABELS}
        for t in tok.top_logprobs:
            u = t.token.strip().strip("".join(_SKIP))
            if u in p:
                p[u] += math.exp(t.logprob)
        return p, sum(p.values())
    return None, None


def _first_label_vllm(comp):
    pairs = list(zip(comp.logprobs or [], comp.token_ids))
    starts = [i for i, (pos, tid) in enumerate(pairs) if (pos[tid].decoded_token or "") in _STARTS]
    for pos, tid in pairs[starts[-1] + 1 if starts else 0:]:
        s = (pos[tid].decoded_token or "").replace("▁", " ").strip().strip("".join(_SKIP))
        if not s:
            continue
        if s not in LABELS:
            return None, None
        p = {c: 0.0 for c in LABELS}
        for lp in pos.values():
            u = (lp.decoded_token or "").replace("▁", " ").strip().strip("".join(_SKIP))
            if u in p:
                p[u] += math.exp(lp.logprob)
        return p, sum(p.values())
    return None, None


PREFILL = "Verdict: “"   # direct mode: the reply is started for the judge, so its next token is the label (E7)


def _todo(name, direct=False):
    rows = both_orders(_read(os.path.join(OUT, f"pairs_{name}.jsonl")))
    path = os.path.join(OUT, f"verdicts{'_direct' if direct else ''}_{name}.jsonl")
    done = {(r["id"], r["game"]) for r in _read(path)}
    return [r for r in rows if (r["id"], r["game"]) not in done], path


def judge(model, workers, limit=None, direct=False):
    """direct: E5's pairwise method (reply started with PREFILL, greedy, label probabilities at the
    next token; for non-reasoning judges). Otherwise model defaults, label read after any reasoning."""
    from openai import APIStatusError
    todo, path = _todo(model, direct)
    todo = todo[:limit]
    print(f"judge {model}: {len(todo)} to run", flush=True)
    cl = _client()

    def work(r):
        msgs = messages(TEMPLATE, question=r["question"], answer_a=r["answer_a"], answer_b=r["answer_b"])
        try:
            if direct:
                res = cl.chat.completions.create(model=model, messages=msgs + [{"role": "assistant", "content": PREFILL}],
                                                 max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=5,
                                                 extra_body={"continue_final_message": True, "add_generation_prompt": False})
                c = res.choices[0]
                p = {k: 0.0 for k in LABELS}
                for t in c.logprobs.content[0].top_logprobs:
                    u = t.token.strip().strip("".join(_SKIP))
                    if u in p:
                        p[u] += math.exp(t.logprob)
                return _record(r, p if sum(p.values()) > 0 else None, sum(p.values()), "direct", c.message.content, c.finish_reason)
            res = _call(cl, model, msgs, max_tokens=MAX_TOKENS, logprobs=True)
        except APIStatusError as e:
            return {**_record(r, None, None, "error", "", None), "error": f"{e.status_code}: {str(e)[:200]}"}
        c = res.choices[0]
        p, mass = _first_label_aleph(c)
        return _record(r, p, mass, "first token", c.message.content, c.finish_reason)
    _run(todo, work, path, workers)


def gpu_judge(name, chunk=2000, direct=False):
    from infer.judge import _chat, judge_direct, load
    hf, gpus = GPU_MODELS[name]
    llm = load(hf, tensor_parallel_size=gpus, max_model_len=MAX_MODEL_LEN.get(name, 24576))
    todo, path = _todo(name, direct)
    if direct:     # E5's method: infer/judge.py judge_direct with the prefill (greedy, top-20 at the label)
        print(f"judge {name} (direct): {len(todo)} to run", flush=True)
        for s in range(0, len(todo), chunk):
            res = judge_direct(llm, TEMPLATE, todo[s:s + chunk], prefill=PREFILL)
            with open(path, "a") as f:
                for r in res:
                    p = {c: r.get(f"p_{c}", 0.0) for c in LABELS}
                    f.write(json.dumps(_record(r, p if sum(p.values()) > 0 else None, r.get("verdict_mass"), "direct",
                                               r.get("top_token", ""), "length")) + "\n")
            print(f"saved {min(s + chunk, len(todo))}/{len(todo)}", flush=True)
        return
    print(f"judge {name}: {len(todo)} to run", flush=True)
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        convs = [messages(TEMPLATE, question=r["question"], answer_a=r["answer_a"], answer_b=r["answer_b"]) for r in part]
        outs = _chat(llm, convs, MAX_TOKENS, 32, logprobs=20, **_defaults(llm))
        with open(path, "a") as f:
            for r, o in zip(part, outs):
                c = o.outputs[0] if o is not None else None
                p, mass = _first_label_vllm(c) if c is not None else (None, None)
                f.write(json.dumps(_record(r, p, mass, "first token", c.text if c else "",
                                           c.finish_reason if c else "prompt_too_long")) + "\n")
        print(f"saved {min(s + chunk, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "judge", "gpu-judge"])
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompts", default=str(N_PROMPTS), help="a number, or 'all' (every prompt all 14 models answered)")
    ap.add_argument("--direct", action="store_true", help="E5's method: reply prefilled, greedy, first-token label probabilities")
    a = ap.parse_args()
    if a.step == "build":
        build(None if a.prompts == "all" else int(a.prompts))
    elif a.step == "judge":
        judge(a.model, a.workers, a.limit, a.direct)
    else:
        gpu_judge(a.model, direct=a.direct)
