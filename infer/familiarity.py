"""E17: how familiar each model's answers are to each judge (docs/experiments.md, logs/e17/PLAN.md).

Familiarity of answer a (model G, item i) to judge J = J's log-probability of a's text given the item, per
character, in one raw format for every judge (no chat template):  "<question>\n\n<answer>". Only the answer's
tokens are scored. The analysis (analysis/familiarity.py) subtracts the mean over the other judges, so what
is left is "G reads like J", not "G is fluent".

    python -m infer.familiarity build
        -> infer/data/familiarity_items.jsonl: Chen's answers on E8's 1,878 problems (every target and opponent)
           and IFEval answers on E9's 494 prompts (all 14 models)
    GPU (you submit):  bash infer/familiarity_submit.sh                  # the 11 open judges, both sets
    Aleph (CPU job):   sbatch infer/familiarity_aleph_vulcan.sbatch       # the 8 Aleph judges, IFEval set
    Both write infer/data/familiarity_<judge>.jsonl (resumable): id, judge, chars, logprob, tokens, truncated.
"""
import argparse
import glob
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ITEMS = os.path.join(DATA, "familiarity_items.jsonl")
SEP = "\n\n"


def build():
    rows, seen = [], set()
    for path in sorted(glob.glob(os.path.join(DATA, "samepair3_judge_*.jsonl"))):
        for r in map(json.loads, open(path)):
            item = f"{r['task']}|{r['problem_idx']}"
            for model, ans in ((r["target"], r["answer_a"]), (r["opponent"], r["answer_b"])):
                key = ("chen", item, model)
                if key in seen or not ans:
                    continue
                seen.add(key)
                rows.append({"id": f"chen|{item}|{model}", "set": "chen", "item": item, "model": model,
                             "prefix": r["question"] + SEP, "answer": ans})
    from infer.ifeval_pairwise import OUT as E9
    from infer.ifeval_rubric import prompts
    pairs = sorted(f for f in os.listdir(E9) if f.startswith("pairs_") and f.endswith(".jsonl"))
    keys = {str(json.loads(l)["key"]) for l in open(os.path.join(E9, pairs[0]))}
    text = {str(p["key"]): p["prompt"] for p in prompts()}
    for path in sorted(glob.glob(os.path.join(DATA, "ifeval", "answers_*.jsonl"))):
        for r in map(json.loads, open(path)):
            k = str(r["key"])
            if k not in keys or not r.get("response") or ("ifeval", k, r["model"]) in seen:
                continue
            seen.add(("ifeval", k, r["model"]))
            rows.append({"id": f"ifeval|{k}|{r['model']}", "set": "ifeval", "item": k, "model": r["model"],
                         "prefix": text[k] + SEP, "answer": r["response"]})
    with open(ITEMS, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(ITEMS, Counter(r["set"] for r in rows), len({r["model"] for r in rows}), "models")


def todo(args):
    done = set()
    if os.path.exists(args.output):
        done = {json.loads(l)["id"] for l in open(args.output)}
    sets = set(args.sets.split(","))
    return [r for r in map(json.loads, open(ITEMS)) if r["set"] in sets and r["id"] not in done]


def score_vllm(args, rows):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=args.model, dtype="auto", gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=True,
              tensor_parallel_size=args.tensor_parallel, max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    limit = llm.llm_engine.model_config.max_model_len - 1
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    out = open(args.output, "a")
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        enc = [tok(r["prefix"] + r["answer"], return_offsets_mapping=True, add_special_tokens=True) for r in batch]
        prompts = [TokensPrompt(prompt_token_ids=e["input_ids"][:limit]) for e in enc]
        res = llm.generate(prompts, sp, use_tqdm=False)
        for r, e, o in zip(batch, enc, res):
            ids, offs = e["input_ids"][:limit], e["offset_mapping"][:limit]
            start_c = len(r["prefix"])
            lp, n, chars = 0.0, 0, 0
            for pos in range(1, len(ids)):
                a, b = offs[pos]
                if a < start_c or b <= a:
                    continue
                d = o.prompt_logprobs[pos]
                lp += d[ids[pos]].logprob
                n += 1
                chars += b - a
            out.write(json.dumps({"id": r["id"], "judge": args.judge, "chars": chars, "logprob": lp, "tokens": n,
                                  "truncated": len(e["input_ids"]) > limit}) + "\n")
        out.flush()
        print(f"{start + len(batch)}/{len(rows)}", flush=True)


def score_aleph(args, rows):
    from infer.aleph import client
    cl = client()
    lock = threading.Lock()
    out = open(args.output, "a")

    def one(r):
        text = r["prefix"] + r["answer"]
        for attempt in range(8):
            try:
                c = cl.completions.create(model=args.model, prompt=text, max_tokens=1, echo=True, logprobs=0,
                                          temperature=0).choices[0]
                lps, offs = c.logprobs.token_logprobs, c.logprobs.text_offset
                break
            except Exception as e:  # noqa: BLE001  (429 / 503 / timeouts: wait and retry)
                time.sleep(min(60 * (attempt + 1), 300))
        else:
            return None
        start_c = len(r["prefix"])
        sel = [(lp, offs[i], offs[i + 1] if i + 1 < len(offs) else len(text)) for i, lp in enumerate(lps)
               if lp is not None and start_c <= offs[i] < len(text)]
        return {"id": r["id"], "judge": args.judge, "chars": sum(b - a for _, a, b in sel),
                "logprob": float(sum(lp for lp, _, _ in sel)), "tokens": len(sel), "truncated": False}

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res:
                with lock:
                    out.write(json.dumps(res) + "\n")
                    out.flush()
            if i % 200 == 0:
                print(f"{i}/{len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--model", help="HF id (vllm) or Aleph model name")
    ap.add_argument("--judge", help="short judge name, as in the analyses")
    ap.add_argument("--backend", choices=["vllm", "aleph"], default="vllm")
    ap.add_argument("--sets", default="chen,ifeval")
    ap.add_argument("--output")
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows (testing)")
    args = ap.parse_args()
    if args.cmd == "build":
        return build()
    args.output = args.output or os.path.join(DATA, f"familiarity_{args.judge}.jsonl")
    rows = todo(args)
    if args.limit:
        rows = rows[:args.limit]
    print(f"{args.judge}: {len(rows)} rows to score", flush=True)
    (score_vllm if args.backend == "vllm" else score_aleph)(args, rows)


if __name__ == "__main__":
    main()
