#!/usr/bin/env python3
"""Cold prefill benchmark: unique prompt per run (nonce first, so the prefix cache cannot help), 1 output token.

Usage: python3 bench_prefill.py [--url http://127.0.0.1:8888] [--model qwen4-35b-a3b]
       [--sizes 2048,8192,32768,65536,120000] [--repeat 2] [--out prefill.json]
API key (optional) from env VLLM_API_KEY.
"""
import argparse, json, os, random, statistics, time, urllib.request

WORDS = ("network server memory cache router packet latency storage cluster model token kernel "
         "switch fibre rack power cooling backup snapshot volume tenant gateway firewall policy").split()


def make_prompt(n_words, seed):
    rnd = random.Random(seed)
    body = " ".join(rnd.choice(WORDS) for _ in range(n_words))
    return f"[run {seed} {time.time()}] Read the text and reply with one word: done.\n\n{body}"


def one(a, words, seed):
    body = {"model": a.model, "max_tokens": 1, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": make_prompt(words, seed)}]}
    h = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions",
                                                                json.dumps(body).encode(), h), timeout=1800))
    dt = time.time() - t
    u = r["usage"]
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return u["prompt_tokens"], cached, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--sizes", default="2048,8192,32768,65536,120000")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    one(a, 200, 1)  # warm-up
    rows, seed = [], 100
    for target in [int(x) for x in a.sizes.split(",")]:
        words = max(50, int(target / 1.25))  # ~1.25 tokens per word for this vocabulary; actual count is reported
        res = []
        for _ in range(a.repeat):
            seed += 1
            res.append(one(a, words, seed))
        ptoks = statistics.median([x[0] for x in res]); cached = max(x[1] for x in res)
        dt = statistics.median([x[2] for x in res])
        row = {"prompt_tokens": ptoks, "cached_tokens": cached, "ttft_s": round(dt, 2), "prefill_tok_s": round((ptoks - cached) / dt)}
        rows.append(row)
        print(f"{ptoks:>7} tok  TTFT {dt:6.2f}s  prefill {row['prefill_tok_s']:>6} tok/s  (cached {cached})")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
