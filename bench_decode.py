#!/usr/bin/env python3
"""Decode benchmark for an OpenAI-compatible endpoint (thinking off).

Usage: python3 bench_decode.py [--url http://127.0.0.1:8888] [--model qwen4-35b-a3b]
       [--tokens 500] [--conc 1,2,3,4,6,8] [--out results.json]
API key (optional) from env VLLM_API_KEY.
"""
import argparse, json, os, statistics, threading, time, urllib.request

TOPICS = ["BGP", "RAID 10", "WireGuard", "DNS", "TLS", "VLANs", "NAT", "IPv6", "Docker", "Kubernetes", "Proxmox", "ZFS"]


def stream_one(a, i, out):
    body = {"model": a.model, "max_tokens": a.tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "presence_penalty": 1.5, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"Explain {TOPICS[i % len(TOPICS)]} in about 400 words. ({time.time()})"}]}
    h = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    t0, ft, n = time.time(), None, 0
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), h)
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("choices") and d["choices"][0]["delta"].get("content") and ft is None:
            ft = time.time()
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
    end = time.time()
    out.append({"ttft": ft - t0, "tokens": n, "tps": n / (end - ft), "start": t0, "end": end})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--conc", default="1,2,3,4,6,8")
    ap.add_argument("--repeat", type=int, default=3, help="runs at concurrency 1 (median reported)")
    ap.add_argument("--out")
    a = ap.parse_args()
    stream_one(a, 0, [])  # warm-up
    rows = []
    for c in [int(x) for x in a.conc.split(",")]:
        reps = a.repeat if c == 1 else 1
        aggs, per, ttft = [], [], []
        for r in range(reps):
            res = []
            th = [threading.Thread(target=stream_one, args=(a, i + r, res)) for i in range(c)]
            [t.start() for t in th]; [t.join() for t in th]
            wall = max(x["end"] for x in res) - min(x["start"] for x in res)
            aggs.append(sum(x["tokens"] for x in res) / wall)
            per += [x["tps"] for x in res]; ttft += [x["ttft"] for x in res]
        row = {"conc": c, "aggregate": round(statistics.median(aggs), 1), "per_stream": round(statistics.median(per), 1),
               "ttft_ms": round(statistics.median(ttft) * 1000)}
        rows.append(row)
        print(f"x{c}: TTFT {row['ttft_ms']} ms | aggregate {row['aggregate']} tok/s | per-stream {row['per_stream']} tok/s")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
