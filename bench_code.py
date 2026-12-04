#!/usr/bin/env python3
"""Decode speed on coding prompts (single stream, thinking off). Compare with bench_decode.py (prose).

Usage: python3 bench_code.py [--url http://127.0.0.1:8888] [--model qwen4-35b-a3b] [--tokens 600]
API key (optional) from env VLLM_API_KEY.
"""
import argparse, json, os, statistics, time, urllib.request

TASKS = [
    "Write a Python function that parses an nginx access log line into a dict (ip, time, method, path, status, bytes, user agent). Include type hints and 3 pytest tests.",
    "Write a Bash script that checks disk usage on all mounted filesystems and prints a warning for any above 85%, with a --threshold option.",
    "Write a TypeScript Express route POST /api/servers that validates a JSON body with zod (hostname, ip, ram_gb, tags[]) and returns 201 with the created object.",
    "Write a Go HTTP server with /healthz and /metrics endpoints; /metrics returns request count and uptime in Prometheus text format.",
    "Refactor this into clean Python with a dataclass and error handling: def f(x): d={}; for l in open(x): k,v=l.split('='); d[k]=v; return d",
]


def run(a, prompt):
    body = {"model": a.model, "max_tokens": a.tokens, "temperature": 0.2, "top_p": 0.8, "top_k": 20, "reasoning_effort": "none",
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt + f" (run {time.time()})"}]}
    h = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    t0, ft, n = time.time(), None, 0
    for line in urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), h), timeout=600):
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("choices") and d["choices"][0]["delta"].get("content") and ft is None:
            ft = time.time()
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
    return n, n / (time.time() - ft), ft - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tokens", type=int, default=600)
    a = ap.parse_args()
    run(a, "print hello world in python")  # warm-up
    speeds = []
    for t in TASKS:
        n, tps, ttft = run(a, t)
        speeds.append(tps)
        print(f"{tps:6.1f} tok/s  {n:4d} tok  TTFT {ttft*1000:4.0f} ms  | {t[:60]}")
    print(f"median {statistics.median(speeds):.1f} tok/s (min {min(speeds):.1f}, max {max(speeds):.1f})")


if __name__ == "__main__":
    main()
