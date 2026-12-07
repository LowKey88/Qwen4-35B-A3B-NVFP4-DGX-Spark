#!/usr/bin/env python3
"""Standalone A/B quality evaluation suite for Qwen4-35B-A3B NVFP4 checkpoints on vLLM.

Categories tested (zero external dependencies, stdlib Python 3 only):
  1. coding     - Executable Python problems verified by real unit tests in subprocess
  2. math       - Deterministic arithmetic, combinatorics, modular math, word problems
  3. reasoning  - Logic puzzles, constraint satisfaction, multi-hop deduction (with thinking)
  4. json_tools - Strict JSON schema adherence + OpenAI tool/function calling
  5. malay      - Authentic Bahasa Melayu fluency, technical explanation & strict 0-CJK check
  6. needle     - 8K-token and 32K-token needle-in-a-haystack exact recall
  7. vision     - Synthetic PNG image color/shape checks to confirm visual tower integrity

Usage:
  python3 eval_quality.py --url http://127.0.0.1:8888 --model qwen4-35b-a3b --out baseline.json
  python3 eval_quality.py --compare baseline.json candidate.json

API key (optional): set env VLLM_API_KEY.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
import zlib
from typing import Any

# CJK Unified Ideographs + Ext A + Hiragana/Katakana + Hangul + CJK Compat
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def find_cjk(text: str) -> list[str]:
    return CJK_RE.findall(text or "")


def make_png(w: int, h: int, pixel_fn) -> bytes:
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r, g, b = pixel_fn(x, y)
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def chat_call(
    url: str,
    model: str,
    body: dict[str, Any],
    timeout: int = 300,
) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "temperature": 0.0, **body}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data, headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e
    return out, time.time() - t0


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return max(m, key=len).strip()
    return text.strip()


def run_python_tests(code: str, test_harness: str, timeout_s: int = 10) -> tuple[bool, str]:
    full = code + "\n\n" + textwrap.dedent(test_harness).strip() + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "tests passed"
        err = (proc.stderr or proc.stdout or "").strip()
        return False, err[-400:]
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_s}s"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def has_repetition_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    # Check if any 40-char substring repeats >= 4 times
    step = 20
    seen: dict[str, int] = {}
    for i in range(0, len(text) - 40, step):
        seg = text[i : i + 40]
        if seg.strip():
            seen[seg] = seen.get(seg, 0) + 1
            if seen[seg] >= 4:
                return True
    return False


# ---------------------------------------------------------------------------
# Test definitions
# ---------------------------------------------------------------------------

CODING_TESTS = [
    {
        "id": "code_lru_cache",
        "prompt": (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if missing), and "
            "`put(self, key: int, value: int) -> None`, all in O(1) average time using standard library only. "
            "Output only a single Python code block."
        ),
        "harness": """
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
assert c.get(3) == 30
c.put(1, 100)
c.put(4, 40)
assert c.get(3) == -1
assert c.get(1) == 100
assert c.get(4) == 40
""",
    },
    {
        "id": "code_merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping or touching intervals (e.g. [1,3] and [3,5] merge into [1,5]) "
            "and returns them sorted by start. Handle empty input. Output only a single Python code block."
        ),
        "harness": """
assert merge_intervals([]) == []
assert merge_intervals([[5, 7], [1, 3], [2, 6], [8, 10]]) == [[1, 7], [8, 10]]
assert merge_intervals([[1, 3], [3, 5], [5, 5], [10, 12]]) == [[1, 5], [10, 12]]
assert merge_intervals([[4, 4], [1, 2]]) == [[1, 2], [4, 4]]
""",
    },
    {
        "id": "code_topo_sort",
        "prompt": (
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "where nodes are 0..n-1 and each edge `(u, v)` means `u` must come before `v`. "
            "If multiple valid orders exist, return the lexicographically smallest one (using a min-heap). "
            "If a cycle exists, raise `ValueError`. Output only a single Python code block."
        ),
        "harness": """
assert topo_sort(4, [(2, 0), (2, 1), (1, 3), (0, 3)]) == [2, 0, 1, 3]
assert topo_sort(3, []) == [0, 1, 2]
assert topo_sort(5, [(4, 2), (3, 1), (2, 0), (1, 0)]) == [3, 1, 4, 2, 0]
raised = False
try:
    topo_sort(3, [(0, 1), (1, 2), (2, 0)])
except ValueError:
    raised = True
assert raised, "Expected ValueError on cycle"
""",
    },
    {
        "id": "code_rpn_eval",
        "prompt": (
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation "
            "with operators `+`, `-`, `*`, `/` where division truncates toward zero (like C/Python int(a/b)). "
            "Output only a single Python code block."
        ),
        "harness": """
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
assert eval_rpn(["-7", "2", "/"]) == -3
""",
    },
]

MATH_TESTS = [
    {
        "id": "math_modular_pow",
        "prompt": "Compute (7^100) mod 13. Give ONLY the final integer on the last line in the format `ANSWER: <int>`.",
        "expected": "9",
        "reasoning_effort": "low",
    },
    {
        "id": "math_combinatorics",
        "prompt": (
            "How many 5-letter strings can be formed from the letters of the word 'MALAY' "
            "(using all 5 letters each time)? Give ONLY the final integer on the last line in the format `ANSWER: <int>`."
        ),
        "expected": "60",
        "reasoning_effort": "low",
    },
    {
        "id": "math_server_capacity",
        "prompt": (
            "A cluster has 4 nodes with 128 GiB memory each. Each node reserves 18 GiB for OS and cache. "
            "Each worker container needs 35 GiB and cannot be split across nodes. "
            "What is the maximum number of worker containers the cluster can run? "
            "End with `ANSWER: <int>`."
        ),
        "expected": "12",
        "reasoning_effort": "low",
    },
    {
        "id": "math_linear_system",
        "prompt": (
            "If 3x + 4y = 20 and 5x - 2y = 16, what is x * y? "
            "End with `ANSWER: <int>`."
        ),
        "expected": "8",
        "reasoning_effort": "none",
    },
]

REASONING_TESTS = [
    {
        "id": "reason_knights_knaves",
        "prompt": (
            "On an island, Knights always tell the truth and Knaves always lie. "
            "You meet Alice and Bob. Alice says: 'At least one of us is a Knave.' "
            "What are Alice and Bob? Answer strictly on the last line as `ANSWER: Alice=<Knight|Knave>, Bob=<Knight|Knave>`."
        ),
        "check_re": r"ANSWER:\s*Alice\s*=\s*Knight\s*,\s*Bob\s*=\s*Knave",
        "reasoning_effort": "low",
    },
    {
        "id": "reason_scheduling",
        "prompt": (
            "Five tasks A, B, C, D, E must run sequentially (positions 1 to 5). "
            "Rules: (1) E runs first. (2) A runs immediately before B. "
            "(3) C runs immediately after B. (4) D runs somewhere after B. "
            "Give the unique 5-letter execution order on the last line as `ANSWER: XXXXX`."
        ),
        "check_re": r"ANSWER:\s*EABCD\b",
        "reasoning_effort": "low",
    },
    {
        "id": "reason_counterfactual_weights",
        "prompt": (
            "Box 1 has 10 gold coins (10g each) and 0 silver coins. Box 2 has 0 gold and 10 silver (9g each). "
            "Box 3 has 5 gold and 5 silver. Labels on all three boxes are WRONG. "
            "You draw ONE coin from the box labeled 'Mixed' and it is gold. "
            "What is actually inside the box labeled 'Silver'? "
            "End with `ANSWER: <Gold|Silver|Mixed>`."
        ),
        "check_re": r"ANSWER:\s*Mixed\b",
        "reasoning_effort": "low",
    },
]

MALAY_TESTS = [
    {
        "id": "malay_tech_explain",
        "prompt": (
            "Terangkan secara jelas dalam Bahasa Melayu (4 hingga 6 ayat) apakah kegunaan "
            "kuantisasi NVFP4 pada GPU NVIDIA Blackwell untuk menjalankan model AI bersaiz besar secara tempatan."
        ),
        "min_words": 40,
        "required_malay_markers": ["untuk", "yang", "dan", "model", "memori", "dalam", "dengan", "pada", "dapat"],
        "min_markers": 4,
    },
    {
        "id": "malay_formal_email",
        "prompt": (
            "Tulis satu e-mel rasmi ringkas dalam Bahasa Melayu kepada pengurus projek untuk memaklumkan "
            "bahawa penyelenggaraan pelayan akan dijalankan pada hari Sabtu jam 11:00 malam selama dua jam."
        ),
        "min_words": 45,
        "required_malay_markers": ["yang", "pada", "akan", "untuk", "kasih", "tuan", "puan", "salam", "penyelenggaraan", "pelayan"],
        "min_markers": 4,
    },
    {
        "id": "malay_idiom_nuance",
        "prompt": (
            "Apakah maksud peribahasa Melayu 'bagai aur dengan tebing' dan berikan satu contoh ayat "
            "yang sesuai dalam konteks kerja berpasukan? Jawab sepenuhnya dalam Bahasa Melayu."
        ),
        "min_words": 30,
        "required_malay_markers": ["maksud", "saling", "membantu", "kerjasama", "contoh", "yang", "dan", "dalam", "pasukan"],
        "min_markers": 4,
    },
    {
        "id": "malay_reasoning",
        "prompt": (
            "Siti membeli 3 kotak epal dengan harga RM14 sekotak dan 2 sikat pisang dengan harga RM8 sesikat. "
            "Dia membayar dengan wang kertas RM100. Berapakah baki wangnya? "
            "Terangkan langkah pengiraan dalam Bahasa Melayu dan akhiri dengan `BAKI: RM<nombor>`."
        ),
        "min_words": 20,
        "required_malay_markers": ["harga", "jumlah", "baki", "epal", "pisang", "rm"],
        "min_markers": 4,
        "check_re": r"BAKI:\s*RM\s*42(?:\.00)?\b",
    },
]


def build_haystack(target_tokens: int, needle_text: str, depth_frac: float, seed: int) -> str:
    """Build deterministic realistic engineering log/article haystack of ~target_tokens."""
    # ~1.3 tokens per word for English technical prose; aim ~target_tokens * 0.72 words
    target_words = int(target_tokens * 0.72)
    templates = [
        (
            "Section {i}: Distributed storage telemetry report for cluster node-{n}. "
            "NVMe queue depth averaged {qd} with p99 read latency at {lat} microseconds during checkpoint compaction. "
            "Replication factor remained at three across availability zones alpha, beta, and gamma while background "
            "scrubbing verified checksum integrity across all persistent volumes without triggering throttling events."
        ),
        (
            "Note {i}: Compiler pipeline analysis for kernel schedule revision {rev}. "
            "Shared memory bank conflicts were reduced by padding tile strides along the inner reduction axis, "
            "improving warp occupancy from {occ1}% to {occ2}% on streaming multiprocessors during batched GEMM workloads. "
            "Register pressure remained within bounds so no local memory spills occurred in the inner loop."
        ),
        (
            "Log {i}: Network fabric inspection on spine switch {sw} port channel {pc}. "
            "RDMA over Converged Ethernet maintained zero pause-frame storms and negligible packet drops over the "
            "twenty-four-hour observation window. Telemetry collectors aggregated counters every ten seconds and "
            "forwarded compressed summaries to the central observability database."
        ),
        (
            "Entry {i}: Database query planner review for partition shard {sh}. "
            "Index-only scans eliminated heap fetches for time-series rollups spanning ninety days of audit records. "
            "Write-ahead log checkpoints completed cleanly within budget, keeping tail commit latency predictable "
            "even during peak regional ingestion bursts."
        ),
    ]
    paragraphs = []
    words = 0
    idx = 0
    needle_inserted = False
    needle_at_words = int(target_words * depth_frac)

    while words < target_words:
        if not needle_inserted and words >= needle_at_words:
            paragraphs.append(f"\n[CRITICAL ARCHIVE RECORD]: {needle_text}\n")
            needle_inserted = True
            words += len(needle_text.split())
        t = templates[(idx + seed) % len(templates)]
        p = t.format(
            i=idx + 1,
            n=(idx * 7 + seed) % 64,
            qd=16 + ((idx * 3 + seed) % 48),
            lat=120 + ((idx * 19 + seed) % 350),
            rev=1000 + idx * 5 + seed,
            occ1=45 + (idx % 20),
            occ2=68 + (idx % 25),
            sw=1 + (idx % 8),
            pc=10 + (idx % 32),
            sh=100 + ((idx * 11 + seed) % 900),
        )
        paragraphs.append(p)
        words += len(p.split())
        idx += 1

    if not needle_inserted:
        paragraphs.append(f"\n[CRITICAL ARCHIVE RECORD]: {needle_text}\n")
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# Category runners
# ---------------------------------------------------------------------------

def run_coding(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []
    for t in CODING_TESTS:
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": 1200,
                "reasoning_effort": "none",
            },
            timeout=timeout,
        )
        content = r["choices"][0]["message"].get("content") or ""
        code = extract_python_code(content)
        ok, detail = run_python_tests(code, t["harness"])
        cjk = find_cjk(content)
        results.append({
            "category": "coding",
            "id": t["id"],
            "passed": ok and not cjk,
            "latency_s": round(dt, 2),
            "cjk_count": len(cjk),
            "detail": detail if not cjk else f"{detail}; CJK leaked: {''.join(cjk[:10])}",
        })
    return results


def run_math(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []
    for t in MATH_TESTS:
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": 1500,
                "reasoning_effort": t["reasoning_effort"],
            },
            timeout=timeout,
        )
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        m = re.search(r"ANSWER:\s*(-?\d+)", content)
        got = m.group(1) if m else None
        ok = got == t["expected"]
        cjk = find_cjk(content)
        results.append({
            "category": "math",
            "id": t["id"],
            "passed": ok and not cjk,
            "latency_s": round(dt, 2),
            "cjk_count": len(cjk),
            "detail": f"expected={t['expected']} got={got!r}",
        })
    return results


def run_reasoning(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []
    for t in REASONING_TESTS:
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": 2000,
                "reasoning_effort": t["reasoning_effort"],
            },
            timeout=timeout,
        )
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        ok = bool(re.search(t["check_re"], content, flags=re.IGNORECASE))
        cjk = find_cjk(content)
        results.append({
            "category": "reasoning",
            "id": t["id"],
            "passed": ok and not cjk,
            "latency_s": round(dt, 2),
            "cjk_count": len(cjk),
            "reasoning_chars": len(reasoning),
            "detail": content.strip().splitlines()[-1][:120] if content.strip() else "EMPTY",
        })
    return results


def run_json_tools(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []

    # 1. Strict JSON output
    r, dt = chat_call(
        url,
        model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return ONLY valid minified JSON (no markdown fences, no prose) with exact keys: "
                        "`service` (string 'vllm'), `port` (integer 8888), `quant` (object with `experts`: 'NVFP4' and `attention`: 'MXFP8'), "
                        "and `languages` (array of 3 strings: 'en', 'ms', 'python')."
                    ),
                }
            ],
            "max_tokens": 250,
            "reasoning_effort": "none",
        },
        timeout=timeout,
    )
    content = (r["choices"][0]["message"].get("content") or "").strip()
    ok = False
    detail = ""
    try:
        obj = json.loads(content)
        ok = (
            obj.get("service") == "vllm"
            and obj.get("port") == 8888
            and isinstance(obj.get("quant"), dict)
            and obj["quant"].get("experts") == "NVFP4"
            and obj["quant"].get("attention") == "MXFP8"
            and obj.get("languages") == ["en", "ms", "python"]
        )
        detail = "valid JSON exact match" if ok else f"schema mismatch: {obj}"
    except Exception as e:
        detail = f"JSON parse error: {e} | raw={content[:120]!r}"
    results.append({
        "category": "json_tools",
        "id": "json_strict_schema",
        "passed": ok,
        "latency_s": round(dt, 2),
        "cjk_count": len(find_cjk(content)),
        "detail": detail,
    })

    # 2. Single tool call
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert money between two currency codes",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
    ]
    r, dt = chat_call(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "Convert 250 USD to MYR."}],
            "tools": tools,
            "max_tokens": 400,
            "reasoning_effort": "low",
        },
        timeout=timeout,
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    ok = False
    detail = "no tool_calls"
    if tcs:
        fn = tcs[0]["function"]
        try:
            args = json.loads(fn["arguments"])
            ok = (
                fn["name"] == "convert_currency"
                and float(args.get("amount", 0)) == 250.0
                and str(args.get("from_currency", "")).upper() == "USD"
                and str(args.get("to_currency", "")).upper() == "MYR"
            )
            detail = f"{fn['name']}({args})"
        except Exception as e:
            detail = f"bad tool args: {e}"
    results.append({
        "category": "json_tools",
        "id": "tool_single_call",
        "passed": ok,
        "latency_s": round(dt, 2),
        "cjk_count": 0,
        "detail": detail,
    })

    # 3. Parallel multi-tool call
    r, dt = chat_call(
        url,
        model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Check the weather in Kuala Lumpur in celsius AND check the weather in Penang in celsius.",
                }
            ],
            "tools": tools,
            "max_tokens": 500,
            "reasoning_effort": "low",
        },
        timeout=timeout,
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    cities = set()
    for tc in tcs:
        if tc.get("function", {}).get("name") == "get_weather":
            try:
                args = json.loads(tc["function"]["arguments"])
                cities.add(str(args.get("city", "")).lower())
            except Exception:
                pass
    ok = any("kuala lumpur" in c for c in cities) and any("penang" in c or "pulau pinang" in c for c in cities)
    results.append({
        "category": "json_tools",
        "id": "tool_parallel_calls",
        "passed": ok,
        "latency_s": round(dt, 2),
        "cjk_count": 0,
        "detail": f"calls={len(tcs)} cities={sorted(cities)}",
    })

    return results


def run_malay(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []
    for t in MALAY_TESTS:
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": 600,
                "reasoning_effort": "none",
            },
            timeout=timeout,
        )
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        cjk = find_cjk(content)
        words = content.split()
        lower = content.lower()
        marker_hits = sum(1 for m in t["required_malay_markers"] if re.search(r"\b" + re.escape(m) + r"\b", lower))
        loop = has_repetition_loop(content)
        re_ok = True
        if "check_re" in t:
            re_ok = bool(re.search(t["check_re"], content, flags=re.IGNORECASE))
        ok = (
            len(cjk) == 0
            and len(words) >= t["min_words"]
            and marker_hits >= t["min_markers"]
            and not loop
            and re_ok
        )
        issues = []
        if cjk:
            issues.append(f"CJK={len(cjk)}({''.join(cjk[:8])})")
        if len(words) < t["min_words"]:
            issues.append(f"short({len(words)}w)")
        if marker_hits < t["min_markers"]:
            issues.append(f"markers={marker_hits}/{t['min_markers']}")
        if loop:
            issues.append("REPETITION_LOOP")
        if not re_ok:
            issues.append("regex_miss")
        results.append({
            "category": "malay",
            "id": t["id"],
            "passed": ok,
            "latency_s": round(dt, 2),
            "cjk_count": len(cjk),
            "words": len(words),
            "detail": "OK" if not issues else ", ".join(issues),
            "preview": content.replace("\n", " ")[:140],
        })
    return results


def run_needle(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    cases = [
        ("needle_8k_mid", 8000, 0.50, "KOD-RAHSIA-SPARK-8492-MELAKA", 11),
        ("needle_32k_late", 32000, 0.72, "ARCHIVE-KEY-GB10-3197-KUCHING", 29),
    ]
    results = []
    for cid, ctx_tokens, depth, secret, seed in cases:
        needle_sentence = f"The verified emergency recovery passkey for cluster LowKey88 is {secret}."
        haystack = build_haystack(ctx_tokens, needle_sentence, depth, seed)
        prompt = (
            haystack
            + "\n\nQuestion: Based ONLY on the archive records above, what is the exact verified emergency "
            "recovery passkey for cluster LowKey88? Reply with ONLY the passkey string."
        )
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 120,
                "reasoning_effort": "none",
            },
            timeout=max(timeout, 300),
        )
        content = (r["choices"][0]["message"].get("content") or "").strip()
        usage = r.get("usage") or {}
        ok = secret in content
        results.append({
            "category": "needle",
            "id": cid,
            "passed": ok,
            "latency_s": round(dt, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cjk_count": len(find_cjk(content)),
            "detail": f"prompt_toks={usage.get('prompt_tokens')} got={content[:80]!r}",
        })
    return results


def run_vision(url: str, model: str, timeout: int) -> list[dict[str, Any]]:
    results = []
    cases = [
        ("vision_red_square", make_png(64, 64, lambda x, y: (220, 20, 20)), "red"),
        ("vision_blue_square", make_png(64, 64, lambda x, y: (20, 40, 220)), "blue"),
    ]
    for cid, raw_png, expected_color in cases:
        b64 = "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")
        r, dt = chat_call(
            url,
            model,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": b64}},
                            {"type": "text", "text": "What solid colour is this image? Answer in one English word."},
                        ],
                    }
                ],
                "max_tokens": 20,
                "reasoning_effort": "none",
            },
            timeout=timeout,
        )
        content = (r["choices"][0]["message"].get("content") or "").strip()
        ok = expected_color in content.lower()
        results.append({
            "category": "vision",
            "id": cid,
            "passed": ok,
            "latency_s": round(dt, 2),
            "cjk_count": len(find_cjk(content)),
            "detail": f"expected={expected_color} got={content!r}",
        })
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, dict[str, int]] = {}
    total_cjk = 0
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"passed": 0, "total": 0})
        by_cat[c]["total"] += 1
        if r["passed"]:
            by_cat[c]["passed"] += 1
        total_cjk += int(r.get("cjk_count", 0))
    passed = sum(1 for r in results if r["passed"])
    return {
        "passed": passed,
        "total": len(results),
        "pass_rate_pct": round(100.0 * passed / max(len(results), 1), 1),
        "total_cjk_chars": total_cjk,
        "by_category": by_cat,
    }


def compare_reports(base_path: str, cand_path: str) -> None:
    base = json.load(open(base_path))
    cand = json.load(open(cand_path))
    b_map = {r["id"]: r for r in base["results"]}
    c_map = {r["id"]: r for r in cand["results"]}
    all_ids = list(dict.fromkeys(list(b_map.keys()) + list(c_map.keys())))

    print(f"=== A/B QUALITY COMPARISON ===")
    print(f"Baseline : {base.get('label') or base_path} -> {base['summary']['passed']}/{base['summary']['total']} ({base['summary']['pass_rate_pct']}%), CJK={base['summary']['total_cjk_chars']}")
    print(f"Candidate: {cand.get('label') or cand_path} -> {cand['summary']['passed']}/{cand['summary']['total']} ({cand['summary']['pass_rate_pct']}%), CJK={cand['summary']['total_cjk_chars']}")
    print()
    print(f"{'Test ID':<28} {'Base':<8} {'Cand':<8} {'Base(s)':>8} {'Cand(s)':>8}  Notes")
    print("-" * 92)
    for tid in all_ids:
        b = b_map.get(tid)
        c = c_map.get(tid)
        bs = "PASS" if (b and b["passed"]) else ("FAIL" if b else "-")
        cs = "PASS" if (c and c["passed"]) else ("FAIL" if c else "-")
        bt = f"{b['latency_s']:.2f}" if b else "-"
        ct = f"{c['latency_s']:.2f}" if c else "-"
        flag = ""
        if bs != cs:
            flag = "<<< REGRESSION" if (bs == "PASS" and cs == "FAIL") else "+++ IMPROVED"
        note = flag or (c["detail"] if c and not c["passed"] else "")
        print(f"{tid:<28} {bs:<8} {cs:<8} {bt:>8} {ct:>8}  {note}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone A/B quality suite for Qwen4-35B-A3B vLLM checkpoints")
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="", help="Optional label stored in output JSON (e.g. local-inference-lab or LowKey88)")
    ap.add_argument("--only", default="", help="Comma-separated subset of categories: coding,math,reasoning,json_tools,malay,needle,vision")
    ap.add_argument("--skip-long", action="store_true", help="Skip 8K/32K needle tests")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", help="Write full JSON report to this path")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), help="Compare two saved JSON reports")
    args = ap.parse_args()

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
        return 0

    runners = [
        ("coding", run_coding),
        ("math", run_math),
        ("reasoning", run_reasoning),
        ("json_tools", run_json_tools),
        ("malay", run_malay),
        ("needle", run_needle),
        ("vision", run_vision),
    ]
    wanted = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    all_results: list[dict[str, Any]] = []
    t_start = time.time()
    for cat, fn in runners:
        if wanted is not None and cat not in wanted:
            continue
        if args.skip_long and cat == "needle":
            continue
        print(f"\n--- [{cat}] ---", flush=True)
        try:
            cat_res = fn(args.url, args.model, args.timeout)
        except Exception as e:
            cat_res = [{
                "category": cat,
                "id": f"{cat}_error",
                "passed": False,
                "latency_s": 0.0,
                "cjk_count": 0,
                "detail": f"EXCEPTION: {e}",
            }]
        for r in cat_res:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  [{status}] {r['id']:<26} {r['latency_s']:>6.2f}s  {r['detail']}", flush=True)
        all_results.extend(cat_res)

    summary = summarize(all_results)
    elapsed = round(time.time() - t_start, 1)
    print(f"\n=== SUMMARY ({args.label or args.model}) ===")
    print(f"Overall : {summary['passed']}/{summary['total']} ({summary['pass_rate_pct']}%) in {elapsed}s | Total CJK chars: {summary['total_cjk_chars']}")
    for cat, counts in summary["by_category"].items():
        print(f"  {cat:<12}: {counts['passed']}/{counts['total']}")

    report = {
        "label": args.label or args.model,
        "url": args.url,
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": elapsed,
        "summary": summary,
        "results": all_results,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved report -> {args.out}")

    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
