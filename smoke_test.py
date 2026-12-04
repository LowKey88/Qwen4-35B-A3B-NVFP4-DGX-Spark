#!/usr/bin/env python3
"""Smoke test: chat, tool calling, thinking and vision against the running server.

Usage: python3 smoke_test.py [--url http://127.0.0.1:8888] [--model qwen4-35b-a3b]
API key (optional) from env VLLM_API_KEY.
"""
import argparse, base64, json, os, struct, time, urllib.request, zlib


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def ch(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    a = ap.parse_args()
    h = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]

    def call(body):
        t = time.time()
        req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps({"model": a.model, **body}).encode(), h)
        return json.load(urllib.request.urlopen(req, timeout=300)), time.time() - t

    r, dt = call({"messages": [{"role": "user", "content": "In two sentences, what is a DGX Spark?"}], "max_tokens": 200, "reasoning_effort": "none"})
    print(f"[chat]    {dt:.1f}s  {r['choices'][0]['message']['content'][:160]!r}")

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r, dt = call({"messages": [{"role": "user", "content": "What's the weather in Kuala Lumpur?"}], "tools": tools, "max_tokens": 300, "reasoning_effort": "low"})
    tc = r["choices"][0]["message"].get("tool_calls")
    print(f"[tools]   {dt:.1f}s  {'OK ' + tc[0]['function']['name'] + ' ' + tc[0]['function']['arguments'] if tc else 'NO TOOL CALL'}")

    r, dt = call({"messages": [{"role": "user", "content": "3 servers with 128 GB RAM each; 5 VMs of 48 GB each. Do they fit? Short answer."}], "max_tokens": 2000})
    m = r["choices"][0]["message"]
    think = m.get("reasoning_content") or m.get("reasoning") or ""
    print(f"[think]   {dt:.1f}s  reasoning {len(think)} chars, answer {(m.get('content') or '')[:120]!r}")

    img = "data:image/png;base64," + base64.b64encode(png(64, 64, (220, 20, 20))).decode()
    r, dt = call({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "What colour is this image? One word."}]}],
                  "max_tokens": 20, "reasoning_effort": "none"})
    print(f"[vision]  {dt:.1f}s  {r['choices'][0]['message']['content'].strip()!r}")


if __name__ == "__main__":
    main()
