#!/usr/bin/env python3
# prefill.png: cold prefill (tok/s bars) + TTFT (line) for Qwen4-35B-A3B-NVFP4 on one DGX Spark.
rows = [("1.7K", 1698, 5916, 0.29), ("9.7K", 9661, 5700, 1.70), ("26K", 26276, 5520, 4.76), ("52K", 52489, 5566, 9.43), ("96K", 96061, 5352, 17.95)]
W, H = 1600, 900
X0, Y0, PW, PH = 110, 190, 1380, 540
MAXV, MAXT = 7000, 20
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Inter,Segoe UI,Arial">',
     f'<rect width="{W}" height="{H}" fill="#0b1220"/>',
     '<text x="60" y="70" fill="#f8fafc" font-size="36" font-weight="700">Cold prefill: Qwen4-35B-A3B-NVFP4 on one DGX Spark</text>',
     '<text x="60" y="108" fill="#94a3b8" font-size="20">Unique prompt per run (no prefix-cache help) · 1 output token · vLLM qwen4 image · FP8 KV · median of 2–3 runs</text>']
for v in range(0, MAXV + 1, 1000):
    y = Y0 + PH - PH * v / MAXV
    s.append(f'<line x1="{X0}" y1="{y:.0f}" x2="{X0+PW}" y2="{y:.0f}" stroke="#1e293b"/><text x="{X0-14}" y="{y+5:.0f}" fill="#64748b" font-size="15" text-anchor="end">{v//1000}K</text>')
for t in range(0, MAXT + 1, 5):
    y = Y0 + PH - PH * t / MAXT
    s.append(f'<text x="{X0+PW+14}" y="{y+5:.0f}" fill="#f59e0b" font-size="15">{t}s</text>')
s.append(f'<text x="{X0-14}" y="{Y0-22}" fill="#76b900" font-size="16" text-anchor="end">prefill tok/s</text>')
s.append(f'<text x="{X0+PW+14}" y="{Y0-22}" fill="#f59e0b" font-size="16">TTFT</text>')
bw = PW / len(rows); pts = []
for i, (lab, ptok, tps, ttft) in enumerate(rows):
    x = X0 + i * bw + bw * 0.22; w = bw * 0.56; h = PH * tps / MAXV
    s.append(f'<rect x="{x:.0f}" y="{Y0+PH-h:.0f}" width="{w:.0f}" height="{h:.0f}" rx="8" fill="#76b900"/>')
    s.append(f'<text x="{x+w/2:.0f}" y="{Y0+PH-h+34:.0f}" fill="#0b1220" font-size="22" font-weight="800" text-anchor="middle">{tps:,}</text>')
    s.append(f'<text x="{x+w/2:.0f}" y="{Y0+PH+34:.0f}" fill="#e2e8f0" font-size="20" font-weight="600" text-anchor="middle">{lab} tokens</text>')
    pts.append((x + w / 2, Y0 + PH - PH * ttft / MAXT, ttft))
s.append('<polyline fill="none" stroke="#f59e0b" stroke-width="4" points="' + " ".join(f"{x:.0f},{y:.0f}" for x, y, _ in pts) + '"/>')
for x, y, t in pts:
    s.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="8" fill="#f59e0b" stroke="#0b1220" stroke-width="2"/>')
    s.append(f'<rect x="{x+12:.0f}" y="{y-34:.0f}" width="66" height="26" rx="5" fill="#0b1220"/><text x="{x+45:.0f}" y="{y-15:.0f}" fill="#f59e0b" font-size="17" font-weight="700" text-anchor="middle">{t:.2f}s</text>')
fy = Y0 + PH + 80
s.append(f'<rect x="{X0}" y="{fy}" width="16" height="16" rx="3" fill="#76b900"/><text x="{X0+24}" y="{fy+14}" fill="#cbd5e1" font-size="17">Prefill throughput: flat at ~5,300–5,900 tok/s from 2K to 96K tokens</text>')
s.append(f'<rect x="{X0}" y="{fy+30}" width="16" height="16" rx="3" fill="#f59e0b"/><text x="{X0+24}" y="{fy+44}" fill="#cbd5e1" font-size="17">Time to first token grows linearly: 96K-token cold prompt ≈ 18 s; follow-up turns hit the prefix cache</text>')
s.append(f'<text x="{W-40}" y="{H-24}" fill="#475569" font-size="16" text-anchor="end">by Hisyam Nasir</text></svg>')
open("prefill_chart.html", "w").write('<html><body style="margin:0;background:#0b1220">' + "".join(s) + "</body></html>")
