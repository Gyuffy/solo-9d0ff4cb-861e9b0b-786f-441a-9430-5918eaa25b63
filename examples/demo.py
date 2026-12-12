#!/usr/bin/env python3
"""端到端演示：建节目 -> 上传 PCM -> 定稿 -> 舞监调整 -> 按样点取音。

仅用标准库。默认连本机 8080，可用环境变量 BASE_URL 覆盖。
"""

import http.client
import json
import os
import struct
from urllib.parse import urlparse

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8080")
SAMPLE_RATE = 48000


def request(method, path, body=None, raw=None):
    parsed = urlparse(BASE_URL)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=10)
    headers = {}
    payload = b""
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw is not None:
        payload = raw
        headers["Content-Type"] = "audio/L16"
    conn.request(method, path, payload, headers)
    resp = conn.getresponse()
    data = resp.read()
    ctype = resp.getheader("Content-Type") or ""
    parsed_body = json.loads(data) if "json" in ctype and data else data
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"{method} {path} -> {resp.status}: {parsed_body}")
    return resp.status, parsed_body


def make_pcm(freq_hz, samples, amplitude=8000):
    """生成一个正弦波的单声道 16-bit 小端 PCM。"""
    import math
    return b"".join(
        struct.pack("<h", int(amplitude * math.sin(2 * math.pi * freq_hz * t / SAMPLE_RATE)))
        for t in range(samples)
    )


def main():
    # 清理可能存在的旧节目。
    try:
        request("DELETE", "/program")
    except RuntimeError:
        pass

    # 1. 建节目：3 句，注明每句句前静音原长与上限（单位：样点）。
    _, created = request("POST", "/program", {
        "sample_rate": SAMPLE_RATE,
        "sentences": [
            {"silence": 4800, "max_silence": 24000},   # 原 0.1s，上限 0.5s
            {"silence": 9600, "max_silence": 24000},   # 原 0.2s
            {"silence": 14400, "max_silence": 24000},  # 原 0.3s
        ],
    })
    print("已建节目：", created)

    # 2. 按句序上传同采样率、单声道、16-bit 小端 PCM。
    for i, freq in enumerate((220, 330, 440)):
        pcm = make_pcm(freq, SAMPLE_RATE // 2)  # 每句 0.5 秒
        status, info = request("PUT", f"/program/sentences/{i}/pcm", raw=pcm)
        print(f"句 {i} PCM 上传：", info)

    # 3. 定稿：开场照原稿播，返回各句起点。
    _, finalized = request("POST", "/program/finalize")
    print("定稿排程：")
    for s in finalized["schedule"]["sentences"]:
        print(f"  句 {s['index']}: 起点样点 {s['speech_start']}，"
              f"句前静音 {s['silence']}")

    # 4. 舞监临场调整：要求句 1 的开口不早于某样点。
    target = finalized["schedule"]["sentences"][1]["speech_start"] + 4800
    _, adjusted = request("PATCH", "/program/sentences/1",
                          {"earliest": target})
    print(f"调整句 1 最早开口为 {target}：接受，"
          f"最大绝对偏差 {adjusted['max_abs_deviation']} 样点")
    for s in adjusted["schedule"]["sentences"]:
        print(f"  句 {s['index']}: 起点样点 {s['speech_start']}，"
              f"句前静音 {s['silence']}")

    # 5. 排不开的调整会被拒绝，原安排不变。
    try:
        request("PATCH", "/program/sentences/0",
                {"earliest": 10 ** 9})
    except RuntimeError as exc:
        print("被拒绝的调整：", exc)

    # 6. 播出机按样点数逐段取 PCM。
    total = 0
    chunks = 0
    while True:
        parsed = urlparse(BASE_URL)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=10)
        conn.request("GET", "/playout/fetch?n=4096")
        resp = conn.getresponse()
        data = resp.read()
        end = resp.getheader("X-Playout-End")
        conn.close()
        if not data:
            print("播放结束。")
            break
        total += len(data) // 2
        chunks += 1
        if end == "true":
            print(f"共取 {chunks} 段、{total} 个样点，到达片尾。")
            break


if __name__ == "__main__":
    main()
