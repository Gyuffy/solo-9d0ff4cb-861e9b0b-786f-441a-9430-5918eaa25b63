"""旁白播出 API（仅依赖 Python 标准库）。

时间一律以样点为单位、从 0 开始计；音频为同采样率单声道 16 位小端 PCM。
所有涉及播出状态的操作都在同一把互斥锁内完成，因此“调时间”与“取音”
天然线性化：任意并发结果都等价于某一种确定的先后顺序。
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

try:  # 同时支持包方式（python -m app.main）与直接脚本方式运行。
    from .scheduler import solve_minimax
except ImportError:  # pragma: no cover
    from scheduler import solve_minimax

MAX_FETCH_SAMPLES = 1_000_000
BYTES_PER_SAMPLE = 2  # 16 位小端


class ProgramState:
    """整套节目的播出状态。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.sample_rate: Optional[int] = None
        self.silence: List[int] = []          # 原稿句前静音（样点）
        self.max_silence: List[int] = []      # 句前静音上限
        self.pcm: List[Optional[bytes]] = []  # 各句 PCM（16-bit LE mono）
        self.finalized = False
        # 时间轴：交替的 silence/pcm 块，每块记录总长与已取走的样点数。
        self.blocks: List[Dict[str, Any]] = []
        self.cursor = 0                       # 已播出的样点总数
        # 舞监对每句开口时间的覆盖约束（None 表示无此约束）。
        self.earliest: List[Optional[int]] = []
        self.latest: List[Optional[int]] = []

    # ---- 派生信息 -------------------------------------------------------

    @property
    def n(self) -> int:
        return len(self.silence)

    def silence_blocks(self) -> List[Dict[str, Any]]:
        return [b for b in self.blocks if b["type"] == "silence"]

    def total_samples(self) -> int:
        return sum(b["length"] for b in self.blocks)

    def locate(self, pos: int) -> Tuple[int, int]:
        """返回包含位置 pos 的 (块下标, 块内偏移)；pos 正好在末尾时返回越界下标。"""
        acc = 0
        for idx, block in enumerate(self.blocks):
            nxt = acc + block["length"]
            if pos < nxt:
                return idx, pos - acc
            acc = nxt
        return len(self.blocks), 0

    def speech_starts(self) -> List[int]:
        """各句开口（PCM 起点）在完整播出时间轴上的绝对样点位置。

        时间轴按“静音0、PCM0、静音1、PCM1……”连续排列。第 i 句的
        开口坐标 = 截至该句的静音前缀和 + 它前面所有 PCM 的固定长度。
        """
        starts: List[int] = []
        silence_acc = 0
        pcm_acc = 0
        for block in self.blocks:
            if block["type"] == "silence":
                silence_acc += block["length"]
            else:
                starts.append(silence_acc + pcm_acc)
                pcm_acc += block["length"]
        return starts

    def pcm_offset_before(self, i: int) -> int:
        """第 i 句之前所有 PCM 块的固定样点总数（坐标换算偏移量）。"""
        return sum(
            len(self.pcm[j]) // BYTES_PER_SAMPLE  # type: ignore[arg-type]
            for j in range(i)
        )

    # ---- 重排程 ---------------------------------------------------------

    def reschedule(self) -> Optional[List[int]]:
        """按当前约束重算各句静音长度；排不开返回 None，状态不变。

        已取部分不可改，静音取到一半时剩余长度仍可调整：
        * 未开始取的静音块：x_i ∈ [0, 上限]；
        * 正在取的静音块（0 < 已取 < 块长）：x_i ∈ [已取, 上限]，
          即已取样点锁死、剩余部分可长可短；
        * 已取完的静音块（其后 PCM 已开口）：x_i 锁死为当前块长。
        舞监的开口时间约束经固定 PCM 偏移换算到静音前缀和坐标。
        静音总样点数守恒，因此节目总长保持不变。
        """
        n = self.n
        a: List[int] = []
        b: List[int] = []
        E: List[Optional[int]] = []
        H: List[Optional[int]] = []

        sil_blocks = self.silence_blocks()
        for i in range(n):
            block = sil_blocks[i]
            sent = block["sent"]
            length = block["length"]
            if sent == 0:
                a.append(0)
                b.append(self.max_silence[i])
            elif sent < length:
                # 取到一半：已取部分锁死，剩余长度仍可调整。
                a.append(sent)
                b.append(self.max_silence[i])
            else:
                # 整块取完、后续 PCM 已开口：长度彻底锁死。
                a.append(length)
                b.append(length)

            # 舞监约束：完整时间轴坐标 -> 静音前缀和坐标。
            offset = self.pcm_offset_before(i)
            e = None if self.earliest[i] is None else self.earliest[i] - offset
            h = None if self.latest[i] is None else self.latest[i] - offset
            if e is not None and e < 0:
                e = 0
            E.append(e)
            H.append(h)

        total = sum(self.silence)  # 静音总量守恒 => 节目总长不变
        x = solve_minimax(a, b, self.silence, total, E, H)
        if x is None:
            return None

        # 落地新静音长度（PCM 块长度永不改变）。
        for i, block in enumerate(sil_blocks):
            if x[i] < block["sent"]:  # 防御：不得短过已取走的部分
                return None
            block["length"] = x[i]
        return x


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


STATE = ProgramState()


class Handler(BaseHTTPRequestHandler):
    server_version = "NarrationPlayout/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # 安静一点
        return

    # ---- 响应工具 -------------------------------------------------------

    def send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, status: int, message: str) -> None:
        self.send_json(status, {"error": message})

    def read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ApiError(400, "请求体必须是 UTF-8 JSON")
        if not isinstance(data, dict):
            raise ApiError(400, "请求体必须是 JSON 对象")
        return data

    # ---- 路由 -----------------------------------------------------------

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/healthz":
                self.send_json(200, {"status": "ok"})
            elif path == "/program/schedule":
                self.handle_schedule()
            elif path == "/playout/fetch":
                self.handle_fetch(parse_qs(parsed.query))
            else:
                raise ApiError(404, "未知路径")
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message)

    def do_POST(self) -> None:
        try:
            path = urlparse(self.path).path.rstrip("/")
            if path == "/program":
                self.handle_create()
            elif path == "/program/finalize":
                self.handle_finalize()
            else:
                raise ApiError(404, "未知路径")
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message)

    def do_PUT(self) -> None:
        try:
            parts = urlparse(self.path).path.rstrip("/").split("/")
            # ['', 'program', 'sentences', '<i>', 'pcm']
            if len(parts) == 5 and parts[1:3] == ["program", "sentences"] and parts[4] == "pcm":
                self.handle_upload_pcm(parts[3])
                return
            raise ApiError(404, "未知路径（PCM 上传路径为 /program/sentences/<i>/pcm）")
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message)

    def do_PATCH(self) -> None:
        try:
            parts = urlparse(self.path).path.rstrip("/").split("/")
            if len(parts) == 4 and parts[1:3] == ["program", "sentences"]:
                self.handle_adjust(parts[3])
            else:
                raise ApiError(404, "未知路径")
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message)

    def do_DELETE(self) -> None:
        try:
            if urlparse(self.path).path.rstrip("/") == "/program":
                with STATE.lock:
                    STATE.reset()
                self.send_json(200, {"status": "deleted"})
            else:
                raise ApiError(404, "未知路径")
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message)

    # ---- 建节目 / 上传 / 定稿 -------------------------------------------

    def handle_create(self) -> None:
        data = self.read_json_body()
        sample_rate = data.get("sample_rate")
        sentences = data.get("sentences")
        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ApiError(400, "sample_rate 必须是正整数")
        if not isinstance(sentences, list) or not sentences:
            raise ApiError(400, "sentences 必须是非空数组")

        silence: List[int] = []
        max_silence: List[int] = []
        for i, item in enumerate(sentences):
            if not isinstance(item, dict):
                raise ApiError(400, f"第 {i} 句配置必须是对象")
            s = item.get("silence")
            m = item.get("max_silence")
            if not isinstance(s, int) or isinstance(s, bool) or s < 0:
                raise ApiError(400, f"第 {i} 句 silence 必须是非负整数（样点）")
            if not isinstance(m, int) or isinstance(m, bool) or m < s:
                raise ApiError(400, f"第 {i} 句 max_silence 必须是 >= silence 的整数")
            silence.append(s)
            max_silence.append(m)

        with STATE.lock:
            STATE.reset()
            STATE.sample_rate = sample_rate
            STATE.silence = silence
            STATE.max_silence = max_silence
            STATE.pcm = [None] * len(sentences)
            STATE.earliest = [None] * len(sentences)
            STATE.latest = [None] * len(sentences)
        self.send_json(201, {
            "sample_rate": sample_rate,
            "sentence_count": len(sentences),
            "total_silence_samples": sum(silence),
        })

    def handle_upload_pcm(self, index_text: str) -> None:
        try:
            idx = int(index_text)
        except ValueError:
            raise ApiError(400, "句下标必须是整数")
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if len(body) % BYTES_PER_SAMPLE != 0:
            raise ApiError(400, "PCM 字节数必须为偶数（16 位样点）")
        if not body:
            raise ApiError(400, "PCM 内容为空")
        with STATE.lock:
            if STATE.sample_rate is None:
                raise ApiError(409, "节目尚未创建")
            if STATE.finalized:
                raise ApiError(409, "节目已定稿，不能再上传")
            if not 0 <= idx < STATE.n:
                raise ApiError(404, "句下标越界")
            STATE.pcm[idx] = body
            self.send_json(200, {
                "index": idx,
                "samples": len(body) // BYTES_PER_SAMPLE,
                "bytes": len(body),
            })

    def handle_finalize(self) -> None:
        with STATE.lock:
            if STATE.sample_rate is None:
                raise ApiError(409, "节目尚未创建")
            if STATE.finalized:
                raise ApiError(409, "节目已定稿")
            missing = [i for i, p in enumerate(STATE.pcm) if p is None]
            if missing:
                raise ApiError(409, f"以下句子缺少 PCM：{missing}")

            blocks: List[Dict[str, Any]] = []
            for i in range(STATE.n):
                blocks.append({"type": "silence", "length": STATE.silence[i], "sent": 0})
                blocks.append({
                    "type": "pcm",
                    "length": len(STATE.pcm[i]) // BYTES_PER_SAMPLE,  # type: ignore[arg-type]
                    "sent": 0,
                    "index": i,
                })
            STATE.blocks = blocks
            STATE.finalized = True
            x = STATE.reschedule()  # 原稿本身可行，这里生成初始安排
            if x is None:
                STATE.finalized = False
                STATE.blocks = []
                raise ApiError(409, "初始排程不可行")
            self.send_json(200, {
                "status": "finalized",
                "schedule": self._schedule_payload(),
            })

    # ---- 查询 / 调整 / 取音 ---------------------------------------------

    def _schedule_payload(self) -> Dict[str, Any]:
        starts = STATE.speech_starts()
        sil = STATE.silence_blocks()
        return {
            "sample_rate": STATE.sample_rate,
            "cursor": STATE.cursor,
            "total_samples": STATE.total_samples(),
            "sentences": [
                {
                    "index": i,
                    "speech_start": starts[i],
                    "silence": sil[i]["length"],
                    "earliest": STATE.earliest[i],
                    "latest": STATE.latest[i],
                    "pcm_samples": len(STATE.pcm[i]) // BYTES_PER_SAMPLE,  # type: ignore[arg-type]
                }
                for i in range(STATE.n)
            ],
        }

    def handle_schedule(self) -> None:
        with STATE.lock:
            if STATE.sample_rate is None:
                raise ApiError(404, "节目不存在")
            self.send_json(200, {
                "finalized": STATE.finalized,
                "schedule": self._schedule_payload() if STATE.finalized else None,
            })

    def handle_adjust(self, index_text: str) -> None:
        try:
            idx = int(index_text)
        except ValueError:
            raise ApiError(400, "句下标必须是整数")
        data = self.read_json_body()

        def parse_bound(name: str) -> Any:
            if name not in data:
                return _UNSET
            value = data[name]
            if value is None:
                return None
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ApiError(400, f"{name} 必须是非负整数或 null")
            return value

        new_earliest = parse_bound("earliest")
        new_latest = parse_bound("latest")

        with STATE.lock:
            if not STATE.finalized:
                raise ApiError(409, "节目尚未定稿，无法调整")
            if not 0 <= idx < STATE.n:
                raise ApiError(404, "句下标越界")

            old_earliest = STATE.earliest[idx]
            old_latest = STATE.latest[idx]
            if new_earliest is not _UNSET:
                STATE.earliest[idx] = new_earliest
            if new_latest is not _UNSET:
                STATE.latest[idx] = new_latest
            e = STATE.earliest[idx]
            h = STATE.latest[idx]
            if e is not None and h is not None and e > h:
                STATE.earliest[idx] = old_earliest
                STATE.latest[idx] = old_latest
                raise ApiError(400, "最早开口时间不能晚于最晚开口时间")

            # 备份静音块长度，排不开时整体回滚（按原安排续播）。
            old_lengths = [b["length"] for b in STATE.silence_blocks()]
            result = STATE.reschedule()
            if result is None:
                for block, length in zip(STATE.silence_blocks(), old_lengths):
                    block["length"] = length
                STATE.earliest[idx] = old_earliest
                STATE.latest[idx] = old_latest
                self.send_error_json(409, "调整后排不开：已拒绝，按原安排续播")
                return

            self.send_json(200, {
                "status": "accepted",
                "index": idx,
                "max_abs_deviation": max(
                    abs(result[i] - STATE.silence[i]) for i in range(STATE.n)
                ),
                "schedule": self._schedule_payload(),
            })

    def handle_fetch(self, query: Dict[str, List[str]]) -> None:
        raw_n = query.get("n", ["1024"])[0]
        try:
            n = int(raw_n)
        except ValueError:
            raise ApiError(400, "n 必须是整数")
        if n <= 0:
            raise ApiError(400, "n 必须是正整数（每次取多少个样点）")
        n = min(n, MAX_FETCH_SAMPLES)

        with STATE.lock:
            if not STATE.finalized:
                raise ApiError(409, "节目尚未定稿")
            begin = STATE.cursor
            out = bytearray()
            produced = 0
            # 完全以全局 cursor 定位；已播块（在 cursor 之前）由不变量
            # 保证不会再被 reschedule 改动。
            while produced < n:
                idx, offset = STATE.locate(STATE.cursor)
                if idx >= len(STATE.blocks):
                    break
                block = STATE.blocks[idx]
                take = min(block["length"] - offset, n - produced)
                if block["type"] == "silence":
                    out += b"\x00\x00" * take
                else:
                    pcm = STATE.pcm[block["index"]]
                    start_byte = offset * BYTES_PER_SAMPLE
                    out += pcm[start_byte:start_byte + take * BYTES_PER_SAMPLE]  # type: ignore[index]
                STATE.cursor += take
                produced += take

            # 用 cursor 重建各块 sent：cursor 之前的块全部取完，
            # 含 cursor 的块取到块内偏移处。
            cur_idx, cur_offset = STATE.locate(STATE.cursor)
            for j, block in enumerate(STATE.blocks):
                if j < cur_idx:
                    block["sent"] = block["length"]
                elif j == cur_idx:
                    block["sent"] = cur_offset
                else:
                    block["sent"] = 0

            end_reached = cur_idx >= len(STATE.blocks)
            self.send_response(200)
            self.send_header("Content-Type", "audio/L16; rate=%d; channels=1" % STATE.sample_rate)
            self.send_header("Content-Length", str(len(out)))
            self.send_header("X-Sample-Rate", str(STATE.sample_rate))
            self.send_header("X-Begin-Sample", str(begin))
            self.send_header("X-End-Sample", str(STATE.cursor))
            self.send_header("X-Playout-End", "true" if end_reached else "false")
            self.end_headers()
            self.wfile.write(out)


_UNSET = object()


def main(host: str = "0.0.0.0", port: int = 8080) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"旁白播出 API 监听 http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    import os

    main(port=int(os.environ.get("PORT", "8080")))
