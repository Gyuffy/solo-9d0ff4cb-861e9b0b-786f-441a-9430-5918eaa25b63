"""端到端测试：在线程中启动真实 HTTP 服务，走完整播出流程。"""

import http.client
import json
import os
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import main  # noqa: E402
from main import Handler, STATE  # noqa: E402


def pcm(value: int, samples: int) -> bytes:
    """生成全填充某 16-bit LE 样点值的 PCM。"""
    return (value & 0xFFFF).to_bytes(2, "little", signed=False) * samples


class Client:
    def __init__(self, port: int):
        self.port = port

    def req(self, method: str, path: str, body=None, raw=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {}
        payload = b""
        if body is not None:
            if raw:
                payload = body
                headers["Content-Type"] = "audio/L16"
            else:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        data = resp.read()
        ctype = resp.getheader("Content-Type") or ""
        parsed = json.loads(data) if "json" in ctype and data else None
        conn.close()
        return resp.status, parsed, data, resp

    def get(self, path):
        return self.req("GET", path)

    def post(self, path, body=None):
        return self.req("POST", path, body)

    def put_raw(self, path, data: bytes):
        return self.req("PUT", path, data, raw=True)

    def patch(self, path, body=None):
        return self.req("PATCH", path, body)

    def delete(self, path):
        return self.req("DELETE", path)


class ApiTests(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    client: Client

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = Client(cls.port)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        self.client.delete("/program")

    def _create_and_finalize(self):
        # 3 句：静音 [10, 20, 30]，上限 [50, 50, 50]，每句 PCM 100 样点。
        status, body, _, _ = self.client.post("/program", {
            "sample_rate": 48000,
            "sentences": [
                {"silence": 10, "max_silence": 50},
                {"silence": 20, "max_silence": 50},
                {"silence": 30, "max_silence": 50},
            ],
        })
        self.assertEqual(status, 201, body)
        for i, val in enumerate((0xA0, 0xB0, 0xC0)):
            status, body, _, _ = self.client.put_raw(
                f"/program/sentences/{i}/pcm", pcm(val, 100)
            )
            self.assertEqual(status, 200, body)
            self.assertEqual(body["samples"], 100)
        status, body, _, _ = self.client.post("/program/finalize")
        self.assertEqual(status, 200, body)
        sched = body["schedule"]
        self.assertEqual(sched["total_samples"], 60 + 300)
        # 完整时间轴坐标：句0=10；句1=10+100(PCM0)+20=130；
        # 句2=130+100(PCM1)+30=260。
        self.assertEqual(
            [s["speech_start"] for s in sched["sentences"]], [10, 130, 260]
        )
        self.assertEqual(
            [s["silence"] for s in sched["sentences"]], [10, 20, 30]
        )

    def test_full_lifecycle_and_pcm_boundaries(self):
        self._create_and_finalize()

        # 取静音：前 10 样点必须全 0。
        status, _, data, resp = self.client.get("/playout/fetch?n=10")
        self.assertEqual(status, 200)
        self.assertEqual(len(data), 20)
        self.assertEqual(data, b"\x00" * 20)
        self.assertEqual(resp.getheader("X-Begin-Sample"), "0")
        self.assertEqual(resp.getheader("X-End-Sample"), "10")

        # 紧接着是第 0 句 PCM，内容与上传一致。
        status, _, data, _ = self.client.get("/playout/fetch?n=100")
        self.assertEqual(data, pcm(0xA0, 100))

        # 跨块取：第 1 句的 20 个静音 + 第 1 句 PCM 前 5 个样点。
        status, _, data, resp = self.client.get("/playout/fetch?n=25")
        self.assertEqual(data, b"\x00" * 40 + pcm(0xB0, 5))
        self.assertEqual(resp.getheader("X-Begin-Sample"), "110")
        self.assertEqual(resp.getheader("X-End-Sample"), "135")

    def test_adjust_accepted_returns_new_starts(self):
        self._create_and_finalize()
        # 句 1 原开口 130（完整时间轴）。要求不早于 140，即其静音前缀和
        # P_1 需 >= 140 - 100(PCM0) = 40（原为 30）。
        status, body, _, _ = self.client.patch(
            "/program/sentences/1", {"earliest": 140}
        )
        self.assertEqual(status, 200, body)
        sents = body["schedule"]["sentences"]
        self.assertGreaterEqual(sents[1]["speech_start"], 140)
        # 总长不变（静音总量守恒）。
        self.assertEqual(body["schedule"]["total_samples"], 360)
        self.assertEqual(sum(s["silence"] for s in sents), 60)
        # 最小化最大绝对偏差：P_1>=40 且 x_2<=total-40=20（原 30，偏差 10），
        # d=5 时 x_2>=25 会使 P_1 最多 35，无法满足，故最优偏差为 10。
        self.assertEqual(body["max_abs_deviation"], 10)

    def test_adjust_rejected_keeps_original_schedule(self):
        self._create_and_finalize()
        # 句 0 静音上限 50，开口最早也只能到 50；要求 >= 80 排不开。
        status, body, _, _ = self.client.patch(
            "/program/sentences/0", {"earliest": 80}
        )
        self.assertEqual(status, 409)
        status, body, _, _ = self.client.get("/program/schedule")
        sents = body["schedule"]["sentences"]
        self.assertEqual(
            [s["speech_start"] for s in sents], [10, 130, 260]
        )
        self.assertEqual(
            [s["silence"] for s in sents], [10, 20, 30]
        )
        self.assertIsNone(sents[0]["earliest"])

    def test_adjust_mid_silence_remaining_length(self):
        self._create_and_finalize()
        # 句 0 静音 10 个样点，先取走 4 个（取到一半）。
        status, _, data, _ = self.client.get("/playout/fetch?n=4")
        self.assertEqual(data, b"\x00" * 8)

        # 要求句 1 最晚开口 125（静音前缀和 P_1 <= 25，原为 30）。
        # 句 0 已取 4 个样点锁死，但其剩余部分（原 6 个）仍可缩短，
        # 所以可以通过压缩句 0 剩余静音 + 句 1 静音共同满足。
        status, body, _, _ = self.client.patch(
            "/program/sentences/1", {"latest": 125}
        )
        self.assertEqual(status, 200, body)
        sents = body["schedule"]["sentences"]
        self.assertGreaterEqual(sents[0]["silence"], 4)  # 不得短过已取
        self.assertLessEqual(sents[1]["speech_start"], 125)
        self.assertEqual(body["schedule"]["total_samples"], 360)

        # 已取的 4 个静音样点无法收回，节目继续播放不受影响：
        # 再取 6 个仍为静音（若句 0 被压到刚好 4，则提前进入 PCM）。
        status, _, data, _ = self.client.get("/playout/fetch?n=6")
        # 数据要么全静音，要么静音后接 PCM，但绝不能出现长度越界。
        self.assertEqual(len(data), 12)

        # 已整块取完的句 0，其 PCM 开口位置不可再移动：给个无法满足的
        # 最早约束（要求开口 >= 999）必须被拒绝。
        # 先把句 0 全部播完。
        self.client.get("/playout/fetch?n=200")
        status, body, _, _ = self.client.patch(
            "/program/sentences/0", {"earliest": 999}
        )
        self.assertEqual(status, 409, body)

    def test_constraints_of_other_sentences_remain(self):
        self._create_and_finalize()
        # 句 1 完整时间轴开口原 130；给最晚 145（对应静音前缀和 <= 45）。
        status, body, _, _ = self.client.patch(
            "/program/sentences/1", {"latest": 145}
        )
        self.assertEqual(status, 200, body)
        # 再调句 0 的最早开口（原 10 -> 不早于 12，对应 P_0 >= 12）。
        status, body, _, _ = self.client.patch(
            "/program/sentences/0", {"earliest": 12}
        )
        self.assertEqual(status, 200, body)
        sents = body["schedule"]["sentences"]
        self.assertEqual(sents[1]["latest"], 145)
        self.assertLessEqual(sents[1]["speech_start"], 145)
        self.assertEqual(sents[0]["earliest"], 12)
        self.assertGreaterEqual(sents[0]["speech_start"], 12)

        # null 清除单条约束，另一句的约束不受影响。
        status, body, _, _ = self.client.patch(
            "/program/sentences/0", {"earliest": None}
        )
        self.assertEqual(status, 200, body)
        self.assertIsNone(body["schedule"]["sentences"][0]["earliest"])
        self.assertEqual(body["schedule"]["sentences"][1]["latest"], 145)

    def test_playout_end_marker_and_overfetch(self):
        self._create_and_finalize()
        # 总长 360 样点，一次要 10 万也只返回剩余部分。
        status, _, data, resp = self.client.get(
            f"/playout/fetch?n={100_000}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(data), 360 * 2)
        self.assertEqual(resp.getheader("X-Playout-End"), "true")
        self.assertEqual(resp.getheader("X-End-Sample"), "360")
        # 播完后再取返回空流与结束标记。
        status, _, data, resp = self.client.get("/playout/fetch?n=16")
        self.assertEqual(status, 200)
        self.assertEqual(data, b"")
        self.assertEqual(resp.getheader("X-Playout-End"), "true")

    def test_validation_errors(self):
        status, body, _, _ = self.client.post("/program", {
            "sample_rate": 0, "sentences": [{"silence": 1, "max_silence": 2}],
        })
        self.assertEqual(status, 400)

        # max_silence < silence 直接拒绝。
        status, body, _, _ = self.client.post("/program", {
            "sample_rate": 48000,
            "sentences": [{"silence": 10, "max_silence": 5}],
        })
        self.assertEqual(status, 400)

        # 合法节目：奇数字节 PCM 拒绝。
        self.client.post("/program", {
            "sample_rate": 48000,
            "sentences": [{"silence": 10, "max_silence": 50}],
        })
        status, _, _, _ = self.client.put_raw(
            "/program/sentences/0/pcm", b"\x00\x00\x00"  # 奇数字节
        )
        self.assertEqual(status, 400)

        self.client.put_raw("/program/sentences/0/pcm", pcm(1, 4))
        status, _, _, _ = self.client.post("/program/finalize")
        self.assertEqual(status, 200)

        # 缺料场景：两句节目只传了零句 PCM。
        self.client.delete("/program")
        self.client.post("/program", {
            "sample_rate": 48000,
            "sentences": [
                {"silence": 1, "max_silence": 2},
                {"silence": 1, "max_silence": 2},
            ],
        })
        status, body, _, _ = self.client.post("/program/finalize")
        self.assertEqual(status, 409)
        self.assertIn("缺少 PCM", body["error"])

        status, _, _, _ = self.client.patch(
            "/program/sentences/0", {"earliest": 1}
        )
        self.assertEqual(status, 409)  # 未定稿

    def test_concurrent_adjust_and_fetch_is_linearizable(self):
        self._create_and_finalize()
        errors = []
        total = 360
        # 并发：一个线程持续取音直到播完，多个线程交替调整（含必被拒绝的）。
        fetched = bytearray()

        def fetch_loop():
            nonlocal fetched
            try:
                while True:
                    status, _, data, resp = self.client.get(
                        "/playout/fetch?n=7"
                    )
                    assert status == 200
                    if not data:
                        assert resp.getheader("X-Playout-End") == "true"
                        break
                    fetched.extend(data)
                    if int(resp.getheader("X-End-Sample")) >= total:
                        break
            except Exception as exc:  # pragma: no cover - 测试断言用
                errors.append(exc)

        def adjust_loop(values):
            try:
                for v in values:
                    status, _, _, _ = self.client.patch(
                        "/program/sentences/1", {"earliest": v}
                    )
                    # 被拒绝（409）是合法结果；只有 5xx 才算故障。
                    assert status in (200, 400, 409), status
                    time.sleep(0)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=fetch_loop)
        # 完整时间轴坐标：句 1 原开口 130，给一组可行与不可行的最早约束。
        t2 = threading.Thread(target=adjust_loop, args=([125, 140, 120, 999, 135],))
        t3 = threading.Thread(target=adjust_loop, args=([150, None, 130],))
        t1.start(); t2.start(); t3.start()
        t1.join(); t2.join(); t3.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(fetched), total * 2)

        # 线性化校验：静音段必须全 0；每段 PCM 必须与某句上传内容逐字节一致，
        # 且三句 PCM 按句序各出现一次（调整只动静音，不动 PCM 与顺序）。
        raw = bytes(fetched)
        # 找到三段非零 PCM 的位置。
        pcm_runs = []
        i = 0
        while i < len(raw):
            if raw[i:i + 2] != b"\x00\x00":
                j = i
                while j < len(raw) and raw[j:j + 2] != b"\x00\x00":
                    j += 2
                pcm_runs.append((i, j))
                i = j
            else:
                i += 2
        self.assertEqual(len(pcm_runs), 3)
        for k, (lo, hi) in enumerate(pcm_runs):
            self.assertEqual(raw[lo:hi], pcm((0xA0, 0xB0, 0xC0)[k], 100))
        # 静音样点总数守恒（60 个样点 = 120 字节）。
        silence_bytes = len(raw) - sum(hi - lo for lo, hi in pcm_runs)
        self.assertEqual(silence_bytes, 120)
        # 静音位置之外不能出现杂样点。
        cursor = 0
        for lo, hi in pcm_runs:
            self.assertEqual(raw[cursor:lo], b"\x00" * (lo - cursor))
            cursor = hi
        self.assertEqual(raw[cursor:], b"\x00" * (len(raw) - cursor))

    def test_state_isolation_between_programs(self):
        # 删除重建后旧状态彻底清空。
        self._create_and_finalize()
        self.client.delete("/program")
        status, body, _, _ = self.client.get("/program/schedule")
        self.assertEqual(status, 404)
        status, _, _, _ = self.client.get("/playout/fetch?n=1")
        self.assertEqual(status, 409)


if __name__ == "__main__":
    unittest.main()
