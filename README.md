# 旁白播出 API（Narration Playout）

面向现场演出的预录旁白播出服务。舞监可以临场调整每句旁白的最早/最晚
开口时间，系统只在**句前静音**上做增减、保持节目总长不变，并让各处
静音长度相对原稿的**最大绝对偏差最小**（L∞ / Chebyshev 最优）。

音频约定：所有句子使用**同一采样率、单声道、16 位小端 PCM**；时间一律
以**样点**为单位、从 0 开始计。仅依赖 Python 3.11 标准库。

## 快速启动

```bash
docker compose up --build
# 服务监听 http://localhost:8080
```

不用 Docker 也可以直接跑（无需安装任何第三方包）：

```bash
python -I run.py              # 默认 0.0.0.0:8080，可用 PORT 覆盖
python examples/demo.py       # 端到端演示（另开一个终端，默认连 8080）
```

## 数据模型与时间轴

定稿后时间轴按下面的块交替排列，总长固定：

```
静音0 | PCM0 | 静音1 | PCM1 | … | 静音(n-1) | PCM(n-1)
```

* 第 i 句句前静音长度记为 x_i，原稿长度为 base_i，上限为 cap_i。
* PCM 块长度永不改变；调整只改静音块。
* 静音总样点数守恒 `Σx_i = Σbase_i`，因此片尾音乐接入点（节目总长）
  保持不动，能准点接上。
* 第 i 句开口（PCM 起点）的完整时间轴坐标
  `= (x_0+…+x_i) + 它之前所有 PCM 的固定长度`。

## 优化问题

在以下约束下最小化 `max_i |x_i − base_i|`：

* `0 ≤ x_i ≤ cap_i`（未开始取的静音块）；
* 舞监给定的开口时间 `earliest_i ≤ 开口_i ≤ latest_i`；
* 已取样点不可改：取到一半的静音块满足 `x_i ≥ 已取样点数`，整块
  取完后该块长度锁死；
* `Σx_i` 守恒。

实现见 `app/scheduler.py`：把约束写成前缀和上的差分约束系统，
通过正/反向松弛传播求不动点窗口，对整数偏差 d 二分得到最小可行值，
再从窗口构造一组最优解。`tests/test_bruteforce.py` 用 600 组随机
小规模实例与穷举暴力解对拍，验证最优性。

## 并发语义

所有修改/读取播出状态的请求都在同一把互斥锁内完成。因此“舞监调时间”
与“播出机取音”即便并发，结果也等价于这两个操作的**某种确定先后顺序**
（线性化）：一次调整要么整体作用于某次取音之前，要么整体在其后，不会
出现半截生效。调整排不开时整体回滚，按原安排续播。

## HTTP 接口

### `POST /program` — 创建节目
```json
{
  "sample_rate": 48000,
  "sentences": [
    {"silence": 4800, "max_silence": 24000},
    {"silence": 9600, "max_silence": 24000}
  ]
}
```
`silence` 是句前静音原稿长度，`max_silence` 是其上限（均为样点数）。

### `PUT /program/sentences/<i>/pcm` — 按句序上传 PCM
请求体为原始 16-bit LE 单声道 PCM 字节（字节数须为偶数）。

### `POST /program/finalize` — 定稿
校验所有句子都已上传 PCM，建立时间轴，返回原稿排程与各句起点。
定稿前不能调整或取音。

### `PATCH /program/sentences/<i>` — 舞监调整开口时间
```json
{"earliest": 12000, "latest": 20000}
```
* 字段可只给一个；传 `null` 清除该条约束；其他句子的约束保持不变。
* 排得开：返回 200、新的各句起点与 `max_abs_deviation`。
* 排不开：返回 409，本次调整被拒绝，静音与约束全部回滚，按原安排续播。
* 已整块取完的句子其开口位置不可移动，对它的不可行调整同样返回 409。

### `GET /playout/fetch?n=<样点数>` — 播出机取下一段 PCM
返回 `audio/L16` 字节流（静音部分以零样点填充），响应头：
`X-Begin-Sample`、`X-End-Sample`、`X-Sample-Rate`、
`X-Playout-End`（到片尾为 `true`）。允许跨块取、允许超取（只返回
剩余部分）。

### `GET /program/schedule` — 查询当前排程与播放光标
### `GET /healthz` — 健康检查
### `DELETE /program` — 删除节目、清空状态

## 目录结构

```
app/
  scheduler.py   差分约束 + 二分 L∞ 最优排程（纯函数，可独立测试）
  main.py        HTTP 服务、时间轴、取音、并发控制
run.py           统一启动入口（隔离模式下注入包路径）
tests/           单元测试、端到端 HTTP 测试、随机暴力对拍
examples/demo.py 端到端演示脚本
Dockerfile, docker-compose.yml
```

## 测试

```bash
python -m unittest discover -s tests
```
