# Qwen4 native e2 vs precision：真实长上下文 c=4 验证（2026-12-15）

问题：上一轮用 `"hello " * N` 测出的 native e2 长上下文优势，在**真实文本**上是否成立？c=4 时
prefill/decode 情况如何，能否稳定运行？

**结论：native e2 在真实长上下文下 prefill 崩塌，不能作为当前默认长上下文路线；precision 完胜。**
真实文本会让每层几乎所有专家都参与路由，e2 的 host complement（10,800/30,720 = 35.2% 专家）
落到 CPU split 路径；`"hello "` 重复只路由极少数热专家、能留在 GPU pool，因此之前的 e2 数字
（p90k 19.0s、4×90k 55.9s）是**合成重复语料的假象**。precision 的真实文本 c=4 快 4–4.5 倍。

## 1. 测试数据与方法

- 语料：`eval/corpora/perplexity-1m/data/wikitext/00..03.txt`（英文真实百科文本）+
  `zhwiki/00..03.txt`（中文维基文本），每个 prompt 按 token 预算约 70% 英文、30% 中文拼接，真实
  长文、非重复。
- token 比例先在同一 e2 服务上标定：wikitext **4.079 chars/token**，zhwiki **1.438 chars/token**。
- 每个 prompt 在 70% 深度插入唯一标记（如 `内部记录：本次维护窗口编号是 WX-4827`），末尾附问题
  （QA：只输出编号；summary：约 250 字总结），以同时检查长距离检索；提示词纯文本 + 中文问题。
- 服务参数均为：native e2 或 precision、`--max-context 262144 --max-concurrency 4
  --prefill-chunk 4096 --kv-dtype rk4v4 --kv-capacity auto --wddm-evictable-budget --vision
  --controller-mode auto --preserve-thinking`，无 `--spec`，warm server。共享 KV auto 411,968 tokens。
- 请求体带 `thinking:false`，但 server 日志仍为 `thinking template default | preserve thinking`；
  16/128 输出都被 thinking 预算用完（`content=""`, finish=length），因此本轮**只比较吞吐/资源，不做
  答案解析质量判定**；e2 24-id 与 precision 逐位一致的门禁来自上一轮（fp8 KV, ctx1024）。
- 所有 wave 使用 client timeout 1200s；服务日志完整保留在 `.temp/p48/s3945_real_c4.log`（e2）、
  `s3946_real_c4_precision.log` / `s3947_prec_real_4x84k.log`（precision）。

## 2. 真实混合长度 c=4（QA, max_tokens=16）

4 条真实 prompt 同时到达；同一批文本分别跑 e2 与 precision：

| prompt tokens | e2 TTFT | e2 total | precision TTFT | precision total |
|---:|---:|---:|---:|---:|
| 20,326 | 2m17.1s | 2m47.5s | **30.2s** | **38.0s** |
| 45,538 | 4m13.7s | 4m51.0s | **57.0s** | **64.5s** |
| 64,222 | 5m16.6s | 5m47.3s | **71.3s** | **79.0s** |
| 85,939 | 5m55.1s | 5m55.6s | **79.0s** | **79.4s** |

- e2：wall **355.6s**；per-request prefill 517–612 tok/s（日志指标），首条 TTFT 已 137s；所有 4 条
  `ok=true`，server 未崩。
- precision：wall **79.4s**（e2 的 1/4.5）；prefill 聚合 ~2.5–3.3k tok/s（throughput 日志
  `prefill 3.27k / 2.46k ... tok/s`），queue 仅 1.6–20ms，devwait 10–22s。precision 中短长上下文
  都明显更快。

## 3. 真实 4×~84k c=4，持续 decode 128 tokens

| | native e2 | precision |
|---|---:|---:|
| prompt tokens（4 条） | 80,612 / 81,961 / 83,621 / 80,333 | 80,606 / 81,955 / 83,615 / 80,327 |
| wall | **509.7 s（8m29.7s）** | **124.2 s（2m4.2s）** |
| TTFT | 8m10.7s–8m26.5s（490.7–506.5s） | 1m51.9s–1m54.3s（111.9–114.3s） |
| total | 8m29.5s–8m29.7s（509.5–509.7s） | 2m3.9s–2m4.2s（123.9–124.2s） |
| prefill（每请求日志） | 628.9–663.9 tok/s | **2.75k–2.95k tok/s** |
| decode（每请求日志） | **33.8–40.5 tok/s** | 12.8–13.0 tok/s |
| 输出 | 128/128 全部完成（thinking 占满） | 128/128 全部完成 |

- **e2 的 decode 单 lane 确实更快（约 3 倍），但 prefill 慢 4.3 倍**；以 4×84k、128 out 计算，
  precision 总耗时 124s，e2 510s。按当前数字，只有当生成输出超过约 7.8k tokens 时 e2 才能追平
  precision 的总时间；正常长上下文请求远小于此。
- 用真实路由时 e2 的 throughput 监控长期是 **prefill 819 tok/s aggregate（4096 token/5s）**，
  4 条 prefill 同时运行也上不去；synthetic `hello` 的 5k tok/s 不再出现。
- GPU 峰值（e2 全程采样）：**23,860 / 24,564 MiB**（97.1%），没有 OOM；两个 wave 之间空闲 70s，
  server 仍 alive，未见 dial resize/slow dial 日志（只有 pool/kv dial attached）。
- 因此：**进程稳定、请求可完成，但性能不可用** —— 4×84k c=4 的 TTFT 8分11秒–8分26秒，无法
  满足 agent/交互式长上下文；不是“可稳定运行”的可用状态。precision 同条件 TTFT 1分52秒–1分54秒、
  wall 2分4秒，稳定且远快。

## 4. 为什么 synthetic 与真实文本差这么多

- `"hello " * N`：每个 chunk 只路由 1–几个固定专家，这些专家常驻设备 pool，host complement 几乎
  不参与；GPU native q4_g64/q5_g64 跑满 → 之前 p90k 17.9s TTFT、~5k tok/s 是**路由复用**的结果。
- 真实 wikitext/zhwiki：一个 4096-token chunk 每层会路由几乎所有 256 个专家；e2 设备 pool 20,760 /
  30,720 槽，host complement **9,960 槽（实际 e2 plan: 10,800/30,720，pool 14,968MiB）**约占
  35% 专家，必须由 **CPU split 半边**按 chunk 计算（q4 gate/up int16 路径 + **q5 down 通用 BF16
  `row_all_tokens<5>`**，不是 GPU native kernel）。CPU 半边在真实路由下成为瓶颈：throughput 日志
  host 100–150%，prefill 819 tok/s aggregate，与 c 数基本不缩放；同时真实路由让 pool 反复换入，
  `upload-src` 累计读取量到 GB 级。
- precision 的 GGML host-leg 同样要处理 host 专家，但它的 GGML q4_k/q5_k CPU 路径、host 映射/
  static seats/prefetch 已经是优化主线；真实文本下 prefill 2.75–2.95k tok/s，远高于 e2 的 CPU
  split 路径。因此**真实数据下 precision 仍是长上下文首选**。
- e2 decode 快（34–40 vs 12.8–13.0 tok/s/lane）只对极长输出有意义；不能抵消 prefill 差距。

## 5. 本轮决策与后续建议

1. **控制器已改回**：长上下文 console auto-line 重新优先 **precision**（`q4native -> precision`），
   native e2 不再自动选中；显式 `qwen4_35b_a3b_e2.ninfer` 启动仍然可用，选 e2 时自动 chunk 4096 保留。
   e2 产物保留在 canonical 路径和 release manifest role `e2`，但状态为**实测不适合真实长上下文
   默认路线**。
2. **门禁不变**：precision PPL 1.177825、q4native 1.175399、e2 PPL 1.175366 / 24-id 与 precision
   逐位一致；本轮未改权重或内核，仅实测并修正调度/文档。
3. 若要继续走 native e2，下一步必须补：
   - q5 **CPU split 快路**（int8/int16 AVX2 量化激活路径；当前 q5 down 是通用 BF16 逐元素点积）；
   - 半精度/多线程 CPU split 团队扩展（真实 prefill 时 CPU 只用到 ~1–1.5 核）；
   - 或把 e2 的 CPU 半边改为 GGML/host-leg 复用（避免 q5 generic）；
   - 用**真实长文**而不是重复 `"hello "` 复测，目标至少接近 precision 的 2.9k tok/s，否则不要让它
     自动接管长上下文。
4. 当前真实 c4 长上下文可用结论：**precision：4×84k TTFT ~1m52–1m54、total ~2m4，稳定完成**；
   **native e2：会完成但 TTFT ~8m11–8m27、total ~8m30，性能不可用**。建议先用 precision。
