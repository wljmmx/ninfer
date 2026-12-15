# Qwen3.6-35B-A3B vs Qwen4-35B-A3B：262k / c=4 并行速度差异分析（2026-12-15）

问题：之前 Qwen3.6-35B-A3B 的 MoE 可以“不掉速并行”，为什么 Qwen4-35B-A3B 在 c=4、max_context=262k 下
达不到？先给结论：**那个“不掉速并行”的 Qwen3.6-35B 数据是 RTX 5090 32 GiB、全部权重（含全部实验专家）
常驻 GPU 的结果；同一 Qwen3.6 35B e2 流式产物在 RTX 4090 24 GB 上做 c=4/262k，今天实测也很慢。
Qwen4 的问题是 24 GB 容量 + Qwen4 自己的 PLE/专家布局，不是控制器选错线或 host KV 拷贝慢。**

## 1. 之前 Qwen3.6-35B-A3B 的“不掉速并行”到底是什么配置

上游 `model-cards/Qwen3.6-35B-A3B-NInfer/README.md` / `docs/performance/qwen3.6-35b-a3b.md`：

- GPU：**RTX 5090 32 GiB**；artifact `qwen3_6_35b_a3b.ninfer` 21.23 GiB（22,790,484,480 B），
  routed experts 全部是 Q4 gate/up、Q5/Q6 down 的常驻权重；KV **INT8 group-64**，prefill chunk 1024，
  CUDA Graph on，prefix reuse off。
- MTP3 语料 C=4/262,144：**实际 KV capacity 734,336 tokens**（auto 按 32GB 余量分，不是 4×262,144），
  startup 后 Device 仍 free **1.06 GiB**；makespan 737.87 s，807,280 decode tokens，**聚合 decode
  1,094.1 tok/s**，avg batch 3.45，MTP acceptance 71.7%。C=1 649.8、C=2 921.2、C=8 1,267.5 tok/s。
- 无投机长上下文 C=1：prompt 260,096 → prefill 5,247 tok/s、TTFT 49.7 s、decode **213.0 tok/s**。
- 这需要 **22.8 GB 权重 + ~7.5 GB KV + 1.06 GiB 余量 ≈ 32 GiB**；24 GB 卡装不下这个组合。注意即使在
  32 GiB 上，auto KV 也只有 734,336 tokens（c4×262k=1,048,576 的 70%），说明它也没有让 4 条 262k
  满长 lane 同时全驻留。

本机 4090 的 Qwen3.6-35B e2（每专家一个对象，gate_up 1024×2048 q4_g64 + down q5_g64，10,240 专家，
2.49 GB 常驻权重，expert cache）在文档中的基线是：**pool 固定 19,456 MiB（全驻留）** 时 8k 解码 236 tok/s、
32k 预填充 724.5 / 解码 45.4 tok/s；DFlash 在 32k 会把 pool 挤下全驻留，实测 40–2,910 tok/s 抖动。
没有 262k/c=4 的快数据。

## 2. 今天在本机 4090 24 GB 实测 Qwen3.6-35B e2（c=4，262k，auto，no-spec，int8 KV）

命令要点：`qwen3_6_35b_a3b_e2.ninfer --max-context 262144 --max-concurrency 4 --prefill-chunk 1024
--kv-dtype int8 --kv-capacity auto --controller-mode auto`（本轮的 fill-aware auto 把共享 KV 定在
411,968 tokens；否则 4090 更放不下）。

- startup 34.5–38.6 s；`[budget]` pool **14,630 MiB**，host tier **4,292 MiB**，unslotted **2,440 / 10,240**
  （24% 专家不在 GPU，host arena 是 pinned 4.3 GB，alias 未发布；KV 4,777 MiB，runtime 4.67 GiB）。
- p27 → 64 out：TTFT 204 ms，total 1.37 s，**decode 55.2 tok/s**。
- p5k → 16 out：**TTFT 20.1 s，prefill 约 204 tok/s**，total 20.4 s。
- 4×p20k 并发（各 32 out）：wall **294.1 s**，TTFT 289–293 s，四条全完成但非常慢。
- 结论：**同一个 Qwen3.6 35B MoE，在 24GB 上把专家流式化后，c=4/262k 并不“不掉速”**；它和 Qwen4
  precision 比反而慢得多（prefill 204 vs 4,280 tok/s）。所以“Qwen3.35B 能做到”不适用于 4090 24GB。

## 3. Qwen4-35B-A3B 到底差在哪

架构层面两者很近：都是 40 层（10 full attention + 30 linear/GDN），256 routed experts、top-8、
hidden 2048、vocab 248,320、262,144 位置。专家本身字节也几乎一样：Qwen4 q4native 每专家 gate/up
q4_g64 557,056 B ×2 + down q5_g64 688,128 B = 1,802,240 B；Qwen3.6 e2 每专家 gate_up 1,114,112 B +
down 688,128 B = 1,802,240 B（相同）。

真正差的是 **Qwen4 还多出 PLE 表等，且根本没有产出 Qwen3.6 e2 那种每专家对象布局**：

| 项 | Qwen3.6-35B e2（4090 用） | Qwen4 precision | Qwen4 q4native |
|---|---|---|---|
| artifact 总大小 | 21.23 GiB | 35.88 GiB | 33.14 GiB |
| 非专家常驻 GPU 权重 | 2.49 GB | 2.88 GiB | ~20.1 GiB（全部专家常驻） |
| PLE 表 | 无（Qwen3.5 MoE） | 10.7 GB host 表 | 10.7 GB host 表 |
| routed experts | 10,240 个，每专家一个 `gate_up`/`down` 对象 | 30,720 个 GGML K-quant 专家矩阵，fused bank | 30,720 个 q4_g64/q5_g64 专家矩阵，**fused bank** |
| 专家 ask | ~18.9 GiB（40 banks × 10,240 专家） | **25,215 MiB**（30,720 槽 × ~844 KiB） | ~20,182 MiB（30,720 槽） |
| 262k/c4 时的 GPU 专家池 | 14,630 MiB（缺 2,440/10,240） | 15,128 MiB（缺约 40% 矩阵槽） | 放不下：20.1 GiB 权重 + 2.3 GiB KV + 1.9 GiB runtime > 24 GB |

- **q4native 不是不能算，而是没有“可流式”的布局**：工程上 Qwen3.6 35B 用的是 `e2` repack
  （`weight/expert/<...>/<e>/gate_up`、每专家一个对象），loader 才会建 `ExpertStream`（host/device 页），
  pool 小的时候还能靠 host tier 补。Qwen4 q4native 是 fused expert bank（`text.blk.N.ffn_gate_exps.weight`
  等），`weights ready 20.1 GiB` 全部常驻；没有池可让位给 KV，所以 c4/262k 会 VRAM overcommit，WDDM 换页
  （上一轮 `nvidia-smi` 23,977/24,564 MiB、`addressed_missing=0`、2048-token chunk 6.5–130 s）。这不是 host
  KV 拷贝慢，而是常驻专家 + KV + runtime 超出 24GB。
- **precision 能流**，但走的是 GGML K-quant 专家矩阵的 host-leg 路径：专家 ask 25,215 MiB 比 Qwen3.6
  e2 的 18.9 GiB 大 30%，L2 设备池只有 ~15.1 GiB（约 60% 矩阵槽），其余每次 decode 从 host 经
  mapped pinned tier 取；GGML 的 CPU/GPU 混合算术也慢于 native q4_g64/q5_g64。这就是 35–36 tok/s（p90k
  单请求）与 32 GiB 上 Qwen3.6 resident 的 213 tok/s 的差距来源，而不是 KV page-in 的 memcpy。
- Qwen4 还多 10.7 GB PLE 表和 QSA indexer 的每层工作；这些让“权重全常驻”的临界点更早越过 24GB。

## 4. 本轮验证：给 Qwen4 做 Qwen3.6 e2 式的每专家 repack，是否就能不掉速？

我把 `tools/repack_experts_v3.py` 扩展到 Qwen4：

- Qwen4 的 fused expert binding 是单对象、无 `parts`，新增解析；MTP 的 3 个 GGML q8 fused expert bank
  不拆（`ggml_block_v1` 不是 row_split）；主 text 的 **120 个 q4_g64/q5_g64 矩阵对象拆成 30,720 个
  per-expert 对象**，产出 `31,831 objects`、`35,600,954,112 B` 的实验 artifact
  （`R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`）。
- 直接跑会暴露第二个缺口：Qwen4 的 split gate/up/down CPU 半边只支持 q4/q6（`split.cpp::code_bits`），
  q4native 的 down 是 **q5_g64**；`NINFER_HOST_FREEZE=1` 后走到 CPU 半边的 q5 专家报
  `routed_swiglu CPU: the split expert form has no kernel for this code width`。已补 `row_all_tokens<5>`
  的 gate/up/down 分支（`code_bits(Q5_G64_FP16)=5`）并构建通过。
- 实验 artifact + `NINFER_HOST_FREEZE=1` 可以启动：startup 60.3 s、warmup 26.8 s，p27 → 64 out 总
  4.79 s（TTFT 3.0 s，约 35 tok/s decode）。**没有比 precision 快**：GPU 池 15.6 GiB 只放 20,760/30,720
  槽，9,960 槽在 host tier，走的是 q5 的通用 BF16 CPU 路径（没有 int8/int16 优化），v0 也不支持把
  q5 走 CPU 快路；而 precision 的 GGML host-leg 有映射 pinned tier + int8 CPU 路，p5k 预填充 ~3.3k、
  p90k 4.28k tok/s 已经明显更快。
- 因此 **Qwen4 e2 是可行的工程方向，但当前原型不是答案**：还要把 native e2 家族也纳入 freeze/
  prefetch 默认（当前 `NINFER_HOST_FREEZE` 只由 `ggml_expert_banks` 的 family default 打开、
  q4native 默认关闭），并补 q5/q4 的 CPU int8/int16 快路；即使做到 Qwen3.6 e2 的 4090 水平
  （p27 ~55 tok/s、p5k ~204 tok/s、4×20k ~294 s），在 262k/c4 仍然远慢于 Qwen3.6 32GB 常驻。

## 5. 结论与下一步建议

1. **Qwen3.6 35B“262k/c4 不掉速”是 RTX 5090 32 GiB 全权重常驻的结果**（MTP3、实际 KV 734,336 tokens、
   free 1.06 GiB、aggregate decode 1,094 tok/s）；它不是 24 GB 上流式专家的可复现结论。本机 4090 的
   Qwen3.6 35B e2 流式版本 c4/262k 实测更慢（prefill 204 tok/s、4×20k 294 s）。
2. **24 GB 上的 Qwen4 没有“全专家常驻 + 262k/c4 KV”的可行组合**：20.1 GiB experts + 1.9 GiB runtime +
   2.3–6.8 GiB KV > 24 GB。想得到 32GB 级结果，直接上 **≥32GB 显存的卡**是唯一确定性路径。
3. 24 GB 上当前最好的是 **precision 的 host-leg（GGML 映射 pinned tier + static seats）**：p90k 单请求
   TTFT 21.1 s / total 23.0 s / prefill 4.28k / decode 35.9 tok/s；4×20k 24.7 s；4×90k 84 s。它比
   Qwen3.6 e2 在 4090 c4/262k 的 204 tok/s prefill 快 20 倍。
4. 若要在 24 GB 上继续挖 Qwen4 的 native 流式：优先补 **q5/q4 CPU 快路 + native e2 family defaults
   （host freeze/prefetch）**，以及把 expert slot 从“每矩阵 3 槽”向 Qwen3.6 的 gate_up fused 靠拢；
   预期上限是 Qwen3.6 e2 的 4090 水平，而不是 32GB 的 1,094 tok/s。

## 6. 2026-12-15 10:xx 更新：native e2 已落地并优于 precision（覆盖 §4 的临时结论）

§4 的 09:2x 原型（`NINFER_HOST_FREEZE=1`，p27 4.79s、约35 tok/s）**已被推翻**：随后定位到根因是
Qwen4 `apply_family_decode_defaults` 仍给 per-expert e2 设置 resident-expert 的 static placement
（pivot 在启动预加载 20,760 设备专家，host 9,960 槽全被 complement 占用 → 首 prefill
“every slot is in flight”）。修复后（per-expert 对象跳过 family defaults；static placement/tier
alias 默认仅 `ggml_expert_banks`；`NINFER_STATIC_PLACEMENT=0` 生效；Q5_G64 CPU split 路径已在
70d5447c8 加入），e2 **不需要** `NINFER_FAMILY_DEFAULTS=0` 或 `NINFER_HOST_FREEZE=1`：

- 产物已提升为 canonical：`R:\model\qwen4_35b_a3b_e2\qwen4_35b_a3b_e2.ninfer`，35,600,954,112 B，
  SHA `c1722bc0fe41ed386e23a022fe75e985919c6f502980beb3e27a4f051b700a3c`，artifact id
  `c6818c6c3f2644e18020eac1176afa90`，31,831 objects（30,720 per-expert 主专家；MTP 3 个 GGML q8
  bank 保持 fused），`text.proposal` full。
- 门禁：24-id 与 precision 逐位一致；PPL **1.175366** vs precision/q4native **1.175399**（Δ −0.000033；
  PPL 非逐位，q5 host CPU 通用算术）。
- c4/262k auto shared KV 411,968 tokens、rk4v4、vision、no-spec、chunk 4096、warm server：
  * p27 → 117 out：**total 2.49 s**（TTFT 0.60 s，decode ~62 tok/s），precision 3.33 s/~35；
  * p5k → 16 out：e2 3.36 s（TTFT 2.9 s），precision 1.83 s（TTFT 1.5 s）—— **唯一 e2 输项（中短 prefill）**；
  * p90k → 64 out：e2 **TTFT 17.9 s / total 19.0 s**，precision 21.1/23.0；
  * 4×p20k 并发（64 out each）：e2 **wall 19.9 s**，precision 24.7 s；
  * 4×p90k 并发（16 out each）：e2 **wall 55.9 s**（TTFT 53.7–55.6 s，全部完成），precision 84.1 s。
- MTP3 k=3 p27：2.56 s/117 out（≈no-spec）；DFlash2 k=12：6.14 s/83 out（慢）→ 长上下文仍自动去 spec。
- 控制器：console auto-line 在 `max_context>=20480` 时 q4native/precision 启动都优先 sibling
  `_e2.ninfer`，找不到才 fallback precision；短上下文保持 q4native。e2 startup 约 35–38 s、warmup
  5.5–6 s。**native e2 现为长上下文首选；precision 退为 fallback / p5k 短中段 prefill 优选项。**

原始 Qwen3.6 对照结论不变：32 GiB 全 resident 的 1,094 tok/s 是硬件容量结果；但现在 24 GB 4090 上
native e2 已在 c4/262k 明显超过 precision（尤其 4×90k 55.9s vs 84.1s），同时仍远低于 32 GiB 常驻。

## 7. 2026-12-15 11:xx 再次修正：真实文本下 native e2 不成立，precision 重新成为长上下文首选

§6 的 e2 优势是在 `"hello " * N` 上测得，**真实文本复测推翻了它**（详见
`qwen4-native-e2-real-long-context-validation.md`）：真实 wikitext/zhwiki 上 4096-token chunk 路由
几乎所有 256 专家，e2 的 host complement（10,800/30,720，35%）必须由 CPU split 半边计算，q5 down
走通用 BF16，throughput 恒 ~819 tok/s aggregate。真实混合 QA（20/45/64/86k tokens）e2 wall 355.6s
vs precision 79.4s；真实 4×~84k/128 out e2 wall 509.7s、TTFT 8m11–8m26 vs precision 124.2s、
TTFT 1m52–1m54。e2 可完成（GPU峰 23,860/24,564MiB、idle 70s存活）但 TTFT 8.5 分钟不可用；decode
33.8–40.5 vs precision 12.8–13.0 的快仅对 >~7.8k 输出才有意义。**控制器长上下文 auto-line 已退回
`q4native -> precision`，e2 保留显式/实验产物。** 之前 §5/§6 的 synthetic 数字只对路由复用 hot-set
情形成立，不能作为真实长上下文容量/性能结论。

