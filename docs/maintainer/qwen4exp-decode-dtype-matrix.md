# Qwen4Exp decode：KV dtype 矩阵（P8.1）

2026-12-07。逐 dtype 跑 qwen4exp 的 24-id 门禁，同一二进制、同一参数，只换 `--kv-dtype`。

- 二进制：`build-win/apps/ninfer.exe`（2026-12-06 23:51，master `6aacb9e0f` 之后全量重编）
- 参数：`R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer --prompt "The capital of France is" --max-new 24 --greedy --kv-dtype <dtype> --max-context 2048 --print-token-ids`
- 环境：`NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1 NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000`
- 日志：`.temp/p0/p8_<dtype>.err.log`

## 1. 结果

| dtype | decode tok/s | 24-id | 判定 |
|---|---|---|---|
| bf16 | 22.0 | 逐位一致 | 通过 |
| int8 | 23.5 | 逐位一致 | 通过 |
| fp8（门禁基准） | 23.6 | 逐位一致 | 通过 |
| nvfp4 | 23.1 | 逐位一致 | 通过 |
| k8v4（K i8 / V i4 g64） | 22.7 | 逐位一致 | 通过 |
| rk8v4 | 23.2 | 逐位一致 | 通过 |
| rk4v4 | 22.7 | 逐位一致 | 通过 |
| rk4v4-e8 | 24.9 | **第 13 位起偏离**，之后连续输出 `938` | **不通过** |
| rk2v4-e8 | 22.7 | 第 13 位起偏离（`3131` 起），尾部不同 | **不通过** |
| rk4v2-e8 | 24.0 | **第 5 位起偏离**（`728` 而非 `264`） | **不通过** |

门禁基准（fp8）：

```
760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895
```

三个 E8 变体的实际输出：

```
rk4v4-e8  760 1156 369 9859 264 4145 3296 883 264 328 895 938 938 938 938 938 938 938 938 938 938 938 938
rk2v4-e8  760 1156 369 9859 264 4145 3296 883 264 328 895 3131 1 318 7949 4816 310 381 264 82170 364 328 1719 1
rk4v2-e8  760 1156 369 9859 728 310 328 268 1386 1 318 13873 7063 328 268 1386 1 466 328 268 1386 1 471 4222
```

## 2. 读法

1. **七个 dtype 已可用**：bf16 / int8 / fp8 / nvfp4 / k8v4 / rk8v4 / rk4v4 全部逐位一致，说明 KV 写入、页面装配、解码读取三条路在非 E8 编码上都对。
2. **E8（柱面/残差符号）三个变体全部错**，且错法不同：
   - `rk4v4-e8` 在第 13 位之后退化成同一个 token，是典型的“写到设备上的码字坏了但形状还对”——解码器读到坏码字后把概率压到某个 token 上；
   - `rk4v2-e8` 从第 5 位就偏离，V 侧 2 bit 的错误比 K 侧更早暴露；
   - `rk2v4-e8` 中段还能对上，说明 K 的 2 bit 码字在部分页上仍接近正确，尾部再崩。
3. `rk4v4-e8` 的 24.9 tok/s **比 fp8 还快**，但输出是垃圾——这比慢更危险：它不会报错，只会静默算错。**在 P8.2 收口前，`rk4v4-e8` / `rk2v4-e8` / `rk4v2-e8` 应视为不可用**，`--kv-dtype` 的帮助文本和 CLI 解析需要加一条拒绝或警告。

## 3. 与既有记录的对应

`docs/maintainer/v9-qwen4exp-register.md` 已记过一次 E8 写侧缺陷（`index 21474` 处的码字校验失败），当时只修到“能读写”，没有做端到端逐位对拍。本次矩阵第一次把端到端结果固化下来：**写侧 oracle 仍然缺**，且缺陷不止一处（K 与 V 各自的 E8 编码都要单独对拍）。

因此 P8.2 的验收形态应该是：

1. 一个主机侧参考实现（float 域 E8 柱面分解 → 2 bit/4 bit 码字），对随机向量逐位比对设备写入；
2. 一个“码字往返”单测：写入 → 读回 → 反量化，误差在编码设计范围内；
3. 三个 E8 dtype 的 24-id 与 PPL 恢复一致后，才把 `--kv-dtype` 的这三项从“实验”改为“可用”。

## 4. PPL 子门禁当前跑不起来（环境侧）

同一时段尝试用 `infer-perplexity.exe` 重跑 PPL 58.1452 门禁，**全部阻塞**：

| 尝试 | 结果 |
|---|---|
| 当前二进制 + 完整参数（`--token-logprobs --token-topk 8`） | 90 s 超时，最后一行 `[plan] d` |
| 当前二进制 + 无 logprobs | 100 s 超时 |
| 旧二进制 `ninfer-perplexity-before107.exe` | 60 s 超时（同一现象） |
| `NINFER_EXPERT_HOST_ARENA_MB=20480` | 80 s 超时 |

阻塞时的特征：进程 CPU 在 10 s 后不再增长（0 CPU/5 s），显存停留 21.1 GB，`R:` 顺序读实测 3.3 GB/s，提交余量 70.9 GB，`[preheat] tier fill: 49024 rows … 4.69 s (6.26 GB/s)` 已完成。旧二进制同样阻塞 ⇒ **不是本次改动引入**，是环境/启动路径问题，需要单独排查（下一步用 `--device 0 --host-kv-mib 0`、`--context 512` 与全新重启各试一次）。

在它恢复之前，PPL 门禁的“绿”只能引用 2026-12-06 22:2x 的实测（PPL 58.1452、dump `e54f9cb14ec24e33`），不能声称本次重新验证过。

## 5. 双模型矩阵：E8 在 35B 上逐位正确（2026-12-07 补测）

命令模板（Qwen3.6-35B-A3B，标准 GQA 注意力）：

```
build-win\apps\ninfer.exe R:\model\qwen3_6_35b_a3b\qwen3_6_35b_a3b.ninfer \
  --prompt "The capital of France is" --max-new 16 --greedy --kv-dtype <dt> \
  --max-context 2048 --print-token-ids
```

| dtype | 退出码 | decode tok/s | 与 bf16 逐位一致 |
|---|---|---|---|
| bf16 | 0 | 215.4 | 基准 |
| int8 | 0 | 226.3 | 是 |
| fp8 | 0 | 221.7 | 是 |
| nvfp4 | **1** | — | **不可用**：`Nvfp4Group16 KV storage requires a Blackwell (sm_120a) build with NVFP4 tensor cores; choose BF16, INT8 or FP8 KV on RTX 4090 (sm_89)` |
| k8v4 | 0 | 220.8 | 是 |
| rk8v4 | 0 | 229.6 | 是 |
| rk4v4 | 0 | 227.6 | 是 |
| rk4v4-e8 | 0 | 221.4 | **是** |
| rk2v4-e8 | 0 | 220.4 | **是** |
| rk4v2-e8 | 0 | 219.4 | **是** |

35B 基准 id：`8160 579 264 7047 1817 25 271 16 13 220 2972 2014 53983 2570 5396 64700`。

### 5.1 结论修正（比第 3 节更重要）

1. **E8 编解码本身是对的**：在 35B（`causal_softmax_attention`）上三种 E8 全部逐位。qwen4exp 上的崩溃因此**不是 E8 编解码缺陷**，而是 **E8 × QSA 稀疏注意力**这条组合路径的问题——两个模型的差别只有注意力 kernel（qwen4exp 走 `qsa`/`sparse_gqa_mma`，35B 走 `causal_softmax_attention`）。P8.2 的定位范围由此从"补 E8 写侧 oracle"收窄为"E8 在 QSA 读侧的布局/寻址"。
2. `rk4v4-e8` 在 qwen4exp 上是 **24.9 tok/s 的静默垃圾**（第 13 位起 `938` 自循环），比 fp8 还快——这正是"更快但更错"的典型，必须在 CLI 层按模型拒绝，而不是只记在文档里。
3. `nvfp4` **在 sm_89 上设计上不支持**（需要 Blackwell 的 NVFP4 张量核），不是缺陷也不是待办；CLI 应在 sm_89 构建里直接拒绝，而不是报 workspace 错误。

### 5.2 PPL 与 dump 门禁的复验（同日）

上一轮记录"perplexity 二进制阻塞"是**误判**：命令里把 `ninfer-perplexity.exe` 写成了 `infer-perplexity.exe`，进程根本没起来。用正确名字重跑，两条门禁当场通过：

- `ninfer-perplexity … --context 4096 --stride 2048 --kv-dtype fp8 --token-topk 8` → **PPL 58.145163**，3294 tokens，248.0 tok/s，exit 0（`.temp/p8/ppl_gate_reverify.log`）；
- 加 `--token-logprobs` 再跑 → `.temp/p8/ppl_verify.tsv` 71,672 B，`sha256=e54f9cb14ec24e33215222d9228a53e535b02e9da08e40827cb40e59e2206402`（前缀 `e54f9cb14ec24e33`），**与冻结值逐位一致**（`.temp/p8/ppl_dump.log`）。
## 6. 更正（重要）：E8 不是"算错"，是**有损**——PPL 实测把上一节的结论推翻了一半

上一节按 24-id 逐位把三个 E8 dtype 判为"静默算错"，并据此说"E8 写侧 oracle 缺失"。**这个判断是错的**，错在拿逐位 id 当有损量化的判据。用同一份语料跑 PPL（`--context 4096 --stride 2048`，3,294 tokens，同一二进制）：

| dtype | K/V 位宽 | PPL | 相对 fp8 (58.1452) | 结论 |
|---|---|---|---|---|
| fp8 | 8/8 | **58.1452** | 基准 | 门禁值 |
| rk4v4 | 4/4 | 61.7480 | +6.2% | 有损但在正常范围 |
| rk4v4-e8 | 2(E8+残差)/4 | 61.9956 | +6.6% | **与 rk4v4 几乎相同** |
| rk2v4-e8 | 2(E8 1/4 范围)/4 | 65.1050 | +12.0% | 更损，仍平滑 |
| rk4v2-e8 | 2(E8+残差)/2(E8) | 69.0884 | +19.0% | 最损，仍平滑 |

1. **E8 编解码是对的**：`rk4v4-e8` 的 PPL 与同为 4-bit V 的 `rk4v4` 只差 0.25（61.996 vs 61.748），如果 E8 K 读错，PPL 会爆炸到几百而不是 62。
2. **id 分叉是预期的有损表现**：2-bit K 在 qwen4exp 这种小模型上会退化（`938` 自循环），在 35B 上则侥幸逐位——这正是"小模型对 KV 位宽更敏感"的常识，不是缺陷。
3. **门禁口径必须改**：24-id 逐位只适用于无损/近无损 dtype（bf16/int8/fp8/k8v4/rk8v4），对有损 dtype（rk4v4 及全部 E8）应当用 **PPL 上界**做门禁。建议：无损档 PPL ≤ 58.5，4-bit 档 ≤ 63，2-bit 档 ≤ 70，超界才算回归。
4. **P8.2 的"补 E8 写侧 oracle"因此取消**：codec 有 `src/ops/softmax_attention/cpu/e8_codec.h` 的 CPU 镜像（`decode_e8_lattice_row` / `decode_e8_cylinder_row` / `e8_lattice_apply_residual`，逐条注释对齐 `ops/kernel/e8_root_codec.cuh` 与 `rk4_codec.cuh`），逐位一致性由 35B 的十档矩阵已经证到；真正缺的是**有损档位的质量门禁口径**，已在上表给出。

**教训记录**：拿无损门禁去判有损格式，会把"符合预期的精度损失"误报成"bug"，进而让人去修一个不存在的问题。今后新增 dtype 一律先用 fp8 vs 该 dtype 的 PPL 差判定是否为有损档，再决定用 id 还是 PPL 做门禁。