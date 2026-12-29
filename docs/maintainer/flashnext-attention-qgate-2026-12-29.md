# Flash-Next stock T=1 质量修复：独立注意力 q|gate 行交错（2026-12-29）

## 结论

本机旧 `qwen3_8_flash_next_iq3xxs_v6.ninfer` 与旧 `qwen3_8_flash_next_iq3xxs_full.ninfer` 在 stock T=1
就输出乱码、错误算术，根因不在推理内核或 Loop 执行，而在 **GGUF → ninfer 转换器漏排了独立注意力投影的
q|gate 行交错**：

- GGUF 的 `attn_q.weight` 对每个 query head 把 `[q_d, gate_d]` 交错存放；NInfer 的
  `text.blk.N.attn_q.weight` 与 `text.blk.N.attn_gate.weight` 需要按普通行主序切开。
- 旧转换器只对融合几何白名单 `FUSED_ATTENTION_GEOMETRIES = {(6144,1024,5120),(4096,512,2048)}`
  在 `fuse_attention_projection` 中做行去交错；Flash-Next 的 12 个 full-attention 层使用 24 heads ×
  head_dim 256，不在白名单中，走 “keep separate” 分支时直接按原顺序切成前后两半。
- 结果：`attn_q.weight` 的 query 半区拿到了一半 query head 和一半 gate 行，gate 半区同样混入 query
  行。248K 词表上这不是小数值误差，输出立刻退化为胡言和错误算术。stock T=1 与 Loop 共用该错误工件，
  所以 T2/T4/T8 也被误判成 Loop 质量问题。

修复后重建的 v7（text-only）在旧 `n4_q1.txt` 门禁语料上 PPL 从 **58.1452** 降到 **1.17145**（同一
3,294 scored tokens、同一 fp8/ctx4096/stride2048 口径），并已通过 stock T1 贪心、默认采样以及
T=1/T=2/T=4/T=8 默认采样的算术题回归（均正确得到 756）。

## 根因证据

- Flash-Next 配置：`text_config.model_type=qwen4_exp_text`，48 层中 36 层 linear_attention + 12 层
  full_attention；full-attention 为 24 heads、2 kv heads、head_dim 256，故 `attn_q` 形状
  `[12288, 2560]`，前 6144 行是 heads 0..11 的 `[q|gate]`，后 6144 行是 heads 12..23 的 `[q|gate]`。
- 实测 v6 工件 `text.blk.3.attn_q.weight` 为 `ggml_iq4_xs`、shape `[12288,2560]`、16,711,680 B；
  两个 binding 分别把 `[0,15728640)` 给 `attention/query`、`[15728640,31457280)` 给
  `attention/output_gate`，即完全按前半/后半切分。旧 full 工件的 `blk.*.attn_q.weight` 同样是这个
  布局。
- 参考实现 `H:\TeleAgentWorks\.temp\repos\llama-latest\src\models\qwen4exp.cpp:1030-1056` 在
  `qwen4_exp` 中按每 head `2*head_dim` 的 stride 建 `Qcur` 和 `gate` 视图；官方 converter
  `tools/convert/qwen4_exp.py:278-295` 与 `tools/convert/gguf_qwen4exp.py:375-379` 同样按 head
  重排 q|gate 行。
- GDN 的独立投影行序已在之前的 `88ef64531` 覆盖（`attn_qkv.weight` 的 V 行与 `attn_gate.weight`
  的 z 行）；本轮问题仅在 full-attention 的 separate `attn_q` 路径。旧文档中把 v6 的 58.1452
  当作“可接受的冻结基线”是只锁了错值，没有质量门。

## 修复

`tools/qwen4exp/convert_gguf_to_ninfer.py` 的 `fuse_attention_projection`：对于不在
`FUSED_ATTENTION_GEOMETRIES` 的独立注意力几何，仍校验
`q_rows == 2 * half == 2 * heads * head_dim`，然后给该对象设置按行重排映射：
先取所有 head 的 query 行、再取所有 head 的 gate 行，即
`h * (2 * head_dim) + r`（query）与 `h * (2 * head_dim) + head_dim + r`（gate）。重排通过现有
`row_map` 机制在 `write_shard` 中整行搬运，保留 GGML 量化块；不再走旧的前半/后半直接切分。
另外新增回归
`tests/convert/test_convert_gguf_to_ninfer.py::test_separate_attention_qgate_parent_rows_are_deinterleaved`，
对合成 8 行（2 heads × head_dim 2）断言重排后的顺序为 `[0,1,4,5,2,3,6,7]`、binding 不变且输出字节
匹配 `permuted_rows`。

重建 v7 的转换命令（实际，输入 IQ3_XXS 两卷 GGUF）：

```
C:\Python314\python.exe tools\qwen4exp\convert_gguf_to_ninfer.py ^
  --text R:\model\qwen4exp\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
         R:\model\qwen4exp\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf ^
  --out R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer ^
  --shard-gb 30 ^
  --config-from R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer ^
  --resources-from R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer ^
  --uses-from R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v6.ninfer --verify
```

（转换时 v6 作为 config/resources/uses donor 尚存在；验证完成后 v6 已删除，因此上述命令只作为历史记录，
不能按原样重跑。）

结果：1096 objects、payload 70.59 GiB（`.ninfer` + part-0001/0002 共 3 文件），日志
`attention projections kept separate: 12 layers (geometry outside the engine's fused forms)`，
verify 386 个抽样对象（148 个 folded norms、120 个行置换）0 mismatched，450 个 transformed
未抽样对象为转换器写入的 145 个 payload；exit 0。**旧 v6（含 `.part`）、旧 IQ3 full（含 `.part`）和
旧 native_full 目录已按用户要求删除，共释放约 305.7 GiB；现在只保留 v7 与 v7_full（及各自
`expert-profile.bin`），旧路径只在历史文档中保留记录，不再被门禁或运行时引用。**

## 验证

- **stock T=1 贪心 24-id**：新 24-id 为
  `1596 1144 4087 1156 579 4145 9463 25 328 760 6511 314 9338 369 3158 14235 1534 61446 13 28320 874 7920 4562 13`，
  输出从 “The user is asking about a cangho...” 的胡言变为连贯英文，且 24-token 内语义正常。
  `tools/gate3.ps1 -Model qwen4exp` 已固定该 ids。
- **贪心算术**（`17*23 + 58*11 - 39*7`，thinking，`--max-new 700`）：177 tokens 完成并正确给出
  `391 + 638 - 273 = 756`。
- **默认采样 T1/T2/T4/T8**（91-token 算术 prompt `--simple`，seed 42，不传 temperature/top_p/top_k，
  无 Loop adapter 时 T1，使用 `R:\model\loop\qwen3_8_flash_next\ckpt_final.safetensors` 的
  gated_workspace adapter 时 T2/T4/T8；max_tokens 1500）：

| T | HTTP | finish | completion (reasoning) | wall s | 结果 |
|---:|---:|---|---:|---:|---|
| 1 | 200 | stop | 291 (116) | 27.8 | 正确 **756** |
| 2 | 200 | stop | 313 (177) | 39.6 | 正确 **756** |
| 4 | 200 | stop | 301 (160) | 50.8 | 正确 **756** |
| 8 | 200 | stop | 289 (184) | 68.6 | 正确 **756** |

  完整结果：`.temp/policy-audit/round9/v7_t{1,2,4,8}_simple_default_s42.result.json`，日志/output
  同前缀 `.engine.log` 与 `.temp/flashnext-fix/v7_t*_simple_default_s42.out`。
- **PPL 门禁**：`D:\ninfer-rtx4090\n4_q1.txt`（17,081 B，3,295 input / 3,294 scored tokens）
  用 `ninfer-perplexity.exe`、fp8 KV、ctx4096/stride2048/topk8、`NINFER_BUDGET_EXPERT_MB=15000`：
  v6 旧值 **58.1452**（TSV sha `e54f9cb14ec24e33`），v7 **1.17144785**（TSV sha
  `47ec4fef6fd84676`）。`tools/gate3.ps1` 已更新 Artifact、qwen4exp ids、PPL Expect `1.17145` 与
  TSV 前缀；`tools\gate3.ps1 -Model qwen4exp -Ppl` 返回 `PASS qwen4exp`、`PASS ppl`、`GATE OK`。
  （部分旧文档写成 `D:\infer-rtx4090` 少了一个 n；门禁脚本本身用的是正确的 `D:\ninfer-rtx4090`。）
- **full 产物**：`qwen3_8_flash_next_iq3xxs_v7_full.ninfer` 从旧 full 复制 vision/mtp/dflash2（431
  objects、566 bindings）并重转 text，得到 1529 objects / 73.09 GiB / 4 files；verify 388 个抽样对象
  0 mismatched。stock T1 贪心 24-id 与 v7 text-only 完全一致；`--simple` 默认采样 T1/T2/T4/T8 的
  completion 分别为 291/275/282/230（reasoning 116/171/156/132），wall 26.5/33.4/46.1/55.1s，全部
  HTTP 200、finish `stop` 且正确得到 **756**。full 上的默认采样 stock T1 PPL 仍为 **1.17144785**
  （TSV sha `47ec4fef6fd84676`），与 text-only v7 一致。
- **DFlash2/MTP（stock T1）**：full 上 CLI greedy 24-token，DFlash2（`--spec dflash2 --draft-tokens 8
  --kv-dtype bf16`）与 MTP（`--spec mtp --draft-tokens 4 --kv-dtype bf16`）的 24-id 均与目标 v7 完全
  一致，decode 14.5/13.5 tok/s。server 默认采样（seed 42、`--simple`、max 1500）T1 均 HTTP 200、
  finish `stop` 且正确得到 756：DFlash2 completion 263（reasoning 128）、wall 10.8s、接受
  212/408（52.0%）、decode 30.0 tok/s；MTP completion 346（reasoning 129）、wall 19.7s、接受
  268/308（87.0%）、decode 20.7 tok/s。结果
  `.temp/policy-audit/round9/v7full_{dflash2,mtp}_default_s42.result.json` 与
  `.temp/flashnext-fix/v7full_*_default_s42.out`。

## 边界与后续

- 现存的 Flash-Next 工件只有 `R:\model\qwen3_8_flash_next_iq3xxs\qwen3_8_flash_next_iq3xxs_v7.ninfer`
  与 `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_v7_full.ninfer`；旧 v6/full/
  native_full 已删除，任何仍指向旧路径或旧 ids 的脚本都需要切换到 v7。
- 本轮是转换器修复，不改动 NInfer 推理内核和 Loop 执行；`2755e2201` 的 Loop T≥2 执行修复仍然有效。
  该模型 T2/T4/T8 的 gated_workspace 路径默认 `loop_cd_omega=0.0`，不触发尚未接入的 LoopCD-Hidden。
- 本轮没有做 full 产物的长期吞吐/质量压测；MTP/DFlash2 在 v7 full 上验证了 stock T1 的 24-id 对拍与
  默认采样短题（含接受率记录），但这不能替代各自独立的长时间接受率/吞吐基准。
- 证据脚本与日志：`.temp/flashnext-fix/`（`convert_v7*.cmd`、`convert_v7*.log`、`v7_cli_*.log`、
  `ppl_v7.*`、`gate3_qwen4exp_final.out`、full 输出）；旧 PPL TSV 在 `.temp/gate3/ppl.tsv`。
