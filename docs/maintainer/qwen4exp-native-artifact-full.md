# 236. 2026-12-21 Qwen4Exp/Flash-Next 完整工件：IQ3 full 与 q4native-style full（text+vision+mtp+dflash2）

目标：交付两个**完整**工件，组件均为 `text + vision + mtp + dflash2`，放在新目录，旧 text-only v6
保持原样。IQ3 full 是正式精度线；native full 是 Path A 的 q4native-style（routed peers 换成
`q4_g64_fp16` gate/up + `q5_g64_fp16` down）实验线。两者都复制 v5_e2 的 vision/mtp/dflash2。

> 2026-12-29 更新：本文交付的旧 IQ3 full、旧 native_full 与 text-only v6 共用有缺陷的 `attn_q` 转换
> （独立注意力 q|gate 行未按 head 去交错），stock T=1 即输出异常，因此旧 full 的 58.4448 PPL/24-id
> 只能作为历史记录；这些旧工件已按用户要求删除（释放约 305.7 GiB），下表路径仅保留历史信息。修复后的
> converter 已生成 `qwen3_8_flash_next_iq3xxs_v7.ninfer` 与
> `qwen3_8_flash_next_iq3xxs_v7_full.ninfer`（后者从旧 full 复制 vision/mtp/dflash2，并重转 text），
> 详见 [flashnext-attention-qgate-2026-12-29.md](flashnext-attention-qgate-2026-12-29.md)。

## 236.1 工件

| | A: IQ3 full（正式） | B: native full（Path A） |
|---|---|---|
| 路径 | `R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_full.ninfer` | `R:\model\qwen3_8_flash_next_iq3xxs_native_full\qwen3_8_flash_next_iq3xxs_native_full.ninfer` |
| 卷 | `.ninfer` + part-0001..0003（4 文件） | `.ninfer` + part-0001..0004（5 文件） |
| payload | 78,476,053,635 B = **73.09 GiB** | 104,769,096,835 B = **97.57 GiB** |
| components | `text, vision, mtp, dflash2` | 同左 |
| objects / bindings / uses | 1529 / 1874 / 1262 | 1529 / 1874 / 1262 |
| uses 分组件 | text 1015, vision 165, mtp 25, dflash2 57 | 同左 |
| resources | text 5（tokenizer 等）+ vision 2（preprocessor configs） | 同左 |
| native experts | 无（保留 GGML IQ2/IQ3/IQ4） | gate/up = q4_g64_fp16 ×96 银行；down = q5_g64_fp16 ×48 银行（144 个 native payload，合计 69.2 GB） |

两个目录都放有 `expert-profile.bin`（从 text-only v6 目录逐字节复制，294,912 B）。**这是
family 默认静态放置的必需 sibling**；缺它时日志是 `profile not found - dynamic placement`，IQ3 full
会复现 `host expert arena: every slot is in flight`，native full 则慢到 ~15 tok/s。旧 v6
三件套（`.ninfer` + 2 parts）完全未改；旧 text-only v6 仍是独立文件。

## 236.2 v5_e2 的构建来源（不是猜的）

`R:\model\qwen3_8_flash_next_v5\qwen3_8_flash_next_v5_e2.ninfer.conversion.json` 记录：
converter `ninfer-v3`，recipe `qwen4_exp`，torch 2.15.0+cpu；`methods[].sources` 给出：
text = `R:\model\qwen4exp\UD-Q4_K_XL\...-00001-of-00004.gguf`；
**mtp = `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`**；
**dflash2 = `Qwen3.8-Flash-Next-DFlash2-BF16.gguf`**；
**vision = `R:\model\qwen4exp\UD-Q4_K_XL\mmproj-BF16.gguf`**。
没有找到字面命令日志；等价旧命令可由 `tools/convert/__main__.py` 的选项和 `.temp/mtp-convert/run.cmd`
还原为：`python -m tools.convert --model UD-Q4_K_XL... --recipe qwen4_exp
--components text,vision,mtp,dflash2 --mtp-gguf ...Q8_0.gguf --mmproj ... --dflash2-gguf ...BF16.gguf
--gguf-config ... --gguf-root ... --device cpu --out ...`。本机 venv 没有 torch，`tools.convert`
无法运行。

**为什么复制而不是现转**：`tools/qwen4exp/convert_gguf_to_ninfer.py --mtp` 只做 `collect()`，不会为
Flash-Next 的 `blk.48` MTP 生成 bindings；现成的 `build_mtp_component` 是 Qwen4-35B 的
`blk.40 + hc_*_down_inject` 布局，不能套 Flash-Next（blk.48 有独立的 `hc_*_down / inject / up`）。
`--dflash2` 能生成 bindings，但现有路径不补 dflash2 uses。v5_e2 的 vision/mtp/dflash2 与 text 量化
无关且已验证，因此新转换器加 `--copy-components-from <v5_e2>`：按对象 payload 范围拷贝三个组件
的 objects/bindings/config（431 个对象、566 条 bindings）；`--uses-from v5_e2` 配合后保留全部
1262 uses（247 非 text），`--resources-from v5_e2` 重新挂上 text 5 + vision 2 个 resource。
metadata-only 检查：非 text uses 247，缺失 param binding 0。转换后的两个工件 components 精确为
`['text','vision','mtp','dflash2']`；v5_e2 的 MTP 是 Q8_0 源经旧 converter 重编码的 q4/q5/q6 组，
本次连同其对象原样带入。

## 236.3 转换器改动（`tools/qwen4exp/convert_gguf_to_ninfer.py`，仅 opt-in，不改共享默认）

1. `_EXPERT_BLOCKS` 由只有 Q4_K/Q5_K/Q6_K，扩为 v6 路由专家实际混用的全部类型：
   `Q2_0 (18,64), IQ4_NL (18,32), IQ2_XXS (66,256), IQ2_XS (74,256), IQ2_S (82,256), IQ3_XXS (98,256),
   IQ3_S (110,256)`（加原有 3 种）。`--native-experts` 此前在 v6 上会 KeyError；预检用
   IQ2_XS/IQ3_XXS/IQ3_S/IQ4_NL/Q2_0 各一个银行 `--requant-one`，均 exit 0；gate q4 银行
   445,644,800 B、down q5 银行 550,502,400 B。
2. `NINFER_NATIVE_EXPERTS_JOBS`（默认 1）：独立银行用线程池起多个 `--requant-one` 子进程；manifest
   可续跑（本次从 15/144 缓存逐次恢复，最终 144/144）。2 workers 约 4–5 banks/min，受 RAM/其他
   测试影响多次暂停，不影响产物。
3. `reencode_text_head(..., keep_values)`：无 proposal 草稿（本转换的 `--copy-components-from` 不建
   proposal，与 v5_e2 一致）时不再保留 float32 [248320,2560] ≈2.5 GiB 的完整 head，改为 8192 行一块
   去量化→q5 row-split→按总平面偏移拼接；peak 由 ~8–10 GiB 降到 ~1 GiB 量级。小样验证（head 前
   1024 行，整块 q5 vs 256 行分块拼接）**逐字节相同**（chunked = full）。
4. 新 `--copy-components-from <reference>` + `--copy-components vision,mtp,dflash2`（默认所有非 text
   组件）：读参考 v3 工件的 directory，复制组件 config/bindings 与绑定对象（可跨卷，按真实
   payload base 取源），不复制 resource 对象（由 `--resources-from` 统一挂上）。给 text-only 旧路径
   保留原行为：没有 `--copy-components-from` 时仍只取 text uses。
5. 使用 `--config-from v5_e2` 得到同款文字 config；`--resources-from/--uses-from v5_e2` 取文字资源
   和完整 uses。没有改任何 family/default/env 默认值；native 也仍然走已提交的 Qwen4Exp
   legacy static-seat 默认修复（1150b3cc0）。

构建命令（实际）：
```
python tools\qwen4exp\convert_gguf_to_ninfer.py \
 --text R:\model\qwen4exp\IQ3_XXS\...-00001-of-00002.gguf ...-00002-of-00002.gguf \
 --out R:\model\qwen3_8_flash_next_iq3xxs_full\qwen3_8_flash_next_iq3xxs_full.ninfer \
 --shard-gb 30 --config-from <v5_e2> --resources-from <v5_e2> --uses-from <v5_e2> \
 --copy-components-from <v5_e2>
# native: 同上，out 用 ...native_full\...native_full.ninfer，末尾加 --native-experts，
#         env NINFER_NATIVE_EXPERTS_JOBS=2
```
之后两目录各复制 `expert-profile.bin`。两主转换均 EXIT=0。

## 236.4 正确性 / 质量门（修复树 exe：`.temp/flashnext_perf/bin`，无 env）

**spec smoke**：两个工件分别跑默认（text）、`--spec mtp --draft-tokens 4`、`--spec dflash2
--draft-tokens 8`；全部 exit 0。spec 必须 `--kv-dtype bf16`：24q/2kv D256 的 attention route 仅
bf16/rk8v4/rk4v4/...；`--kv-dtype fp8` + spec 会报既有
`causal_softmax_attention workspace ... served by the BF16, rk8v4/rk4v4 ... only`，不是工件缺组件。

| 指标 | text-only v6 baseline | A IQ3 full | B native full |
|---|---:|---:|---:|
| 4K-1 prefill | 2.03–2.06k | **2.06k** | 810 |
| 4K-64 prefill / decode | 2.03–2.06k / 50.7 | **2.15k / 50.0** | 825.7 / **13.2** |
| 24-id | ... 328 895（golden） | **... 328 895（exact）** | ... 328 **951**（末位差 1） |
| PPL (ctx4096,stride2048,fp8,BUDGET=15000) | 58.4448, sha 5b5c10854d47c256 | **58.444828, sha 5b5c10854d47c256（同）** | **55.435062, sha 6ff1e871fec4da3e** |
| PPL Δ | — | 0 | **−3.0098 / −5.15%**（q4/q5 比 IQ3_XXS 精度高，数值契约改变，须独立 gate） |

A 的 token 质量与原 v6 同（24-id exact、PPL 与 dump sha 同），完整组件不影响 text；短上下文 decode
见 `.temp/flashnext_perf/logs/fullA_24id.log` 79.0（24 new）；4K 同 50.0。B PPL 运行中 print 了
`[preheat] tier fill bank=.. refused: host expert arena: every slot is in flight`，仍 exit 0 并完成
3294 scored tokens（因 B 的 host arena 装不下 complement）；数值 55.435062 可复现但该日志噪声需
和后续 placement 实验一起看。

## 236.5 Path A（native）性能结论：**在本机 4090 24GB / 64GB 上是负结果，卡在 host 容量，不是内核**

B 4K prefill **−61%**、decode **−74%**，比 IQ3 full 慢，不能作为性能线。启动日志（
`logs/fullB_4k1.log`, `fullB2_default_smoke.log`）：

- `[host] static seats: disabled, class 0 holds 21202 slots for 36000 complement experts; falling back
  to the window cache`。A 是 `[host] static seats: 43068 experts pinned to fixed slots, 144 banks,
  refused=0`，这是差别的根源。
- B host 槽数 32651 < complement 36000；`slot_bytes` B 1,081,344 vs A 950,272。B 的 host grant
  `29,696 MiB`（29 GiB lock budget；host guard allowance 31,135 MiB）；A grant 24,846 MiB 就够。
- B 专家大：native payload 97.57 GiB vs IQ3 73.09 GiB；`[budget] resident weights need` 68.2 GiB
  vs 43.8 GiB。GPU pool 只有 16,236 MiB（~16–18k / 73728 experts），complement 装不进 host 固定席。
- 已试 tuning：`NINFER_EXPERT_HOST_ARENA_MB=31000` + `--max-context 4160` → host 34091 槽 vs
  complement 36768，仍 disabled；再 `32100` + `NINFER_UPLOAD_STAGE=0` → host 35300 vs 36768，仍
  disabled，短 smoke 15.8/16.2 tok/s 无改善。allowance 上限约 32.2 GiB，不能开更大。
- 不能靠把 down 改 q4 缩槽：`token_swiglu.cu:528-541` 的 int codec 只处理 Q5/Q6，其他走 Q8Codec；
  `grouped_swiglu.cu` 的 down 同样只 Q5/Q6，否则走 grouped_q8_down；q4 down 需要内核改动，不能
  当快捷方案。Qwen4-35B q4native 之所以快，是 19.8 GiB 全驻 GPU；Flash-Next native 97.6 GiB
  超出 GPU+host 容量，必须另有 placement 配方或进一步 kernel 工作，未做。

因此交付的 B 是**完整、可加载、可跑 spec 的 native 工件**（数值更好但 PPL 契约改变），但**不替代**
A 的性能线。A（IQ3 full）可作正式交付；native 作为实验工件保留，待 placement 方案。

## 236.6 证据文件

`.temp/flashnext_perf/`：`logs/fullA2_*`, `logs/fullB2_*`, `logs/fullA_4k*`, `logs/fullB_4k*`,
`logs/fullA_24id.log`, `logs/fullB_24id.log`, `logs/ppl_ppl_fullA.log`, `logs/ppl_ppl_fullB.log`,
`ppl_ppl_fullA*`, `ppl_ppl_fullB*`, `logs/fullB_tune1_short.log`, `logs/fullB_tune2_short.log`,
`check_both_manifests.py`, `convert_native_full_2w_f.log`, `convert_iq3_full.log`,
`convert_v6_native*.log`。converter 改动在本文件同 commit；`expert-profile.bin` 副本在两新目录。
