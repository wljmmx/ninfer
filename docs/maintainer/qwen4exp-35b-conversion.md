# Qwen4-35B-A3B to .ninfer: the conversion path and what it needs (P10)

Date: 2026-12-07. Repo: `master`. Scope: converting
`R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` into a v3 `.ninfer` with the
**quantisation payload untouched** (GGML Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_NL stay verbatim), as the
campaign's P10 requires.

## 1. What works now

`C:\Python314\python.exe tools\qwen4exp\convert_gguf_to_ninfer.py --text <shard1> <shard2>
--out R:\model\qwen4_35b_a3b\qwen4_35b_a3b_ud_q4_k_xl.ninfer --shard-gb 30` produces
**911 objects / 33.66 GiB / 2 files** with no bindings pointing at a missing object. Format census of
the result: `ggml_q8_0` 413, `bf16` 217, `fp32` 142, `ggml_q5_k` 65, `ggml_q4_k` 48, `ggml_q6_k` 24,
`ggml_iq4_nl` 2, `q5_g64_fp16` 1 (the re-encoded head, see 2.3). Log: `.temp\p10\convert35b_b.log`.

Four converter defects had to be fixed, all of them invisible in the Qwen3.8 GGUF the tool was written
for:

1. **Metadata prefix.** The released Qwen4 GGUFs spell every field `qwen4exp.*` (llama.cpp arch
   `qwen4exp`); the tool read `qwen3_5.*` only, so `hidden_size`, `block_count`, `vocab_size`,
   `layer_types` all came back empty and `expand_text()` died with `IndexError: list index out of
   range`. `text_config()` now tries `("qwen3_5.", "qwen4exp.")` through `pick()/num()/real()`.
2. **`layer_types` is a boolean mask.** The GGUFs carry `attention.recurrent_layers` as 41 booleans
   (`true` = SSM/`linear_attention`), not as strings. It is now parsed into
   `["linear_attention" if x else "full_attention"]`, and the length is checked against
   `num_hidden_layers` (a first attempt measured the *string* and produced 257 "layers").
3. **`vocab_size` comes from the tensor, not the metadata.** There is no `qwen4exp.vocab_size`; the
   token array stringifies to 2.8M characters. The converter now takes the vocabulary from
   `text.token_embd.weight`'s first extent (248320) in `main()`.
4. **The head must be re-encoded, and that used to need torch.** `linear_topk`
   (`src/ops/linear_topk/linear_topk.cpp:resolve_profile`) refuses every head profile except
   Q5_G64_FP16 with the full 248320 rows, or Q8/FP8/Q4 at a 5120-wide input — the GGUF's head is
   Q6_K, so it must become `q5_g64_fp16` / `row_split_k128_v1`, exactly as the reference artifact
   stores it. The old path imported torch; this environment has none. The encoder was reimplemented
   in numpy (`encode_q5_row_split`) and validated **byte for byte** against the reference artifact's
   own 248320x2560 head: base, high-bit and scale planes identical for 1,024 rows.

## 2. What blocks a load

`ninfer.exe <artifact>` now fails at the config census, i.e. the graph is complete and the blocker is
metadata, not tensors:

```
error: Qwen3.5 config: text config: unknown member gguf.qwen3_5.attention.compress_ratios
```

The engine's accepted key set is flat and family-owned (`src/models/text_core.cpp:20-31` plus
`src/models/qwen3_8_flash/text_config.cpp:45-66`): `hc_count`, `hc_lowrank`, `indexer_n_heads`,
`indexer_kv_heads`, `indexer_head_dim`, `indexer_compress_ratio`, `indexer_budget`, `ple_embed_dim`,
`ngram_size`, `heads_per_ngram`, `split_ngram_parts`, `ple_conv_kernel_size`, `ple_conv_dilation`,
`ple_layer_ids`, `ple_shard_shape`, `output_gate_type`, `image_token_id`, `video_token_id`,
`vision_start_token_id`, `vision_end_token_id`, plus the neutral set (`num_attention_heads`,
`num_key_value_heads`, `head_dim`, `rope_parameters`, `linear_*`, `num_experts`,
`num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`, `attention_bias`,
`mamba_ssm_dtype`, `norm_topk_prob`, `hidden_act`, `eos_token_id`). The converter's `gguf.qwen3_5.*`
carry-over is therefore wrong for this binder and must be replaced by that schema.

The reference artifact's own config (47 keys) is the schema to mirror:

```
hidden_size 2560, vocab_size 248320, num_hidden_layers 48, max_position_embeddings 262144,
hc_count 4, hc_lowrank 320, num_attention_heads 24, num_key_value_heads 2, head_dim 256,
linear_num_key_heads 16, linear_num_value_heads 48, linear_key_head_dim 128,
linear_value_head_dim 128, linear_conv_kernel_dim 4, indexer_n_heads 4, indexer_kv_heads 1,
indexer_head_dim 128, indexer_compress_ratio 4, indexer_budget 2048, num_experts 512,
num_experts_per_tok 10, moe_intermediate_size 640, shared_expert_intermediate_size 640,
ple_embed_dim 2560, ngram_size 3, heads_per_ngram 8, split_ngram_parts 128,
ple_conv_kernel_size 4, ple_conv_dilation 3, ple_layer_ids [1], ple_shard_shape [2500012, 160],
rms_norm_eps 1e-06, tie_word_embeddings false, attention_bias false,
mamba_ssm_dtype "float32", norm_topk_prob true, output_gate_type "sigmoid",
eos_token_id 248044, image_token_id 248056, video_token_id 248057,
vision_start_token_id 248053, vision_end_token_id 248054,
rope_parameters {"mrope_interleaved": true, "mrope_section": [11,11,10],
                 "partial_rotary_factor": 0.25, "rope_theta": ...}
layer_types [... "indexed_attention" for the QSA layers ...]
```

Note `layer_types` spells the QSA layers `indexed_attention` (not `full_attention`); `expand_text()`
only special-cases `linear_attention`/`gdn`/`mamba`, so either spelling selects the attention set, but
the binder's own artifacts use `indexed_attention`.

## 3. The PLE geometry gap (the real model-support item)

The 35B's PLE table lives in **shard 00002** as `per_layer_token_embd.weight`, IQ4_NL,
`[128, 160003584]` (10.73 GiB) — 16 heads x 128 = **2048** elements per token, matching
`embedding_length_per_layer_input 128` and `hidden_size 2048`.

NInfer's reader is hardcoded to the Qwen3.8 geometry: `src/models/qwen3_8_flash/ple/table.h` has
`kPleHeads = 16`, `kPleRowElements = 160`, `kPleEmbeddingElements = 2560`, `kPleRowBytes = 90`, and
`supported_ple_table()` requires `width == 160`. The reference table logs
`encoding ggml_iq4_nl/ggml_block_v1, 320001536 rows x 160`.

So the 35B needs either

* the row geometry generalised to width 128 (IQ4_NL row = 4 x 18 B = 72 B, not 90 B) plus
  `kPleWidth`/`kPleChannels`/`kPleProjectionRows` derived from `ple_embed_dim`, or
* an explicit reprojection of the table, which the campaign's "quantisation unchanged" rule forbids.

That is P10.2, and it is a source change in `src/models/qwen3_8_flash/ple/` and the PLE kernel launch
geometry, not a converter option.

A second, smaller finding: the engram file `Qwen4-35B-A3B-engram-Q8_0.gguf_file` is **not** needed —
its single tensor is the same PLE table already present in shard 00002 (Q8_0 instead of IQ4_NL).
Passing both makes the loader reject the artifact with `duplicate object id
text.per_layer_token_embd.weight`; the Q8_0 copy would also double the file size.

## 4. Reproduction

```
C:\Python314\python.exe H:\TeleAgentWorks\repo\tools\qwen4exp\convert_gguf_to_ninfer.py ^
  --text R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
         R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --out R:\model\qwen4_35b_a3b\qwen4_35b_a3b_ud_q4_k_xl.ninfer --shard-gb 30
```

`H:\TeleAgentWorks\repo\.temp\p0\run.ps1 -Tag p10_smoke35b -ArgsFile .temp\p10\smoke35b.args
-ExtraEnv "NINFER_BUDGET_EXPERT_MB=15000;NINFER_EXPERT_HOST_ARENA_MB=21504" -TimeoutSec 240`
is the smoke test (one GPU task at a time, arena capped per the standing rule).
## 5. The converter now emits the binder's schema (P10.1)

`text_config()` was rewritten in this round: it no longer carries the GGUF's fields under a
`gguf.qwen3_5.*` prefix (the binder has no such namespace and fails the census on the first unknown
member). It now maps `qwen4exp.*` / `qwen3_5.*` metadata onto the flat, family-owned names the
parser reads (`src/models/text_core.cpp` plus `src/models/qwen3_8_flash/text_config.cpp`), with the
groups' all-or-nothing rule respected:

| binder key | GGUF source | 35B value |
|---|---|---|
| `hc_count` / `hc_lowrank` | `hyper_connection.count` / `low_rank` | 4 / 256 |
| `indexer_n_heads` / `_kv_heads` / `_head_dim` / `_compress_ratio` / `_budget` | `attention.indexer.head_count` / `key_length` / `top_k` + `full_attention_interval`, kv heads 1 | 4 / 1 / 128 / 4 / 2048 |
| `linear_num_key_heads` / `linear_num_value_heads` / `linear_key_head_dim` / `linear_value_head_dim` / `linear_conv_kernel_dim` | `ssm.group_count`, `ssm.inner_size / state_size`, `ssm.state_size`, `ssm.conv_kernel` | 16 / 32 / 128 / 128 / 4 |
| `num_experts` / `num_experts_per_tok` / `moe_intermediate_size` / `shared_expert_intermediate_size` | `expert_count` / `expert_used_count` / both feed-forward lengths | 256 / 8 / 512 / 512 |
| `ple_embed_dim` / `ngram_size` / `heads_per_ngram` / `split_ngram_parts` / `ple_conv_kernel_size` / `ple_conv_dilation` / `ple_layer_ids` | `embedding_length_per_layer_input x 16`, `ple.*` | 2048 / 3 / 8 / 16 / 4 / 3 / [1] |
| `rope_parameters` | `rope.dimension_sections` `rope.dimension_count / head_dim`, `rope.freq_base` | `{mrope_interleaved, [11,11,10], 0.25, 1e7}` |
| `layer_types` | `attention.recurrent_layers` (boolean mask) | 41 entries, `indexed_attention` at 3,7,…,39 and 40 |

`ple_shard_shape` is a tensor fact, so `main()` fills it after `collect()` from
`text.per_layer_token_embd.weight` (shape `(rows, width)` because `collect()` reverses GGML ne):
35B is **160,003,584 rows x 128**, 16 parts -> shard `[10,000,224, 128]`.

## 6. Two blockers left before a first token

1. **Resources are not synthesised.** `load_resources()` copies `tokenizer.json` (12.8 MB in the
   reference), `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json` and
   `ple_hash_controls` (exactly **280 B = 3 x int64 multipliers + 16 x int64 vocab sizes + 16 x
   int64 offsets**) from an artifact of the *same* model via `--resources-from`. There is no 35B
   artifact yet, and copying the Qwen3.8's controls would give the wrong head vocabulary. The fix is
   to synthesise all five from GGUF metadata — the tokenizer from `tokenizer.ggml.{tokens,merges,
   token_type}` plus the chat template, and the hash controls from `ple.layer_multipliers` (3),
   `ple.head_vocab_sizes` (16) and `ple.head_offsets` (16), which the 35B GGUF carries verbatim.
2. **The PLE row width is a compile-time 160.** `src/models/qwen3_8_flash/ple/table.h` fixes
   `kPleRowElements = 160` / `kPleRowBytes = 90` / `kPleEmbeddingElements = 2560`; the 35B table is
   128 wide (72 B rows) because its hidden is 2048. That is a source change (row geometry from
   `ple_embed_dim`, plus the kernel launch parameters), not a converter option.

Neither blocks the other two campaign items (P9 tokenizer, P11 regression), and both are P10-only.
## 6. 转换器补齐（2026-12-07，P10.1b）

第一轮"能转但加载不进去"之后，逐项把 **GGUF → v3** 的语义补全，全部在
`tools/qwen4exp/convert_gguf_to_ninfer.py`，量化载荷保持原样：

| 缺口 | 处理 | 证据 |
|---|---|---|
| `qwen4exp.*` 元数据前缀 | `text_config()` 按 `("qwen3_5.", "qwen4exp.")` 依次取值 | 35B 配置 47 字段全部解析 |
| `layer_types` 缺省 | 由 `attention.recurrent_layers` 布尔掩码推出（`True`=SSM） | 41 项，3/7/…/39/40 为 `indexed_attention` |
| `vocab_size` 无键 | 取 `token_embd.weight` 行数 | 248,320 |
| 资源文件（tokenizer/chat template/生成配置/PLE 哈希表） | `build_resources()` 从 GGUF 合成五个资源 | 转换日志 `synthesised resources: …` |
| `uses` 表 | `--uses-from` 参考工件 + 按角色后缀补全（`complete_uses`） | 加载不再报 `missing Use` |
| Q8_0 编码引擎无此名 | `transcode_q8_0()` 转 `q8_g32_fp16`/`row_split_k128_v1`，**码与尺度逐字节保留** | 410 个对象，转换日志 |
| 最终 HC 投影要 bf16 | `dequant_matrix()` 解 Q8_0 后 `bf16_round` | `output_hc_down/up` = bf16 |
| GDN 输入投影融合名不同 | `plan_gdn_fusions()` 按头几何切 `attn_qkv_gate` → query/key/value/z | 层 0 六段全部绑定 |
| GDN 衰减投影 | `ssm_beta_alpha` → 单个 bf16 父对象 `gdn_control`，按名字绑 a/b | 参考工件同构（a 在 [0,rank)） |
| 逐层 HC 块 | `hc_{attn,ffn}_down_inject` → 父对象 `..._pair`（down+inject），`up`/`norm` bf16 | 参考工件同构 |

产物 `R:\model\qwen4_35b_a3b\qwen4_35b_a3b_ud_q4_k_xl_v7.ninfer`：916 对象、33.58 GiB、2 卷。

## 7. 唯一剩余阻塞：PLE 行宽 128 ≠ 160（P10.2）

```
error: PLE requires a supported encoding with width 160
```

35B 的 per-layer embedding 表是 `160003584 × 128`（16 头 × 128 = 2048 = hidden，IQ4_NL 行 72 B），
而 `src/models/qwen3_8_flash/ple/table.h` 把几何写死为 `kPleHeads 16 / kPleRowElements 160 /
kPleRowBytes 90`，`supported_ple_table()` 要求 `width == 160`（Qwen3.8 的 2560 = 16 × 160）。

**这是纯几何参数化，不是算法差异**：行宽 = `ple_embed_dim / kPleHeads`，行字节 = `row/2 + row/16`
（128 → 72 B），投影行数 = `ple_embed_dim * kPleStreams + ple_embed_dim`。改动面在
`ple/table.{h,cpp}`、`ple/row_reader.*`、`ple/prepare.*`、`ple/gpu.*`、`execution/ple_layer.cpp`
和 PLE kernel 的启动参数；Qwen3.8 的数值在同一套公式下退化为今天的常量，因此可以保持逐位不变。
## 5. 35B 落地链路（2026-12-07，逐阻塞点）

从 `error: text: missing resource tokenizer.json` 到 `[ple] table … 160003584 rows x 128, supported`，
共清了七个阻塞点。每个都是"引擎自己的契约"与"GGUF 的事实"之间的差异，记在这里以便下一个模型复用。

| # | 引擎报错 | 事实 | 处理 |
|---|---|---|---|
| 1 | `missing resource tokenizer.json` | GGUF 只有 token 表，没有 tokenizer.json | 由 GGUF 合成五个文本资源（见 §5.1） |
| 2 | `text/output_head: missing Use …` | 参考 artifact 的 uses 引用了本模型没有的参数 | `filter_uses(…, bound)` 只保留已绑定参数的授权 |
| 3 | `text.output_hc_down.weight: unknown tensor format: ggml_q8_0` | `src/artifact/formats.cpp` 的 `kFormats` **没有** `ggml_q8_0` | `output_hc_*` 先反量化成 bf16（a16 mixer 只吃 bf16），其余 Q8_0 转 `q8_g32_fp16`（码字与 fp16 尺度逐字节保留） |
| 4 | `missing logical parameter text/layers/0/gdn/query` | 35B 把 GDN 输入投影融成 `attn_qkv_gate [12288, 2048]` | 按声明的头几何切片：query 2048、key 2048、value 4096、z 4096 |
| 5 | `missing … gdn/a_projection` | GGUF 的 `ssm_beta_alpha` 是 **beta 在前**，引擎要求 A‖B | 父张量里交换一次两半，A 取 `[0, rank*cols)`、B 取 `[rank*cols, 2*rank*cols)` |
| 6 | `input projection: unsupported multi-parent geometry` | `src/ops/weight_input.cpp` 只接受单父张量、且顺序 q,k,gate,v、格式 `Q8_G32_FP16` | 新增 `fuse_attention_projection()`：把 `attn_q`(8192 行) 与 `attn_k/v` 拼成一个 `attn_qkv` 父张量；第 40 层原为 Q5_K，先加宽到 Q8（唯一一处偏离，已在文档标注） |
| 7 | `invalid config … unknown member gguf.qwen3_5.attention.compress_ratios` | 配置是扁平、按族拥有的 schema | 转换器直接输出该 schema（见 §2） |

### 5.1 tokenizer.json 的关键一条：内联标签不是 special

`src/models/qwen3_5/frontend/frontend.cpp:586-605` 会编码 `kThinkingControl`，再用
`skip_special_tokens=true` 解码，要求结果里仍能看到 `</think>`。若把 `<think>`/`</think>`
标成 `special: true`，解码时被跳过，启动即失败：
`error: Qwen tokenizer cannot present the canonical thinking control suffix`。

参考 artifact 的 `added_tokens` 里，六个内联标签的 `special` 是 **false**：
`<tool_call> </tool_call> <tool_response> </tool_response> <think> </think>`。
其余 27 个（`<|im_start|>`、`<|vision_start|>`、`<tts_pad>` 等）为 true。
合成器按此规则输出，35B 与 3.8 的 vocab/merges 逐项一致（248,044 / 247,587），
唯一差异就是这六个标志位。

### 5.2 已知的另一处硬编码几何（未完成）

`src/ops/gated_residual/geometry.h:4` 把 `kWidth/kStreams/kRank` 固定成 2560/4/320，
35B 是 2048/4/256，因此 `hc_mix` 的 `describe_matrix` 报
`invalid compact BF16 weight metadata`。修法与 PLE 行宽同构：几何改成运行期对象
（`HcGeometry hc_geometry()` + `set_hc_geometry(width, rank)`，默认值等于旧常量），
由 `parameters.cpp` 在读到 `hidden_size`/`hc_lowrank` 时设置。此项进行中。
