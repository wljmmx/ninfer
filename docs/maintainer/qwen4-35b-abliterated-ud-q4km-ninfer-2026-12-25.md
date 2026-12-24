# Qwen4-35B-A3B-abliterated UD-Q4_K_M → NInfer q4native (task-117)

Date: 2026-12-25. Artifact accepted after final7 guarded smoke. Old q4native and the release
folders were not modified. Raw inputs live under
`R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m`; the new artifact lives in its own directory:

`R:\model\qwen4_35b_a3b_abliterated_q4native\`

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen4_35b_a3b_abliterated_q4native.ninfer` | 21,029,692,928 | `958428B954B5CFAB79EB3A9164CAF35C74550C3B072B80CDD3A5B555AB62AE69` |
| `qwen4_35b_a3b_abliterated_q4native.ninfer.part-0001` | 14,557,588,504 | `0597E0BF7ED5BA962F4954EF03554E9991BBEF75914CC083779157343184EFFC` |

The directory contains only those two files. The artifact is 1231 objects / 1568 bindings / 1038
uses, 33.14 GiB payload, with components `text`, `mtp`, `dflash2`, `vision` plus the text proposal
head. Text config (43 keys), uses, tokenizer resources and PLE hash controls are identical to the
old q4native artifact; the new abliterated GGUF supplies the weights and the new `mmproj` supplies
the vision resource.

## Inputs and verification

| input | bytes | SHA-256 (checked against SC117 `SHA256SUMS.txt`) |
|---|---:|---|
| `hfmirror\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `93808e18f16e4b34ed3a40d016f1eaa4464e520ccc4b247cba1d842d71137f4a` |
| `UD-Q4_K_M\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

Shard 2 and `mmproj-BF16.gguf` are byte-identical to official Unsloth `Qwen4-35B-A3B-GGUF` and
were fetched from ModelScope `unsloth/Qwen4-35B-A3B-GGUF` (resolve/master) for speed. Shard 1 is
the abliterated file and was fetched through `hf-cdn.sufy.com/Abel715/Qwen4-35B-A3B-abliterated-UD-GGUF`
(exact same LFS SHA-256 as SC117). An earlier Xunlei copy at
`UD-Q4_K_M\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002(1).gguf` has the right size but
SHA-256 `47fe0022…c1b981` and must not be used; it was left untouched. SC117's own
`Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf` was not present as a final file.

## What is in the artifact

* **text** — new SC117 UD-Q4_K_M abliterated text weights. `--native-experts` re-encoded all 120
  routed-expert banks: 80 `q4_g64_fp16` gate/up and 40 `q5_g64_fp16` down. The dynamic tier has
  16 `IQ4_XS` source banks (layers 0–7 gate/up); those were streamed through the existing native
  encoder after adding `IQ4_XS: (136, 256)` to `_EXPERT_BLOCKS`.
  * `text.token_embd.weight` is the **old q4native IQ4_NL table** (286,064,640 B), copied with
    `--token-embedding-from`/reference-token copy. UD-Q4_K_M's Q5_K token table crashes the
    current final7 engine at first prefill even with `--spec none`; the IQ4_NL table takes the
    known-good host-resident mapped path. Abliteration does not modify token embeddings.
* **mtp** — new 2026-12-07 block-40 weights taken from new shard 1 (30 tensors). QKV is the fused
  `q8_g32_fp16` parent. Its eight Q5_K matrices (`attn_output`, three routed experts, three shared
  experts, fused `nextn.eh_proj` split into `fc_embedding`/`fc_hidden`) were widened Q5_K → float32
  → symmetric per-32 Q8 → GGML Q8_0 blocks. Q5_K MTP crashes the current engine even with
  `--spec none`. This is an up-widening, not a byte-exact copy. HC/norm/indexer/router casts are the
  usual converter BF16 handling.
* **dflash2** — reused old `R:\model\qwen4_35b_a3b\dflash2-q4_0.pack` (405,419,008 B, SHA-256
  `0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29`) with
  `H:\repo-current\.temp\p48\dflash2-config.json`; pack and config are unchanged. It is the old
  base-model drafter, not retrained on the abliterated target.
* **vision** — new `mmproj-BF16.gguf` embedded byte-exactly; expanded to the same 27-layer/333-object
  vision component and same config as old q4native. Its SHA-256 is identical to the old resource.
* **proposal** — full-vocabulary 248320×2048 `q4_g64_fp16` head, generated automatically because
  a draft component is present.

Final format census: `bf16` 719, `fp32` 60, `q4_g64_fp16` 135, `q5_g64_fp16` 125,
`q8_g32_fp16` 173, `ggml_iq4_nl` 2, `ggml_q8_0` 9, `q6_g64_fp16` 1, resources 7. This is the same
format/shape/binding/use surface as old q4native (deliberately chosen after the Q5_K token/MTP
engine crashes above).

## Validation (final7 exes)

`converter --verify`: 149 sampled plain objects + 124 folded norms, **0 mismatched**; 1087
transformed/authored objects were not sample-verified. Both produced volumes were then SHA-256
computed (table above).

Guarded smoke used clean `NINFER_*` env, final7 `ninfer.exe`/`ninfer-serve.exe`, one process at a
time, `--greedy --kv-dtype fp8 --no-thinking`, and an external host guard floor 8000 MiB.

| run | result | min host free | killed |
|---|---|---:|---|
| CLI text, `--max-context 1024 --max-new 24` | rc 0, prompt 28 → 2 generated, reply `OK` | 37,464.7 MiB | false |
| serve, `--vision --spec mtp --draft-tokens 2 --max-context 8192 --default-max-tokens 32` | text 200 `OK`; vision 200 `white` ("What color is the circle…?"); MTP **2/2 accepted (100%)** | 14,577.8 MiB | false |
| serve, `--spec dflash2 --draft-tokens 6 --max-context 8192 --default-max-tokens 32` | prompt 4,023 → 11 output (`The quick brown fox jumps over the lazy dog.`), **DFlash2 accepted 7/18 (38.9%)**, decode 138 tok/s | 36,402.4 MiB | false |

The vision+MTP server logged `[vision-preflight] … falling back to routed experts on host`, then
`[vision-reclaim]` shrank the expert pool 17,988.8 → 16,964.0 MiB and uploaded the vision weights
(267.7 MiB). This is the same class of fallback/reclaim the old q4native final7 vision run showed
(its log: reclaim 17,988.8 → 16,452.0 MiB). Logs and `smoke_result.json` are in
`H:\dshworkfiles\prep\smoke_abliterated\` on the build host.

## Converter port and tests

The temporary copy carried the fixes first; they were ported to
`tools/qwen4exp/convert_gguf_to_ninfer.py`:

1. `_EXPERT_BLOCKS["IQ4_XS"] = (136, 256)` — native requant of dynamic `IQ4_XS` gate/up banks.
2. `_prepare_mtp_sidecar`, `MTP_Q8_WIDEN`, `_mtp_q8_0_from_lowbit` and the Q5_K branch of
   `_mtp_fused_attention` — accept a full first shard as `--mtp-sidecar`, keep only `blk.40.*`,
   widen the eight dynamic Q5_K matrices to Q8_0, and widen/fuse Q5_K QKV to q8_g32. `_raw_range`
   and `_ggml_from` now preserve authored `blob` payloads.
3. `--token-embedding-from <artifact>` + `load_artifact_tensor()` — copy the text token table from
   a same-model known-good artifact (the old q4native IQ4_NL table in this run), keeping object id,
   shape and bindings. Without it a direct UD-Q4_K_M conversion still emits the Q5_K token table,
   which currently crashes the engine; this is an engine bug, not fixed here.

`tests/convert/test_convert_gguf_to_ninfer.py` adds self-contained tests for IQ4_XS native requant,
Q5_K MTP widening, sidecar filtering, Q5_K QKV head-order/deinterleaving, blob preservation and
the v3 reference-tensor reader. The final artifact was built by the temp converter carrying the
same logic immediately before the repo port; the repo command below is the reproducible form:

```powershell
$env:NINFER_GGUF_PY = "-"
python tools/qwen4exp/convert_gguf_to_ninfer.py `
  --text R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\hfmirror\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf `
         R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\UD-Q4_K_M\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf `
  --out R:\model\qwen4_35b_a3b_abliterated_q4native\qwen4_35b_a3b_abliterated_q4native.ninfer `
  --shard-gb 30 --native-experts `
  --config-from R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer `
  --uses-from R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer `
  --token-embedding-from R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer `
  --mtp-sidecar R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\hfmirror\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf `
  --dflash2-pack R:\model\qwen4_35b_a3b\dflash2-q4_0.pack `
  --dflash2-config H:\repo-current\.temp\p48\dflash2-config.json `
  --vision-mmproj R:\model\qwen4_35b_a3b_abliterated_ud_q4_k_m\mmproj-BF16.gguf `
  --verify
```

## Known caveats

* Token table is the old q4native IQ4_NL table, not UD-Q4_K_M's Q5_K table. Underlying token
  embedding is unchanged by abliteration; this is a known-good engine-path fallback.
* New MTP weights are used, but the eight non-QKV matrices are Q5_K → Q8_0 widened (not bit-exact).
  QKV itself is Q5_K → q8_g32 by the existing encoder. MTP accepted 2/2 in the short smoke.
* DFlash2 is the old base-model pack/config; target verification preserves correctness, but
  acceptance/speed can differ (smoke 7/18).
* The Q5_K `token_embd` and Q5_K `mtp` engine crashes remain an engine-side issue; the converter
  workarounds above are needed until fixed. Raw Q8_0 MTP sidecar + old IQ4_NL token was also
  proven to work as a fallback.
