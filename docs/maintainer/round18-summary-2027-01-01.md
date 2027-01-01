# Round 18（2027-01-01）：decode 50t/s 回归/时序分析、C8 并发、state=1 无投机基线

用户：live 长期 ~50 tok/s，远低于单运行 110–135 与 v1.1 C8 state=1 ~100；要求完整解码时序分析，目标
C8 全并发单 lane ≥60、state=1 无 MTP/DFlash2 ≥130、开 MTP/DFlash2 更高且接受率 >22%。

## 1. 结论（实测，final build 9c007b5bf + round18 增量 pin）

- **live 长上下文 50→66–74**：live（state=8 启动后缩到 1）启动 `[tier-plan] fixed=5399 (state=571,
  workspace_graphs=2414)`、QSA 32768/131072 后 free≈1.2GiB；长请求+保留 checkpoint 触发 WDDM
  pressure（free=0 → pool 13735→12198→9126、static seats disabled/dynamic fallback），每轮 host 提交
  从 ~33ms 涨到 ~55ms → decode 40–52。改为 **state=1 启动 + 提前 QSA growth（dwell/quiet=0）**：
  fixed=4391、runtime free≈2.3–2.5GiB、pool 12782、无 WDDM；live 108K cached（DFlash2 k6）实测
  **66.4 / 73.6 tok/s**，accept **22.2 / 22.5%**，短 greedy 42/128 **127.2 tok/s / 48.7%**。
- **DFlash2 轮次是 host-submit 瓶颈**：`NINFER_SPEC_ROUND_TIMING`/`NINFER_DFLASH_CAPTURE_TIMING`
  实测 108K k6 每轮 `launch=24–43ms (avg 31.9–32.4)`、`wait=0.001ms`、prep/prepin/ple≈0.3ms；
  GPU 工作完全被 host 提交掩盖。每轮 tokens=1+k·accept ≈2.33；要 130 需轮时 ≤18ms，当前 32ms。
  QSA eager pin 增量只值 ~1.3ms/轮（见 §3），不是主因。
- **state=1 无投机（no-spec）**：短 greedy 42/128 实测 **66.5–68.1 / 57.1–58.6 tok/s**（q4native C8
  配方 state=1 QSA32768/131072）。stage：`host_submit≈10.5ms gpu_span≈13.3ms wait≈2.9ms`
  （token≈13.4ms）。`NINFER_KV_NO_HOST_RESIDENCY=1` 恢复了 ordinary 整步图（host_submit→2.0ms），
  但 GPU span 仍 13–15ms、decode 仅 61.1/42.7（更慢）；`NINFER_HOST_LEG_LAYER_GRAPH=1` 仅
  +1–2%；完整 C1 recipe（EC14900）缺 `MOE_TOKEN_FAST/Q5_C8/DEC_Q8_SHARED` 反而 26–34 tok/s。
  **130 tok/s 目标本轮未达**：当前 GPU 每 token ~13ms（host ~10.5ms）是结构性瓶颈，需 GPU kernel/
  host-leg 专家/QSA 路径优化；本轮只确认了原因与否定多个参数杠杆。
- **DFlash2 k6**：短 128.1/113.4 tok/s、accept 48.7/46.7%；108K cached 70.7 tok/s / **22.2%**
  （k7 同场景 70.1 / 20.8%），cold cached_1 79.3 / 28.3%。长上下文接受率 >22% 达成（k6）。
- **MTP k3**（默认 KV host residency、无整步图）：短 98.9/91.1 tok/s、accept 64.3/59.6%——
  接近 v1.1 的 ~100，但低于 DFlash2 k6/k7。MTP k3 + `NINFER_KV_NO_HOST_RESIDENCY=1` 整步图捕获
  很慢（batch 1..4 即 >90s）且 WDDM active free≈334MiB，未完成，不作为默认。
- **C8 全并发**：state=8 启动 + DFlash2 k6，8 个并发短 prompt（33 token，纯 decode，无 prefill
  重叠）全部完成，各 lane 活跃 decode **125.0 / 87.3 / 71.9 / 66.5 / 77.0 / 70.7 / 77.8 / 116.9
  tok/s（全部 ≥60）**，accept 37.7–64.8%。但 42–59 token prompt 并发冷启动时 prefill/decode 重叠，
  k7 各 lane 33–70（均值 ~51）、k6 state1 启动 44–73（均值 ~56）；state=1 启动首次 8 并发需
  4.6s 把 state 1→8 并 QSA restore（construction slots 4096/window32768），首轮有排队。
  因此「纯 C8 解码」达标；「并发冷 prefill 重叠窗口」与「state1 启动首次突发」仍有差距。

## 2. 关键时序证据

- live req#19（110,916 prompt, out 800）：decode 52.3 tok/s、accept 530/1883 (28.1%)，
  `decodehost 15.0s / devwait 0.287s`；req#20 40.6 tok/s，`decodehost 2.2s / devwait 39.6ms`。
  同时 `[wddm-governor] enter free=0.0`、pool 13735→12198→10662→9126、static seats 反复
  disabled→enabled。
- 受控 108K DFlash2：req#3 `[spec-finish-t] launch=25.8–40.3ms wait=0.001–0.002ms`；
  `[stage] round: host_submit=10.5ms gpu_span=13.3ms wait=2.9ms`（no-spec）。
- `[ffn]`/`[layer]`：no-spec columns=1 每层 mixer≈0.11ms + ffn≈0.23ms（总 0.34ms/layer）；
  DFlash2 columns=8 每层 mixer≈0.15 + ffn≈0.50（总 0.64ms/layer）。
- `[qsa-host-prepare]` direct 108K：每层 total≈0.13ms（含 54210 个 pin 条目）；10 层≈1.3ms/轮。

## 3. 本轮代码改动

- task-98（wddm-pin）：`kv_stream_host_tier.{h,cpp}` 增 `mapping_epoch()`（真实 victim 释放/
  reset/resize bump，空 slot 不 bump）；`qsa_stream_runtime.h` 新增 `QsaEagerPinCache` 与
  eviction-aware `qsa_eager_pin_incremental_step`（按 tier identity/window epoch/mapping epoch/
  row geometry 缓存每行已 pin 前缀，只 pin 尾；pin 内 eviction 清缓存下一步全量）；`qsa_layer.cpp`
  eager direct 去掉 `window>=n_blocks` gate 接新 helper；`decode.cpp` captured pre-pin 同样按每层
  mapping epoch 增量。host 测试 `ninfer_qsa_eager_pin_test` PASS（含 6 组新场景）。
  GPU A/B：state=1 no-spec 短 66.8/57.1（旧 66.5/57.8）；108K DFlash2 k6 69.6/22.2% vs 70.7/22.2%
  （噪声内）；**收益可忽略，正确性无回归**。
- `tools/console/lmcache_console.py`：`STARTUP_ENV_SPECS` 增加 5 个有界整型启动 knob
  （`NINFER_STATE_IMAGE_DEVICE_SLOTS` 1..8；`NINFER_STATE_PROFILE_QSA_(SMALL_DWELL_MS|STATE_QUIET_MS|
  DWELL_MS|RESTORE_DWELL_MS)` 0..600000），使 console API 可下发 state=1 启动与立即 QSA growth；
  release 副本同步。
- docs：`round18-spec-acceptance-plan.md`（task-96，k/MTP 证据表与 A/B 臂）、
  `round18-state1-nospec-plan.md`（task-97，KV host residency/图/状态路径）、
  `round18-qsa-incremental-pin-2027-01-01.md`（task-98）、本文件。

## 4. Live 重启配置与验证（engine pid 84488）

- 启动：`--spec dflash2 --draft-tokens 6`，console_env `NINFER_STATE_IMAGE_DEVICE_SLOTS=1` +
  4 个 state-profile QSA dwell/quiet=0。启动后 `QSA small-state growth slots 4096→32768,
  window 32768→131072`（free_before 3124 → after 2544），runtime state_lanes=1、pool=12782.25。
- live 实测：short greedy 42/128 **127.2 tok/s / accept 48.7%**；108,394 cold prefill 3.93k、
  decode 77.7 / 39.1%；108K cached（prompt 108,419 / 108,428）**66.4 / 73.6 tok/s，accept 22.2 /
  22.5%**、cache 108,402/108,413 (100.0% checkpoint)、TTFT 0.94–1.0s；free≈2272 MiB、
  pool 12782、WDDM inactive、host free 15.2GB、engine WS 32.7GB / PM 52.7GB。
- 注意：state=1 启动优先服务长上下文单路/顺序 agent；C8 纯并发短请求在标准 state=8 启动下达标
  （见 §1），live 当前 state=1 启动首次 8 并发有 1→8 grow 排队与 construction QSA 4096/32768。
- 未打 tag、未创建 GitHub release；R 盘 release 目录已复制新 exe（manifest 待 task226 更新）。

## 5. 仍未达 / 后续

- state=1 无投机 ≥130：当前 66–68（host 10.5ms + GPU 13ms）。需 kernel 级优化（host-leg 专家读/
  QSA streamed attention、或让 host-leg 全驻留/更大 expert pool），非本轮参数/增量 pin 可闭合。
- DFlash2/MTP 开启后 >130：DFlash2 短 128、长 70（host launch 32ms/轮）；MTP k3 短 99。整步图在
  host-leg 场景受 captured 慢路径与 WDDM 限制；后续需减少每轮 host launch（层图/融合/图捕获
  修复）或优化 verify 宽度与接受率（k6 已 >22%）。
- C8 冷启动 prefill 重叠窗口 per-lane 仍 33–73；需 prefill/decode 资源隔离开关或并发调度策略。


## 6. 追加（继续调查：k5/k6、MTP 图、state=1 no-spec 130 差距、PLE preset 负结果）

- DFlash2 长上下文扫描（108K cached，state=1，QSA 32768/131072）：
  - k7：70.1 tok/s / accept 20.8%；k6：70.7 / 22.2%；**k5：77.1 / 28.5%**；k4 短 115.9/96.5 更慢。
  - 短 42/128：k7 129.7/45.7%；k6 128.1/48.7%（B 113.4/46.7%）；**k5 130.0/108.8 tok/s，accept 58.0/52.6%**。
    `k5 + NINFER_DEVROUTE=1` 短 A **132.9**（B 111.9）、长 76.1（28.5%）——DEVROUTE 噪声级。
  - **live 改为 k5**（pid 23556，state=1，QSA 32768/131072，free≈2376MiB，pool 12782，WDDM off）。
- MTP k3 整步图：`NINFER_KV_NO_HOST_RESIDENCY=1 + MTP_SPEC_COST=0 + EC=11000 + STATE_PROFILE_QSA=0 + state=1`
  成功捕获 `speculative family captured backend=mtp mode=round profiles=24，+28.1MiB`、无 WDDM、free≈1.8GiB；
  但短 decode **69.7/57.2**（accept 64.3/59.6）低于 eager MTP k3 98.9/91.1（图内 host-leg GPU alias 慢）。
  MTP eager k3 未超过 DFlash2 k5；MTP/DFlash2 长期均未达 >130。
- state=1 无投机 ≥130 的进一步证据：
  - `NINFER_HOST_LEG=0`（动态 split）：短 49.7/44.5、host 18ms/gpu 18.5ms，更慢；static host-leg 是正收益。
  - EC 扫描（eager）：EC12800 66.5/57.8 gpu≈13.2ms；EC14900 75.1/62.7 gpu≈12.6；EC16000 79.2/68.6 gpu≈12.0ms/
    host≈10.9ms（每 +1GiB EC ≈ −0.4–0.5ms GPU；host_submit 仍 ~10.5–11ms）。
  - C1 + `NINFER_LOOP_AUTOLOAD=0` + `--kv-capacity 262144`（显式）：`[kv-tier] logical=4096 resident=4096`
    → `[graph] ordinary family captured`（loop_loaded=0，batches=1 profiles=8）：host_submit≈0.9–1.1ms，但 gpu_span
    仍 10.8–11.6ms、短 decode 87.3/67.8；canonical q4native artifact 同配置 86.7/81.1（非 artifact 差异）。
    C1 配方自动 KV 4682 页（resident 4096）会跳过图；修复三 env 的 C1 短 75.1/62.7，仍远低于 130。
  - 历史 §184（Dec20 build b785e264c，prompt 261,553，C1 EC16000/slots65536/window524288/图）为
    gpu_span 7.36ms / decode 133.6–137.2。当前同配置（C1+LOOP_AUTOLOAD=0+显式 kv262144+EC16000+slots65536）：
    短 89.8/82.0（gpu 9.2–10.8ms）；108K cached 94.2（gpu 8.7–12.6ms，prefill 2.45k、free624 偏紧、WDDM 未 enter）。
    → 12/20→现在存在约 **2–3ms GPU 步体回归**（`[decode-gpu] mean≈9.5–10ms`）；QSA 仅 ~1ms、pin/图/host 已排除；
    候选为 Dec26–31 的 linear/Q5/route/GDN/tier closeout 提交，需旧 build A/B 或逐项 revert 定位。
  - PLE verify window 预置（opt-in `NINFER_PLE_VERIFY_PRESET=1`）：k5 短 129.1/107.1（accept 不变）vs 130.0/108.8，
    launch 仍 24–48ms，无收益；未启用并已撤回该改动。
- 结论更新：C8 纯 decode、live 长上下文 66–77、DFlash2 accept>22% (k5 28.5%) 已达成；state=1 no-spec ≥130 与
  开启投机 >130 仍未达，当前最大可行动项是定位 12/20→现在 ~2–3ms GPU 步体回归（旧可跑 C1 7.36ms/135）。
