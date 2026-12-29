# Loop adapter 启动 bypass 被 controller auto 解除：DSH 复读核查与修复（2026-12-29）

## 结论

- DSH 会话 `session-e532cf47-6c27-46d1-9a82-7acb59a06e53` 的异常复读（step 8，reasoning 中 `MemoryAllocationType` 重复 362 次）**不是 LMCache/KV 短哈希误匹配**造成的。
- live 的实际接口使用完整 token 序列和 256-bit BLAKE3 键；内存 checkpoint 会用 128-bit digest 做候选，再精确比较全部 token；未启用的本地 `RedisKvTier` 仍使用 64-bit `KvBlockKey`，但不是 live 路径。
- 可复现的触发条件是与默认启动意图不一致的 **Loop T=2 + 服务端默认采样**：
  - 同一份按 e532 step 8 transcript 重建的 22-message / 79-tool 请求（36,146 prompt tokens），`LMCACHE_RESTORE=0` 且 `cache 0 (0.0%)`，T=2 默认采样仍输出复读模板（16,000 tokens 触顶，3/3 运行）；关闭投机采样后同样复读。
  - T=1 时 4/4 运行正常完成 tool call（两个固定 seed、两个无 seed），延迟 50–98 秒，输出 216–4,271 token。
  - T=2 的 greedy + DFlash2 运行（seed 42）正常完成 tool call（725 output）。问题不是投机解码本身或缓存恢复所独有，而是 T=2 在默认采样下的退化倾向。
- 运行时根因：自动发现 Loop adapter 时，模型实例默认设置 `NINFER_LOOP_BYPASS=1`（保持 T=1）。但 `Engine::Impl` 的 `loop_mode` 初始值为 `0`，控制台状态显示 `mode=auto`；controller 在 `apply_controller_mode` 中看到 `loop_mode==0 && requested_mode!=stable` 后会调用 `set_loop_mode("auto")`，而 auto 采用 adapter 的 `default_passes=2`，等于静默解除 bypass 并切到 T=2。控制台页面并不会主动调用 `/control/loop`；历史 live 的具体启动方式已不可从现存日志复核，但状态机路径已由前后对照复现。

## 修复

`src/runtime/engine/engine.cpp` 在 `Impl` 构造尾部、warmup 线程 join 成功之后，根据 adapter 已加载且启动 bypass 为真，把初始 `loop_mode` 设为 `1`（off）；否则仍为 `0`（auto）：

```cpp
loop_mode.store(ninfer::loop::loop_adapter().loaded() &&
                        ninfer::loop::loop_adapter_bypass()
                    ? 1
                    : 0,
                std::memory_order_release);
```

行为变化：默认启动时 `/control/state` 的 `loop.mode` 为 `off`、`active_passes=1`、`bypass=true`；即使 controller 进入 live auto，loop 仍保持 T=1。显式 `POST /control/loop {"mode":"auto"}` 或 `"t2"` 仍可 opt-in T=2，随后 `{"mode":"off"}` 可切回。

## 验证

- 源码构建 `ninfer-serve`（`build-win/apps/ninfer-serve.exe`，SHA-256 `887E67583F9779FD93A66041251992E44B6DEC827D41C96744CAA6D977F55173`）。
- `tools/gate.cmd quick`：KV seam test 通过（exit 0）；console `test_console_control_state.mjs`、console env 测试通过。
- 修复后隔离引擎：启动 `loop.mode=off`；短请求后 POST `/control/mode auto`，controller `live=true`/`applied` 时 loop 仍 `off`、`active_passes=1`；显式 `/control/loop auto` 后 `active_passes=2`、`bypass=false`；`/control/loop off` 可还原。显式 `NINFER_LOOP_BYPASS=0` 在启动阶段因 `loop: a batched recurrent pass is missing active bindings` 失败，是既有问题，本修复未触及。
- 修复后 live（`R:\infer-a3b-release-20261224-final7\ninfer-serve.exe`，PID 18264）`/health` ok；`/control/state` 为 `loop.mode=off`、`active_passes=1`、`bypass=true`；一次 HTTP chat 冒烟请求返回 200，之后状态仍为 T=1。
- 原始证据：`.temp/policy-audit/round9/`（replay、T=1/T=2 对照、修复前后控制探针、构建与测试日志）和 `.temp/policy-audit/round7/restore_ab.json`（LMCache A/B，六次均冷缓存且无非预期回复）。

## 边界

- e532 的异常发生在有 99.5% checkpoint 命中的请求上（req#10），但上述重放在 cache=0 时同样复现，因此复读不需要缓存恢复；没有证据表明存在跨 prompt 的短哈希串答。
- OpenClaw 侧检查：WSL 的 OpenClaw provider 配置指向 `127.0.0.1:11434/v1` 和 `192.168.50.5:11434/v1`（Ollama），未发现 11438/NInfer 配置；其历史调度中的重复回答不能归因于 NInfer KV 缓存。若 OpenClaw 调度的是使用 NInfer 的 DSH 会话，则受同一 T=2 默认采样问题影响，本次修复同样覆盖。
- 未对 Loop T=2 做质量背书；其显式开启仍是实验路径。本次未运行全量 base/precision/e2 gates，仅运行 quick seam 与 console 测试及上述定向复现。

## 后续

T≥2 本身的门控、跨 pass 状态与捕获时序缺陷及修复见
[loop-t2-execution-quality-2026-12-29.md](loop-t2-execution-quality-2026-12-29.md)。
