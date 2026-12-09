# qwen4_35b/q4lite — q4lite 引擎移植目录

- 来源：Strata v0.2.29 `engine/src/q4lite/`（140 文件）+ `engine/include/strata/q4lite/`（3 文件），
  适配副本放本目录；保留上游 MIT 版权头与来源说明。
- 目录规则与构建目标见 docs/maintainer/qwen4-35b-q4lite-port-plan.md。
- 本目录只服务 Qwen4-35B-A3B（几何 hidden 2048 / 40 层 / 256 专家 top-8 / PLE 128 / HC 4·256 / GDN 16·32）。
- 不修改 `src/models/qwen3_8_flash/` 与 `src/models/common/text_arch/` 的家族语义。
