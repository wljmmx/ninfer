# qwen4_35b/frontend — Qwen4-35B-A3B 家族专用前端

本目录只服务 Qwen4-35B-A3B（架构 `qwen4exp`，几何 hidden 2048 / 40 文本层 / 256 专家 top-8 /
PLE 行宽 128 / HC 4·256 / GDN 16·32），不与其他模型家族（Qwen3.8-Flash-Next / Qwen3.6-MoE / Qwen3.8-27B）共享模板。

## chat_template.jinja

- 来源：`R:\model\qwen4_35b_a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` 的
  `tokenizer.chat_template` 元数据（GGUF 自带，11,373 字节）。
- SHA-256：`87063dc150cec939aec8dfd9cb2ffb3b812fccc99ef023d8adc847881f6f1308`
- tokenizer 事实：`tokenizer.ggml.model = gpt2`、`tokenizer.ggml.pre = qwen4`、
  `eos_token_id = 248046`、`add_bos_token=False`、`add_eos_token=False`。
- 这是 P9.3“模板字节对拍”的家族参考；引擎渲染必须逐字节一致（reasoning effort 行、`<tools>` 段、空白规则）。

## 规则

- 不得把此模板放入 `common/text_arch/frontend` 或其它家族目录。
- 模板变更必须同时更新本文件 SHA-256 与对拍 golden。
