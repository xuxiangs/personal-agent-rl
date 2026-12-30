[English](TEMPLATE.md) | [中文](TEMPLATE.zh-CN.md)

# 模板、逐轮 SFT 与在线采样

SFT 将基座固定在 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的 revision `15852e8c16360a2fea060d615a32b45270f8a8fc`。官方 tokenizer 会连同 chat_template.jinja 一起保存，调用模板时显式指定 enable_thinking=false。换用其他 Router 或 Worker 模型时，在各自的固定版本上做同样的检查。

## 固定模板的行为

| 片段 | 当前 Qwen3.5 渲染方式 | 当前助手目标的处理 |
| --- | --- | --- |
| 工具定义 | 系统消息里的 tools JSON 块 | 仅作上下文，labels=-100 |
| 工具调用 | tool_call / function / parameter XML | 当前助手生成的调用参与监督 |
| 工具返回 | user 消息里的 tool_response，连续返回会自动合并 | 仅作上下文，labels=-100 |
| 生成前缀 | 助手标记加上空思考块 | 固定前缀，labels=-100 |
| 当前助手结束符 | im_end | 参与监督，末尾多余换行会被去掉 |
| 历史助手 | 早于最后一次用户消息的助手回复会省掉思考块 | 作为当前样本的上下文 |

我们的窗口合并策略就是为了迁就这个模板的一个细微特性：只要来了新的用户消息，模板就会把更早助手回复里的思考块省掉，导致跨用户轮次后完整渲染出来的前缀发生改变。为了绝不出错，SFT 先逐条构造并校验每个助手目标的生成前缀，再只把跟在同一轮用户发言后面的助手目标合并到一起，并逐项确认合并后原目标的完整 token 前缀分毫不差。每个保留下来的助手输出只监督一次，更早用户轮次的助手回复则只充当上下文。

## SFT 已实现的检查

training/sft_data.py 会对每条目标逐一核对五项不变量：

- 补全后的文本必须以该轮生成前缀开头，分词后的 token 前缀也要逐个对上。
- 当前输出包含 EOS，且 labels 和 input_ids 按位置一一对应。
- 用户消息、工具返回、更早用户轮次的助手回复以及 padding 位置统一填 -100，绝不直接算损失。
- 超过最大长度的目标整条跳过并记录出处，只保留能完整装下的目标。
- 同一来源对话和相关任务组始终待在同一个 split 里。

首轮公开子集已经通过官方 tokenizer 检查，产出 9,327 个训练目标和 832 个验证目标，打包成 5,336 个和 496 个窗口。源码里还留了一个参考前缀检查器，用来对比稳定模板和会漂移的模板，入口见[运行 skill](../.agents/skills/run-personal-agent-rl/SKILL.md)；SFT 命令和 CPU/GPU 验收则看[单卡 SFT](../.agents/skills/run-personal-agent-rl/references/sft-h800.md)。

## 在线 RL 的采样契约

到了在线 RL 阶段，适配器会逐轮记下真实的 prompt token、生成 token、采样 logprob、模板参数和 policy_version。解析工具调用时，原始文本和 token 原封不动保留，可执行的结构化工具名和参数另存一份。训练时直接拿着当轮真实上下文算动作概率，并校验训练端与采样端的输入是不是完全一致。

把结构化历史重新渲染一遍其实非常容易暗中走样——JSON 数字格式、空白字符、参数键顺序、思考块前缀，随便哪一处变动都会悄悄改掉 token ID。逐轮留存 prompt token 和生成 token，就能把这类漂移第一时间揪出来。模型生成部分、工具观察、固定提示和停止边界各自打标，实际采样参数和结束原因也一并留档。

异步客户端直接把真实的 prompt IDs 发给 vLLM，原样收回生成的 token IDs、logprob、EOS、采样设置和冻结的 policy_version。Harness 会在结构化消息之外保存原始 generation 记录，遇到残缺 XML 就走格式修复。HTTP 协议和版本变化检查由 CPU 测试覆盖，GPU 实验也用同一个客户端采样。一句话总结：SFT 训的是公开示范上的 teacher-forcing token，在线 RL 训的则是当前策略实打实采出来的原始 token。

