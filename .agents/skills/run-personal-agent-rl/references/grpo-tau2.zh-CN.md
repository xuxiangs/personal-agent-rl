[English](grpo-tau2.md) | [中文](grpo-tau2.zh-CN.md)

# 公开 tau2 GRPO 流程

## 范围与前置条件

本流程覆盖固定版本公开任务准备、官方环境执行与评分、带预算的用户与评分客户端、冻结策略采集、有界 LoRA 更新、Adam 状态延续，以及同步策略发布。CPU 验证使用脚本回调运行真实公开工具与评分，并用合成 token 序列完成两轮真实小模型更新与发布。完整模型的 GPU 运行见 [RESULTS.md](../../../../docs/RESULTS.md)。训练循环训练直接工具动作策略，Worker 路由及其成本奖励属于本地环境。

循环要求 SFT 结果通过验收、下一轮评测完成、导出的 adapter 与该运行对应，以及 GPU 无占用。它只停止自己启动的推理进程。

## 独立公开环境运行时

运行时在 runtime/tau2/uv.lock 中固定 tau2 源码提交 5bfa7e37b36656b37dc6d022156be6563c1007f3。该版本在文本运行时初始化阶段也导入音频辅助模块；Python 3.12 及列出的导入依赖保持已验证的执行环境。主训练环境和 vLLM 环境保持独立。

~~~bash
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends portaudio19-dev
uv sync --frozen --project runtime/tau2 --python 3.12
git clone --filter=blob:none --no-checkout https://github.com/sierra-research/tau2-bench.git runtime/tau2-upstream
git -C runtime/tau2-upstream checkout --detach 5bfa7e37b36656b37dc6d022156be6563c1007f3
runtime/tau2/.venv/bin/python scripts/prepare_tau2.py --upstream runtime/tau2-upstream --output data/environments/tau2-execution-v1
~~~

准备过程直接从固定 Git 版本读取文件，记录 8 个领域文件和 2 个用户模拟器指南文件的哈希，并从官方 train 确定性预留 validation。Retail 划分为 59 train / 15 validation / 40 test；airline 为 15 / 15 / 20。训练循环使用 retail，官方 test 保留给最终评测。该 validation 预留建立 RL 划分隔离，并未消除这些验证任务在早期 SFT 中的暴露。重建时使用新的输出目录。

## API 角色与预算

configs/grpo/tau2_retail_pilot.json 使用国内代理端点，用户模拟器为 gpt-4.1-mini-2025-04-14，评分器为 gpt-4.1。验收时，带日期的 gpt-4.1-2025-04-14 端点返回 HTTP 500，而 gpt-4.1 别名通过了受控的正、负断言检查。逐请求记录指定模型名与返回模型名；代理别名不能证明模型版本不可变。同一次比较中保持两个角色的配置固定。

固定版本的零售任务中，112 个任务的奖励依据包含 DB 和 NL_ASSERTION，另外 2 个仅包含 DB。适配器保留官方奖励组合，并要求评分器对每条预期断言恰好返回一次布尔结果。空、缺失、重复或格式错误的断言评分归为不可判定。API 或用户模拟器故障不参与优势计算；模型动作错误和声明的上下文限制计为失败奖励。日志保留终止原因和原始生成记录。

A800 配置设定的共享预算为 30 CNY，覆盖验证、采样及多轮运行。两个角色共用 results/grpo/api-budget-20261113-v1.json。客户端在发送前预留保守费用，限制输出 token，并禁用 SDK 重试；用量未知时保留预留额，报告用量超过预留时阻止后续调用。配置的公开单价为用户模型输入/输出每百万 token 0.4/1.6 USD、评分模型 2/8，再乘以 7.3 CNY/USD 和保守的 2 倍计费倍率。该账本按配置单价控制预算，并非代理结算账单；修改费率前核对账户价格。

可选瞬时错误恢复：max_attempts 默认是 1，上限为 3；retry_delay_seconds 默认为 10，并按指数退避。仅重试 HTTP 429、500、502、503 和 504。每次尝试分别预留预算，之前失败请求的未知用量继续保留。数值型 Retry-After 延迟在 60 秒以内会被遵守；更长或无效的延迟会结束请求。认证及其他永久性错误立即失败。错误记录不包含代理响应正文和凭据。

可选布尔参数 disable_thinking 仅在为 true 时发送供应商参数 thinking.type=disabled；缺省或 false 保持现有请求行为。configs/grpo/tau2_retail_validation_deepseek.json 为用户模拟器和裁判统一选择 https://api.deepseek.com 的 deepseek-flash，通过进程环境中的 DEEPSEEK_API_KEY 提供密钥。预算按官方公布的高峰缓存未命中价格，即每百万输入/输出 token 为 0.3/1.2 美元，再乘以 7.3 和 2 保守计算，并继续使用原有共享的 30 元账本。模型名称是供应商别名。公开环境评估前先验证接口兼容性和受控裁判断言。在相同的 15 个验证任务上对比 SFT 与 GRPO，并固定两个角色的配置；单独统计供应商失败和模型失败。使用不同模拟器或裁判得到的分数属于独立实验。官方价格：https://api-docs.deepseek.com/quick_start/pricing/。

SHUBIAOBIAO_API_KEY 通过进程环境提供认证，其值保持在配置、清单、日志和 Git 之外。将已有预算迁移到服务器前，先对本地账本调用 pa_rl.runtime.api_budget 中的 freeze_for_transfer。将该账本原样复制到远端配置路径并核对 SHA-256；保留本地 handoff 标记，防止两台主机各自消费一份预算。进程被强制终止后留下的 RUNNING 或预算锁，需要先核对所属进程再恢复。

## 采样与更新协议

A800 配置每轮采样 8 个任务，每个任务生成 4 条独立轨迹，temperature=1、top_p=1。记录原始 prompt/response token IDs、采样 logprob、动作 mask 和 policy_version。用户及工具观察作为上下文，训练器直接使用采样回复 token。公开采集拒绝把官方 validation/test 用于训练，也拒绝仅训练超长轨迹中剩余的一部分。

奖励使用官方任务评分。本地夹具的证据和路由惩罚不计入其中。组内优势使用总体标准差，reward_resolution=0.001、std_floor=0.01；因故障导致有效样本不足或奖励相同的组会跳过。采集失败的输出标记为 FAILED，并不会传给训练器。

configs/grpo/a800_tau2_pilot.json 指定 BF16 LoRA、dropout 0、学习率 5e-6、micro-batch 1、累积 4、1 个 epoch，每轮最多更新 8 次优化器。目标函数为仓库现有的 token 平均 GRPO 家族裁剪目标，clip_low=0.2、clip_high=0.28、kl_beta=0。Adam 动量跨轮延续，并核对 adapter 与设置身份；学习率调度在每个有界轮次内重新开始。可选的 KL 项以采样策略作为参考。

循环在发布前检查首次更新的旧策略 KL 绝对值和裁剪比例，两项上限均为 0.05。这用于拦截明显不匹配。循环保存更新、冻结与重载验收结果，合并新 adapter，要求产生新的 policy_version，再开始下一轮采样。同一张 GPU 交替执行采样与学习。

configs/grpo/a800_tau2_loop_16k.json 选择 configs/grpo/a800_tau2_pilot_16k.json、configs/grpo/tau2_retail_pilot_16k.json、configs/grpo/tau2_retail_validation_16k.json 和 configs/inference/a800_grpo_1gpu_16k.json。它们将采样与学习的上下文统一为 16384，保留任务选择和奖励协议，并继续使用同一份 30 CNY 账本。

有界重试配置使用 configs/grpo/a800_tau2_loop_16k_retry.json、configs/grpo/tau2_retail_pilot_16k_retry.json 和 configs/grpo/tau2_retail_validation_16k_retry.json：串行采集、max_attempts=3、retry_delay_seconds=10。它从已验收的 SFT 基线开始。

## 启动与恢复

在 SFT 完成及评测检查通过后，从仓库根目录运行。新实验使用新的循环根目录。A800 配置执行 2 轮更新，并在更新前后对预留的 15 个验证任务做配对评测。这些 API 请求共用 30 CNY 预算。模型质量通过官方任务结果衡量，同时记录训练 loss。

~~~bash
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/run_grpo_loop.py --config configs/grpo/a800_tau2_loop_16k_retry.json --initial-export runs/export/router-sft-full-no-test-overlap-v1 --output runs/grpo/a800-tau2-retry-pilot-v1
~~~

循环记录固定输入文件的哈希、每次尝试的日志、采集摘要、参数更新、导出及 state.json。发生已处理的失败后重跑同一命令，会保留已完成轮次并创建新的尝试目录。现有 GPU 进程、同时运行的循环或预算写入者会阻止启动。改变配置或策略身份需要声明新的实验。GPU 失败、预算耗尽或发布失败时，当前策略仍指向最后一次已提交的策略。

## 配对验证与离线回放

从项目根目录生成计划。此命令检查验证集成员，写入新目录，全程不创建模型客户端。再次运行时更换输出路径。

~~~powershell
uv run --no-sync python -m pa_rl.runtime.tau2_repeat --config configs/grpo/tau2_retail_validation_deepseek.json --output results/evaluation/pro6000-repeat-plan-20261211-v1
uv run --no-sync pytest -q tests/test_tau2_repeat.py tests/test_tau2_collection.py tests/test_grpo_training.py
~~~

种子从 101 到 105，每换一个种子就交换策略先后顺序。每个种子下，每版策略都运行全部 15 个预留任务各一次。计划从配置读取数据划分和题目数，使用预定种子序列覆盖配置中的单个种子。离线核验时，加上 `--replay` 指向已完成的运行目录，并指定新的输出目录。回放检查题目和种子身份、策略版本、清单条件、轨迹哈希与计数，再从原始记录生成 `comparison.json` 和分种子的 `diagnostics.json`。使用脚本回调时，配置需标记 `scripted_acceptance_only`。采集失败或缺少某组评测时停止回放，组内无效尝试单列。只有两版策略都完成 5 次有效尝试的题目才计入共同的可靠性分母。

付费执行需要另选运行模式。在独立环境中启用 `--execute`，用 `--sft-router` 和 `--grpo-router` 分别指定不同的冻结策略配置。两套服务都需要在线。执行前在运行配置中设置共享账本路径和已授权的累计上限。两版使用相同的用户、裁判、采样设置与工具环境。目标实验采用温度 1、top-p 1、上下文 16384、回复上限 512，关闭思考。单列尚未结算的 API 预留费用。供应商成本不含 GPU 费用。参数完全相同的重复调用和尝试写入次数用于筛选复盘案例，单凭计数无法认定越权。

覆盖率消融使用[训练配置](../../../../configs/grpo/pro6000_tau2_full_pass.json)，对照组只把 `cover_all_turns` 设为 `false`。固定起始导出模型、冻结采样文件和优化器状态。设为 `true` 时，单个 epoch 最多更新 8 次，全部微批次均匀分配到各次更新。对照训练结果的 `coverage`、逐步指标和验证集表现。判断目标函数本身的影响前，需补充 token 数或计算量匹配的对照。

只学成功轨迹的对照使用同一配置的副本，将 `objective` 设为 `success_sft`，`kl_beta` 设为 `0`，`cover_all_turns` 设为 `true`。训练器检查整份冻结的训练输入，再选出二元奖励为 1 的轨迹。训练只对掩码指定的动作计算交叉熵，不使用优势加权和裁剪。运行清单同时记录输入规模和筛选后的 `selected_successes`、`selected_turns`、`selected_tokens`。覆盖率以筛选后的子集为分母。默认的 `grpo` 目标保留已有的优化器状态约定。对照组从新的优化器状态开始。

用 `first_difference` 查看每个有效配对的提示与回答 token ID 首次不一致的位置。`first_difference_in_outcome_flips` 只统计结果相反的配对。缺少提示 ID 的记录标记为 `unavailable`。种子相同也可能得到不同的模拟用户消息。报告表现时仍保留全部有效配对。

在训练采集器上设置 `--extra-per-failure 2`，每题最多追加 2 次。初始组完成后，只有全部尝试有效且奖励全为零的题才追加一次。遇到成功、无效尝试或达到上限就停止该组。使用最终组内的全部有效尝试重新计算优势。各轮使用相同的追加上限以固定种子步长。加上 `--extend-from` 可复用配置、策略版本相同且全部有效的完整初始训练采样。调用前检查输入哈希、种子和题目归属。扩展摘要同时计入复用和新采样，供应商费用单列本次增量，`resampling` 字段分别报告样本数。该成功比例受采样规则影响。

在重复验证配置中将 `share_opening` 设为 `true` 来诊断共享开场。第一份策略按题目与种子保存第一条模拟用户回复。第二份策略只在模拟器模型、消息和工具定义相同时复用副本。后续回复继续实时生成。有效配对的首次提示 token 不同或缺失时，比较程序会报错。省略该选项则继续使用独立模拟。首份策略承担共享调用的费用，比较成本时应扣除共享部分的影响。

## 验收命令

~~~bash
runtime/tau2/.venv/bin/python tools/verify_docs.py
PA_RL_TAU2_SOURCE=data/environments/tau2-execution-v1 runtime/tau2/.venv/bin/python -m pytest -q tests/test_tau2_official.py tests/test_tau2_collection.py tests/test_api_budget.py tests/test_grpo_loop.py
uv run --frozen --extra sft --extra llm pytest -q tests/test_grpo_training.py
~~~

Windows 使用 runtime/tau2/.venv/Scripts/python.exe，并通过进程环境变量设置 PA_RL_TAU2_SOURCE。官方工具验收使用公开训练任务和明确标记为脚本的 actor/user/judge 回调。代理接口验收单独测试用户生成和受控评分判断。完整模型的 GPU 运行见 [RESULTS.md](../../../../docs/RESULTS.md)。
