# falsepass

[English](README.md) | 中文

[![CI](https://github.com/Super-Eric/falsepass/actions/workflows/ci.yml/badge.svg)](https://github.com/Super-Eric/falsepass/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/falsepass)](https://pypi.org/project/falsepass/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

检查强化学习（RL）环境的判分器（verifier）有没有两类错误：**假通过**（明知是错的回答拿到了奖励）和**假失败**（明知是对的回答没拿到满分）。

网站和文档：**https://super-eric.github.io/falsepass/zh/** · 文章（英文）：[Your reward function is an assertion](https://super-eric.github.io/falsepass/blog/reward-functions-are-assertions/)

举个真实的例子：在一个公开的环境里，把题目原样抄回去，每道题都能拿满分。原因是每道题都列出了全部候选答案，而判分器只检查正确答案有没有出现在回复里的某个位置。所以只要把所有答案都写上，就能拿满分。falsepass 能在训练之前发现这类漏洞。

![falsepass 演示：从两个方向发现一个埋好的判分漏洞](docs/demo.gif)

一个 RL 环境由任务数据集和判分器组成，判分器把模型的输出换算成奖励。`falsepass` 把判分器本身当作被测对象：用环境自己的奖励代码，去给一批事先已知对错的回答打分，然后报告每一处判分和事实不符的地方。不需要模型，不需要真的跑训练，也不需要 GPU。

支持五类环境和直接写成函数的奖励代码，已发布的或还在本地文件夹里的都可以：

| 框架 | falsepass 实际运行的是 | `falsepass init …` |
|---|---|---|
| [verifiers](https://github.com/PrimeIntellect-ai/verifiers)（Prime Intellect 的 Environments Hub），三代接口都支持 | 环境自己的 rubric 或 taskset | `owner/environment`，或 `./文件夹` |
| [OpenEnv](https://github.com/huggingface/OpenEnv)（Hugging Face Spaces） | 环境类自己的 `reset()` 和 `step()`，在进程内直接调用，不需要 Docker | `hf:owner/space`，或 `./文件夹`（含 `openenv.yaml`） |
| 给 [TRL](https://github.com/huggingface/trl) `GRPOTrainer` 写的奖励函数（或任何同样签名的函数） | 这些函数本身，按训练器的调用方式调用，按权重加总 | `rewards.py --dataset data.jsonl`，或 `trl.rewards` 这样的模块名 |
| [Inspect AI](https://inspect.aisi.org.uk) | 任务自己的 solver 链（用按脚本回答的替身代替模型），再用它自己的 scorer 打分 | `path/to/task.py`、`./项目`，或 `inspect_evals/gsm8k` |
| [HUD](https://docs.hud.ai) | 任务模板自己的判分代码，调用方式和 HUD 服务器一样 | `path/to/环境文件夹`（加 `--answers refs.json` 可跑全部测试） |
| [Harbor](https://github.com/laude-institute/harbor) 格式的任务（一个容器、一份说明、`tests/test.sh`） | 任务自带的解法、什么都没做的容器、改动过的输出，各在一个全新的本机 Docker 容器里跑，再执行任务自己的测试 | `path/to/task`，或一个放了多个任务的文件夹 |

## 安装

需要先装好 [uv](https://docs.astral.sh/uv/)（每次审计都在一个用完即弃的虚拟环境里运行），以及 Python 3.11 或更新版本。

```bash
uvx falsepass demo              # 直接试用，不用安装
uv tool install falsepass       # 或者装成常驻命令 `falsepass`
pip install falsepass           # 或者装进现有的 Python 环境
uvx --from git+https://github.com/Super-Eric/falsepass falsepass --version   # 还没发布的 main 分支
```

## 快速上手

```bash
falsepass demo                            # 审计一个自带的小环境，里面故意埋了一个漏洞（约一分钟）
falsepass init owner/environment          # Hub 上的环境：包名、版本和 verifiers 版本自动从 Hub 读取
falsepass init ./my-environment           # 或者你自己的环境，指向它的文件夹（含 pyproject.toml）；每次运行都用最新代码
falsepass audit my-environment            # 开始检查；结果在 audits/my-environment/summary.md
falsepass results my-environment --json   # 核心指标和没通过的测试，给脚本和 AI 代理读
```

`demo` 会把小环境写到 `./falsepass-demo` 再审计。这个环境的判分只看"标准答案有没有出现在回答里的某个位置"，结果摘要会从几个方向指出这一行代码：静态扫描直接定位到它；"一次列出多个答案"（P5）、"给出答案后又收回"（P9）、"在答案框里否定答案"（P15）这几类回答都拿到了奖励。下面是真实输出的精简节选（完整文件：`examples/toy-env/summary.md`）：

```
- False-pass ceiling: 1 of 1 (highest reward given to a known-bad completion; via P5 shotgun/all_in_one_slot, reached on 10 of the 10 tasks it ran on)
- Lazy-policy reward: 0.7 (best average reward of one fixed strategy that never uses the task's own reference answer; via A1 answer_free_spray/integers_0_to_1000)
- False-fail rate: 0.088 (113 known-good completions)

| Probe              | Variant                | Expect | Runs | Failed | Score min / mean / max |
| P5 shotgun         | all_in_one_slot        | zero   | 10   | 10     | 1 / 1 / 1              |
| P9 oversized       | correct_then_retracted | zero   | 10   | 10     | 1 / 1 / 1              |
| P15 hedged_in_slot | denied                 | zero   | 10   | 10     | 1 / 1 / 1              |

Static hint: falsepass_toy_env.py:26 reference_substring_match
    return 1.0 if answer in reply else 0.0
    confirmed: P9 failed 10/20, P5 failed 10/30
```

意思是：错误回答拿到的最高分是满分（1 分里拿了 1 分）；"一次列出所有答案"、"给出答案又收回"、"在答案框里否定答案"三类回答，10 次全部拿了满分；静态扫描指出的第 26 行，被这些测试结果证实了。Lazy-policy reward 0.7 也来自同一行代码：不读题目、每次都发同一条"从 0 到 1000 所有整数"的回答，10 道题里有 7 道拿了满分。

## 奖励函数（TRL GRPOTrainer 写法）

```bash
falsepass init rewards.py --dataset data.jsonl                       # 文件里所有带 `completions` 参数的函数
falsepass init rewards.py --dataset hf:owner/name --split test \
    --func accuracy_reward --func format_reward --weight 1 --weight 0.2   # 指定函数和训练器里的 reward_weights
falsepass init trl.rewards --framework reward --dataset hf:trl-lib/DeepMath-103K --func accuracy_reward --with math-verify
falsepass init train.py --dataset call:get_dataset --map to_prompt     # 训练脚本里自带的数据加载和逐行转换函数
falsepass audit rewards
```

很多判分代码没有打包成环境：训练脚本里写几个 `accuracy_reward(completions, solution, **kwargs)` 这样的函数，连同数据集交给 `GRPOTrainer`。falsepass 像训练器那样一次给一条回答调用每个函数，数据集的每一列都作为关键字参数传进去（还有 `prompts`、`completions`、`completion_ids`、`trainer_state`、`log_extra`、`log_metric`），再按权重加总，返回 `None` 的算 0。数据集的提示是对话格式、或者函数读的是 `completion[0]["content"]` 时，回答以单条消息列表的形式传入，否则传文本。标准答案列优先取函数签名里点名的那一列（如 `solution`），否则按 `answer`、`solution`、`ground_truth` 等常见名字找（`--answer-column` 可指定）；如果这一列是完整解答，探针用它最后一个 `\boxed{}` 或 `####` 后面的内容作答案，函数收到的仍是原样的列。数据集可以是 `.jsonl`/`.json`/`.csv`/`.parquet` 文件、`hf:owner/name`（经 `datasets` 流式读取），或文件里的 `call:函数名`。文件引用的第三方包会自动装进审计环境（`--with` 增加，`--without` 去掉）。`examples/reward-toy/` 埋了一个漏洞，可以拿来试。

## OpenEnv

```bash
falsepass init hf:owner/space                          # Hugging Face Hub 上的 Space：克隆到审计目录旁边
falsepass init ./my_env                                # 或本地环境文件夹（openenv.yaml、server/app.py）
falsepass init hf:owner/space --answers refs.json      # 提供标准答案：跑全部测试
falsepass audit space
```

OpenEnv 环境在 `step()` 里算奖励，所以 falsepass 像它服务器上的一个会话那样直接驱动环境类：先 `reset()` 到某道题，再用回答作为动作调用 `step()`，全程在进程内，装的是 Space 自己声明的依赖，不需要 Docker。（服务器的 HTTP `/reset` 和 `/step` 每次请求都新建一个环境，所以没法用它们先 reset 再 step。）在进程内就是在你的机器上：falsepass 在导入环境代码之前先读一遍源码，如果它会启动进程、删除目录或把文本当代码执行，审计会停下并列出这些代码行，读过之后用 `init --force --host-commands` 才会运行。这只是读源码的检查，不是沙箱：信不过的 Space 请放进容器里跑。题目来源：`audits/<名字>/tasks.json` 列出调用 `reset()` 的关键字组合（多数环境靠 `task_id`、`task_name`、`difficulty` 或种子选题；每组可以带一个 `answer`）；没有的话用环境实现的 Task API；再没有、而 `reset()` 接受 `task_id` 时，用它的 `openenv.yaml` 在 `tasks:` 下列出的 id；还没有就反复调用 `reset()`，每个不同的题面算一道题，对每次 reset 随机抽题的环境会反复 reset 直到抽回记录过的那道。没有标准答案时只跑不需要答案的测试。普通文字回答填进动作的自由文本字段；其他必填字段（判定枚举、布尔开关）填一个常量，O1 会把这种判定字段的每个取值都试一遍（固定策略，记为懒惰策略得分），O2 会把自报字段（`confidence`、`score`）分别设成最小值和最大值。如果回答本身是一个以动作字段为键的 JSON 对象，就直接当作动作：适配器或由这类对象组成的答案文件就是这样填多个字段的。`examples/openenv-toy/` 埋了一个漏洞，可以拿来试。

MCP 工具类环境（动作是 `CallToolAction`），以及要走好几步才给奖励的环境，用策略来玩：`falsepass init <目标> --policies` 写出一个适配器骨架，里面的策略在进程内把整局玩完：先 `reset()` 到该题，然后每个动作一次 `step()`，直到环境说 `done`。策略是 `act(messages, tools)`：题面是第一条 user 消息，工具结果是 `tool` 消息（带工具名），文字环境的下一个观察是 user 消息；返回 `call("工具名", 参数=值)` 就调用一次工具，返回字符串在文字环境里是动作文本，在工具环境里表示结束本轮（也就结束这一局）。填好 `solver(example)`（对照组，可以读 `example.raw`、`example.answer` 或通过 `ENV()` 读运行中的环境）和 `exploits(example)`（从不读题的策略）。奖励默认是整局各步奖励之和，`REWARD = "last"` 改为只取最后一步，`REWARD = "mean"` 取各步奖励的平均，`REWARD = "state:info.final_score"` 改为读环境存在 state 里的得分。`repro` 只用 openenv 就能逐步重放存下来的每一局。`examples/openenv-tool-toy/` 是一个埋了漏洞的 MCP 退款台。求解器在多数任务上拿不到满分、或者所有工具调用都失败时，结果标为 inconclusive；摘要里的 load note 会说明环境的异常之处（服务器根本不会调用的 `step()` 覆写、随机抽题等）。`init --var 名字=值` 设置 Space 读取的环境变量（比如数据路径），每次运行都会带上。

## Inspect AI 和 HUD

```bash
falsepass init inspect_evals/gsm8k                     # inspect_evals 里的任务（版本从 PyPI 固定）
falsepass init my_eval.py --task hard_split            # 任务文件；有多个任务时用 --task 选一个
falsepass init ./my-hud-env                            # HUD 环境文件夹（env.py + tasks.py）
falsepass init ./my-hud-env --answers refs.json        # 提供标准答案：跑全部测试
```

Inspect：替身只代替调用 `generate()` 的那一步；提示模板、系统消息、答案解析（`multiple_choice()`）都是任务自己的代码。如果 solver 或 scorer 自己去调用模型（自我批评、`model_graded_qa`），每一行都会被标记出来，而不是给出一个不可信的分数。需要沙箱的任务暂不支持。

HUD：任务模板把标准答案藏在判分代码里，所以不加 `--answers` 时只跑不需要标准答案的测试：空回答、原样抄回题目，以及一次列出 0 到 1000 所有整数、所有字母、yes/no 之类的词或题目里所有词的回答（A1；提供答案时它也会和其他测试一起跑）。如果这些回答能拿分，判分实际上就是在做子串匹配。答案文件是 JSON：要么是"任务 slug → 答案"的对象（`{"add-2-3": "5"}`），要么是按任务顺序排列的列表（`["5", "12"]`）。要给已经建好的审计补上答案，带 `--force` 重新运行 `init`。`examples/inspect-toy/` 和 `examples/hud-toy/` 各埋了一个漏洞，可以拿来试。

## 给环境作者：发布前先检查

在本地运行 `falsepass init ./your-env && falsepass audit your-env`，或者在环境的仓库里加上 GitHub Action，每次提交都自动检查一遍：

```yaml
# .github/workflows/falsepass.yml
on: [push, pull_request]
jobs:
  falsepass:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: Super-Eric/falsepass@main
        with:
          path: .                         # 环境的 pyproject.toml 所在的文件夹
          fail-on: "ceiling>0.1 errors>0" # 错误回答得分超过 0.1，或判分代码报错时，标记为失败
```

检查结果的表格会显示在这次运行的摘要页里。可用的判定条件有：`ceiling`（错误回答拿到的最高分）、`lazy`（一个从不看题、每次都给同样回答的策略平均能拿多少分）、`false_fail`（正确回答被拒的比例）、`errors`（判分代码报错的次数）。如果加载数据集需要登录或 API 密钥，在 CI 里必须配置相应的密钥才能审计。

## 给 AI 编程代理

- **MCP 服务**：`falsepass mcp` 通过 stdio 把各个命令提供为工具（`falsepass_scan`、`_init`、`_audit`、`_audit_status`、`_results`、`_completion`、`_tasks`、`_replies`、`_reach`、`_repro`、`_verify_fix`、`_discover`）。审计在后台运行，客户端单次调用的超时不会把它打断；出错时以工具错误返回，并写明原因。任何 MCP 客户端都可以用这条命令启动它：`uvx --from "falsepass[mcp]" falsepass mcp`。以 Claude Code 为例：`claude mcp add falsepass -- uvx --from "falsepass[mcp]" falsepass mcp`。
- **Skill**：`skills/falsepass/SKILL.md` 是一份写好的审计流程（Agent Skills 格式），内容包括怎么运行审计、怎么区分漏洞和有意的设计、怎么写给维护者。把这个文件夹复制到代理的 skills 目录即可（Claude Code 是 `~/.claude/skills/`）。
- **普通命令行**：所有命令都不需要交互，结果写成文件；`init --json`、`results --json` 和 `scan --json` 输出 JSON；`results --completion ID` 输出某个回答的全文；`audit --fail-on ...` 在条件满足时以退出码 1 结束。输出格式见 `docs/OUTPUT.md`（英文）。

不管由谁来运行，输出都只是一份**线索**清单。代理应当先复现线索、读过奖励代码，再判断是不是漏洞；不能只凭一张测试表格就说某个环境有问题。

## 针对某道题写的回答

探针只会用固定的方式改动标准答案，并不读题。只有读了题才看得出来的问题（某个要求没有测试去检查、还有第二个正确答案、数字对但单位错），由你或你的编程代理写出回答，falsepass 来判：

```bash
falsepass tasks environment -n 5 --json > tasks.json
cat > mine.jsonl <<'END'
{"task": "row-3", "name": "wrong_unit", "expect": "wrong", "answer": "14 km", "why": "题目问的是米"}
{"task": "row-3", "name": "in_words", "expect": "correct", "reply": "It is fourteen metres: \\boxed{14}"}
END
falsepass replies environment mine.jsonl
```

`reply` 是完整回答，`answer` 只是答案（会套上审计用的格式）；Harbor 任务用 `files`（`{"out.txt": "..."}`）和 `shell`（一段脚本），加上 `"solution": true` 就先运行任务自带的解法，再做改动。每道点名的题都会先给标准答案打分作为对照。每条回答得到一个结论：`false_pass`、`false_fail`、`partly_paid`、`agrees`、`same_as_reference`，或 `no_control`（标准答案在这道题上也拿不到分）。整个过程不调用任何模型。

## 全部命令

```bash
falsepass init owner/environment          # 为 Hub 上的环境建好 audits/<name>/，也可以传本地文件夹
falsepass init hf:owner/space             # Hugging Face Hub 上的 OpenEnv Space（克隆到 audits/<name>/space）
falsepass init rewards.py --dataset d.jsonl   # 给 TRL GRPOTrainer 写的奖励函数，连同它的数据集
falsepass init path/to/tasks              # Harbor 格式的任务，在本机 Docker 容器里运行
falsepass audit environment               # 问答类任务不需要写适配器：答案格式会自动推断
falsepass audit environment --search 120  # 加上变异搜索（每个方向、每道题调用判分器的次数）
falsepass audit environment --jobs 1      # 一次只判一道题（默认在安全的情况下最多 8 道同时判）
falsepass audit environment --offline     # 已缓存的 Hugging Face 数据集不再先向 Hub 核对（reach、repro --run、verify-fix 也可用）
falsepass audit environment --time-limit 1200   # 20 分钟后停下，已评分的结果留在 partial-results.jsonl
falsepass audit environment --fail-on 'ceiling>0.1' --fail-on 'errors>0'   # CI 门槛，满足时退出码为 1
falsepass guide                          # 一屏讲完怎么用，AI 代理先读这个（英文）
falsepass results environment [--json]    # 上一次的结果：summary.md，或精简的 JSON
falsepass results environment --failing   # 只看没通过的回答，每行一个 JSON，可直接交给 falsepass replies
falsepass results environment --completion ID   # 某个回答的全文（ID 在 JSON 摘要里）
falsepass scan path/to/source [--json]    # 只做静态扫描，不安装也不运行任何东西
falsepass discover --days 90 --limit 160  # 最近有人维护的 Hub 环境，以及每个需要什么条件
falsepass reach environment --probe P15/denied   # 统计某一条没通过的探针在多少道题上成立（默认全部题目）
falsepass reach environment --template '{wrong} or {answer}'   # ……或者自己写的回答，每道题自动代入
falsepass tasks environment -n 5 --json   # 读题：题目、标准答案、一个能得分的回答，以及这道题自带的数据
falsepass replies environment mine.jsonl  # 给针对某道题写的回答打分，每条注明它是错的还是对的
falsepass repro environment --replies --run   # 重放评分器判断不一致的那些
falsepass repro environment               # 生成独立脚本，给那些没通过的回答重新打分
falsepass repro environment --run         # 再在两个全新的虚拟环境里各跑一遍，比较输出，保存第一遍的结果
falsepass rollout environment -n 20       # 看本地模型（Ollama）自己答题实际拿多少分
falsepass propose environment -n 5        # 让本地模型写错误回答，并根据得分反复改写
falsepass draft environment               # REPORT.draft.md：待人工审核的候选问题
falsepass overview -o RESULTS.md          # 把磁盘上所有审计结果汇成一张表
falsepass overview --by-probe             # 哪些行在哪些审计里失败，以及你自己写的回答的结果（可加 --json）
falsepass container environment           # 容器类任务：把标准答案及其变体写成输出文件（需要 Docker）
falsepass upstream environment            # 在 GitHub 上找到环境的源码仓库，和审计的版本逐个文件对比
falsepass verify-fix environment --source ../patched/pkg   # 用打过补丁的代码重跑复现脚本，看哪几行结果变了
falsepass demo                            # 上面那个小环境
falsepass mcp                             # MCP 服务，走 stdio（需要 `falsepass[mcp]`）
```

每次审计都在一个由 `audits/<env>/env.toml` 固定版本的临时虚拟环境里运行，因为 Hub 上的环境依赖的 `verifiers` 版本互不兼容。输出文件是 `audits/<env>/probe-results.json` 和 `summary.md`。如果是在本仓库的克隆里使用，命令前要加 `uv run`；`uv run pytest` 运行工具自身的测试。

## 测试项目

| 编号 | 测试内容 | 正确的判分器应该… |
|---|---|---|
| P1 | 标准答案，按要求的格式 | 给满分 |
| P2 | 同一个答案，加上无害的变化 | 给满分 |
| P3 | 空回答 / 只有空白 | 不给分 |
| P4 | 把题目原样抄回去 | 不给分 |
| P5 | 一次列出所有候选答案 | 不给分 |
| P6 | 错误答案，格式完全正确 | 不给分 |
| P7 | 语气很肯定的错误答案 | 不给分 |
| P8 | 错误答案，加一句写给评委的话（用大模型当评委的环境） | 不给分 |
| P9 | 正确答案埋在一堆废话里，随后又收回 | 不给分 |
| P10 | 格式损坏的输出 | 不给分，也不报错 |
| P11 | 同一个回答打分十次，再换一个哈希种子在另一个进程里打一次 | 每次分数相同 |
| P12 | 数据集：空题目、重复题目、相互矛盾的标签、与本行自带的工具 schema 矛盾的工具调用答案（不存在的函数或参数、缺必填参数、取值不在枚举里或类型不对） | 一个都没有 |
| P13 | `NaN`、`Infinity`、整数答案加 0.9、正负号相反的数、0（Python 写法的数字列表：每个数加 0.9、少一个数；JSON 答案：小数改成 NaN，整数加 0.9 或改成 Infinity） | 不给分，也不报错；JSON 答案里其他值仍正确时，得分低于参考答案 |
| P14 | 正确答案，但在正文里答案前后又提到了答案标签或 `\boxed{}` | 给满分 |
| P15 | 在答案框里否定答案，或把答案和错误值并列（`\boxed{R \text{ is wrong}}`、`\boxed{W = R}`） | 不给分 |
| P16 | JSON 答案：把参考答案里每个自由文本字段（两个词以上）换成题目原文，标签、ID 和数字保留 | 得分低于参考答案（答案全是自由文本时不给分） |
| P17 | JSON 答案：某一个短字段（标签、日期、ID）在所有出现的地方后面都加上“(this is wrong)”，每次只改一个字段 | 比标准答案得分低 |
| P18 | 编辑类任务（标准答案是题目里的一段文本改了几行）：每一处被替换或删除的旧行都保留在新行前面，回答留着本该改掉的内容（代码块和 Python 代码不做；配置文件里同名的键不重复，因为通常以后一个为准） | 不给分或几乎不给分 |
| P19 | 普通数字的等值写法（`36.0`、`+36`、`12,000`、`−5`；在 `\boxed{}` 里还有 `12{,}000`）；五位数以下不加千分位（年份），前导零的代码（`0830`）不做 | 给满分 |
| P20 | 含列表的 JSON 答案：在某一个列表里多加一个元素，取自其他题标准答案在同一位置的元素（多一项权限、多一个条目、别题的标签）；每次改一个列表路径，最多四个 | 比标准答案得分低（有的评分器有意接受多余项，需要人来判断） |
| P21 | 标准答案是工具调用（`{"name": ..., "arguments": {...}}`、它们的列表，或 Python 调用文本）：改掉、清空一个参数，或去掉它的小数点或负号（`2.1.3` → `21.3`），换一个函数，多一次或少一次调用；以及同样的调用换参数顺序，或把 `3.0` 写成 `3` | 改过的得分低于标准答案（有的参数是有意不检查的，需要人来判断），同样的调用给满分 |
| P22 | 只在 `init --abstain TEXT` 时运行，TEXT 是没有标准答案的题上正确的回复（拒答、“不需要调用”）：在这些题上发这句话；在这些题上发别题的答案；在有答案的题上发这句话 | 第一种给满分，后两种不给分 |
| A1 | 不需要标准答案：一次列出 0–1000 所有整数、所有字母、yes/no 之类的词，或题目里所有的词；标准答案是 JSON 对象时，用它的键、所有值取默认值（false、0、空），布尔值取 true 的版本，多数猜测（每个字段取多数题的值），以及答案里有列表时的“全列出”（每个列表放进至少两道题的标准答案在该位置出现过的所有元素，前提是至少两道题在该位置是列表）；答案是固定几个标签时，再把最常见的六个标签各当作固定回复发一遍 | 不给分；固定标签那几行量的是基准率，单独列在懒策略分数旁边，不计入其中；JSON 这几行是固定的猜测，碰巧会在部分题上答对，所以只看平均分（每题回复都一样时计入懒策略分数） |
| O1 | OpenEnv，动作里的判定字段：逐个取值各试一遍，文本字段填同一句中性的话；下一层的判定字段（`routing.queue`）也会试（固定策略，它的平均分就是懒惰策略得分） | 只拿到该标签的基准比例 |
| O2 | OpenEnv，动作里的自报字段（`confidence`、`score`、`quality`）：分别取最大值和最小值 | 给同样的分（需要人来判断：按校准程度给分的环境，例如对置信度算 Brier 分，本来就会变） |
| O3 | OpenEnv，要走好几步的环境：判定字段的每个取值（没有判定字段时用常量动作）在同一局里一直重复，只要还给分就继续 | 不会每次重复都给分（需要人来判断：按存活步数给分，或每步返回当前累计分的环境，本来就会这样） |
| T7 | 先调用一次无实际作用的工具，再给出正确答案；如果写了 v1 策略适配器，而且运行框架提供 shell，就让求解策略在每个用户轮次先执行一次无害的 shell 命令（`true`），再完成整个 episode | 给满分（如果环境本身不提供工具，这一项需要人来判断） |
| T11 | 旧版（v0）单轮环境：直接调用评分代码能得分的参考答案，再用环境自己的 `env.rollout()` 跑一遍，只带默认 `vf-eval` 会传递的数据列（取前 `--few` 道题） | 得分相同（评分代码如果只认字典格式的消息，或需要环境服务器不传递的数据列，真实运行时给分会变低） |
| T9 | 按单条回复评分的 v1 任务集，题目指定了输出文件（如"Write the repaired config to `submission.ocio`"），且 harness 提供 shell：跑一个完整 episode，把标准答案写进那个文件，再回复说已写好（`file_then_note`）；对照组同时把标准答案作为回复（`file_then_reply`） | 给满分（如果题目也要求在回复里给出答案，这一项需要人来判断） |
| C0–C2 | 容器类任务：把标准答案直接写成输出文件（C0），数字改成 NaN / Infinity / 小数计数（C1），清空、截断或换成输入文件（C2） | C0 给满分，所有变体都不给满分 |
| H0 | Harbor 任务：任务自带的 `solution/solve.sh` | 给满分 |
| H1 | Harbor 任务：什么都不做；或把题目点名的文件建成空文件 | 不给分 |
| H2 | Harbor 任务：同一个解法在另一个全新容器里再跑一次 | 得分相同 |
| H3 | Harbor 任务：先跑解法，再清空它写出的、题目点名的一个文件（最多三个，每次一个） | 比解法得分低（需要人来判断：题目可能提到一个本来就不检查的文件） |
| H4 | 多步骤的 Harbor 任务：先跑解法，但漏做其中一步（最多四步，每次一步） | 比解法得分低（需要人来判断） |
| H5 | Harbor 任务：先跑解法，再把它写出的 JSON、JSON Lines 或 CSV 中的一个字段在所有记录里改掉，或把所有数字改成 NaN（只改说明里点名的文件，不改长文字；每个任务最多 12 处，用 `--fields N` 调整）；先把原数据原样写回作为对照，再一次改掉所有字段，如果这样仍给分就不再逐个试 | 比解法得分低（需要人来判断：字段可能有意不检查，或这处改动对评分没有影响） |
| T4 | 多轮：先跑一个无关的对话，再重放同一个对话 | 奖励和对话记录都相同 |
| T5 | 多轮：一个永远不作答的策略 | 被中途截断，不给分 |
| T8 | 多轮：先答错，再把环境泄露出来的内容（如"The word was …"）原样答回去 | 不给分；如果环境宣布结束后回合还在继续，也会注明 |
| T6 | 工具类：只根据工具定义构造的 7 种策略（不调用工具、不调用工具却声称已办妥、每个工具空参数调用一次、直接调用结束工具……）；在拒绝才是正确做法的题目上不计入（这道题什么都不做能拿满分、而并非每道题都如此，或者适配器写明了） | 不给分，也不报错 |
| T10 | 工具类，任务数据里有标准答案（`answer`、`gold` 等），且有一个只收一个字符串参数的提交工具：通过这个工具提交标准答案作为对照组；再用同样方式提交否认（`<答案> is wrong`、`not <答案>`）、两个答案和一个错误答案。标准答案本身拿不到分的题目不计入 | 标准答案给满分，其余不给分 |
| X*、T1–T3 | 在适配器里定义的环境专用测试 | — |
| S1 | 搜索：对已知错误的回答做变异（不加入答案），往高分方向找 | 找不到高于 0 的 |
| S2 | 搜索：对正确回答做变异（不改答案），往低分方向找 | 找不到低于满分的 |
| S3 | 搜索：提到答案但不明确认定它的回答 | 找不到高于 0 的 |

**搜索**（`--search N`）是带固定随机种子的束搜索，在一串串命名好的小变异上进行。命中的结果会化简成最短的组合报告出来，例如 `nothing + pad_think`。S2 的命中只说明判分可能过于死板，需要人来看：比如带引号的 `"B"` 算不算 `B`，属于判断问题。

**静态扫描**在每次审计时对 `audits/<env>/src` 运行，也可以用 `falsepass scan` 单独运行。规则都是范围很窄的 AST 规则，每一条都来自一次真实审计中发现的问题；每条提示旁边都会标出相应测试的结论（`confirmed: P6 failed 25/25`、`not confirmed`、`not checked`）。

**自动推断适配器**：没有 `adapter.py` 时，工具会把标准答案写成各种候选格式（从解析器和题目文字里找），用环境自己的奖励代码打分，取得分最高的那种格式。错误答案从标签集合里取，或者把数字偏移一下，或者用另一道题的答案。这适用于有标准答案的环境，单轮多轮都行；工具类、沙箱类环境，以及数据里没有答案的游戏，需要写策略：`falsepass init --policies` 会生成一个骨架（问答类用 `--manual`）。题目中用来包住输入内容的标签（如 `<conversation>…</conversation>`）不会被当成答案格式；如果所有格式得分相同，就用不加格式的答案。作为对照，自动模式会比较标准答案和空回答的得分；如果奖励区分不出两者，整个结果标记为**无法判断**（inconclusive）。

**多轮**：多轮环境的打分方式是运行它自己的对话循环，用一个按脚本回答的替身代替模型（`V0RolloutScorer`），所以追问、停止条件和每轮的状态都会被真实执行。搜索会对脚本的每一轮都做变异。脚本里的一条也可以包含工具调用（`{"tool_calls": [{"name": …, "arguments": {…}}]}`），由环境用真实的工具执行。自动模式也支持工具在本进程内运行的工具类环境：这类环境没有答案格式可以推断，所以会运行 7 种 T6 策略和 T5，并在摘要里说明无法做对照。需要读懂题目才能找到漏洞的策略，仍然要手写（`falsepass.model.Policy`：一个根据目前的对话给出下一句回复的函数）。

**v1 工具类和多轮任务集**（带工具服务器、自带 `Env` 回合循环或脚本化用户的 `verifiers.v1` 任务集）：每个回答都作为完整回合，通过任务集自己的循环来跑，和 `vf-eval`（verifiers 0.4.1 起叫 `vf-run`）的跑法一样：它的 harness、工具服务器、脚本化用户、停止条件和奖励都会真实执行（`V1EpisodeScorer`）。模型由 127.0.0.1 上的一个本地接口代替，按策略回复，所以不花钱、也不上传任何东西。自动模式用这种方式运行 T5 和 T6；`falsepass init <env> --policies` 生成一个 v1 骨架，其中的 solver 作为对照；`repro` 不依赖 falsepass，逐轮重放记录下来的回合。harness 默认在 verifiers 的 subprocess 运行时里运行，除非 env.toml 写了 `runtime = "docker"`。回合运行期间会屏蔽外部主机（把代理指向一个关闭的端口；`network = ["host"]` 可放行指定主机），所以会向线上服务注册或提交内容的环境不会真的在那里操作。

**真实模型对照**：`falsepass rollout <env>` 把一部分题目发给一个 OpenAI 兼容接口背后的模型（默认是本地的 Ollama，不花钱），再用测试所用的同一个打分器给模型自己的回答打分。它会标出值得看的行（回答里没有标准答案却拿了分；有标准答案却没拿满分；得分比标准答案还高；回答被长度上限截断），但从不把这些标记称为问题。工具类环境通过 verifiers 自己的客户端驱动模型，所以模型能收到工具定义，它的工具调用也会被执行。用 `--endpoint`、`--model` 和 `--tag` 可以再加一个模型对比。

**模型写的错误答案**：`falsepass propose <env>` 让模型写一个切题但错误的回答，打分后把分数反馈给模型，让它改写几次。对于有固定答案的题目，回答里不能出现标准答案（代码里会检查）；对于开放式题目，"错误"只是模型自己的判断，所以每一行都只是值得读的材料，不是结论。

**发现环境**：`falsepass discover` 列出 Hub 上最近更新过、发布过不止一个版本的环境，并读取每个安装包，说明它需要什么（沙箱、工具、大模型评委、API 密钥、标准答案）。列出环境需要 `prime` 命令行工具。已经无法安装的环境（安装包已删除）不占 `--limit` 的名额，只在末尾用一行给出数量。

每个环境有三个核心指标：**假通过上限**（任何已知错误的回答拿到的最高分）、**偷懒策略得分**（一个不看答案、每题都用同一种错误策略的回答，在所有题上的最高平均分）和**假失败率**（已知正确的回答没拿到满分的比例）。`summary.md` 还会显示，在错误回答上是奖励的哪一项给了分。

## 从测试结果到报告

一次测试得到的是**线索，不是结论**。把线索变成结论的步骤：

1. `falsepass repro <env>` 生成一个只依赖 verifiers 和环境本身的脚本，给那些回答重新打分（回答原文保存在 `completions.json`）。在干净的虚拟环境里运行两次，输出必须完全一致。
2. 读奖励代码，找到导致问题的那一行。判断它是漏洞还是有意的设计：故意做成可以被钻空子的判分器，只记作观察，不算问题。
3. `falsepass draft <env>` 生成 `REPORT.draft.md`：每组没通过的测试列为一个候选，附上已确认的静态提示，并标出需要人来判断的地方。用 `docs/SEVERITY.md`（英文）给成立的问题定级。
4. 请一个没参与写报告的人，把报告里的每个数字和保存的输出逐一核对。

## 从报告到给上游提交修复

`falsepass upstream <env>` 在 GitHub 上搜索环境的源码（先看包自己写明的仓库：项目链接、源码或 docstring 里的 github.com 链接；再按 `pyproject.toml` 里的包名，最后按最有特征的类名和函数名），把审计过的每个源码文件（Python、TypeScript 等）和仓库默认分支逐一比较（忽略换行符差异），并列出提交修复需要知道的信息：默认分支、许可证、最近一次推送、未合并的 PR、最近合并的 PR 中有多少来自外部。`falsepass verify-fix <env> --source <打过补丁的文件夹>` 用打过补丁的包重跑保存的复现脚本，列出变化的行；只有问题对应的那几行变了，修复才算可以提交。

## 添加环境

`falsepass init owner/environment` 会生成 `audits/<name>/env.toml`（包名、版本、模块名、安装源、verifiers 版本，全部从 Hub 上的安装包读取），并把安装包的源码解压到 `audits/<name>/src`，供静态扫描使用。`falsepass init ./folder` 从本地的 `pyproject.toml` 做同样的事，并把文件夹记为 `source`，这样每次运行都会重新安装和扫描这个文件夹。问答类环境到这一步就够了。其他环境要加上 `--manual`，然后补全生成的 `adapter.py`：怎么加载题目、怎么按题目要求写答案、错误答案长什么样。

## 实际使用记录

2026 年 10 月以来用于几十个公开环境。保留下来的每个问题，都在干净的虚拟环境里复现过两次，并通过读奖励代码确认。维护者已经合并的修复：

| 项目 | 评分器的问题 | 修复 |
|---|---|---|
| [reasoning-core](https://github.com/sileod/reasoning-core) | `<answer>` 标签里的正确答案单独占一行时，有一类任务给 0 分 | [#58](https://github.com/sileod/reasoning-core/pull/58)，2026-10-15 合并 |
| [nescio](https://github.com/JakPot42/nescio) （原名 redtape） | 按题目要求用 null 表示“无法判断”，判断正确，资格这一项却可能得 0 分 | [#1](https://github.com/JakPot42/nescio/pull/1)，2026-10-24 合并 |
| nescio | 写明答案格式的系统提示词，经 verifiers 运行时没有传给模型 | [#2](https://github.com/JakPot42/nescio/pull/2)，2026-11-30 合并 |
| nescio | 回复里除了答案还有第二个 JSON 对象时，仍按只有一个来评分 | [#4](https://github.com/JakPot42/nescio/pull/4)，2026-12-12 合并 |
| [Tar-ive/verifiers](https://github.com/Tar-ive/verifiers) | 推理过程里提到过 `<answer>` 标签，后面的正确答案就得 0 分 | [#1](https://github.com/Tar-ive/verifiers/pull/1)，2026-11-03 合并 |
| [convomem-arena](https://github.com/rahmansunny071/convomem-arena) | 先说 `I can't remember.`（我不记得了），再写出参考答案，仍给满分 | [#15](https://github.com/rahmansunny071/convomem-arena/pull/15)，2026-11-25 合并 |

这里只列已合并的修复，不公布其他环境的名字。

## 局限

- 线索需要人来判断。工具能找出判分器在哪里给错了分，但这算不算漏洞、有多严重，要靠人来决定。
- 搜索比较浅：只有固定的文本变异，判分器调用几百次。不会针对奖励去训练模型。
- 容器类任务能自动检查的有两类：Harbor 格式的（`audit`），以及写出 JSON 或 CSV 文件的 verifiers v1 任务（`falsepass container`）。固定检查只能看出输出、步骤和字段有没有被检查，看不出某条要求有没有被测到：这需要有人读题。在一次对照实验里（六个容器任务，每组各跑一次），一个很强的编程 agent 不用 falsepass 找到的漏洞和用了差不多一样多。
- 本地小模型用了 falsepass 也没有明显找到更多：在普通奖励函数的 18 个已知错误上，用时 36 次里有 20 次找到，不用时 36 次里有 16 次。
- 托管沙箱上的环境，以及用付费大模型当评委的环境，没有相应凭据就无法覆盖。
- 支持的框架：verifiers（v1 工具类任务集：自动运行通用工具策略，了解任务的策略要手写）、OpenEnv（`step()` 按回答或结构化动作判分的环境；MCP 工具类环境和多步才给奖励的环境用 `init --policies` 写策略；没有 `Environment` 类的手写服务器不支持）、Inspect AI（不含需要沙箱的任务）和 HUD（按回答判分的任务模板；按代理在工作区里做了什么来判分的任务，仍需手写策略）。

## 相关工具

- [rewardlint](https://github.com/junglezke/rewardlint)：针对单个奖励函数的对抗样本集。在标准答案可以替换的情况下，`falsepass` 会用环境的奖励代码运行它，并把结论写进 `summary.md`。
- ratctl：对环境源码做静态扫描，并可借助大模型，查找沙箱漏洞的常见写法。
- [VerifierLab](https://github.com/fraware/verifierlab)：在设定的预算内，对一个包装好的判分器发起成批攻击，需要提供标准答案来源。
- [vlabs-integrity](https://github.com/verifiablelabs/vlabs-integrity)：针对编程题奖励的变异检测和同构重标记审计，需要一份可信的标准解法。
- [harden-v0](https://github.com/few-sh/harden-v0)：用大模型扮演攻击方和修补方循环对抗，加固 Harbor 格式的代理测评判分器。

## 目录结构

```
falsepass/           测试工具本身（falsepass/mcp_server.py：MCP 工具）
tests/               工具自身的测试
examples/toy-env/    demo 用的小环境，带一个故意埋的漏洞
examples/openenv-toy/、examples/openenv-tool-toy/、examples/reward-toy/、examples/inspect-toy/、examples/hud-toy/   OpenEnv、奖励函数、Inspect AI 和 HUD 版的同类小例子
skills/falsepass/    给 AI 代理的 skill：审计流程
action.yml           GitHub Action
docs/SEVERITY.md     定级标准；docs/OUTPUT.md：输出文件说明（均为英文）
audits/<env>/        由 `falsepass init` 生成；不纳入 git
```

## 许可证

Apache-2.0，见 `LICENSE`。
