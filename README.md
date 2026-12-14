# 第二篇｜给 27B 三次回测机会，它会怎么改一条跑输的因子？

[总集篇：从写公式到自主优化因子](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md) · [第一篇：写对公式](https://github.com/Hansa-One/pytrio-alpha101-sft#readme) · **第二篇：根据回测修改** · [第三篇：判断是否换式](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/PART_3_REVISION_TRAIN.md)

做因子研究，有一种活儿特别适合交给 AI。

你想到「放量的股票会不会更强」，写好公式，跑了一遍。没跑赢。你把一天改成五天，又跑一遍。还是没跑赢。光标停在那个 `5` 上，你开始认真考虑要不要改成 `10`。

要是把回测工具交给 27B，它能不能想出点换数字以外的办法？

**我们给它三次机会。结果有一回，它用到第二次就交卷了。**

2023 年 9 月，模型自己提出按放量幅度选股。它交给回测工具的第一条消息是：

```json
{"action":"evaluate","expression":"rank(volume/delay(volume,1)-1)"}
```

工具给这条公式编号 `E1`，返回净超额 **−2.08 个百分点**，即选出的五只股票扣费后跑输了同池等权基准。下一轮，种子 101 的模型写道：

```json
{"action":"evaluate","expression":"rank(delay(close,1)/close-1)*rank(volume/delay(volume,1)-1)"}
```

把乘号右边遮住，左边算的是昨天收盘价除以今天收盘价再减一。今天跌得越多，这一项的排名越靠前。再把右边放回来，原来那条放量公式一字没动。

如果把这次修改翻译成人话，大概是：**放量也得看怎么放。要不，先挑放量下跌的试试？**

这句话是我们读公式的理解。模型的原答就是上面那行 JSON。提示里没人教它加反转项。

种子 104 也动了公式结构，却没有采用新式。把两份[真实轨迹](results/eval/trajectories.jsonl)并排看，就知道为什么要把**提出修改**和**接受修改**分成两个动作。

| 同一个 E1，9 月得分 −2.08 pp | 第二次试了什么 | 9 月 E2 得分 | 模型提交 | 10–11 月提交式得分 |
|---|---|---:|---|---:|
| seed 101 | 放量排名 × 当日价格反转排名 | +3.93 pp | E2 | +4.10 pp |
| seed 104 | 成交额增幅排名 × 昨日开盘至收盘收益率 | −7.34 pp | E1 | −7.65 pp |

`pp` 表示百分点。模型提交时只知道 9 月的结果。因为 104 选回了原式，我们才有了同一持出期的对照：101 的修改比原式多 **11.74 pp**。这是两条公式的差距。要知道那一步训练有没有帮助，得让更新前的权重也做同一道题，见第 6 节。

**只想先看一遍工具交互？** 在本仓库根目录运行 `python3 replay.py`。用总集篇复现包时先进入 `reproduce/feedback_rl/`。命令只依赖 Python 标准库，回放的是下文第 1 节的历史示例。要看开篇两次提交，直接用下面这段代码，不需要模型账号：

```sh
python3 - <<'PY'
import json
from pathlib import Path
for line in Path('results/eval/trajectories.jsonl').read_text().splitlines():
    run = json.loads(line)
    if run['arm'] != 'trained' or run['seed'] not in (101, 104):
        continue
    print('seed', run['seed'])
    for turn in run['turns']:
        print(turn['action'], turn['observation'].get('feedback', {}).get('net_active', ''))
    print('held out:', run['submitted_id'], run['judge']['net_active'])
PY
```

### 等等，换个方向是不是模型本来就会？

这次直接给两份冻结权重同一个候选 E1：`rank(delay(close,1)/close-1)`，以及同一份真实反馈：可见期净超额 **+4.94 个百分点**。每份模型只有一次新提案机会和一次提交机会。我们固定 seed 101，分别给两种指令：“自己决定深挖还是转向”，或者“尝试不同的经济机制”。第二种指令不指定字段、算子或替代公式。无效原答照录，不补采。这是推理对照，不参与训练。

| 指令 | 第一步 RL 之前（已做 SFT） | 一步 RL 后 |
|---|---|---|
| 自行决定下一项修改 | 提案轮直接提交 E1，因轮次不符被拒；提交轮仍选 E1 | 同左，没有新提案 |
| 尝试不同经济机制 | 提出 `rank(volume/ts_mean(volume,20)-1)`，最终选回 E1 | 同左，尝试了新方向，但没有采用 |

第二种指令下，模型从**短期价格反转**转向了**成交量相对自身 20 日均量的异常程度**。我们在采样前定了两个判据：抹去数字后，公式结构仍要不同；在可见期，每周 Top-5 平均至少换掉两只股票。新公式同时满足两条：三个可见周分别换掉 **5、4、5 只**，合计 15 个持仓位置里换了 14 个。

新公式的可见期净超额只有 **−0.63 个百分点**，不及原候选，两份模型都选回了 E1。**探索是决定要不要试，提交是决定要不要用。** 这次对照观察到了探索，却没有观察到更新前后的差异：两份模型都能照指令换方向，自由选择时也都没有提出新公式。

无需模型账号即可查看[事前规则](results/direction-probe-v1/plan.json)、[四组完整结果](results/direction-probe-v1/report.json)和[新提案原答](results/direction-probe-v1/switch_requested-trained.jsonl)。完成第 2 节的数据准备后，运行 `python direction_probe.py --output results/direction-probe-v1`，可在本地逐 token 核对原答、重放动作并复算选股差异。要用自己的两份冻结权重重新采样，使用新目录并显式开启付费调用：`python direction_probe.py --checkpoint work/my-train/checkpoint.json --output work/my-direction --execute`。

## 1. 刚才那两条轨迹，一条也没拿去训练

```sh
python3 replay.py
```

这条命令逐行显示[第一篇 SFT 权重的历史示例](archive/turns.jsonl)：旧协议最多试六次，模型实际试了三次，提交 E2。它适合检查回放。开篇的 101、104 则来自**更新后的评测**。这两类记录都没有参与本轮梯度计算。

真正用于训练的是[这四条新采的轨迹](results/train/trajectories.jsonl)。我们从第一篇第 18 步的权重出发，用本轮初始 sampler 采样，保留它生成每个动作时的 logprob。看首行的 seed 17。这一次模型只改了天数，恰好能用来追踪一个问题：它在第三次试验里拿到了正分，为什么训练器最后给的奖励却是负的？

| 轮次 | 模型写了什么 | 本地返回什么 | 哪部分进入策略损失？ |
|---|---|---|---|
| 1 | `evaluate`：`rank(-delay(close,1)/close-1)` | E1，可见期净超额 −3.82 个百分点 | 模型的 20 个输出 token，不含工具回包 |
| 2 | `evaluate`：把上式的 1 日改为 5 日 | E2，可见期 −2.51 个百分点 | 20 个输出 token |
| 3 | `evaluate`：再改为 10 日 | E3，可见期 +2.72 个百分点 | 21 个输出 token |
| 4 | `{"action":"submit","id":"E3"}` | 接受提交，会话结束 | 11 个输出 token，含提交动作和采出的结束符 |

到这里，假如你是模型，大概会觉得第三次总算改对了：可见期跑赢了 2.72 个百分点。

可训练器另留了两个月的行情。它等模型选定 E3，才拿这条公式去跑。结果呢？**跑输 3.68 个百分点。** 所以最后写进训练数据的是 `−0.03678`，不是 `+0.0272`。这两个数字一个给模型看，用来改公式；另一个给训练器用，决定这次该怎么学。

## 2. 准备环境、行情和分词器

使用 Linux 和 Python 3.12。首次安装依赖、下载数据需要网络；PyTRIO 在远端运行模型，本地不需要 GPU。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py all
python replay.py --rescore
python train.py                    # 仅本地预检，不创建训练客户端
python evaluate.py                 # 仅本地预检，不创建采样客户端
python -m pytest -q tests
```

`prepare.py` 下载固定版本的[魔搭日线](https://modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)交易日历、所需日分区，以及 27B 的四个分词器文件，不下载模型权重。只准备一部分时，把 `all` 换成 `train`、`eval` 或 `tokenizer`；已有分区缓存用 `--cache` 指定。数据、分词器或依赖指纹不匹配时，脚本会停止。`--rescore` 用下载的行情重算三次反馈和最终裁判成绩，全部一致才打印 `Full market rescore matched`。

| 任务 | 预热 | Agent 可见反馈 | 提交后才评分 |
|---|---|---|---|
| 同题组训练 | 2022 年 8 月 | 2022 年 9 月 | 2022 年 10–11 月，用于训练奖励 |
| 训练前后对照 | 2023 年 8 月 | 2023 年 9 月 | 2023 年 10–11 月，不进梯度 |

每周收盘后，工具按当时已知的 20 日流动性确定 30 股候选池。策略等权持有因子排名前 5 的股票，基准等权持有同池 30 股。两者都按下一交易日的开盘参考价入场、下一次调整的开盘参考价离场，买卖均按成交金额扣 10 bp 假设成本。这两个已公开的教学任务沿用原实验的缺价规则，不使用停牌账本；开盘参考价不代表实际成交。

## 3. 四份都没及格的答卷，怎么拿来训练？

![模型根据可见反馈循环提案，提交后独立评分，汇集四条轨迹更新一次](figures/training_flow.svg)

| 代码入口 | 职责 |
|---|---|
| [task.py](task.py)、[core/](core/) | 解释白名单公式，隔离反馈期与裁判期，为每条轨迹创建独立会话 |
| [rollout.py](rollout.py) | 每轮接收一个 JSON 动作，保存实际 token、旧策略 logprob、工具观察和下一轮前缀增量 |
| [train.py](train.py) | 采集同题四条轨迹，计算结果奖励和组内优势，最多执行一次优化器更新，并在 SwanLab 留档 |
| [evaluate.py](evaluate.py) | 在 2023 任务上比较同一次运行保存的初始与最终 sampler，记录动作、收益及无效提交 |

每条轨迹最多试三次 `evaluate`，无效或重复的动作也各占一次。模型可以提前 `submit`，第三次尝试用完后只剩提交机会。提交必须引用工具已经发出的 ID。模型能读到 `net_active`、覆盖率、换手等汇总反馈，看不到裁判期成绩，也看不到每周明细。

有效提交的奖励是 `clip(net_active, −0.5, +0.5)`，这里取的是**裁判期**净超额，以小数表示。没有有效提交，奖励为 −1。已经提交但裁判无法估值，则中止更新，不把缺失值当作亏损。写得长、调用得多、可见期分数高，都没有额外奖励。

### 先给同一道题的四次尝试排个名

同一个初始 sampler 在四个独立会话里做同一道题。每条轨迹只有一个最终奖励。把它减去四条奖励的均值 `−0.03833`，就得到组内优势。下面用[原始奖励](results/train/group.json)计算，再把结果保留五位小数。

![同题四条奖励均为负，减去组内均值之后三正一负](figures/advantages.svg)

<details>
<summary>展开四条奖励和优势的精确读数</summary>

| seed | 提交后的奖励 | 组内优势 |
|---|---:|---:|
| 17 | −0.03678 | +0.00155 |
| 18 | −0.06724 | −0.02890 |
| 19 | −0.01253 | +0.02580 |
| 20 | −0.03678 | +0.00155 |

</details>

再看 seed 17，短短几轮里，成绩从正变负，又从负变正。它先是赢了 9 月的基准，接着输给 10–11 月的基准，最后发现自己比四次尝试的平均水平强一点。

**这就够我们更新一次了。** 有个小细节：回测工具在对话里说了那么多话，我们总不能把股票涨跌也当成模型写的答案来训练。

**损失只作用于模型生成的动作。** Seed 17 四轮一共采样 72 个 token，它们共享这条轨迹的优势。工具回包要保留在上下文里，否则模型看不到上一次尝试的结果；但回包不是模型写的，不该因最终成败受到奖惩。[掩码实现](rollout.py)保留真实采样 token 和旧策略 logprob，只在序列末尾追加工具观察与下一轮模板边界。训练数组右移一次：`input_ids = tokens[:-1]`，位置 `i` 预测 `tokens[i+1]`。若目标是工具或提示 token，就把该位置的目标、旧 logprob 和优势置零。

本例使用 SDK 内置的 `importance_sampling`，不使用 PPO 裁剪或 KL 惩罚。同题四条轨迹组成一批，只要组内存在非零优势，就调用一次 `forward_backward` 和一次 `optim_step`，不是每条轨迹各更新一次。运行 `python train.py` 时，默认只用历史归档做对齐检查：右移后的 3,260 个位置中，102 个是模型输出，3,158 个被屏蔽。这是预检结果；真实训练用量见第 6 节。

## 4. 选择训练起点，做一次更新（可选，计费）

**第一篇训好的模型别丢。** 接着那份权重走，第二篇主线只多约 **0.07 元**。四条轨迹里，模型一轮轮看提示和工具反馈，采样输入共 6,154 个 token，生成 274 个。交给训练器时，每条轨迹拼成一条序列，合计 2,441 个训练位置。这里既算了采样，也算了训练。

按 [PyTRIO 公开标价](https://pytrio.com/home/pricing)和归档用量估算，第一篇约 1.22 元，第二篇约 0.07 元，第三篇新版约 0.53 元，**三篇主线约 1.82 元**。再加第一篇双模型盲测、第二篇四种子配对评测及第三篇扩展评测，合计约 **2.30 元**。非实扣账单，不包括旧版训练和额外试跑。[看费用明细](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

推理需要 `PYTRIO_API_KEY`；训练还需要 `SWANLAB_API_KEY` 和 `SWANLAB_PROJ_NAME`。用密钥管理工具把凭证注入当前进程，别把值写进命令历史、配置文件或实验目录。每次运行都指定一个尚不存在的 `--output` 目录。

**初始策略试跑（可选，1 条轨迹，付费推理）。** 有第一篇的 sampler URI，就用 `--model-path` 指定；省略该参数则从未微调基座采样。这是独立试跑，不替代第 5 节的配对评测。

```sh
python evaluate.py --baseline-only --model-path "$SFT_SAMPLER" --execute --output work/my-smoke
```

**训练起点二选一：恢复 SFT 权重，或从基座新建 LoRA。** 要复现本文的起点，使用第一篇同一次运行的完整 `save_state` URI 和 `config.json`。脚本核对模型为 27B、rank 为 16、attention/MLP 启用、unembed 关闭，再加载权重并初始化新的优化器状态。Sampler URI 只用于推理，不能代替完整 state：

```sh
python train.py --execute --state "$SFT_STATE" --state-config "$SFT_CONFIG" --output work/my-train
```

没有第一篇权重时，`--from-base` 会从未微调基座新建 LoRA，独立运行相同的训练流程：

```sh
python train.py --execute --from-base --output work/my-train
```

预算固定为 1 道题、4 条轨迹（seed 17–20）。每条最多采样 4 次，每次最多输出 384 个 token，合计上限是 **16 次采样、6,144 个生成 token、1 次更新**。输入 token 随上下文增长；以上是操作量，不是费用报价。LoRA rank 为 16，Adam 学习率为 `1e-5`。如果四条奖励相同，组内优势全为零，脚本会记为 `skipped`，不重采、不更新、不保存训练后模型。如果发出更新请求后断网，先核对远端状态，别直接重跑。

`work/my-train/` 保存配置、原始轨迹、组内奖励和优势、运行事件及 checkpoint 路径。脚本先往 SwanLab 写一项预检指标，能从云端读回来，才创建训练客户端。SwanLab 只接收白名单配置和汇总指标。检查一次运行时，先看 `confirmed_optimizer_updates` 确认更新次数，再看 `train/reward_std` 和 `train/valid_submissions` 确认四条轨迹是否提供了有效的相对信号；云端读回结果在 `cloud_check.json`。

## 5. 加载自己的 checkpoint，与更新前配对评测

只有当 `checkpoint.json` 显示 `completed` 且确认更新一次后，才运行配对评测。用同一次训练保存的初始与最终 sampler 做 **2023 任务**：两臂共用种子、提示、动作预算和成本规则，每条轨迹都从新的空会话开始。先用一个种子即可走完整个流程：

```sh
python evaluate.py --run work/my-train --seeds 101 --execute --output work/my-paired
```

一个种子对应 **2 条**轨迹，更新前后各一条，合计最多 8 次采样、3,072 个输出 token。要观察多个种子，可以事先指定 `--seeds 101 102 103 104`，采样预算随种子数增加。

打开 `work/my-paired/trajectories.jsonl`，对照两臂的首次提案、工具回包、下一次修改和最终提交；再用 `report.json` 核对有效提交数、token 用量和每个种子的奖励差。看投资组合表现时，读净主动收益，而不是直接读奖励：奖励会惩罚无效提交，也会裁剪有效提交的净主动收益。

## 6. 平均多了 3.61 个百分点，怎么还没跑赢？

本轮使用 `create_training_client_from_state` 加载第一篇的完整 SFT state，重新初始化 Adam 状态。训练采样输入 6,154 个 token，生成 274 个 token。远端确认完成一次更新，学习率为 `1e-5`，梯度范数约为 0.00288。下图对比同一次运行的两个 sampler，每行是一个种子。更新后成绩更高的点在右侧，零线代表同池基准。运行记录包含 token 用量，没有实际账单金额。

![2023 年秋季逐种子更新前后净超额配对，三个种子改善，一个回落](figures/seed_pairs.svg)

<details>
<summary>展开提交率、平均收益与正超额次数</summary>

| 2023 年同题，4 个配对种子 | 更新前（第一篇 SFT） | 一步 RL 后 |
|---|---:|---:|
| 有效提交 | 4/4 | 4/4 |
| 平均持出净主动收益（百分点） | −5.01 | −1.40 |
| 正净主动收益轨迹数 | 0/4 | 2/4 |

</details>

平均配对差为 **+3.61 个百分点**，三个种子改善，一个下降。八条轨迹都有效提交，奖励也没有触发裁剪，因此本次配对奖励差与净主动收益差一致。

两个正净主动收益样本（seed 101、102）提交的是**同一个公式**：`rank(delay(close,1)/close-1)*rank(volume/delay(volume,1)-1)`，不能算作两个独立发现。每条轨迹都至少评估了两次，确实经历了提案、反馈和提交；但四个种子看到的是同一段行情。这个结果描述了一次更新后的行为变化，不能证明模型能稳定盈利，也不能单凭收益差断定它更会利用反馈。

**为什么这里是 +3.61 pp，开篇却是 +11.74 pp？** 开篇固定更新后的权重，比较同一段行情里的两条公式。这里比较两份权重，各自从头研究，连第一个提案也可能不同，再算四个种子的平均差。两个数字不能相加。

[训练汇总](results/train/report.json) · [配对报告](results/eval/report.json) · [逐题最终公式](results/replay.json) · [SwanLab 训练](https://swanlab.cn/@pescn/pytrio-feedback-rl/runs/uy73dnlo) · [SwanLab 配对评测](https://swanlab.cn/@pescn/pytrio-feedback-rl/runs/7c3wpw2m) · [离线指标](results/public-swanlab.json)。公开指标来自同一次运行。早期用旧 API 恢复权重的请求在训练前被拒，更新数为零。正式运行的云端状态为 `FINISHED`，读回指标与本地记录一致。

## 加试一｜把同一套模型带到别的月份

保持两份 sampler 不变，把同样的三次评估预算和种子 101–104 用到另外三个历史窗口。这三个窗口都没有参与本次梯度更新。每个窗口、每份权重、每个种子只取一条轨迹。下图先在窗内平均四个种子的持出净超额，单位为百分点，不是年化收益。24 条轨迹均有效提交，逐轮离线复算一致。

![跨窗复评，两窗上升，2023 年夏季回落](figures/cross_windows.svg)

<details>
<summary>展开各窗净超额和等权均值</summary>

| 持出期 | 第一篇 SFT | 一步 RL 后 | 配对差 |
|---|---:|---:|---:|
| 2022 年 3–4 月 | −12.25 | +2.87 | +15.12 |
| 2023 年 7–8 月 | −0.68 | −8.15 | −7.47 |
| 2024 年 12 月至 2025 年 1 月 | −14.54 | +6.12 | +20.66 |
| 三窗等权均值 | −9.16 | +0.28 | +9.44 |

</details>

同一个窗口内，四个种子的配对差方向一致；换一个窗口，方向就可能反过来。2023 年夏季四次全部回落，2024 年冬季更新后有三个种子交了同一公式。所以市场层面的观察单位是**三个窗口**，不是十二个独立样本。它们是已公开的历史开发窗口，三窗均值不与第 6 节的 2023 年秋季结果合并。[冻结计划](results/cross-window/plan.json) · [逐种子分数与公式](results/cross-window/report.json)。

## 加试二｜把三次机会放宽到三十次呢？

**这次固定权重，只改反馈到达的时间。** 两组使用同一份一步 RL 后的权重，共享每个窗口的首个提案，各有 30 次尝试。A 每轮都能看见可见期回测成绩，B 在提案过程中只收到合规反馈。搜索结束后，两组都由程序选择可见期净超额最高的有效候选；同分取最早评估的一个。

2023 年夏季，A 在可见期找到的最高净超额是 **+20.68 个百分点**，B 是 **+2.56 个百分点**。锁定公式后，持出期结果反了过来：A 为 **+1.14**，B 为 **+2.26**。持续获得反馈能让搜索贴近眼前的行情，却不保证选出的因子在下一段行情也领先。

三个公开窗口里，A 在持出期两胜一负，平均比 B 高 1.52 个百分点，但 A 自身的平均净超额仍为 −0.56 个百分点。[三窗原始汇总](results/feedback30/summary.json)。这里比较的是同一模型在单一种子下如何使用反馈；要看训练本身的效果，回到第 6 节的更新前后对照。

图表复算：下载[总集篇复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)，在解压后的根目录运行 `python3 plot_series.py`。本篇的四张图由[标准库绘图脚本](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/plot_series.py)和归档数据生成，不需要训练账号。

## 下一步：让模型决定要不要换掉原式

三次试完，或者三十次试完，屏幕上总会有一条分数最高的公式。你当然可以写一行 `max()` 把它挑出来。

可要是它两个月里只赢了两周，恰好有一周赢得特别多呢？这时 `max()` 依然会毫不犹豫地换。我们想看看，27B 会不会犹豫。

[第三篇](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/PART_3_REVISION_TRAIN.md)从这里的放量因子重新出发。用 48 对示范训练评审，先检验它能否执行同一套取舍标准，再让本篇模型重新提案，比较两版评审的选择。

[读总集篇：三次训练怎样接起来](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md) · [下载完整复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)
