# NanoQuant

[English](README.md) · [实验页](https://wenhaochai.com/exps/nanoquant.html)

让语言模型写交易 bot，让这些 bot 互相比赛，再让模型不断改进它们。这个 repo 里有最后选出的九个 bot、全部结果，以及整个流程的一份精简实现，大约 600 行 Python。

市场来自公开比赛 [Bot Trading](https://github.com/ShangZhou0817/bot-trading)：十个 bot 给同一个合约报价，合约的真实价值要到收盘才公布。成绩叫 **CE 增长**：一个谨慎的交易者，愿意用每天多少的稳定收益，来换这个 bot 不稳定的收益。什么都不做是 0。

## 和这九个 bot 对打

```bash
./setup.sh                                  # 下载比赛的引擎，建好环境
./nq play bots/nine mine.py --days 100      # 十个座位：九个 bot 加上你的
```

一个 bot 是一个文件，里面有一个 `Bot` 类，可以从 `contest/examples/baseline.py` 改起。打一天大约要一个核 20 到 60 秒。

## 九个 bot

| bot | 作者 | 来源 | 混合对手，400 天 | 强对手，500 天 | 特点 |
|---|---|---|---|---|---|
| [`giveway`](bots/nine/giveway.py) | Claude Opus 5.6 | swarm 第 21 赛季 | +63% [+57, +70] | +11% [+8, +13] | 让别人花钱去推报价，没人推时才自己动手 |
| [`smalllot`](bots/nine/smalllot.py) | Claude Opus 5.6 | swarm 第 13 赛季 | +44% [+40, +48] | +18% [+15, +20] | 只做小单，仓位越大，报价移得越多 |
| [`evenstance`](bots/nine/evenstance.py) | Claude Opus 5.6 | swarm 第 15 赛季 | +53% [+48, +57] | +12% [+10, +14] | 认出强对手时，换一套设置 |
| [`lotstance`](bots/nine/lotstance.py) | Claude Opus 5.6 | swarm 第 15 赛季 | +53% [+47, +58] | +12% [+8, +14] | 看订单簿的厚薄来定价差 |
| [`opentilt`](bots/nine/opentilt.py) | Claude Opus 5.6 | swarm 第 15 赛季 | +49% [+43, +56] | +8% [+5, +10] | 短期预测只轻轻影响长期仓位 |
| [`softroom`](bots/nine/softroom.py) | Claude Opus 5.6 | swarm 第 14 赛季 | +40% [+34, +47] | +10% [+6, +13] | 少跟嘈杂的信号，盘面危险时后退 |
| [`touchdepth`](bots/nine/touchdepth.py) | GPT-6.3 Astra | swarm 第 12 赛季 | +40% [+35, +45] | +9% [+7, +12] | 数最优价上有几张单，判断竞争有多激烈 |
| [`arena-opus`](bots/nine/arena-opus.py) | Claude Opus 5.6 | arena 第 16 轮 | +41% [+35, +47] | +9% [+7, +12] | 在真实价值上维护一张概率网格 |
| [`arena-astra`](bots/nine/arena-astra.py) | GPT-6.3 Astra | arena 第 16 轮 | +42% [+37, +47] | −6% [−7, −4] | 用小型神经网络预测对手的报价 |

方括号里是 95% 区间。这 900 天里，九个 bot 都没有出局。和九个比赛自带的示例 bot 同桌时，`touchdepth` 在 200 天里出局过 1 天。

这九个 bot 和一位职业量化交易员同桌打了 1,000 天，最好的 bot 和人类打平。

| 名次 | 座位 | CE growth | 平均收益 |
| --- | --- | --- | --- |
| 1 | `smalllot` | +17.9% [+16.5, +19.3] | +24.2% [+22.7, +25.8] |
| 2 | 人类 | +17.6% [+15.5, +19.6] | +34.0% [+30.8, +37.3] |
| 3 | `giveway` | +12.0% [+10.5, +13.6] | +20.5% [+18.7, +22.3] |
| 4 | `lotstance` | +11.5% [+9.6, +13.5] | +21.2% [+19.5, +22.9] |
| 5 | `evenstance` | +10.8% [+9.5, +12.2] | +16.5% [+15.1, +17.8] |
| 6 | `softroom` | +9.0% [+6.8, +11.2] | +23.4% [+21.1, +25.7] |
| 7 | `touchdepth` | +8.4% [+6.6, +10.2] | +20.5% [+18.5, +22.7] |
| 8 | `arena-opus` | +7.6% [+5.8, +9.4] | +17.7% [+15.9, +19.5] |
| 9 | `opentilt` | +5.3% [+3.2, +7.4] | +16.7% [+14.8, +18.6] |
| 10 | `arena-astra` | −5.6% [−6.9, −4.3] | +2.6% [+1.0, +4.3] |

方括号里是 95% 区间。没有座位出局。完整的故事在 [blog](https://wenhaochai.com/blogs/nanoquant.html) 里。

## 第一部分：arena

30 个模型各写一个 bot，谁也看不到别人的代码。所有 bot 在同一个池子里打，每个模型看到只有编号的排名，然后再改自己的 bot。我们打了 16 轮，GPT-6.3 Astra 每一轮都有最好的 bot。

<img src="docs/arena.png" width="560" alt="30 个模型最后一轮的 bot 的 CE 增长">

```bash
./nq arena configs/arena.toml               # 想让哪个模型参加，就给它加一段配置
```

## 第二部分：swarm 和最后的挑选

最多七个 agent 共用一个书架，上面有每个 bot 的代码、笔记和成绩。提交的 bot 去打 agent 没见过的日子。几个小时没有人超过榜首，裁判就让最好的几个 bot 重打新的日子，写下这一季学到了什么，给每个 agent 出一个新问题，再换对手。裁判也是一个 agent。22 个赛季里，它们一共交出 403 个不同的 bot。[22 个赛季学到了什么](docs/seasons.md)（英文）是全部发现的精简版。

<img src="docs/seasons.png" width="640" alt="每季冠军在同样 100 天里的 CE 增长">

最后，两部分一共 163 个候选一轮一轮地打，剩下九个：163、86、22、13、9。我们要的是既强、打法又不完全一样的 bot，所以这九个不是排行榜的前九名，[理由和弱点见这里](bots/nine/README.md)（英文）。

```bash
./nq swarm configs/swarm.toml
./nq select bots/seasons bots/arena --rivals bots/nine --cuts 100:22 400:13 500:9
```

## 目录

| | |
|---|---|
| `nanoquant/market.py`、`score.py` | 打一天，算成绩，在同样的日子里比较两个 bot |
| `nanoquant/arena.py` | arena 的每一轮 |
| `nanoquant/swarm.py` | 书架、裁判和赛季 |
| `nanoquant/select.py` | 最后的挑选 |
| `nanoquant/box.py`、`check.py`、`desk.py` | 沙箱，bot 代码的检查，以及和看不到代码的对手做测试 |
| `prompts/` | 给模型的说明 |
| `bots/nine`、`bots/arena`、`bots/seasons` | 九个 bot；30 个模型各自最后的 bot；每一季的冠军 |
| `bots/first_attempts`、`bots/second_round` | 最早的实验里的 bot，那时每个模型独自写，只写一次或两次 |
| `results/` | arena、swarm 和挑选的全部成绩，CSV 格式 |
| `tests/run.sh` | 不用模型，用替身 agent 把全部流程跑一遍，约六分钟 |

`arena`、`swarm` 和 `select` 要在 Linux 上运行，并且需要 [bubblewrap](https://github.com/containers/bubblewrap)，因为它们会运行没有人读过的代码。`play` 和 `check` 不需要。我们只在 Linux 上测试过。

这里的代码是重新写的精简版。我们自己的实验步骤相同，但是分散在一个集群上，用了约 74,000 CPU 核时。有两点不同：我们的 arena 在每一轮之后还给模型一份匿名的市场记录；我们的 swarm 里，裁判的工作由一个 agent 在一个很长的会话里和我们一起完成。

agent 的程序在沙箱里运行，它自己的权限检查是关掉的。它能读到你在 `keep` 里交给它的登录信息，所以请用可以随时撤销的那种。

## 致谢

感谢 [Bot Trading](https://github.com/ShangZhou0817/bot-trading) 的作者，这个项目建立在这个比赛的引擎和规则之上。引擎不在这个 repo 里，由 `setup.sh` 下载。

## 许可证

[MIT](LICENSE)。它不包括比赛的引擎和示例 bot，那不是我们的代码。`bots/arena`、`bots/first_attempts` 和 `bots/second_round` 里有些 bot 是从示例 bot 改起的，还保留着其中一部分代码。
