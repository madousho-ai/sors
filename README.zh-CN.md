# SORS

**State-conditioned Option Ranking System**

[![License: MIT](https://img.shields.io/badge/license-MIT-0a0a0a.svg?style=for-the-badge&labelColor=000000)](LICENSE)

[English](README.md) | **简体中文**

给定一段状态、一组问题和调用方自己定义的选项，SORS 只输出这些选项上的概率分布。

**模型下载：** [🤗 SakuraYuyuko/Sors-2B](https://huggingface.co/SakuraYuyuko/Sors-2B)

![SORS 架构](docs/sors-architecture.svg)

SORS 对每个选项单独打分。每道题按选项拆成若干分支：共享前缀（先状态、后问题），后面接 `Option: <|D1|> 选项文字` 和 `Answer:`。
前缀只编码一次，所有分支共用，所以一个菜单的开销是读一遍状态，再加每个选项一小段后缀。全量微调的 Qwen3.5 主干按因果顺序读每个分支，
在 `Answer:` 处取最后一层的隐状态，由一个标量头给出这个选项的分数；再在这道题自己的选项上做 softmax，得到概率。
选项的名称和数量都由调用方在请求里决定，一个菜单最多 255 项，换一组选项不用重新训练。

每个分支都看不到别的选项，所以打乱菜单只会打乱分数的顺序，一个选项的分数也不受菜单上其他选项影响。
标量头读最后一层归一化后的隐状态，从第一步起和主干一起在每道题的菜单上训练 softmax。
有歧义的题训练目标是一个概率分布，不是单一答案；一半的题隐藏选项说明，一半的菜单加一个「以上都不是」选项。

## 跑分

Sors-2B 只用我们自己合成的数据集 synth-intents-v6.2 训练（数据集整理完成后开源）：34 个领域、中英文共 71,684 道题，每道题只训一遍
（batch 72 共 1,056 步，见 [DATASETS.md](DATASETS.md)）。它是 synth-intents-v6（按数据家族从 synth-intents-v5.25 的 516,464 道题里挑出的 56,990 道），
加上 8,000 道 30 个选项以上的意图菜单题（synth-intents-v6.1，训过但没有单独发布），再加 6,694 道由程序生成的单项事实是非题（邮件、运维记录、订单）。
下表里的评估集都不参与训练。合成数据由我们从零编写，不包含任何现有数据集的内容。我们拿训练材料（45,305 段不同的文本）逐条比对了下表的全部评估集：
归一化后完全相同的文本为 0；共享连续 8 个词（其中至少 3 个是单词）的条目，MASSIVE 和公开 JevBench 为 0，Banking77 的 3,080 条里有 3 条，
BoolQ 的 3,270 条里有 4 条，都是「I don't want to be charged for」、节假日列表这类日常短语或列举。

| 评估集 | 题数 | [Sors-2B](https://huggingface.co/SakuraYuyuko/Sors-2B) v6.2 | 上一版 v6（2026-11-18） |
|---|---:|---:|---:|
| Banking77 | 3,080 | 69.6 | 67.5 |
| Banking77 + 描述 | 3,080 | 81.3 | 79.0 |
| MASSIVE | 2,974 | 73.0 | 71.9 |
| MASSIVE + 描述 | 2,974 | 82.3 | 81.9 |
| BoolQ | 3,270 | 84.3 | 84.9 |
| CLINC150 在范围内，去掉「超出范围」一项 | 1,000 | 74.3 | 56.8 |
| CLINC150 超出范围识别，AUROC | 2,000 | 0.913 | 0.803 |
| PhishNChips：发件域名与链接域名不同（准确率） | 2,000 | 91.9 | 74.4 |
| PhishNChips：用免费公共邮箱发件（准确率） | 2,000 | 97.8 | 62.3 |
| Public JevBench easy | 48 | 100.0 | 100.0 |
| Public JevBench original | 72 | 90.3 | 97.2 |
| Public JevBench hard | 111 | 77.5 | 71.2 |
| Public JevBench 合计 | 231 | 86.1 | 85.3 |
| Decision Index 0.3 公开分 | 140,620 | 29.00 | 27.68 |

除 AUROC 和 Decision Index 公开分外，数值是准确率（%）。

- **Banking77 和 MASSIVE 每道题都在完整的意图菜单上作答**：Banking77 一次给出全部 77 个意图，MASSIVE 一次给出全部 60 个意图，
  没有先用检索或其他模型挑出 top-K 候选再让模型选。「+ 描述」是在每个意图名后面附一句说明。
- CLINC150 用 1,000 道超出范围和 1,000 道在范围内的测试题测量。「超出范围」那一项赢的频率取决于一个训练里没有锚点的偏置，换种子就能差几个点，所以表里报的是去掉这一项后的在范围内准确率和 P(超出范围) 的 AUROC。带着这一项在完整测试集上，在范围内准确率 67.6、超出范围 82.7（v6：55.2 和 31.8）。
- PhishNChips 两行是 Decision Index 的 2,000 封 PhishNChips 邮件上的单项事实题，真值由 `from` 和 `link_url` 字段算出；误报率分别从 38.2 降到 3.0、从 6.4 降到 1.6。综合判断「这封是不是钓鱼」提升较小（准确率 55.3 到 61.3）：建议拆成单项事实来问，再自己组合。
- 校准没有变差：期望校准误差在 MASSIVE 上是 0.074（v6：0.078），在 BoolQ 上是 0.044（0.043）。
- Public JevBench 是 JevBench 的公开题集，用 JevBench 官方 CLI 和它的 `typesafe` adapter 评测；三档分别只有 48 / 72 / 111 题，几个点以内的差距属于噪声；「合计」是全部 231 题的准确率（199 题答对）。
- Decision Index 公开分是我们自己用公开的 Decision Index kit（0.3 版，HTTP 引擎）跑的，没有提交到榜单；超出服务上下文长度的请求按 kit 的规定记为答错。
- 种子与已知退步：这个配方训了三个种子，逐题和 v6 的两个种子比较；发布的是 seed 1。事实核对题三个种子都成立（误报率不超过 5.3%，AUC 不低于 0.939）。超出种子噪声、低于 v6 的只有 MMLU-Pro（三种子平均 34.6，v6 35.9）；When2Call MCQ、Habermas Machine 和 HoVer 在这个种子的单次 Decision Index 评测里偏低（skill 0.519 到 0.425、0.155 到 0.096、0.137 到 0.096），多种子比较下都在噪声内。CLINC150 在种子之间波动很大，seed 1 是三个里最好的（去掉超出范围项后在范围内 74.3，另两个 64.6 和 67.3；AUROC 0.913，另两个 0.800 和 0.784）。中文 Telegram 垃圾消息留出集上 seed 1 是 86.7，v6 是 88.0，seed 0 和 seed 2 是 89.2 和 88.8。
- 在 [JevBench 榜单](https://benchmarkheaven.com/jev-models)上，2026-10-29 的权重综合排名 261 个模型中的第 165，能力分 31.4，校准分 76.5；当前权重还没有上榜。
- 这是 2026-12-04 发布的权重，Hugging Face revision 为 `v6.2-261204`，已打包视觉编码器。之前的权重仍可通过 Hugging Face revision 获取：`v6-2026-11-18`（synth-intents-v6）、`v78-2026-10-29`（synth-intents-v5.17）和 `v5.3-2026-10-08`（synth-intents-v5.3）。

## 部署

### 直接运行

需要 Python 3.13、[uv](https://docs.astral.sh/uv/) 和一块 CUDA GPU。

```bash
uv sync
PYTHONPATH=src .venv/bin/python scripts/serve.py \
  --init SakuraYuyuko/Sors-2B --max-tokens 16384 --warmup --port 8000
```

`--init` 写 HF 仓库名时，第一次启动会把模型下载进标准 HF 缓存（`~/.cache/huggingface`），之后直接从缓存加载；
私有仓库读取本机的 `hf auth login` 或 `HF_TOKEN`。离线环境加 `--local-files-only` 只读缓存，`--revision` 可以指定分支、tag 或 commit。
`--init` 也接受本地模型目录。
设置 `SORS_API_KEY` 或 `--api-key` 后，请求需要带 `Authorization: Bearer <key>`。加上 `--demo` 会在 `/demo/playground/` 开一个试用页。

### 请求

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Sors-2B",
    "state": "I need to cancel my subscription before it renews.",
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "What does the customer want?",
        "criteria": {
          "Cancel a subscription": null,
          "Reset a password": null,
          "Track a shipment": null
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Does the customer need this done right away?"
      }
    }
  }'
```

`model` 必须和服务名一致。服务名默认取 HF 仓库名的最后一段或模型目录名，这里是 `Sors-2B`，可以用 `--model-name` 改。一个请求里可以放多道问题，共用同一段 `state`。

返回（概率数值为示意）：

```json
{
  "model": "Sors-2B",
  "answers": {
    "intent": {
      "type": "choice",
      "choice": "Cancel a subscription",
      "probabilities": {"Cancel a subscription": 0.99, "Reset a password": 0.005, "Track a shipment": 0.005},
      "confidence": 0.985
    },
    "urgent": {"type": "noul", "noul": 0.71}
  },
  "usage": {"input_tokens": 118, "output_tokens": 2}
}
```

问题有三种类型：`choice` 在调用方给的选项里选一个（2–255 项，每个选项可以附一段说明）；`noul` 是是非题，返回答「是」的概率；
`score` 是有序等级。`state`、`instructions` 和选项说明都可以是字符串或 JSON，`state` 里还可以放图片。

### 图片

Sors-2B 能读 `state` 里的图片。模型目录自带 Qwen3.5-2B-Base 的冻结视觉编码器和图像预处理器，`serve.py` 不加任何参数就收图片。
请求格式沿用 TypeSafe System One 的 [images](https://docs.typesafe.ai/images) 规范：图片列在请求顶层的 `assets` 里，键是调用方取的引用串，
引用串写在 `state` 的哪里，图片就在哪里。

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Sors-2B",
    "state": {"screenshot": "img-1", "note": "The user wants to check out."},
    "assets": {"img-1": {"type": "image", "format": "png", "data_base64": "<base64 PNG>"}},
    "questions": {
      "next": {
        "type": "choice",
        "instructions": "Which button should be clicked next?",
        "criteria": {"Add to cart": null, "Checkout": null, "Sign in": null}
      }
    }
  }'
```

- 只在 `state` 里读图，`instructions` 或 `criteria` 里出现引用串会被拒收。
- 支持 PNG 或 JPEG，宽高各 280–1568 像素，单张不超过 16 MiB；服务会把每张图缩到不超过 `--max-image-pixels`
  （默认 1024×1024，每 32×32 像素一个 token）。
- 视觉编码器是底座原样的权重；synth-intents-v6.2 只有文字题，图片题的准确率还没有测过。`scripts/export-model.py` 加 `--no-vision` 可导出纯文字模型目录。

### Docker

同一个模型目录可以挂进容器运行，构建与启动方法见 [docker/README.md](docker/README.md)。

## 测试

```bash
uv sync
SORS_DATASETS_DIR=../decidophobia-dataset HF_HUB_OFFLINE=1 .venv/bin/pytest
```

默认用 pytest-xdist 占满所有核并行跑；单独调一条测试时加 `-n0` 串行。
`tests/*_gpu.py` 默认跳过，加 `--gpu` 才跑，需要 CUDA。

## License

代码使用 [MIT](LICENSE)。模型权重沿用 Qwen 的 Apache-2.0。API 形状参照 TypeSafe 的
[System One](https://typesafe.ai/blog/introducing-system-one-models-and-jev)，本项目与 TypeSafe AI 无关联。
