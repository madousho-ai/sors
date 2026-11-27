"""空输入先验项: 选择题菜单的各行在「没有内容」的输入下分数相等.

candidate 架构里每个选项单独过主干得一个标量分, 再在选项间 softmax. 所以每一行的分数里有一项只跟这一行的文字
有关、跟材料和问句无关的偏移. 训练目标只在看到内容时约束各行的相对高低, 这一项偏移没人管: 换个种子就漂,
通用的应答行 (no、what can i ask you) 一抬高, 在范围内的题就被它吸走 (CLINC 上同配方两个种子差十几个点).

做法: 批里每道选择题另编一份「空输入」的菜单 (材料与问句都换成占位词, 选项原样), 过同一个模型, 要求各行分数
在行间 softmax 之后是均匀分布, 损失是 KL(均匀 ‖ softmax). 兜底行 (都不是、信息不足) 在空输入下本来就是对的答案,
不进这个分布. 是非题与评分题不做: 它们的先验 (没看到依据就答否) 是有用的信息.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import replace

import torch

from sors.core.menu import MenuExample
from sors.training.loss import gather_slot_logits

# 空输入的几种写法. 只用一种的话模型可以专门记住它; 每道题按自己的内容定死用哪一种, 重跑结果相同.
NULL_FILLERS = ("N/A", "...", "(none)")

# 兜底行有两种认法. 名字: 整个名字就是一句兜底的说法 (下划线与连字符当空格, 不分大小写).
_NAMES = frozenset((
    "none", "none of these", "none of the above", "none of them", "other", "others", "not listed", "no match", "neither",
    "nothing", "something else", "anything else", "out of scope", "unsupported", "unsupported request", "not applicable",
    "n/a", "na", "unknown", "insufficient information", "cannot be determined", "not covered",
    "其他", "其它", "都不是", "以上都不是", "不适用", "无法判断", "その他", "該当なし", "기타", "해당 없음"))
# 说明 (或只有一句话的行): 里面有一句兜底的说法. 都是几个词连在一起的: 训练数据里普通意图的名字和说明常带
# other / unknown / nothing / none 这些单个的词 (join_from_other_supplier、Unknown or forgotten username), 它们不算.
_PHRASES = re.compile(
    r"\bnone of (these|the|those|them)\b|\bnot listed\b|\bsomething else\b|\banything else\b|\bout of scope\b"
    r"|\bnot covered by\b|\binsufficient information\b|\bcannot be determined\b|\b(does not|doesn'?t) apply\b"
    r"|\bnot applicable\b|\bningun[ao] de est|\bno hay informaci[oó]n suficiente\b|\bkeine dieser\b|\bkeiner der\b"
    r"|\breichen nicht aus\b|都不是|都不适用|以上都不|信息不足|无法判断|无法确定|当てはまらない|情報が足りない"
    r"|해당하는 선택지가 없|정보가 부족", re.I)
_SHORT = 12  # 说明不超过这么多词才看: 长说明里偶然出现 not listed 的是普通选项


def is_catch_all(row: str) -> bool:
    """菜单的一行 (「名字: 说明」或只有名字) 是不是兜底行 (都不是、信息不足这一类)."""
    name, _, description = row.partition(": ")
    if name.lower().replace("_", " ").replace("-", " ").strip() in _NAMES:
        return True
    text = description or name
    return len(text.split()) <= _SHORT and bool(_PHRASES.search(text))


def _filler(text: str, salt: str) -> str:
    return NULL_FILLERS[zlib.crc32(f"{salt}:{text}".encode()) % len(NULL_FILLERS)]


def null_examples(examples: list[MenuExample]) -> tuple[list[MenuExample], list[list[bool]]]:
    """(空输入的菜单, 每份菜单哪些行算数). 只取选择题; 材料与问句换成占位词, 选项、码、上下文标签原样.
    兜底行留在菜单上但不算数; 算数的行不到两行的题不取."""
    nulls, rows = [], []
    for ex in examples:
        counted = [not is_catch_all(name) for name in ex.option_names]
        if ex.qtype != "choice" or sum(counted) < 2:
            continue
        # 问句的占位词也按材料定: 同一句问句 (What does the user want?) 配很多材料, 只按问句定就永远是同一种
        question = _filler(f"{ex.query}\n{ex.question or ''}", "question")
        nulls.append(replace(ex, query=_filler(ex.query, "state"), question=question, target=None,
                             partner_query=None, cot=None, trace=None, partner_trace=None, images=(),
                             contrast_group=None, latent_n=None, latent_text=None))
        rows.append(counted)
    return nulls, rows


def null_prior_loss(logits: torch.Tensor, slot_ids: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """(B, V) x (B, K) x (B, K) 布尔 -> 标量: 每份菜单在算数的行上 KL(均匀 ‖ softmax), 对菜单取平均.
    各行分数相等时是 0. 不算数的行 (兜底行、补位列) 不进 softmax, 也不吃这一项的梯度."""
    scores = gather_slot_logits(logits, slot_ids).float().masked_fill(~rows, float("-inf"))
    log_q = scores.log_softmax(-1).masked_fill(~rows, 0.0)
    n = rows.sum(-1)
    return (-log_q.sum(-1) / n - n.log()).mean()


def null_prior_batch(examples: list[MenuExample], tokenizer, d_ids, k_max, layout, max_length, type_marker,
                     context_marker, architecture, *, option_branches: bool = True) -> dict[str, torch.Tensor]:
    """这一批的空输入菜单, 键都带 null_ 前缀 (训练线程用之前从批里取走, 与决策那一遍各自分组).
    就是 null_examples 那几道题照常 collate 的批, 外加 null_rows (B', k_max): 哪些行算数. 批里没有可用的选择题时是空字典."""
    from sors.core.batch import collate

    nulls, counted = null_examples(examples)
    if not nulls:
        return {}
    batch = collate(nulls, tokenizer, d_ids, k_max, layout, max_length, type_marker, context_marker,
                    architecture=architecture, option_branches=option_branches)
    rows = torch.zeros(batch["slot_ids"].shape, dtype=torch.bool)
    for i, row in enumerate(counted):
        rows[i, :len(row)] = torch.tensor(row)
    return {f"null_{k}": v for k, v in {**batch, "rows": rows}.items()}
