"""训练目标: 交叉熵到正确的 D 码, 分母有三种 (training_loss 的 kind).

menu       只在这条样本给出的 k 个槽上做 softmax. 与推理形状一致, 但菜单外的 D 从不进分母,
           超出训练菜单长度的 D 永远不吃梯度.
all-slots  分母是全部 256 个 D 槽. 菜单外的 D 每一步都被压低, 训的是「只说菜单上有的码」.
vocab      分母是整个词表 (151936 个 token). 前两种给全部 D 码的 logit 同时加一个常数时 loss 不变,
           没有任何东西把 D 码整体推到 15 万个普通 token 之上; 这一种每一步都压低普通 token,
           训的是「答题位置只说 D 码」. 普通 token 的输出行冻结, 压低它们要靠 LoRA 改 h、以及 D 行自己抬高.

目标都是菜单第 gold 位绑的那个 D 码 (slot_ids 里的 id).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gather_slot_logits(logits: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
    """(B, V) x (B, K) -> (B, K); slot_ids == -1 的位置填 -inf."""
    mask = slot_ids >= 0
    got = logits.gather(1, slot_ids.clamp_min(0))
    return got.masked_fill(~mask, float("-inf"))


def slot_cross_entropy(logits: torch.Tensor, slot_ids: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(gather_slot_logits(logits, slot_ids), gold)


def all_slot_cross_entropy(
    logits: torch.Tensor, slot_ids: torch.Tensor, gold: torch.Tensor, d_ids: list[int],
) -> torch.Tensor:
    """分母是全部 D 槽 (256 个), 不论菜单几项; 目标是菜单第 gold 位的那个 D.

    菜单外的 D 也在分母里, 于是每一步都会被压低 —— 训练的是「只说菜单上有的码」.
    词表里其余的 token 仍不进分母.
    """
    d = torch.tensor(d_ids, device=logits.device)
    target_id = slot_ids.gather(1, gold[:, None])  # (B, 1)
    hit = target_id == d[None, :]  # (B, n_d)
    if not bool(hit.any(1).all()):
        raise ValueError("gold slot is not one of d_ids")
    return F.cross_entropy(logits[:, d], hit.int().argmax(1))


def vocab_cross_entropy(
    logits: torch.Tensor, slot_ids: torch.Tensor, gold: torch.Tensor, reduction: str = "mean",
) -> torch.Tensor:
    """分母是整个词表; 目标是菜单第 gold 位绑的那个 D 的 token id. 普通 token 的梯度就是它的概率,
    概率越高压得越狠. reduction="none" 给逐题的值, 评估用."""
    target = slot_ids.gather(1, gold[:, None]).squeeze(1)
    if bool((target < 0).any()):
        raise ValueError("gold points at a padding slot")
    return F.cross_entropy(logits, target, reduction=reduction)


LOSSES = ("menu", "all-slots", "vocab")


def smooth_target(target: torch.Tensor, slot_ids: torch.Tensor, eps: float) -> torch.Tensor:
    """标签平滑, 只在菜单的 k 行上摊: (1 - eps) * target + eps / k. 补位列 (slot_ids == -1) 仍是 0.
    硬标签的正确那一行因此是 1 - eps + eps / k, 其余每行 eps / k. eps 0 原样返回同一个张量."""
    if eps == 0:
        return target
    on = (slot_ids >= 0).to(target.dtype)
    return (1 - eps) * target + eps * on / on.sum(1, keepdim=True)


def menu_log_probs(
    kind: str, logits: torch.Tensor, slot_ids: torch.Tensor, d_ids: list[int],
) -> torch.Tensor:
    """(B, K): 菜单每一行那个 D 码的对数概率, 分母按 kind 取 (菜单 k 个槽 / 全部 D 槽 / 整个词表). 补位列是 -inf."""
    slot = gather_slot_logits(logits, slot_ids)
    if kind == "menu":
        z = torch.logsumexp(slot, 1, keepdim=True)
    elif kind == "all-slots":
        d = torch.tensor(d_ids, device=logits.device)
        if not bool((torch.isin(slot_ids, d) | (slot_ids < 0)).all()):
            raise ValueError("a menu slot is not one of d_ids")
        z = torch.logsumexp(logits[:, d], 1, keepdim=True)
    elif kind == "vocab":
        z = torch.logsumexp(logits, 1, keepdim=True)
    else:
        raise ValueError(f"unknown loss {kind!r}; expected one of {LOSSES}")
    return slot - z


def target_cross_entropy(
    kind: str, logits: torch.Tensor, slot_ids: torch.Tensor, target: torch.Tensor, d_ids: list[int],
) -> torch.Tensor:
    """对目标分布的交叉熵 -Σ target · log p, 批内取平均. target (B, K) 与 slot_ids 平行;
    one-hot 目标时等于按 gold 下标算的那一种."""
    if bool(((target > 0) & (slot_ids < 0)).any()):
        raise ValueError("target puts probability on a padding slot")
    logp = menu_log_probs(kind, logits, slot_ids, d_ids)
    return -torch.where(target > 0, target * logp, torch.zeros_like(logp)).sum(1).mean()


def consistency_js(logits: torch.Tensor, slot_ids: torch.Tensor, align: torch.Tensor) -> torch.Tensor:
    """同一道题两种排法之间的 Jensen-Shannon 散度, 按对取平均. 行 2i 与 2i+1 是第 i 对,
    align (n, K) 是 batch.pair_alignment 给的对齐: 前一份第 j 行的描述在后一份的第 align[i, j] 行, 补位 -1.

    两份各自只在菜单 k 行上 softmax (不论训练 loss 用哪个分母: 这里只比概率在菜单上怎么分),
    按描述对齐成 P、Q, M = (P + Q) / 2, JS = ½ KL(P‖M) + ½ KL(Q‖M). 0 = 两种排法给每条描述的概率相同,
    上限 ln 2. 梯度同时流进两份, 把它们往 M 拉; 不需要标签."""
    if logits.shape[0] != 2 * align.shape[0]:
        raise ValueError(f"{logits.shape[0]} rows of logits for {align.shape[0]} pairs")
    on = align >= 0
    counts = (slot_ids >= 0).sum(1).reshape(-1, 2)
    if not bool((counts == on.sum(1)[:, None]).all()):
        raise ValueError("align does not cover each menu's rows")
    # 补位先填 0 再做运算: -inf 减 -inf 是 nan, 即使事后被 where 丢掉, 反传时也会把 nan 带进梯度
    la = torch.log_softmax(gather_slot_logits(logits[0::2], slot_ids[0::2]), 1).masked_fill(~on, 0.0)
    lb = torch.log_softmax(gather_slot_logits(logits[1::2], slot_ids[1::2]), 1)
    lb = lb.gather(1, align.clamp_min(0)).masked_fill(~on, 0.0)
    lm = torch.logaddexp(la, lb) - math.log(2)
    term = 0.5 * (la.exp() * (la - lm) + lb.exp() * (lb - lm))
    return torch.where(on, term, torch.zeros_like(term)).sum(1).mean()


def contrast_margin_loss(logits: torch.Tensor, slot_ids: torch.Tensor, rows: dict[str, torch.Tensor],
                         margin: float) -> torch.Tensor:
    """原题与改动题的成对对数几率差损失 (batch.contrast_rows 给 rows). 每一行 d = log p(B) - log p(A), 只在菜单上比
    (差与分母无关); 一组的差 Δ = 答 B 那些行的 d 平均 - 答 A 那些行的 d 平均, 损失 softplus(margin - Δ), 按组平均.
    两份材料共有的特征在 Δ 里抵消; 模型给两道题一样的输出时 Δ = 0, 损失 softplus(margin)."""
    r = rows["row"].to(logits.device)
    slots = gather_slot_logits(logits[r], slot_ids[r])
    d = slots.gather(1, rows["pos_b"].to(logits.device)[:, None]) - slots.gather(1, rows["pos_a"].to(logits.device)[:, None])
    d = d.squeeze(1)
    g, is_b = rows["group"].to(logits.device), rows["is_b"].to(logits.device)
    n = int(rows["group"].max()) + 1
    sign = is_b.to(d.dtype) * 2 - 1
    count_b = torch.zeros(n, device=d.device, dtype=d.dtype).index_add_(0, g, is_b.to(d.dtype))
    count_a = torch.zeros(n, device=d.device, dtype=d.dtype).index_add_(0, g, (~is_b).to(d.dtype))
    weight = torch.where(is_b, 1 / count_b[g], 1 / count_a[g])
    gap = torch.zeros(n, device=d.device, dtype=d.dtype).index_add_(0, g, sign * weight * d)
    return F.softplus(margin - gap).mean()


def score_emd_loss(logits: torch.Tensor, slot_ids: torch.Tensor, levels: torch.Tensor,
                   target: torch.Tensor) -> torch.Tensor:
    """评分题的分级距离项. levels (batch.score_levels) 给每行的级别, 非评分题全是 -1.
    每道评分题: 菜单 softmax 后按级别排好, EMD = Σ_j (CDF_p(j) - CDF_t(j))², j 到倒数第二级 (最后一级两边都是 1).
    返回 各评分题 EMD 之和 / 整批行数 (按题数加权, 非评分题记 0), 没有评分题时是 0."""
    rows = (levels >= 0).any(1)
    if not rows.any():
        return logits.new_zeros(())
    lv = levels[rows]
    p = torch.softmax(gather_slot_logits(logits[rows].float(), slot_ids[rows]), dim=-1)
    t = target[rows].to(p.dtype)
    n_levels = int(lv.max()) + 1
    idx = lv.clamp_min(0)
    keep = (lv >= 0).to(p.dtype)
    p_lv = torch.zeros(p.shape[0], n_levels, dtype=p.dtype, device=p.device).scatter_add_(1, idx, p * keep)
    t_lv = torch.zeros_like(p_lv).scatter_add_(1, idx, t * keep)
    gap = (p_lv.cumsum(1) - t_lv.cumsum(1))[:, :-1]
    return (gap ** 2).sum() / logits.shape[0]


def menu_hit_counts(
    logits: torch.Tensor, slot_ids: torch.Tensor, target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """训练批上的正确率读数, 返回 (答对几道, 算了几道). 模型的选择是菜单 k 行里 logit 最高的那一行
    (菜单外的 D 码、普通 token 不参与, 与评估时的 accuracy 同一种读法); 目标 target (B, K) 是 collate 给的分布,
    平滑之前. 选中的那一行在 target 上是最大值 (并列最大时选中其中任意一行都算) 就是答对.
    target 在菜单上处处相等的题 (文本没提、标成均匀的那些) 没有答案, 不计入分母."""
    on = slot_ids >= 0
    pick = gather_slot_logits(logits, slot_ids).argmax(1, keepdim=True)
    top = target.masked_fill(~on, float("-inf")).amax(1)
    low = target.masked_fill(~on, float("inf")).amin(1)
    scored = top - low > 1e-6
    hit = (target.gather(1, pick).squeeze(1) >= top - 1e-6) & scored
    return hit.sum(), scored.sum()


def menu_hits(logits: torch.Tensor, slot_ids: torch.Tensor, target: torch.Tensor) -> tuple[int, int]:
    """Host-facing accuracy counts; training batches the device counts with its other metrics."""
    hits, scored = menu_hit_counts(logits, slot_ids, target)
    return int(hits), int(scored)


def expected_reward_loss(
    kind: str, logits: torch.Tensor, slot_ids: torch.Tensor, reward: torch.Tensor, d_ids: list[int],
    reduction: str = "mean",
) -> torch.Tensor:
    """期望奖励损失 -Σ p_i · r_i (vague 方向): reward (B, K) 与 slot_ids 平行, 每行一个 0/1 奖励.
    概率落在任何 r=1 的行上都不罚, 落在 r=0 的行上才罚; r=1 的几行之间没有相互推挤的梯度.
    分母按 kind (同 menu_log_probs). reduction="none" 返回每题一个值."""
    p = menu_log_probs(kind, logits, slot_ids, d_ids).exp()
    per = -torch.where(reward > 0, reward * p, torch.zeros_like(p)).sum(1)
    return per if reduction == "none" else per.mean()


def training_loss(
    kind: str, logits: torch.Tensor, slot_ids: torch.Tensor, gold: torch.Tensor, d_ids: list[int],
    target: torch.Tensor | None = None, reward: torch.Tensor | None = None, reward_row: torch.Tensor | None = None,
) -> torch.Tensor:
    """训练循环用的损失. menu = 分母只有菜单 k 个槽; all-slots = 全部 D 槽; vocab = 整个词表.
    target 给了就对这个分布求交叉熵 (软标签、标签平滑); 不给就只认 gold, 与加 target 之前逐位相同.
    reward_row (B,) 有 True 时, 那几行换成期望奖励损失 (expected_reward_loss, 奖励在 reward 里), 其余行照旧,
    整批按行平均; 没有奖励行时与不给这两个参数逐位相同."""
    if reward_row is not None and bool(reward_row.any()):
        tgt = target if target is not None else F.one_hot(gold, slot_ids.shape[1]).to(logits.dtype)
        logp = menu_log_probs(kind, logits, slot_ids, d_ids)
        ce = -torch.where(tgt > 0, tgt * logp, torch.zeros_like(logp)).sum(1)
        rw = expected_reward_loss(kind, logits, slot_ids, reward, d_ids, reduction="none")
        return torch.where(reward_row, rw, ce).mean()
    if target is not None:
        return target_cross_entropy(kind, logits, slot_ids, target, d_ids)
    if kind == "menu":
        return slot_cross_entropy(logits, slot_ids, gold)
    if kind == "all-slots":
        return all_slot_cross_entropy(logits, slot_ids, gold, d_ids)
    if kind == "vocab":
        return vocab_cross_entropy(logits, slot_ids, gold)
    raise ValueError(f"unknown loss {kind!r}; expected one of {LOSSES}")


def answer_mass(
    logits: torch.Tensor, slot_ids: torch.Tensor, d_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """格式遵从的三个读数, 都在全词表 softmax 下量. 训练目标只在 k 个槽上归一, 管不到这里.

    m_answer   这条样本菜单里 k 个槽的概率之和 —— 与 baseline 脚本的 m_answer 同一个量
    m_offmenu  其余 D 槽的概率之和: 说了 D-token 但指向菜单里没有的位置
    top1_in    全词表 argmax 是不是菜单里的槽, 即自由贪心解码会不会吐出合法答案
    """
    p = torch.softmax(logits.float(), dim=-1)
    m = (p.gather(1, slot_ids.clamp_min(0)) * (slot_ids >= 0)).sum(1)
    all_d = p[:, torch.tensor(d_ids, device=logits.device)].sum(1)
    top1_in = (logits.argmax(-1, keepdim=True) == slot_ids).any(1)
    return m, all_d - m, top1_in


def branch_ce(lp1: torch.Tensor, lp2: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """逐分支的 D1 / D2 交叉熵 (dual 读出第一阶段): 选项 i 的目标是 t_i 份 D1、1 - t_i 份 D2.
    lp1 / lp2: (B, K) 整个词表上的 log P(D1) / log P(D2); target: (B, K) 菜单上的目标概率; valid: (B, K).
    每道题正、负两部分各自按权重归一后各占一半 (1 对 255 的意图题不会被 D2 压倒); 没有负部分的题 (单选项) 只算正部分.
    返回各题平均."""
    t = target.float() * valid
    n = (1 - target.float()) * valid
    pos = -(t * lp1).sum(-1) / t.sum(-1).clamp_min(1e-12)
    neg_mass = n.sum(-1)
    neg = -(n * lp2).sum(-1) / neg_mass.clamp_min(1e-12)
    per = torch.where(neg_mass > 0, 0.5 * pos + 0.5 * neg, pos)
    return per.mean()
