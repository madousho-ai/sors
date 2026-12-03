"""训练循环. 每一步的菜单都是现组的: 同一条 query 每次见到的选项集和位置都不同.

train() 不认识数据集: 拿一个 sample_fn (给 n 和 rng, 还 n 条 MenuExample) 和若干 EvalSet.
评估点上的打分与指标在 sors.evaluation.scoring, 这里只决定什么时候评、评哪些.
单数据集、双数据集混合、只评估不训练 (steps=0), 都是调用方组 sample_fn 的事.
"""

from __future__ import annotations

import functools
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch

from sors.core.batch import (collate, contrast_rows, contrast_units, pair_alignment, score_levels, token_groups,
                             trim_left_padding)
from sors.core.menu import MenuExample, arrangements
from sors.core.model import decision_logits, grouped_last_logits, last_logits, select_batch, trainable_param_groups
from sors.core.decision import architecture_config
from sors.core.prompt import DEFAULT_LAYOUT
from sors.evaluation.scoring import EvalSet, consistency_eval, evaluate
from sors.training.loss import (consistency_js, contrast_margin_loss, gather_slot_logits, menu_hit_counts, score_emd_loss,
                                smooth_target, training_loss)
from sors.training.cot import cot_batch, cot_lm_loss
from sors.training.monitor import ParamDrift, writeback_blocks
from sors.training.prefetch import device_prefetch, prefetch_batches, validate_data_preparation
from sors.training.schedule import lr_scale

SampleFn = Callable[[int, random.Random], list[MenuExample]]


@dataclass
class TrainConfig:
    steps: int = 300
    batch_size: int = 8
    k_max: int = 16
    max_length: int = 512
    lr_lora: float = 1e-4
    lr_embed: float = 1e-3
    lr_decision: float | None = None  # 新增决策层单独的学习率; None = 跟主干共用 lr_lora (旧行为)
    head_start: int | None = None  # dual 读出: 前 head_start 步只训逐分支 D1/D2 (第一阶段), 之后切到标量头
    branch_weight: float = 1.0  # dual 读出第二阶段里逐分支 D1/D2 项的权重 (0 = 只用选项间 softmax)
    token_mass_weight: float = 0.0  # token 读出 (DecisionConfig.readout="token") 时 -log(P(D1)+P(D2)) 的权重; 0 = 不加
    train_slot_rows: bool = True  # 放开的 token 行 (D 行 + 类型 / 上下文行) 是否训练; candidate 提示里不用 D token 时关掉
    weight_decay: float = 0.0
    max_grad_norm: float | None = None  # 全局梯度范数上限, 见 clip_gradients; None = 不裁剪 (旧行为)
    optimizer: str = "adamw"  # OPTIMIZERS: adamw 是 torch 的 AdamW; adamw8bit 是 bitsandbytes 的 8-bit 状态版, 只在 CUDA 上
    lr_schedule: str = "constant"  # constant | cosine
    warmup_steps: int = 0
    layout: str = DEFAULT_LAYOUT  # context-first | menu-first | chat
    type_marker: bool = False  # 'Question (<|bool|>):' 里带类型 token
    context_marker: bool = False  # state 两头包 <|context_start|> <|context_end|>, 超长只截包裹里的 state
    loss: str = "all-slots"  # loss.LOSSES: vocab 整个词表; all-slots 全部 D 槽; menu 菜单 k 个槽. scripts/train.py 总是显式传, 默认 vocab
    label_smoothing: float = 0.0  # 目标分布里摊到菜单各行的份额, 见 loss.smooth_target; 0 = 不平滑
    consistency: float = 0.0  # 一致性项的权重 λ, 见 step_loss; > 0 时 sample_fn 要给成对的题 (menu.with_partners)
    contrast_weight: float = 0.0  # 原题/改动题成对损失的权重, 见 contrast_term; 0 = 不算
    contrast_margin: float = 2.0  # 成对损失要求的对数几率差间隔 m
    contrast_qtypes: tuple[str, ...] | None = None  # 成对损失只算这些题型的配对; None = 全部
    score_emd: float = 0.0  # 评分题分级距离项 (loss.score_emd_loss) 的权重; 0 = 不算
    cot_weight: float = 0.0  # 计算过程语言模型损失 (training.cot) 的权重; 0 = 不算, 批里也不带 cot 张量
    distill_weight: float = 0.0  # 蒸馏式内化 (training.distill) 里学生读出贴老师读出的权重; 0 = 不蒸馏, 批里也不带 trace
    teacher_weight: float = 1.0  # 蒸馏时老师分支 (前缀 + 计算过程 + 选项) 自己的答案损失权重
    distill_fade: tuple[float, float] | None = None  # 逐步内化 (distill.trace_keep): 老师读的计算过程从右往左删的起止 (总步数比例)
    latent_curriculum: tuple[float, float] | None = None  # 隐式推理课程 (training.latent_curriculum) 的起止 (总步数比例); None = 不用
    latent_lm_weight: float = 1.0  # 隐式推理课程里还没换掉的计算过程文字的下一个词损失权重
    null_prior: float = 0.0  # 空输入先验项 (training.null_prior) 的权重; 0 = 不算, 批里也不带 null_ 张量
    eval_every: int = 100
    initial_eval: bool = True  # 开训前 (step 0) 先评一次; False 跳过. steps == 0 (只评估) 时照评
    save_every: int = 0  # 每隔几步交一次存档给 train() 的 on_checkpoint, 最后一步除外 (调用方另存); 0 = 途中不存
    probe_size: int = 200  # 训练中的评估点每个评估集抽几道题, 见 probe_passes
    probe_passes: int = 5  # 每道题排成几种随机的样子 (行打乱、码随机), 训练中与最后一步都用这个数
    micro_batches: int = 1  # 每步的 prompt 按长度分几组各自前向 (model.grouped_last_logits); 1 = 整批一次, 旧行为
    micro_tokens: int = 0  # > 0 时改按补齐后的 token 预算分组 (batch.token_groups), micro_batches 不再起作用
    log_every: int = 20
    seed: int = 0
    accumulate_gradients: bool = False  # 每组立即反传，保持一个逻辑 batch 一次更新
    candidate_prefix_cache: str = "off"  # CLI defaults new candidates to auto; old configs retain full forwards.
    data_workers: int = 2  # 后台 CPU 分词/组批线程；0 = 同步准备
    data_prefetch: int = 2  # 最多提前准备的批数，独立于有效 batch 与 micro_batches
    data_backend: str = "process"  # process: 子进程准备, 不与训练线程抢 GIL; thread: 训练进程内的线程
    device_prefetch: int = 1  # CUDA 上提前几批锁页并在副 stream 上拷进显存; 0 = 用到时才拷

OPTIMIZERS = ("adamw", "adamw8bit")


def full_precision_params(m) -> list[torch.nn.Parameter]:
    """8-bit 优化器下仍用 32 位动量的参数: D 码行 (从零学起、lr 是主干的 100 倍, 8-bit 优化器论文指出
    嵌入一类参数最容易被量化弄得不稳) 和决策模型在主干外新增的层. 两样合起来只有几百万参数."""
    decision = getattr(m, "decision_config", None) is not None
    return [p for n, p in m.named_parameters()
            if p.requires_grad and (n.endswith(".rows") or (decision and not n.startswith("base.")))]


def make_optimizer(name: str, groups: list[dict], weight_decay: float,
                   full_precision: list[torch.Tensor] = ()) -> torch.optim.Optimizer:
    """adamw8bit 把 Adam 的两份动量存成分块量化的 uint8 (每参数 2 字节, fp32 是 8 字节),
    全参训练时省下的显存最多. 元素少于 4096 的张量 bitsandbytes 自己留在 32 位;
    full_precision 里的参数也留在 32 位. adamw 忽略 full_precision, 它本来全是 32 位."""
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=weight_decay)
    if name == "adamw8bit":
        import bitsandbytes as bnb  # gpu 依赖组里才有

        opt = bnb.optim.AdamW8bit(groups, weight_decay=weight_decay)
        # bitsandbytes 的覆盖默认记在进程级单例里, 按 id(p) 查; 换成这个优化器私有的一份,
        # 免得别的优化器 (测试里一个进程建好几个) 拿到同一个 id 的新参数也被改成 32 位
        mng = bnb.optim.GlobalOptimManager.__new__(bnb.optim.GlobalOptimManager)
        mng.initialize()
        for p in full_precision:
            mng.pid2config[id(p)] = {"optim_bits": 32}
        opt.mng = mng
        return opt
    raise ValueError(f"unknown optimizer {name!r}; choose from {OPTIMIZERS}")


EXECUTION_ONLY = ("micro_batches", "micro_tokens", "accumulate_gradients", "data_workers", "data_prefetch",
                  "data_backend", "device_prefetch", "initial_eval")  # 只影响执行方式, 续跑时可以改


class Fp32Master:
    """低精度 (bf16 / fp16) 的可训参数各配一份 fp32 主权重, 优化器只更新主权重.

    bf16 在 1.0 附近的间距是 2^-8, 单步 1e-5 量级的改动直接写回 bf16 会被舍入掉, 权重原地不动;
    在 fp32 上累积, 攒够一个间距 bf16 那份才跟着变. 全参时的 bf16 主干要这个.
    fp32 的参数原样留在 params 里 (peft 的 LoRA 权重本来就是 fp32), 旧 run 逐位不变.

    每步: backward 之后 pull_grads() 把梯度搬到主权重上 (模型上那份清掉, 否则下一次 backward 累加上去),
    opt.step() 之后 push() 把主权重写回模型."""

    def __init__(self, params: list[torch.Tensor]):
        self.pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.params: list[torch.Tensor] = []
        for p in params:
            if p.dtype in (torch.bfloat16, torch.float16):
                w = p.detach().float().clone().requires_grad_(True)
                self.pairs.append((p, w))
                self.params.append(w)
            else:
                self.params.append(p)

    def pull_grads(self) -> None:
        for p, w in self.pairs:
            w.grad = None if p.grad is None else p.grad.float()
            p.grad = None

    @torch.no_grad()
    def push(self) -> None:
        for p, w in self.pairs:
            p.copy_(w)

def clip_gradients(params, max_norm: float | None) -> float:
    """全部参数的梯度合起来算一个 L2 范数; 给了上限且超过时按同一比例缩到上限. 返回裁剪前的范数.
    在主权重上做 (pull_grads 之后), 与更新看到的是同一份梯度."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))
    if max_norm is not None:
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(scale.to(g.dtype))
    return float(norm)


def scalar_items(prefix: str, d: dict) -> list[tuple[str, float]]:
    """把 evaluate() 的结果拍平成 TensorBoard 标量: 嵌套 dict 接成 a/b/c, None 丢掉."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += scalar_items(f"{prefix}/{k}", v)
        elif v is not None:
            out.append((f"{prefix}/{k}", v))
    return out


def probe_passes(examples: list[MenuExample], size: int, passes: int, key: str) -> list[list[MenuExample]]:
    """训练中每个评估点都用的那一套: 抽 size 道 (不够就全部, 顺序照旧), 排成 passes 种随机的样子
    (menu.arrangements: 行打乱、码随机). 全由 key 定死, 整场训练每个评估点比的都是同一批题、同样的排法,
    曲线上两点的差别只来自模型. 用自己的 rng, 不动训练抽题的那一个."""
    rng = random.Random(key)
    if len(examples) > size:
        examples = [examples[i] for i in sorted(rng.sample(range(len(examples)), size))]
    return arrangements(examples, passes, rng)


def eval_record(m, tok, d_ids, eval_sets: dict[str, EvalSet], probes: dict[str, list[list[MenuExample]]],
                cfg: TrainConfig, final: bool) -> dict:
    """一个评估点的读数, 按评估集名分:
      consistency       探针子集 (probe_passes) 上的一致性. 每个评估点都有
      final=True 时再加两样, 都用全量评估集:
      eval              部署形态 (连续编号) 下的 evaluate(): 正确率、NLL、校准等
      consistency_full  cfg.probe_passes 种随机排法下的一致性, 排法由 seed 和集名定死"""
    args = (cfg.k_max, cfg.max_length, cfg.layout, cfg.type_marker, cfg.context_marker)
    rec = {"consistency": {name: consistency_eval(m, tok, d_ids, probes[name], es.batch_size, *args, pos_class=es.pos_class)
                           for name, es in eval_sets.items()}}
    if final:
        rec["eval"] = {name: evaluate(m, tok, d_ids, es, *args) for name, es in eval_sets.items()}
        rec["consistency_full"] = {
            name: consistency_eval(m, tok, d_ids, arrangements(es.examples, cfg.probe_passes,
                                                               random.Random(f"full-{cfg.seed}-{name}")),
                                    es.batch_size, *args, pos_class=es.pos_class)
            for name, es in eval_sets.items()}
    return rec


def step_target(exs: list[MenuExample], b: dict, eps: float) -> torch.Tensor | None:
    """一步训练用的目标分布. 全是硬标签且不平滑时返回 None, 损失照旧只认 gold (旧 run 逐位复现);
    否则是 collate 给的 target (硬标签那几行是 one-hot), 再按 eps 在各自菜单上平滑."""
    if eps == 0 and all(ex.target is None for ex in exs):
        return None
    return smooth_target(b["target"], b["slot_ids"], eps)


def contrast_term(cfg: TrainConfig, exs: list[MenuExample], b: dict, logits: torch.Tensor) -> torch.Tensor | None:
    """原题与改动题的成对对数几率差损失 (loss.contrast_margin_loss), 乘权重之前. cfg.contrast_weight 0
    或批里没有可用的配对时是 None."""
    if cfg.contrast_weight <= 0:
        return None
    rows = contrast_rows(exs, cfg.contrast_qtypes)
    return None if rows is None else contrast_margin_loss(logits, b["slot_ids"], rows, cfg.contrast_margin)


def score_term(cfg: TrainConfig, exs: list[MenuExample], b: dict, logits: torch.Tensor,
               target: torch.Tensor | None = None) -> torch.Tensor | None:
    """评分题的分级距离项 (乘权重之前), 按整批题数平均. cfg.score_emd 0 时是 None.
    目标分布用 b["target"] (软标签原样, 不加标签平滑)."""
    if cfg.score_emd <= 0:
        return None
    levels = score_levels(exs, b["slot_ids"].shape[1]).to(logits.device)
    return score_emd_loss(logits, b["slot_ids"], levels, b["target"] if target is None else target)


def score_item_emd(cfg: TrainConfig, exs: list[MenuExample], b: dict, logits: torch.Tensor) -> float | None:
    """日志用: 这一批每道评分题的 EMD 平均. score_term 是除以整批题数的那个量, 这里换算回每道评分题."""
    emd = score_term(cfg, exs, b, logits)
    n_score = sum(ex.qtype == "score" for ex in exs)
    return None if emd is None or not n_score else float(emd) * len(exs) / n_score


def step_loss(
    cfg: TrainConfig, exs: list[MenuExample], b: dict, logits: torch.Tensor, d_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """一步的 (总损失, 交叉熵, JS). 交叉熵是 training_loss, 对 batch 里每一条取平均.
    cfg.consistency > 0 时 exs 必须是 menu.with_partners 排好的 [a, a', b, b', ...], 总损失再加
    consistency · consistency_js (两种排法按描述对齐后的 JS, 按对平均); 不成对就报 ValueError.
    consistency 0 时 JS 是 None、总损失就是交叉熵那个张量."""
    ce = training_loss(cfg.loss, logits, b["slot_ids"], b["gold"], d_ids,
                       target=step_target(exs, b, cfg.label_smoothing), reward=b.get("reward"), reward_row=b.get("reward_row"))
    margin = contrast_term(cfg, exs, b, logits)
    total = ce if margin is None else ce + cfg.contrast_weight * margin
    emd = score_term(cfg, exs, b, logits)
    total = total if emd is None else total + cfg.score_emd * emd
    if cfg.consistency <= 0:
        return total, ce, None
    align = pair_alignment(exs, b["slot_ids"].shape[1]).to(logits.device)
    js = consistency_js(logits, b["slot_ids"], align)
    return total + cfg.consistency * js, ce, js


def _metric_tensor(ce, js, logits, slots, target, noul_mask=None):
    """Keep reporting detached on-device until one bulk read at the step boundary.

    Float64 preserves the original scalar values for the same Python weighted
    accumulation; it changes neither the loss graph nor its reduction order.
    """
    hits, count = menu_hit_counts(logits.detach(), slots, target)
    values = (ce, js if js is not None else ce.new_zeros(()), hits, count)
    if noul_mask is not None:
        q = gather_slot_logits(logits.detach(), slots).softmax(-1)
        conf = q.max(-1).values.to(torch.float64)
        # bool 的两类分布中 max(q) >= .8 等价于 P(yes) >= .8 或 <= .2, 与行序无关.
        values += (conf.sum(), conf.new_tensor(len(conf)), ((conf >= 0.8) & noul_mask).sum(), noul_mask.sum())
    return torch.stack([value.detach().to(torch.float64) for value in values])


def planned_groups(cfg: TrainConfig, lengths: list[int] | None, b: dict, unit=1):
    """cfg.micro_tokens > 0 时的分组 [(行, 宽度), ...], 行是设备上的下标; 否则 None, 沿用按组数均分.
    lengths 是 CPU 上每行的真实长度 (后台准备时算好); 没给就从设备读一次."""
    if cfg.micro_tokens <= 0:
        return None
    if lengths is None:
        lengths = b["attention_mask"].sum(1).tolist()
    device = b["input_ids"].device
    return [(torch.tensor(rows, device=device), int(max(lengths[r] for r in rows)))
            for rows in token_groups(lengths, cfg.micro_tokens, unit)]


def backward_groups(m, cfg: TrainConfig, exs: list[MenuExample], b: dict, d_ids: list[int],
                    lengths: list[int] | None = None, stats: dict | None = None):
    """完整 JS 配对一起分组，每组立即反传；调用方整步只清一次梯度、更新一次。

    CE 按 prompt、JS 按 pair 取平均，完整配对使二者均可乘本组 prompt 数 / 整批 prompt 数。
    返回整步的 detached CE、JS、hits、n，各组的计算图在循环内释放。
    cfg.micro_tokens > 0 时按 token 预算分组 (见 planned_groups), 配对不拆开。
    cfg.distill_weight > 0 时 (training.distill) 另加老师答案损失与学生贴老师的蒸馏项, 两者都按带计算过程的题数 /
    整批题数折算; stats 给了就写入整步的 teacher_ce / distill (各按带计算过程的题平均), teacher_hits / teacher_n.
    """
    size = len(exs)
    distilling = cfg.distill_weight > 0
    teacher_parts = []
    paired = cfg.consistency > 0
    width = 2 if paired else 1
    if size == 0 or size % width or cfg.micro_batches < 1:
        raise ValueError("empty batch, incomplete consistency pairs, or invalid micro_batches")
    alignment = pair_alignment(exs, b["slot_ids"].shape[1]).to(b["input_ids"].device) if paired else None
    noul_mask = b.get("noul_mask") if stats is not None else None
    if stats is not None and noul_mask is None:  # 独立调用者可直接交 collate 的批; train 已在 CPU 后台备好
        noul_mask = torch.tensor([ex.qtype == "bool" for ex in exs], device=b["input_ids"].device)
    target = step_target(exs, b, cfg.label_smoothing)
    contrasts = contrast_rows(exs, cfg.contrast_qtypes) if cfg.contrast_weight > 0 else None
    levels = score_levels(exs, b["slot_ids"].shape[1]).to(b["input_ids"].device) if cfg.score_emd > 0 else None
    spans = contrast_units(exs, width) if contrasts is not None else width
    if contrasts is not None and cfg.micro_tokens <= 0 and cfg.micro_batches > 1:
        raise ValueError("the contrast loss with accumulated groups needs --micro-tokens (pairs stay in one group)")
    plan = planned_groups(cfg, lengths, b, spans)
    if plan is None:
        lengths_t = b["attention_mask"].sum(1).reshape(-1, width).max(1).values
        order = torch.argsort(lengths_t, descending=True, stable=True)
        plan = [((units[:, None] * width + torch.arange(width, device=units.device)).flatten(), None)
                for units in torch.tensor_split(order, min(cfg.micro_batches, len(order)))]
    reports, weights, margin_parts, emd_parts, mass_parts, branch_parts, lm_parts = [], [], [], [], [], [], []
    lm_tokens = int(b["latent_text_mask"].sum()) if "latent_text_mask" in b else 0  # 整批文字 token 数 (CPU 上备好时不读设备)
    dual = getattr(getattr(m, "decision_config", None), "readout", "scorer") == "dual"
    stage_one = dual and not m.head_active
    n_groups = int(contrasts["group"].max()) + 1 if contrasts is not None else 0
    for rows, text_width in plan:
        units = rows[::width].div(width, rounding_mode="floor")
        extra = branch_loss = None
        if distilling:
            from sors.training.distill import distill_outputs
            out = distill_outputs(m, select_batch(b, rows, text_width))
            logits = out["student_logits"]
            n_t = len(out["teacher_rows"])
            if n_t:
                t_target = None if target is None else target[rows][out["teacher_rows"]]
                t_ce = training_loss(cfg.loss, out["teacher_logits"], out["teacher_slots"],
                                     b["gold"][rows][out["teacher_rows"]], d_ids, target=t_target)
                t_metric = _metric_tensor(t_ce, None, out["teacher_logits"], out["teacher_slots"],
                                          b["target"][rows][out["teacher_rows"]])
                teacher_parts.append(torch.stack([t_ce.detach() * n_t, out["distill"].detach() * n_t,
                                                  t_metric[2], t_metric[3]]))
                extra = (cfg.teacher_weight * t_ce + cfg.distill_weight * out["distill"]) * (n_t / len(rows))
            del out
        elif getattr(m, "decision_config", None) is not None:
            logits = decision_logits(m, select_batch(b, rows, text_width))
            branch = m.pop_branch() if dual else None
            branch_loss = None
            if branch is not None:
                from sors.training.loss import branch_ce
                branch_loss = branch_ce(*branch, b["target"][rows], b["slot_ids"][rows] >= 0)
                branch_parts.append(branch_loss.detach() * len(rows))
                if not stage_one and cfg.branch_weight > 0:
                    extra = cfg.branch_weight * branch_loss
            lm = m.pop_latent_lm() if hasattr(m, "pop_latent_lm") else None
            if lm is not None:  # 文字损失按 token 平均: 本组 token 和 / 整批文字 token 数, 合起来就是整批平均
                lm_parts.append(lm[0].detach())
                if cfg.latent_lm_weight > 0:
                    term = cfg.latent_lm_weight * lm[0] / (lm_tokens * (len(rows) / size))
                    extra = term if extra is None else extra + term
            mass = m.pop_token_mass() if hasattr(m, "pop_token_mass") else None
            if mass is not None:
                mass_parts.append(mass.detach() * len(rows))
                if cfg.token_mass_weight > 0:
                    extra = cfg.token_mass_weight * mass if extra is None else extra + cfg.token_mass_weight * mass
        elif text_width is None:
            input_ids, mask = trim_left_padding(b["input_ids"][rows], b["attention_mask"][rows])
            logits = last_logits(m, input_ids, mask)
        else:
            logits = last_logits(m, b["input_ids"][rows][:, -text_width:], b["attention_mask"][rows][:, -text_width:])
        slots, gold, targets = b["slot_ids"][rows], b["gold"][rows], b["target"][rows]
        ce = training_loss(cfg.loss, logits, slots, gold, d_ids,
                           target=None if target is None else target[rows],
                           reward=b["reward"][rows] if "reward" in b else None,
                           reward_row=b["reward_row"][rows] if "reward_row" in b else None)
        js = consistency_js(logits, slots, alignment[units]) if paired else None
        weight = len(rows) / size
        loss = ce if js is None else ce + cfg.consistency * js
        if extra is not None:
            loss = loss + extra
        if levels is not None:  # 组内按行平均, 乘 weight 后就是整批 Σ EMD / 整批行数
            emd = score_emd_loss(logits, slots, levels[rows], targets)
            emd_parts.append(emd.detach() * len(rows))  # 本组评分题 EMD 之和
            loss = loss + cfg.score_emd * emd
        local = None
        if contrasts is not None:
            sub = [exs[i] for i in rows.tolist()]
            picked = contrast_rows(sub, cfg.contrast_qtypes)
            if picked is not None:
                local = contrast_margin_loss(logits, slots, picked, cfg.contrast_margin)
                share = (int(picked["group"].max()) + 1) / n_groups
                margin_parts.append(share * local.detach())
                # ce/js 乘了 weight 才反传, 成对项另按本组的配对数 / 整批配对数折算, 合起来与整批一次算相同
                loss = loss + cfg.contrast_weight * local * (share / weight)
        if stage_one:  # 第一阶段只有逐分支 D1/D2 项; 选项间 CE 照算, 只作日志
            loss = branch_loss
        (weight * loss).backward()
        reports.append(_metric_tensor(ce, js, logits, slots, targets,
                                      noul_mask=None if noul_mask is None else noul_mask[rows]))
        weights.append(weight)
        del logits, loss, ce, js, local, extra
    values = torch.stack(reports).cpu().tolist()
    if stats is not None:
        stats["calib"] = [sum(row[4] for row in values),
                          *[sum(int(row[i]) for row in values) for i in (5, 6, 7)]]
    if stats is not None and branch_parts:  # 逐分支 D1/D2 交叉熵, 各题平均
        stats["branch"] = float(torch.stack(branch_parts).sum().cpu()) / size
    if stats is not None and lm_parts:  # 隐式推理课程: 文字的下一个词损失, 整批按 token 平均 (乘权重之前)
        stats["latent_lm"] = float(torch.stack(lm_parts).sum().cpu()) / lm_tokens
    if stats is not None and mass_parts:  # 各选项 -log(P(D1)+P(D2)) 的整批平均 (按行数加权)
        stats["token_mass"] = float(torch.stack(mass_parts).sum().cpu()) / size
    if stats is not None and distilling:
        t = torch.stack(teacher_parts).sum(0).cpu().tolist() if teacher_parts else [0.0, 0.0, 0, 0]
        n_t = sum(int((ex.trace or "") != "") for ex in exs)
        stats.update(teacher_ce=t[0] / n_t if n_t else None, distill=t[1] / n_t if n_t else None,
                     teacher_hits=int(t[2]), teacher_n=n_t)
    ce_sum, js_sum = 0.0, 0.0
    # Python 3.12+ sum uses compensated floating-point accumulation. Keep the
    # original sequential += rounding while batching the device readback.
    for weight, row in zip(weights, values):
        ce_sum += weight * row[0]
        js_sum += weight * row[1]
    hits_sum, n_sum = (sum(int(row[i]) for row in values) for i in (2, 3))
    margin_sum = float(torch.stack(margin_parts).sum().cpu()) if margin_parts else None
    n_score = int((levels >= 0).any(1).sum()) if levels is not None else 0
    emd_mean = float(torch.stack(emd_parts).sum().cpu()) / n_score if n_score else None
    return ce_sum, js_sum if paired else None, hits_sum, n_sum, margin_sum, emd_mean


def null_prior_backward(m, cfg: TrainConfig, null: dict) -> float:
    """空输入先验项那一遍 (training.null_prior): null 是批里取出来的空输入菜单 (键已去掉 null_ 前缀).
    按 token 预算分组, 每组立即反传 cfg.null_prior · 本组份额 · loss, 梯度与决策项累加在同一次更新里.
    返回整批菜单的平均损失 (乘权重之前)."""
    from sors.training.null_prior import null_prior_loss

    costs, counted = null.pop("costs").tolist(), null.pop("rows")
    plan = planned_groups(cfg, costs, null) or [(torch.arange(len(costs), device=counted.device), None)]
    parts = []
    for rows, width in plan:
        logits = decision_logits(m, select_batch(null, rows, width))
        loss = null_prior_loss(logits, null["slot_ids"][rows], counted[rows])
        share = len(rows) / len(costs)
        (cfg.null_prior * share * loss).backward()
        parts.append(share * loss.detach())
        del logits, loss
    return float(torch.stack(parts).sum().cpu())


# 每个分支额外按几个 token 计. DeltaNet 每段至少一个 64-token 块, 每块一份递归状态 (16 头 x 128 x 128),
# 约合 128 个 token 的隐藏状态; 但梯度检查点下状态只在重算的那一层里短暂存在, 而 token 预算管的是 24 层
# 都要留下的层输入, 所以按 128 / 24 摊薄, 取 8. 取 128 时一步被切成 15 组 (minimal 5 组), 慢了约 3 倍.
BRANCH_STATE_TOKENS = 8
REFERENCE_STATE = 16 * 128 * 128  # 推出上面那个 8 的状态大小: Qwen3.5 0.8B / 2B 每层的 V 头 x head_k_dim x head_v_dim


def branch_state_tokens(config) -> int:
    """每个分支替递归状态记几个 token: 状态比 REFERENCE_STATE 大 (扩过 V 头或头维度) 就按比例放大,
    不比它大的、没有线性注意力的都记 BRANCH_STATE_TOKENS."""
    text = config.get_text_config()
    heads = getattr(text, "linear_num_value_heads", None)
    if heads is None:
        return BRANCH_STATE_TOKENS
    state = heads * text.linear_key_head_dim * text.linear_value_head_dim
    return max(BRANCH_STATE_TOKENS, -(-BRANCH_STATE_TOKENS * state // REFERENCE_STATE))


def _backbone_config(m):
    """主干的 config; 决策模型、peft 包装与裸 LM 都认."""
    if getattr(m, "decision_config", None) is not None:
        return m.decoder.config
    return (m.get_base_model() if hasattr(m, "get_base_model") else m).config


def batch_costs(batch: dict, architecture: str, state_tokens: int = BRANCH_STATE_TOKENS,
                latent_steps: int = 0) -> list[int]:
    """每行按 token 计的前向开销, 供 token_groups 控显存. candidate 的 attention_mask 只覆盖前缀,
    分支 token 与每个分支的递归状态 (state_tokens, 见 branch_state_tokens) 另算; 其余架构就是真实长度.
    latent_steps: 每个隐式位置 1 个 token, 外加它留下的一份递归状态 (sors.core.latent)."""
    lengths = batch["attention_mask"].sum(1).tolist()
    if architecture != "candidate":
        return lengths
    suffix = batch["suffix_attention_mask"].sum(-1)
    branches = (batch["slot_ids"] >= 0).sum(1)
    costs = [int(p) + int(s) + int(k) * state_tokens + latent_steps * (1 + state_tokens)
             for p, s, k in zip(batch["prefix_lengths"].tolist(), suffix.sum(1).tolist(), branches.tolist())]
    if "trace_attention_mask" in batch:  # 蒸馏: 计算过程一段 + 老师那套分支 (与学生分支同样多、同样长)
        trace = batch["trace_attention_mask"].sum(1).tolist()
        costs = [c + (t + int(s) + int(k) * state_tokens if t else 0)
                 for c, t, s, k in zip(costs, trace, suffix.sum(1).tolist(), branches.tolist())]
    return costs


def _prepare_batch(spec: tuple, sample, tokenizer):
    """后台准备一批. 模块级函数配 functools.partial, 子进程才拿得到."""
    d_ids, k_max, layout, max_length, type_marker, context_marker, architecture, *rest = spec
    cot_weight, paired, packed, distill, marker, state_tokens, latent_steps, null_prior = \
        (list(rest) + [0.0, False, False, False, False, BRANCH_STATE_TOKENS, 0, False][len(rest):])[:8]
    examples, after_sampling = sample
    # 打包前向只读前缀与选项续写; 逐选项完整分支不必准备、序列化、拷进显存
    batch = collate(examples, tokenizer, d_ids, k_max, layout, max_length, type_marker, context_marker,
                    architecture=architecture, option_branches=not packed, traces=distill, option_marker=marker)
    batch["noul_mask"] = torch.tensor([ex.qtype == "bool" for ex in examples], dtype=torch.bool)
    if cot_weight > 0:  # 语言模型那一遍的张量也在后台准备, 随批一起拷进显存; 训练线程用之前从批里取走
        batch.update(cot_batch(examples, tokenizer, d_ids, layout, max_length, type_marker, context_marker,
                               paired=paired, architecture=architecture))
    # 每行真实长度在这里算成 CPU 整数, 训练线程按 token 预算分组时不必读设备
    costs = batch_costs(batch, architecture, state_tokens, latent_steps)
    if null_prior:  # 空输入先验项的菜单也在后台准备 (training.null_prior), 键带 null_ 前缀, 训练线程用之前取走
        from sors.training.null_prior import null_prior_batch
        null = null_prior_batch(examples, tokenizer, d_ids, k_max, layout, max_length, type_marker, context_marker,
                                architecture, option_branches=not packed)
        if null:
            plain = {k.removeprefix("null_"): v for k, v in null.items()}
            null["null_costs"] = torch.tensor(batch_costs(plain, architecture, state_tokens))
            batch.update(null)
    return batch, examples, after_sampling, costs


def train(
    m, tok, d_ids: list[int], sample_fn: SampleFn, eval_sets: dict[str, EvalSet],
    cfg: TrainConfig, log_path=None, writer=None, guard=None, on_checkpoint: Callable[[int], None] | None = None,
    *, resume: dict | None = None, on_state: Callable[[dict], None] | None = None, stop_after: int | None = None,
) -> list[dict]:
    """跑 cfg.steps 步 (0 = 只评估). 返回评估记录. 每条记录也追加写到 log_path.

    评估点是 step 0 与每 eval_every 步, 以及最后一步. 每个评估点都跑探针 (eval_record 的 consistency):
    每个评估集固定抽 cfg.probe_size 道, 固定 cfg.probe_passes 种随机排法. 最后一步 (steps 0 时就是 step 0)
    再跑全量的 eval 与 consistency_full.

    on_checkpoint(step): cfg.save_every > 0 时, 每 save_every 步做完 (同一步有评估就在评估之后) 叫一次,
    由调用方把 m 存下来. 最后一步不叫, 训练结束后调用方本来就存.

    resume: 完整状态或旧权重恢复的 {step, history}；sample_fn 必须是尚未推进的原数据管线。
    cfg.steps 始终是原目标步数。stop_after 只限制本次执行的更新次数，完整更新后可由 on_state 存档。
    on_state 在 save_every 边界及本次末步收到模型、master、optimizer、RNG 和统计窗口；应同步复制/写盘。
    原采样器内部状态通过完整重放 step 次采样调用重建，native 状态额外校验采样 RNG 一致。

    writer: torch.utils.tensorboard.SummaryWriter, 可选. 标量:
      train/loss, train/lr_*        每 log_every 步. train/loss 只是交叉熵, 与加一致性项之前的 run 同一个量
      train/accuracy                每 log_every 步, 这几步训练批上的正确率 (loss.menu_hits: 菜单上 logit 最高的一行
                                    是不是目标分布的最大行; 均匀标签的题不计). 批里是打乱过、换过码的题, 成对时两份都算
      train/js                      cfg.consistency > 0 时, 成对题的 JS (乘 λ 之前)
      train/contrast_margin         cfg.contrast_weight > 0 时, 原题/改动题成对损失 (乘权重之前)
      train/score_emd               cfg.score_emd > 0 时, 每道评分题的分级距离 EMD 平均 (乘权重、除整批题数之前)
      train/conf_mean               每 log_every 步, 训练批上原始 T=1 菜单分布的首选置信度平均
      train/noul_decisive_rate      同上, bool 题中 P(yes) >= .8 或 <= .2 的比例; 窗口里有 bool 题时记录
      train/cot_loss                cfg.cot_weight > 0 时, 计算过程的语言模型损失 (乘权重之前; 批里有带 cot 的题才算)
      train/cot_key_loss            同上, 只算关键 token (算式结果、比较、条件成立与否、选中的选项; training.cot.key_spans)
      train/cot_rest_loss           同上, 其余 token; 两项都按 token 平均, 只进日志
      train/latent_lm               cfg.latent_curriculum 时, 还没换成隐式位置的计算过程文字的下一个词损失 (按 token 平均, 乘权重之前)
      train/latent_stage            同上, 当前课程阶段 (0 = 计算过程全是文字, latent_steps = 全是隐式位置)
      train/null_prior              cfg.null_prior > 0 时, 空输入菜单各行分数离均匀的 KL (training.null_prior, 乘权重之前)
      consistency/<set>/<metric>    每个评估点, 探针子集上的 accuracy / agree / js
      eval/<set>/<metric>           最后一步, 全量评估集的正确率那一套 (与旧 run 的同名标量同一个量)
      consistency_full/<set>/<metric>  最后一步, 全量评估集的一致性
      <group>/<set>/calib/...       上述三组评估各自的整集置信度与 choice/noul/score 校准指标
      sys/tctl_c, sys/thermal_waits 温度与被温度闸拦下的次数
    guard: ThermalGuard, 可选. 每步之前和每次评估之前各问一次.

    log_path 的每条记录另有 train_accuracy / train_accuracy_n: 上一个评估点以来全部训练题上的正确率与题数
    (step 0 还没训练, 是 None / 0).
    train_conf_mean / train_conf_n 与 train_noul_decisive_rate / train_noul_n 同样覆盖上一个评估点以来的训练题.
    """
    # sample_fn 必须是新建的原版本管线。重建全部采样调用，包含 queue、码计数、问法与配对的随机流。
    validate_data_preparation(cfg.data_workers, cfg.data_prefetch, cfg.data_backend)
    if cfg.device_prefetch < 0:
        raise ValueError("device_prefetch must be nonnegative")
    if cfg.micro_tokens < 0:
        raise ValueError("micro_tokens must be nonnegative")
    architecture = architecture_config(m)
    if architecture["kind"] == "candidate":
        m.set_candidate_prefix_cache(cfg.candidate_prefix_cache)
    if resume and resume.get("architecture", {"kind": "slots"}) != architecture:
        raise ValueError("resume architecture differs from the saved decision model")
    if architecture["kind"] != "slots" and cfg.loss != "menu":
        raise ValueError("decision architectures define a menu distribution; use loss='menu'")
    start = int(resume["step"]) if resume else 0
    if not 0 <= start <= cfg.steps or (stop_after is not None and stop_after < 1):
        raise ValueError("invalid completed step or stop_after")
    if cfg.optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}; choose from {OPTIMIZERS}")
    if resume and "config" in resume:
        # 加 optimizer 之前的存档全是 AdamW 训的
        saved = {"optimizer": "adamw", **resume["config"]}
        changed = {k for k, v in saved.items()
                   if k not in EXECUTION_ONLY
                   and asdict(cfg).get(k) != v}
        if changed:
            raise ValueError(f"resume config changed: {sorted(changed)}")
    end = cfg.steps if stop_after is None else min(cfg.steps, start + stop_after)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    for i in range(start):
        sample_fn(cfg.batch_size, rng)
        if (i + 1) % 250 == 0:
            print(f"resume: restored sampling through step {i + 1}/{start}", flush=True)
    if resume and "rng" in resume and rng.getstate() != resume["rng"]:
        raise ValueError("sampler replay diverged: verify original data, code, arguments and Python version")
    history: list[dict] = list(resume.get("history", [])) if resume else []
    log_f = open(log_path, "a") if log_path else None
    waits = resume.get("waits", 0) if resume else 0
    since_eval = list(resume.get("since_eval", [0, 0])) if resume else [0, 0]
    since_eval_calib = list(resume.get("since_eval_calib", [0.0, 0, 0, 0])) if resume else [0.0, 0, 0, 0]
    probes = {name: probe_passes(es.examples, cfg.probe_size, cfg.probe_passes, f"probe-{cfg.seed}-{name}")
              for name, es in eval_sets.items()}

    def tctl() -> float | None:
        return guard.read() if guard else None

    def do_eval(step: int, train_loss: float | None, final: bool):
        nonlocal waits
        if guard:
            waits += guard.wait()
        hits, n = since_eval
        since_eval[:] = [0, 0]
        rec = {"step": step, "train_loss": train_loss, "train_accuracy": hits / n if n else None,
               "train_accuracy_n": n, "t": round(time.time() - t0, 1), "tctl_c": tctl(), "thermal_waits": waits}
        conf_sum, conf_n, decisive, noul_n = since_eval_calib
        rec.update(train_conf_mean=conf_sum / conf_n if conf_n else None, train_conf_n=conf_n,
                   train_noul_decisive_rate=decisive / noul_n if noul_n else None, train_noul_n=noul_n)
        since_eval_calib[:] = [0.0, 0, 0, 0]
        rec["drift"] = drift.ratios()
        rec.update(eval_record(m, tok, d_ids, eval_sets, probes, cfg, final))
        if writer:
            writer.add_scalar("train/drift/backbone", rec["drift"]["backbone"], step)
            for group in ("consistency", "eval", "consistency_full"):
                for name, r in rec.get(group, {}).items():
                    for tag, v in scalar_items(f"{group}/{name}", r):
                        writer.add_scalar(tag, v, step)
            if rec["tctl_c"] is not None:
                writer.add_scalar("sys/tctl_c", rec["tctl_c"], step)
            writer.add_scalar("sys/thermal_waits", waits, step)
            writer.flush()
        history.append(rec)
        line = json.dumps(rec)
        print(line, flush=True)
        if log_f:
            log_f.write(line + "\n")
            log_f.flush()

    elapsed = resume.get("elapsed", history[-1].get("t", 0) if history else 0) if resume else 0
    t0 = time.time() - elapsed
    m.train()
    drift = None if resume else ParamDrift(m)  # 新训练的起点在第 0 步评估之前; 续训的等拷回权重后再建
    # 读出阶段要在 step 0 评估之前定好: dual 读出第一阶段的分数是 lm_head 上的对数几率, 不是没训过的标量头
    readout = getattr(getattr(m, "decision_config", None), "readout", "scorer")
    token_readout = readout in ("token", "dual")  # 两者都读带 <|D1|> 的菜单
    if readout == "dual" and cfg.steps > 0:  # 只评估 (steps 0) 时阶段照存档里记的
        if cfg.head_start is None or not 0 < cfg.head_start < cfg.steps or not cfg.accumulate_gradients:
            raise ValueError("the dual readout needs 0 < head_start < steps and --accumulate-gradients")
        m.head_active = start >= cfg.head_start  # 续训时按已完成步数定阶段; 过了切换点的存档里标量头已是训过的值
        m.branch_in_head_stage = cfg.branch_weight > 0
    elif cfg.head_start is not None:
        raise ValueError("head_start needs the dual readout")
    if resume is None and (cfg.initial_eval or cfg.steps == 0):
        do_eval(0, None, final=cfg.steps == 0)
    if cfg.steps == 0:
        if log_f:
            log_f.close()
        return history

    if not cfg.train_slot_rows:  # 提示里不出现这些行: 梯度恒为零, 不进主权重, 也不占优化器状态
        m.get_input_embeddings().rows.requires_grad_(False)
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    full = resume is not None and "optimizer" in resume
    if full:
        if params.keys() != resume["model"].keys():
            raise ValueError("trainable parameter names differ from the training state")
        with torch.no_grad():
            for name, p in params.items():
                if p.shape != resume["model"][name].shape or p.dtype != resume["model"][name].dtype:
                    raise ValueError(f"resume parameter shape or dtype mismatch: {name}")
                p.copy_(resume["model"][name])
    groups = trainable_param_groups(m, cfg.lr_lora, cfg.lr_embed, cfg.lr_decision)
    if drift is None:  # 续训: 起点是拷回续训权重之后
        drift = ParamDrift(m)
    feedback_blocks = writeback_blocks(m)
    # 主干那一组 (LoRA 或 full 的主干) 与单独成组的决策层共用一份主权重; rows 那一组照旧
    n_body = len(groups[0]["params"])
    master = Fp32Master(groups[0]["params"] + (groups[2]["params"] if len(groups) > 2 else []))
    groups[0]["params"] = master.params[:n_body]
    if len(groups) > 2:
        groups[2]["params"] = master.params[n_body:]
    # D 码行在 rows 组里不经过 Fp32Master; 决策层固定 fp32, Fp32Master 原样交出同一个对象
    opt = make_optimizer(cfg.optimizer, groups, cfg.weight_decay, full_precision=full_precision_params(m))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_scale(s, cfg.warmup_steps, cfg.steps, cfg.lr_schedule)
    )
    if full:
        if len(master.params) != len(resume["master"]):
            raise ValueError("master parameter count differs from the training state")
        with torch.no_grad():
            for p, saved in zip(master.params, resume["master"]):
                if p.shape != saved.shape or p.dtype != saved.dtype:
                    raise ValueError("master parameter shape or dtype mismatch")
                p.copy_(saved)
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        if resume.get("cuda_rng"):
            torch.cuda.set_rng_state_all([s.cpu() for s in resume["cuda_rng"]])
        random.setstate(resume["python_rng"])
    elif start:
        # 原逻辑第1501次更新用第1500位置的LR；保持总日程，跳过新warmup。
        lrs = [base * lr_scale(start, cfg.warmup_steps, cfg.steps, cfg.lr_schedule) for base in sched.base_lrs]
        for group, lr in zip(opt.param_groups, lrs):
            group["lr"] = lr
        sched.last_epoch, sched._step_count, sched._last_lr = start, start + 1, lrs
    resume_info = dict(resume.get("resume_info", {})) if resume else {}
    if resume and not full:
        resume_info.update(optimizer_reset_at=start, torch_rng_reset_at=start,
                           lr_at_resume=[g["lr"] for g in opt.param_groups])
    running, running_js, running_hits, running_n = resume.get("running", [0.0, 0.0, 0, 0]) if resume else (0.0, 0.0, 0, 0)
    running_calib = list(resume.get("running_calib", [0.0, 0, 0, 0])) if resume else [0.0, 0, 0, 0]
    running_cm, running_cm_n = 0.0, 0
    running_emd, running_emd_n = 0.0, 0
    running_cot, running_cot_n = 0.0, 0
    running_gn, running_gn_n = 0.0, 0  # 裁剪前的全局梯度范数, 每个日志窗口取平均
    cot_tokens = {"key": [0.0, 0], "rest": [0.0, 0]}  # 每个日志窗口里 cot 关键 / 其余 token 的损失之和与个数
    consumed_rng = rng.getstate()

    def samples():
        # Keep all sampler state transitions on the training thread, in order.
        for step in range(start + 1, end + 1):
            examples = sample_fn(cfg.batch_size, rng)
            if cfg.distill_fade is not None:  # 逐步内化: 按这一步的课程截短老师读的计算过程
                from sors.training.distill import shorten_examples, trace_keep
                examples = shorten_examples(examples, trace_keep(step, cfg.steps, cfg.distill_fade))
            if cfg.latent_curriculum is not None:  # 隐式推理课程: 按这一步的阶段把计算过程的前几句换成隐式位置
                from sors.training.latent_curriculum import curriculum_examples, latent_stage
                k_lat = m.decision_config.latent_steps
                examples = curriculum_examples(examples, latent_stage(step, cfg.steps, k_lat, cfg.latent_curriculum),
                                               k_lat)
            yield examples, rng.getstate()

    if cfg.latent_curriculum is not None and not (architecture.get("latent_steps") and cfg.accumulate_gradients
                                                  and cfg.candidate_prefix_cache == "packed"):
        raise ValueError("the latent curriculum needs a candidate model with latent steps, the packed prefix cache "
                         "and --accumulate-gradients")
    if cfg.cot_weight > 0 and architecture["kind"] not in ("minimal", "slots"):
        raise ValueError("the cot loss supports the minimal and slots architectures")
    if cfg.distill_fade is not None and cfg.distill_weight <= 0:
        raise ValueError("distill_fade needs distill_weight > 0")
    if cfg.distill_weight > 0 and (architecture["kind"] != "candidate" or cfg.candidate_prefix_cache != "packed"
                                   or not cfg.accumulate_gradients):
        raise ValueError("distillation needs the candidate architecture, the packed prefix cache and --accumulate-gradients")
    distill_stats, running_distill = {}, [0.0, 0.0, 0, 0, 0]  # teacher_ce·n, distill·n, teacher_hits, teacher_n, 步数
    if cfg.token_mass_weight > 0 and not (readout == "token" and cfg.accumulate_gradients):
        raise ValueError("token_mass_weight needs the candidate token readout and --accumulate-gradients")
    running_mass = [0.0, 0]  # 每个日志窗口里 -log(P(D1)+P(D2)) 之和与步数
    running_branch = [0.0, 0]  # 每个日志窗口里逐分支 D1/D2 交叉熵之和与步数
    running_latlm = [0.0, 0]  # 每个日志窗口里隐式推理课程文字损失 (按 token 平均) 之和与步数
    if cfg.null_prior < 0 or (cfg.null_prior > 0 and (architecture["kind"] != "candidate" or readout != "scorer")):
        raise ValueError("null_prior is a weight >= 0 and needs the candidate architecture with the scorer readout")
    running_null = [0.0, 0]  # 每个日志窗口里空输入先验项 (乘权重之前) 之和与步数
    prepare = functools.partial(_prepare_batch, (list(d_ids), cfg.k_max, cfg.layout, cfg.max_length,
                                                 cfg.type_marker, cfg.context_marker, architecture["kind"],
                                                 cfg.cot_weight, cfg.consistency > 0,
                                                 architecture["kind"] == "candidate" and cfg.candidate_prefix_cache == "packed",
                                                 cfg.distill_weight > 0, token_readout,
                                                 branch_state_tokens(_backbone_config(m)),
                                                 getattr(getattr(m, "decision_config", None), "latent_steps", 0),
                                                 cfg.null_prior > 0))

    def capture_state(step):
        # callback 必须在返回前复制/写盘；这些张量直接引用当前训练状态。
        return {"step": step, "config": asdict(cfg), "architecture": architecture,
                "model": {n: p.detach() for n, p in params.items()},
                "master": [p.detach() for p in master.params], "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "rng": consumed_rng, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else [],
                "python_rng": random.getstate(), "history": list(history), "since_eval": list(since_eval),
                "since_eval_calib": list(since_eval_calib), "running_calib": list(running_calib),
                "running": [running, running_js, running_hits, running_n], "waits": waits,
                "elapsed": time.time() - t0, "resume_info": resume_info}

    dev = next(m.parameters()).device
    data_wait = 0.0  # 训练线程等下一批的秒数, 每 log_every 步清零; 接近 0 说明数据准备不在关键路径上
    try:
        with prefetch_batches(samples(), prepare, tok, workers=cfg.data_workers, capacity=cfg.data_prefetch,
                              backend=cfg.data_backend) as prepared:
            batches = device_prefetch(prepared, dev, cfg.device_prefetch)
            for step in range(start + 1, end + 1):
                if guard:
                    waits += guard.wait()
                waited = time.perf_counter()
                b, exs, consumed_rng, lengths = next(batches)
                data_wait += time.perf_counter() - waited
                cot = {k: b.pop(k) for k in [k for k in b if k.startswith("cot_")]}  # 决策分组按行切批, 不能带着它
                null = {k.removeprefix("null_"): b.pop(k) for k in [k for k in b if k.startswith("null_")]}
                opt.zero_grad(set_to_none=True)
                if cfg.accumulate_gradients:
                    distill_stats.pop("token_mass", None)
                    distill_stats.pop("branch", None)
                    distill_stats.pop("latent_lm", None)
                    if readout == "dual" and not m.head_active and step > cfg.head_start:
                        m.activate_head()  # 第二阶段: 标量头从 e_D1 - e_D2 起步
                        print(f"step {step:5d}  dual readout: switched to the scalar head", flush=True)
                    ce_value, js_value, hits, n, cm_value, emd_value = backward_groups(
                        m, cfg, exs, b, d_ids, lengths, stats=distill_stats)
                    calib = distill_stats["calib"]
                    if "branch" in distill_stats:
                        running_branch = [running_branch[0] + distill_stats["branch"], running_branch[1] + 1]
                    if "token_mass" in distill_stats:
                        running_mass = [running_mass[0] + distill_stats["token_mass"], running_mass[1] + 1]
                    if "latent_lm" in distill_stats:
                        running_latlm = [running_latlm[0] + distill_stats["latent_lm"], running_latlm[1] + 1]
                    if distill_stats.get("teacher_n"):
                        k = distill_stats["teacher_n"]
                        running_distill = [running_distill[0] + distill_stats["teacher_ce"] * k,
                                           running_distill[1] + distill_stats["distill"] * k,
                                           running_distill[2] + distill_stats["teacher_hits"], running_distill[3] + k,
                                           running_distill[4] + 1]
                else:
                    groups = planned_groups(cfg, lengths, b) or cfg.micro_batches
                    logits = (decision_logits(m, b, groups) if architecture["kind"] != "slots" else
                              grouped_last_logits(m, b["input_ids"], b["attention_mask"], groups))
                    loss, ce, js = step_loss(cfg, exs, b, logits, d_ids)
                    metrics = _metric_tensor(ce, js, logits, b["slot_ids"], b["target"],
                                             noul_mask=b["noul_mask"])
                    cm = contrast_term(cfg, exs, b, logits.detach())
                    cm_value = None if cm is None else float(cm)
                    emd_value = score_item_emd(cfg, exs, b, logits.detach())
                    loss.backward()
                    ce_value, js_value, hits, n, *calib = metrics.cpu().tolist()
                    calib[1:] = [int(v) for v in calib[1:]]
                    js_value = js_value if js is not None else None
                    hits, n = int(hits), int(n)
                    del logits, loss, ce, js
                cot_value = None
                if cot:  # 语言模型那一遍单独反传, 梯度与决策项累加在同一次更新里
                    cot_stats = {}
                    cot_loss = cot_lm_loss(m, cot, cot_stats)
                    (cfg.cot_weight * cot_loss).backward()
                    cot_value = float(cot_loss.detach())
                    for part, (total, count) in cot_stats.items():  # 关键 token / 其余 token, 按 token 数加权
                        cot_tokens[part][0] += total
                        cot_tokens[part][1] += count
                    del cot_loss
                if null:  # 空输入菜单那一遍同样单独反传, 梯度累加在同一次更新里
                    running_null = [running_null[0] + null_prior_backward(m, cfg, null), running_null[1] + 1]
                master.pull_grads()
                grad_norm = clip_gradients([p for g in opt.param_groups for p in g["params"]], cfg.max_grad_norm)
                running_gn, running_gn_n = running_gn + grad_norm, running_gn_n + 1
                opt.step()
                master.push()
                sched.step()
                if cfg.accumulate_gradients:
                    opt.zero_grad(set_to_none=True)  # 更新完成后的梯度可立即释放，评估和存档也留出显存
                running += ce_value
                running_hits, running_n = running_hits + hits, running_n + n
                since_eval[0] += hits
                since_eval[1] += n
                for i, value in enumerate(calib):
                    running_calib[i] += value
                    since_eval_calib[i] += value
                if js_value is not None:
                    running_js += js_value
                if cm_value is not None:  # 成对损失 (乘权重之前), 只进日志, 不进续训状态
                    running_cm, running_cm_n = running_cm + cm_value, running_cm_n + 1
                if emd_value is not None:  # 每道评分题的 EMD (乘权重之前), 同上只进日志
                    running_emd, running_emd_n = running_emd + emd_value, running_emd_n + 1
                if cot_value is not None:  # 计算过程的语言模型损失 (乘权重之前), 只进日志
                    running_cot, running_cot_n = running_cot + cot_value, running_cot_n + 1
                if step % cfg.log_every == 0:
                    avg = running / cfg.log_every
                    avg_js = running_js / cfg.log_every
                    acc = running_hits / running_n if running_n else None
                    t = tctl()
                    print(f"step {step:5d}  loss {avg:.4f}" + (f"  js {avg_js:.4f}" if js_value is not None else "")
                          + (f"  acc {acc:.3f}" if acc is not None else "")
                          + (f"  cmargin {running_cm / running_cm_n:.4f}" if running_cm_n else "")
                          + (f"  emd {running_emd / running_emd_n:.4f}" if running_emd_n else "")
                          + (f"  cot {running_cot / running_cot_n:.4f}" if running_cot_n else "")
                          + (f"  teacher {running_distill[0] / running_distill[3]:.4f}  t_acc "
                             f"{running_distill[2] / running_distill[3]:.3f}  distill {running_distill[1] / running_distill[3]:.4f}"
                             if running_distill[3] else "")
                          + (f"  d1d2 {running_mass[0] / running_mass[1]:.4f}" if running_mass[1] else "")
                          + (f"  latlm {running_latlm[0] / running_latlm[1]:.4f}" if running_latlm[1] else "")
                          + (f"  nullkl {running_null[0] / running_null[1]:.4f}" if running_null[1] else "")
                          + (f"  branch {running_branch[0] / running_branch[1]:.4f}" if running_branch[1] else "")
                          + "".join(f"  cot_{k} {v[0] / v[1]:.4f}" for k, v in cot_tokens.items() if v[1])
                          + f"  {time.time() - t0:.0f}s" + (f"  tctl {t:.0f}°C" if t is not None else ""), flush=True)
                    if writer:
                        writer.add_scalar("sys/data_wait_ms", 1e3 * data_wait / cfg.log_every, step)
                        writer.add_scalar("train/loss", avg, step)
                        if running_calib[1]:
                            writer.add_scalar("train/conf_mean", running_calib[0] / running_calib[1], step)
                        if running_calib[3]:
                            writer.add_scalar("train/noul_decisive_rate", running_calib[2] / running_calib[3], step)
                        if running_gn_n:
                            writer.add_scalar("train/grad_norm", running_gn / running_gn_n, step)
                        if acc is not None:
                            writer.add_scalar("train/accuracy", acc, step)
                        if js_value is not None:
                            writer.add_scalar("train/js", avg_js, step)
                        if running_cm_n:
                            writer.add_scalar("train/contrast_margin", running_cm / running_cm_n, step)
                        if running_emd_n:
                            writer.add_scalar("train/score_emd", running_emd / running_emd_n, step)
                        if running_cot_n:
                            writer.add_scalar("train/cot_loss", running_cot / running_cot_n, step)
                        if cfg.distill_fade is not None:
                            from sors.training.distill import trace_keep
                            writer.add_scalar("train/trace_keep", trace_keep(step, cfg.steps, cfg.distill_fade), step)
                        if running_branch[1]:
                            writer.add_scalar("train/branch_ce", running_branch[0] / running_branch[1], step)
                        if readout == "dual":
                            writer.add_scalar("train/head_active", float(m.head_active), step)
                        if running_mass[1]:
                            writer.add_scalar("train/token_mass", running_mass[0] / running_mass[1], step)
                        if running_latlm[1]:
                            writer.add_scalar("train/latent_lm", running_latlm[0] / running_latlm[1], step)
                        if running_null[1]:
                            writer.add_scalar("train/null_prior", running_null[0] / running_null[1], step)
                        if cfg.latent_curriculum is not None:
                            from sors.training.latent_curriculum import latent_stage
                            writer.add_scalar("train/latent_stage", latent_stage(
                                step, cfg.steps, m.decision_config.latent_steps, cfg.latent_curriculum), step)
                        if running_distill[3]:
                            writer.add_scalar("train/teacher_loss", running_distill[0] / running_distill[3], step)
                            writer.add_scalar("train/teacher_accuracy", running_distill[2] / running_distill[3], step)
                            writer.add_scalar("train/distill", running_distill[1] / running_distill[3], step)
                        for k, v in cot_tokens.items():
                            if v[1]:
                                writer.add_scalar(f"train/cot_{k}_loss", v[0] / v[1], step)
                        for role, v in drift.ratios([r for r in drift.params if r != "backbone"]).items():
                            writer.add_scalar(f"train/drift/{role}", v, step)
                        for j, blk in enumerate(feedback_blocks):
                            ratio = blk.pop_writeback_ratio()
                            if ratio is not None:
                                writer.add_scalar(f"train/writeback/block{j}", ratio, step)
                        for i, g in enumerate(opt.param_groups):
                            writer.add_scalar(f"train/lr_group{i}", g["lr"], step)
                        if t is not None:
                            writer.add_scalar("sys/tctl_c", t, step)
                    running, running_js, running_hits, running_n = 0.0, 0.0, 0, 0
                    running_calib = [0.0, 0, 0, 0]
                    for blk in feedback_blocks:  # 没有 writer 时也要清, 否则累加的统计一直涨
                        blk.pop_writeback_ratio()
                    running_cm, running_cm_n = 0.0, 0
                    running_emd, running_emd_n = 0.0, 0
                    running_cot, running_cot_n = 0.0, 0
                    running_distill = [0.0, 0.0, 0, 0, 0]
                    running_mass = [0.0, 0]
                    running_latlm = [0.0, 0]
                    running_null = [0.0, 0]
                    running_branch = [0.0, 0]
                    running_gn, running_gn_n = 0.0, 0
                    cot_tokens = {"key": [0.0, 0], "rest": [0.0, 0]}
                    data_wait = 0.0
                if step % cfg.eval_every == 0 or step == cfg.steps:
                    do_eval(step, ce_value, final=step == cfg.steps)
                if on_checkpoint and cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:
                    on_checkpoint(step)
                if on_state and (step == end or (cfg.save_every > 0 and step % cfg.save_every == 0)):
                    on_state(capture_state(step))
    finally:
        if log_f:
            log_f.close()
    return history
