"""期望奖励损失 (vague 方向, 用户 2026-12-03): 每个选项一个 0/1 奖励, 题的损失 = -Σ p_i · r_i (p 在菜单上归一).

跑:  .venv/bin/pytest tests/test_reward_loss.py
"""


import random

import torch

from sors.core.batch import targets
from sors.core.menu import MenuExample, reorder_menu
from sors.training.loss import expected_reward_loss, training_loss


def _logits(rows):
    """每行 3 个菜单槽 (D 码 id 10, 11, 12) 的 logit, 其余词表位置 -inf 以外随便."""
    lg = torch.full((len(rows), 16), -30.0)
    for i, r in enumerate(rows):
        lg[i, 10:13] = torch.tensor(r)
    return lg


SLOTS = torch.tensor([[10, 11, 12]])


def test_expected_reward_loss_is_minus_the_probability_on_rewarded_rows():
    lg = _logits([[0.0, 1.0, 2.0]])
    p = torch.softmax(torch.tensor([0.0, 1.0, 2.0]), 0)
    got = expected_reward_loss("menu", lg, SLOTS, torch.tensor([[1.0, 0.0, 1.0]]), list(range(16)))
    assert torch.allclose(got, -(p[0] + p[2]))


def test_putting_all_mass_on_any_rewarded_row_reaches_the_same_minimum():
    r = torch.tensor([[1.0, 0.0, 1.0]])
    a = expected_reward_loss("menu", _logits([[20.0, 0.0, 0.0]]), SLOTS, r, list(range(16)))
    b = expected_reward_loss("menu", _logits([[0.0, 0.0, 20.0]]), SLOTS, r, list(range(16)))
    assert torch.allclose(a, b, atol=1e-6) and float(a) < -0.999


def test_training_loss_mixes_reward_rows_and_cross_entropy_rows_per_row():
    lg = _logits([[0.0, 1.0, 2.0], [0.5, 0.0, -1.0]])
    slots = SLOTS.repeat(2, 1)
    gold = torch.tensor([2, 0])
    target = torch.tensor([[0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])
    reward = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    row = torch.tensor([True, False])
    got = training_loss("menu", lg, slots, gold, list(range(16)), target=target, reward=reward, reward_row=row)
    p0 = torch.softmax(torch.tensor([0.0, 1.0, 2.0]), 0)
    ce1 = -torch.log_softmax(torch.tensor([0.5, 0.0, -1.0]), 0)[0]
    assert torch.allclose(got, (-(p0[0] + p0[2]) + ce1) / 2)


def test_training_loss_without_reward_rows_is_unchanged():
    lg = _logits([[0.0, 1.0, 2.0]])
    gold = torch.tensor([1])
    base = training_loss("menu", lg, SLOTS, gold, list(range(16)))
    same = training_loss("menu", lg, SLOTS, gold, list(range(16)), reward=torch.zeros(1, 3),
                         reward_row=torch.tensor([False]))
    assert torch.equal(base, same)


def test_reward_gradient_does_not_push_between_rewarded_rows():
    lg = _logits([[1.0, 0.0, 1.0]]).requires_grad_()
    expected_reward_loss("menu", lg, SLOTS, torch.tensor([[1.0, 0.0, 1.0]]), list(range(16))).backward()
    g = lg.grad[0, 10:13]
    assert torch.allclose(g[0], g[2]) and float(g[1]) > 0 > float(g[0])


def _ex(reward):
    return MenuExample(query="q", options=[0, 1, 2], gold_idx=0, label=0, option_names=["a", "b", "c"],
                       target=[0.5, 0.0, 0.5], reward=reward)


def test_collate_targets_carry_the_reward_and_mark_reward_rows():
    out = targets([_ex([1, 0, 1]), MenuExample(query="q", options=[0, 1], gold_idx=1, label=1, option_names=["x", "y"])],
                  list(range(300)), 3)
    assert out["reward"].tolist() == [[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    assert out["reward_row"].tolist() == [True, False]


def test_reordering_a_menu_moves_the_rewards_with_their_rows():
    ex = reorder_menu(_ex([1, 0, 0]), [2, 0, 1])
    assert ex.reward == [0, 1, 0] and ex.option_names == ["c", "a", "b"]


def test_menu_example_rejects_a_reward_of_the_wrong_length():
    try:
        _ex([1, 0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_reward_must_have_at_least_one_rewarded_row():
    try:
        _ex([0, 0, 0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")




def _mixed():
    from test_contrast_margin import OPTS
    return [MenuExample(query="the shoes pinch, can I get a size up", options=[0, 1, 2], gold_idx=0, label=0,
                        option_names=OPTS, target=[0.5, 0.0, 0.5], reward=[1, 0, 1]),
            MenuExample(query="please cancel it", options=[0, 1, 2], gold_idx=1, label=1, option_names=OPTS)]


def test_step_loss_uses_the_expected_reward_on_reward_rows():
    from sors.training.loop import TrainConfig, step_loss
    from test_evaluate import D5, _hand_batch
    exs = _mixed()
    b = _hand_batch(exs)
    b.update({k: v for k, v in targets(exs, list(range(300)), 3).items() if k in ("reward", "reward_row")})
    logits = torch.randn(len(exs), 10, generator=torch.Generator().manual_seed(3))
    got = step_loss(TrainConfig(loss="vocab"), exs, b, logits, D5)[0]
    want = training_loss("vocab", logits, b["slot_ids"], b["gold"], D5, target=b["target"],
                         reward=b["reward"], reward_row=b["reward_row"])
    plain = training_loss("vocab", logits, b["slot_ids"], b["gold"], D5, target=b["target"])
    assert torch.allclose(got, want) and not torch.allclose(got, plain)


def test_backward_groups_matches_the_whole_batch_reward_gradient():
    from sors.core.batch import collate
    from sors.core.model import last_logits
    from sors.training.loop import TrainConfig, backward_groups, step_loss
    from test_evaluate import _tiny
    tok, ids, m = _tiny()
    exs = _mixed()
    cfg = TrainConfig(k_max=3, loss="vocab", micro_batches=2, accumulate_gradients=True)
    b = collate(exs, tok, ids, 3)
    m.zero_grad(set_to_none=True)
    loss, ce, _ = step_loss(cfg, exs, b, last_logits(m, b["input_ids"], b["attention_mask"]), ids)
    loss.backward()
    expected = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    got_ce, *_ = backward_groups(m, cfg, exs, b, ids)
    assert abs(got_ce - ce.item()) < 2e-5
    for k, p in m.named_parameters():
        if k in expected:
            torch.testing.assert_close(p.grad, expected[k], rtol=2e-4, atol=2e-5)


VQ = [{"id": "route", "ask": ["Which queue should take this?"],
       "options": {"return_item": "Send an item back for a refund", "exchange_size": "Swap for another size",
                   "parcel_trace": "Where a parcel is now"}}]
VC = [{"id": "vague_shoes", "label": "Customer message", "goal": "breadth", "text": "these sneakers pinch at the toe",
       "questions": [{"question": "route", "answer": {"return_item": 1, "exchange_size": 1, "parcel_trace": 0},
                      "reward": True, "fallback": "other"}]},
      {"id": "vague_soft", "label": "Customer message", "goal": "breadth", "text": "where is my box",
       "questions": [{"question": "route", "answer": {"parcel_trace": 3, "return_item": 1}}]}]


def _vague_items():
    from sors.data.synth_v5 import load_synth_v5
    from test_synth_v5 import _data, _find
    items = load_synth_v5(_data(vague=(VQ, VC)))
    return _find(items, "vague_shoes", "route"), _find(items, "vague_soft", "route")


def test_a_reward_binding_loads_its_zero_one_rewards_and_a_soft_binding_does_not():
    it, soft = _vague_items()
    assert it.reward == [1, 1, 0] and it.target == [0.5, 0.5, 0.0]
    assert soft.reward is None


def test_sampled_reward_examples_keep_each_reward_on_its_own_row_and_the_fallback_row_gets_zero():
    from sors.data.synth_v5 import item_example
    it, _ = _vague_items()
    rng = random.Random(4)
    seen_fallback = False
    for _ in range(20):
        ex = item_example(it, rng, 0.0, fallback_rate=0.5)
        got = {n.split(":")[0]: r for n, r in zip(ex.option_names, ex.reward)}
        assert got["return_item"] == 1 and got["exchange_size"] == 1 and got["parcel_trace"] == 0
        if len(ex.options) == 4:
            seen_fallback = True
            assert sum(ex.reward) == 2
    assert seen_fallback
