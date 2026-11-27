"""空输入先验项 (training.null_prior): 选择题的每个选项在「没有内容」的输入下也有一个分数, 它只跟这一行的文字有关.
训练里没有东西约束它, 换个种子它就漂, 通用的行 (no、what can i ask you) 一抬高就把题吸走.
这一项让同一份菜单在空输入下各行的分数相等; 兜底行 (都不是、信息不足) 在空输入下本来就该高, 不算在内.
"""

import pytest

from sors.core.menu import MenuExample


@pytest.mark.parametrize("row", [
    "none_of_these: None of these options applies", "insufficient_information: Insufficient information to determine the answer",
    "not_listed: The request matches none of the options above", "out_of_scope: Request not covered by the listed intents",
    "other: Something else", "no_match: None of these fits", "something_else: Anything not listed here",
    "unsupported_request: None of the listed intents", "None of these options applies", "out of scope: none of the listed intents",
    "none_of_these", "other", "Other", "N/A", "unknown",
    "none_of_these: 这些选项都不适用", "insufficient_information: 信息不足，无法判断答案", "以上都不是", "其他",
    "none_of_these: どの選択肢も当てはまらない", "insufficient_information: 答えを判断するには情報が足りない",
    "none_of_these: 해당하는 선택지가 없음", "insufficient_information: 답을 판단하기에 정보가 부족함",
    "none_of_these: Ninguna de estas opciones es aplicable",
    "insufficient_information: No hay información suficiente para determinar la respuesta",
    "none_of_these: Keine dieser Optionen trifft zu",
    "insufficient_information: Die Informationen reichen nicht aus, um die Antwort zu bestimmen",
])
def test_fallback_rows_are_catch_all(row):
    from sors.training.null_prior import is_catch_all
    assert is_catch_all(row)


@pytest.mark.parametrize("row", [
    "no", "yes", "maybe", "what can i ask you", "cancel_order: The customer wants to cancel an order",
    "card_not_working", "option_b: The customer requests an end to automatic renewal.", "退款: 用户要求退回已付的钱",
    "transfer: Move money to another account at a different bank that is not one of ours and was never listed before today",
    # 训练数据里的普通意图: 名字或短说明里带 other / unknown / nothing / none 这些词, 但不是兜底行
    "join_from_other_supplier", "unknown_sign_in", "other_side_contacted_me", "rough_handling_nothing_broken",
    "noise_from_residents: Noise from other residents", "nothing_owed_letter: Letter confirming nothing is owed",
    "find_my_username: Unknown or forgotten username", "wifi_new_area: Wifi for an area that has none",
    "other_language: Speaking to someone in another language", "其他供应商转入", "换到其他门店",
])
def test_ordinary_rows_are_not_catch_all(row):
    from sors.training.null_prior import is_catch_all
    assert not is_catch_all(row)


def menus():
    return [
        MenuExample("red context", [10, 20, 30], 0, 10, ["red", "blue", "other: Something else"], question="Which color?"),
        MenuExample("blue context", [1, 0], 1, 0, ["no", "yes"], question="Which color?", qtype="bool"),
        MenuExample("green context", [0, 1, 2], 2, 2, ["red", "green", "blue"], question="Which color?", qtype="score"),
        MenuExample("long context", [10, 20], 1, 20, ["red", "blue"], question="Which color?", target=[0.2, 0.8],
                    codes=[5, 9], cot="red then blue", trace="red then blue", partner_query="short context"),
        MenuExample("short context", [10, 20], 0, 10, ["red", "none_of_these"], question="Which color?"),
    ]


def test_null_examples_keep_the_menu_of_each_choice_question_and_blank_its_content():
    from sors.training.null_prior import NULL_FILLERS, null_examples
    nulls, rows = null_examples(menus())
    assert [n.option_names for n in nulls] == [["red", "blue", "other: Something else"], ["red", "blue"]], \
        "only choice questions with at least two ordinary rows get a null menu"
    assert rows == [[True, True, False], [True, True]], "catch-all rows stay on the menu but are not counted"
    for n, src in zip(nulls, (menus()[0], menus()[3])):
        assert n.query in NULL_FILLERS and n.question in NULL_FILLERS
        assert (n.options, n.codes, n.context_label, n.qtype) == (src.options, src.codes, src.context_label, "choice")
        assert (n.target, n.cot, n.trace, n.partner_query, n.images) == (None, None, None, None, ())


def test_null_examples_are_the_same_every_time_and_use_more_than_one_filler():
    from sors.training.null_prior import null_examples
    many = [MenuExample(f"context {i}", [10, 20], 0, 10, ["red", "blue"], question="Which color?") for i in range(40)]
    first, _ = null_examples(many)
    again, _ = null_examples(many)
    assert first == again
    assert len({n.query for n in first}) > 1 and len({n.question for n in first}) > 1


def _menu_logits(scores, width=6):
    """(B, V) logits whose column j holds row j's score, with slot_ids pointing at them; None marks a padding slot."""
    import torch
    logits = torch.full((len(scores), width), -50.0)
    slots = torch.full((len(scores), max(map(len, scores))), -1, dtype=torch.long)
    for i, row in enumerate(scores):
        for j, s in enumerate(row):
            logits[i, j], slots[i, j] = s, j
    return logits.requires_grad_(True), slots


def test_null_prior_loss_is_the_kl_from_uniform_over_the_counted_rows():
    import math
    import torch
    from sors.training.null_prior import null_prior_loss
    logits, slots = _menu_logits([[0.0, math.log(3.0)], [1.0, 1.0, 1.0]])
    rows = torch.tensor([[True, True, False], [True, True, True]])
    want = (-math.log(2) - 0.5 * (math.log(0.25) + math.log(0.75)) + 0.0) / 2  # 第二份菜单已经均匀
    torch.testing.assert_close(null_prior_loss(logits, slots, rows), torch.tensor(want), atol=1e-6, rtol=1e-6)


def test_null_prior_loss_ignores_the_score_of_a_catch_all_row():
    import torch
    from sors.training.null_prior import null_prior_loss
    rows = torch.tensor([[True, True, False]])
    low, slots = _menu_logits([[0.3, -0.4, -9.0]])
    high, _ = _menu_logits([[0.3, -0.4, 9.0]])
    torch.testing.assert_close(null_prior_loss(low, slots, rows), null_prior_loss(high, slots, rows))
    loss = null_prior_loss(high, slots, rows)
    loss.backward()
    assert high.grad[0, 2] == 0, "the catch-all row gets no gradient from this term"
    assert high.grad[0, 0] > 0 > high.grad[0, 1], "the row above the others is pushed down, the one below is pulled up"


CANDIDATE_SPEC = (4, "context-first", 512, False, False, "candidate")


def _prepared(examples, null_prior):
    """_prepare_batch 的批, 规格与训练循环给 candidate 打包前向的相同; 末位是空输入先验项开没开."""
    from test_decision import tokenizer
    from sors.training.loop import _prepare_batch
    tok, d, _ = tokenizer()
    spec = (list(d), *CANDIDATE_SPEC, 0.0, False, True, False, False, 8, 0, null_prior)
    return _prepare_batch(spec, (examples, None), tok)[0], tok, d


def test_prepared_batch_carries_the_null_menus_only_when_the_term_is_on():
    from sors.core.batch import collate
    from sors.training.loop import batch_costs
    from sors.training.null_prior import null_examples
    off, _, _ = _prepared(menus(), False)
    assert not any(k.startswith("null_") for k in off), "a run without the term must prepare exactly what it did before"
    on, tok, d = _prepared(menus(), True)
    assert {k: v.tolist() for k, v in on.items() if not k.startswith("null_")} == {k: v.tolist() for k, v in off.items()}
    nulls, _ = null_examples(menus())
    want = collate(nulls, tok, d, *CANDIDATE_SPEC, option_branches=False)
    for key, value in want.items():
        assert on[f"null_{key}"].tolist() == value.tolist(), key
    assert on["null_rows"].tolist() == [[True, True, False, False], [True, True, False, False]]
    assert on["null_costs"].tolist() == batch_costs(want, "candidate", 8)


def test_prepared_batch_has_no_null_menus_when_no_choice_question_qualifies():
    on, _, _ = _prepared([menus()[1], menus()[2], menus()[4]], True)
    assert not any(k.startswith("null_") for k in on)


def choice_menus():
    names = ["red", "blue", "green", "long", "short", "context", "color"]
    return [MenuExample(f"{names[i]} context " * (i + 1), [10, 20, 30][:k], i % k, [10, 20, 30][i % k], names[i:i + k],
                        question="Which color?") for i, k in enumerate((3, 2, 3, 2))]


def _null_batch(tok, d):
    """choice_menus 的空输入批 (逐选项完整分支, 配不共享前缀的前向), 键不带前缀, 带 costs."""
    import torch
    from sors.training.loop import batch_costs
    from sors.training.null_prior import null_prior_batch
    null = {k.removeprefix("null_"): v for k, v in null_prior_batch(choice_menus(), tok, d, *CANDIDATE_SPEC).items()}
    null["costs"] = torch.tensor(batch_costs(null, "candidate", 8))
    return null


def _skewed_model():
    """全参可训的小 candidate 模型, 标量头放大到各行的空输入分数明显不相等."""
    import torch
    from test_candidate import candidate_model
    m, tok, d, _ = candidate_model(blocks=0, trainable="full")
    m.set_candidate_prefix_cache("off")
    with torch.no_grad():
        m.scorer.weight.mul_(30)
    return m, tok, d


def _null_kl(m, tok, d):
    import torch
    from sors.training.null_prior import null_prior_loss
    null = _null_batch(tok, d)
    m.eval()
    with torch.no_grad():
        value = float(null_prior_loss(m.forward_batch(null), null["slot_ids"], null["rows"]))
    m.train()
    return value


def test_null_prior_backward_gives_the_gradient_of_the_weighted_loss_whatever_the_grouping():
    import torch
    from sors.training.loop import TrainConfig, null_prior_backward
    from sors.training.null_prior import null_prior_loss
    m, tok, d = _skewed_model()
    m.train()
    null = _null_batch(tok, d)
    loss = null_prior_loss(m.forward_batch(null), null["slot_ids"], null["rows"])
    assert float(loss.detach()) > 0.01, "the fixture must start away from a flat null prior"
    (3.0 * loss).backward()
    want = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert any(g.abs().sum() > 0 for n, g in want.items() if n.startswith("base.")), "the term must reach the backbone"
    for budget in (0, 1):  # 0 = 整批一组; 1 = 每份菜单各自一组
        m.zero_grad(set_to_none=True)
        value = null_prior_backward(m, TrainConfig(null_prior=3.0, micro_tokens=budget), _null_batch(tok, d))
        assert abs(value - float(loss.detach())) < 1e-5
        for n, g in want.items():  # 分组只改求和顺序: 容差与决策项分组累积的对照 (test_candidate_integration) 相同
            torch.testing.assert_close(dict(m.named_parameters())[n].grad, g, atol=3e-5, rtol=3e-4, msg=f"{n} budget {budget}")


def _train(m, tok, d, weight):
    from sors.training.loop import TrainConfig, train
    cfg = TrainConfig(steps=40, batch_size=4, k_max=4, loss="menu", log_every=20, eval_every=1000, initial_eval=False,
                      accumulate_gradients=True, micro_tokens=4096, lr_lora=1e-3, lr_decision=1e-3, null_prior=weight,
                      data_workers=0, candidate_prefix_cache="off")
    train(m, tok, d, lambda n, rng: choice_menus()[:n], {}, cfg)


def test_training_with_the_null_prior_logs_it_and_flattens_the_null_scores(capsys):
    on, tok, d = _skewed_model()
    off, _, _ = _skewed_model()
    before = _null_kl(on, tok, d)
    _train(off, tok, d, 0.0)
    assert "nullkl" not in capsys.readouterr().out
    _train(on, tok, d, 5.0)
    assert "  nullkl " in capsys.readouterr().out
    assert _null_kl(on, tok, d) < 0.2 * before, "the term must flatten the scores the menu rows get without content"
    assert _null_kl(on, tok, d) < 0.5 * _null_kl(off, tok, d), "and the ordinary loss alone does not do that"


def test_null_prior_needs_the_candidate_scorer():
    from test_decision import tiny_model
    from sors.training.loop import TrainConfig, train
    m, tok, d, _ = tiny_model(kind="minimal", trainable="full")
    cfg = TrainConfig(steps=1, batch_size=2, k_max=4, loss="menu", initial_eval=False, null_prior=1.0, data_workers=0)
    with pytest.raises(ValueError, match="null_prior"):
        train(m, tok, d, lambda n, rng: choice_menus()[:n], {}, cfg)


def _cli():
    import importlib.util
    import pathlib
    script = pathlib.Path(__file__).resolve().parents[1] / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("train_cli_null_prior", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


CANDIDATE_FLAGS = ["--architecture", "candidate", "--decision-blocks", "0", "--loss", "menu"]


def test_cli_takes_the_null_prior_weight_and_names_it_in_the_run_tag():
    cli = _cli()
    plain = cli.build_parser().parse_args(CANDIDATE_FLAGS)
    on = cli.build_parser().parse_args([*CANDIDATE_FLAGS, "--null-prior", "0.5"])
    assert (cli.resolve_null_prior(plain), cli.resolve_null_prior(on)) == (0.0, 0.5)
    assert "-np" not in cli.run_tag(plain), "runs without the term keep their directory names"
    assert "-np0.5" in cli.run_tag(on)


@pytest.mark.parametrize("flags", [
    [*CANDIDATE_FLAGS, "--null-prior", "-1"],
    ["--loss", "menu", "--null-prior", "1"],
    ["--architecture", "minimal", "--loss", "menu", "--null-prior", "1"],
    ["--architecture", "candidate", "--decision-blocks", "0", "--decision-readout", "token", "--null-prior", "1"],
])
def test_cli_rejects_a_null_prior_it_cannot_train(flags):
    cli = _cli()
    with pytest.raises(SystemExit, match="null-prior"):
        cli.resolve_null_prior(cli.build_parser().parse_args(flags))
