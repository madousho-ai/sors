"""synth-intents-v6: v5.25 上的一份逐道绑定名单 (selection.json), 训练时读 v5.25 再按名单筛.

名单由 spec.json 的规则生成 (build_selection: ladder_split 留出每类的评测题, ladder_pool 每类取 n 道), 记下 v5.25
每个文件的 sha256; 读的时候 v5.25 对不上 sha256、或名单里有 v5.25 没有的绑定, 都报错, 不悄悄训一份别的数据.
"""
import hashlib
import json
import pathlib
import shutil
import tempfile

import pytest

from sors.data.synth_v5 import load_synth_v5
from sors.data.synth_v6 import build_selection, load_synth_v6, select_bindings, source_sha256
from test_synth_v5 import EDITED, TELECOM_C, TELECOM_Q, _data


def _key(it):
    return (it.domain, it.context_id, it.question_id)


def _assets(keys, sha=None):
    """一个数据根: synth-intents-v5.25 (带改动材料的小样本) 与 synth-intents-v6 (selection.json 选 keys)."""
    root = pathlib.Path(tempfile.mkdtemp())
    src = _data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED]))
    shutil.copytree(src, root / "synth-intents-v5.25")
    shutil.rmtree(src)
    v6 = root / "synth-intents-v6"
    v6.mkdir()
    sel = {"source": "synth-intents-v5.25", "source_sha256": sha or source_sha256(root / "synth-intents-v5.25"),
           "spec": {"note": "fixture"}, "bindings": [list(k) for k in keys]}
    (v6 / "selection.json").write_text(json.dumps(sel))
    return root


def test_only_the_selected_bindings_are_loaded_in_source_order_with_edits_pointing_inside():
    full = load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED])))
    hotel = next(it for it in full if it.domain == "hotel")
    want = [("telecom", "telecom_queue_a/cf", "pickup"), ("hotel", hotel.context_id, hotel.question_id),
            ("telecom", "telecom_queue_a", "pickup")]
    root = _assets(want)
    try:
        items = load_synth_v6(datasets_dir=root)
    finally:
        shutil.rmtree(root)
    assert [_key(it) for it in items] == [k for k in map(_key, full) if k in set(want)]
    edited = next(it for it in items if it.context_id == "telecom_queue_a/cf")
    assert _key(items[edited.contrast]) == ("telecom", "telecom_queue_a", "pickup")


def test_an_edit_whose_source_was_not_selected_loses_the_link_instead_of_pointing_outside():
    pool = select_bindings(load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED]))),
                           [("telecom", "telecom_queue_a/cf", "pickup")])
    assert len(pool) == 1 and pool[0].contrast is None and pool[0].pair is None


def test_a_selected_binding_missing_from_the_source_is_an_error():
    root = _assets([("telecom", "telecom_queue_a", "pickup"), ("telecom", "nope", "pickup")])
    try:
        with pytest.raises(ValueError, match="nope"):
            load_synth_v6(datasets_dir=root)
    finally:
        shutil.rmtree(root)


def test_a_source_that_changed_since_the_selection_was_written_is_an_error():
    root = _assets([("telecom", "telecom_queue_a", "pickup")], sha={"telecom.contexts.json": "0" * 64})
    try:
        with pytest.raises(ValueError, match="sha256"):
            load_synth_v6(datasets_dir=root)
    finally:
        shutil.rmtree(root)


def test_source_sha256_covers_every_file_except_caches():
    d = pathlib.Path(tempfile.mkdtemp())
    try:
        (d / "a.json").write_text("{}")
        (d / "sub").mkdir()
        (d / "sub" / "b.json").write_text("[]")
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "x.pyc").write_bytes(b"\0")
        assert source_sha256(d) == {"a.json": hashlib.sha256(b"{}").hexdigest(),
                                    "sub/b.json": hashlib.sha256(b"[]").hexdigest()}
    finally:
        shutil.rmtree(d)


def test_build_selection_takes_n_per_class_after_holding_out_each_class_and_dropping_listed_materials():
    full = load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED])))
    spec = {"classes": {"base": ["base"]}, "n": {"base": 3}, "eval_n": 1, "salt": "t:"}
    keys = build_selection(full, spec, drop={"telecom_rule_1"})
    assert 3 <= len(keys) <= 4 and len(set(keys)) == len(keys)
    assert not any(c == "telecom_rule_1" for _, c, _ in keys)
    assert keys == build_selection(full, spec, drop={"telecom_rule_1"})


# ---- --dataset synth-v6

def test_synth_v6_is_its_own_selector_and_does_not_combine_with_v5():
    from test_train_cli import _mod
    assert _mod.parse_datasets("synth-v6") == ["synth-v6"]
    for both in ("synth-v6+synth-v5", "synth-v6+synth-v5.25"):
        with pytest.raises(SystemExit, match="synth-v6"):
            _mod.parse_datasets(both)


def test_training_on_synth_v6_reads_only_the_selection_and_records_it():
    import random
    from test_train_cli import _args, _mod
    full = load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED])))
    want = [_key(it) for it in full[:4]]
    root = _assets(want)
    from sors.data.paths import asset_path
    shutil.copytree(asset_path("synth-simple-eval"), root / "synth-simple-eval")
    try:
        sample, _, info = _mod.build_data(_args("synth-v6", eval="simple", datasets_dir=str(root),
                                                passes=f"{full[0].goal}=1"))
    finally:
        shutil.rmtree(root)
    assert info["synth_v5_items"] == 4 and info["synth_v6_selection"]["bindings"] == 4
    assert len(sample(4, random.Random(0))) == 4
    parser = _mod.build_parser()
    assert "-fallback0.5" in _mod.run_tag(parser.parse_args(["--dataset", "synth-v6"]))


# ---- extra: 长菜单加量 (v6.1)

def _v5(ctx, k, q="q"):
    from sors.data.synth_v5 import V5Item
    return V5Item(domain="d", context_id=ctx, question_id=q, kind="k", goal="breadth", label="", texts=["t"], asks=["a"],
                  rows=[f"r{j}" for j in range(k)], bare=None, qtype="choice", target=None, gold=0)


def _long_items():
    return [it for m in range(200) for it in (_v5(f"cancel#{m}/b", 40 if m % 2 else 3, "q1"), _v5(f"cancel#{m}/b", 3, "q2"))]


def test_extra_long_menus_come_only_from_material_groups_the_classes_did_not_take():
    items = _long_items()
    base = {"classes": {"base": ["base"]}, "n": {"base": 20}, "eval_n": 10, "salt": "t:"}
    plain = set(build_selection(items, base))
    spec = dict(base, extra=[{"name": "longmenu", "min_options": 30, "eval_n": 6, "n": 15, "salt": "lm:"}])
    keys = build_selection(items, spec)
    added = [k for k in keys if k not in plain]
    assert plain <= set(keys) and len(added) == 15
    rows = {(it.domain, it.context_id, it.question_id): it for it in items}
    assert all(len(rows[k].rows) >= 30 for k in added)
    taken = {c for _, c, _ in plain}
    assert not {c for _, c, _ in added} & taken


def test_a_smaller_extra_n_is_a_prefix_and_its_held_out_menus_never_train():
    items = _long_items()
    base = {"classes": {"base": ["base"]}, "n": {"base": 20}, "eval_n": 10, "salt": "t:"}
    plain = set(build_selection(items, base))
    small = set(build_selection(items, dict(base, extra=[{"name": "lm", "min_options": 30, "eval_n": 6, "n": 5, "salt": "lm:"}])))
    big = build_selection(items, dict(base, extra=[{"name": "lm", "min_options": 30, "eval_n": 6, "n": 1000, "salt": "lm:"}]))
    assert small <= set(big)
    long_total = sum(len(it.rows) >= 30 for it in items)
    long_in_big = sum(len(it.rows) >= 30 for it in items if (it.domain, it.context_id, it.question_id) in set(big))
    assert long_in_big < long_total  # 留出的长菜单题永远不进训练


def test_synth_v6_1_is_its_own_selector_and_reads_its_own_directory():
    import random
    from test_train_cli import _args, _mod
    assert _mod.parse_datasets("synth-v6.1") == ["synth-v6.1"]
    with pytest.raises(SystemExit):
        _mod.parse_datasets("synth-v6.1+synth-v6")
    full = load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED])))
    root = _assets([_key(it) for it in full[:3]])
    (root / "synth-intents-v6").rename(root / "synth-intents-v6.1")
    from sors.data.paths import asset_path
    shutil.copytree(asset_path("synth-simple-eval"), root / "synth-simple-eval")
    try:
        sample, _, info = _mod.build_data(_args("synth-v6.1", eval="simple", datasets_dir=str(root),
                                                passes=f"{full[0].goal}=1"))
    finally:
        shutil.rmtree(root)
    assert info["synth_v5_items"] == 3 and info["synth_v6_selection"]["name"] == "synth-intents-v6.1"
    assert len(sample(3, random.Random(0))) == 3


# ---- extra: 整个领域加入 (v6.2 的 fact_check)

def _domain_items():
    from sors.data.synth_v5 import V5Item
    base = _long_items()
    new = [V5Item(domain="fact_check", context_id=f"fact_check_xatm/m{m:05d}", question_id=f"q{j}", kind="k", goal="breadth",
                  label="", texts=["t"], asks=["a"], rows=["no", "yes"], bare=None, qtype="bool", target=None, gold=0)
           for m in range(30) for j in range(2)]
    return base + new


def test_a_domain_rule_adds_every_binding_of_that_domain_and_leaves_the_rest_unchanged():
    items = _domain_items()
    lm = {"name": "longmenu", "min_options": 30, "eval_n": 6, "n": 15, "salt": "lm:"}
    base = {"classes": {"base": ["base"]}, "n": {"base": 20}, "eval_n": 10, "salt": "t:", "extra": [lm]}
    before = build_selection(items, base)
    after = build_selection(items, dict(base, extra=[lm, {"name": "fact_check", "domain": "fact_check"}]))
    added = [k for k in after if k not in set(before)]
    assert set(before) <= set(after)
    assert added == [(it.domain, it.context_id, it.question_id) for it in items if it.domain == "fact_check"]


def test_a_domain_rule_skips_dropped_materials():
    items = _domain_items()
    spec = {"classes": {"base": ["base"]}, "n": {"base": 20}, "eval_n": 10, "salt": "t:",
            "extra": [{"name": "fact_check", "domain": "fact_check"}]}
    keys = build_selection(items, spec, drop={"fact_check_xatm/m00003"})
    assert sum(k[0] == "fact_check" for k in keys) == 58
    assert not any(c == "fact_check_xatm/m00003" for _, c, _ in keys)


def test_synth_v6_2_is_its_own_selector_and_reads_its_own_directory():
    import random
    from test_train_cli import _args, _mod
    assert _mod.parse_datasets("synth-v6.2") == ["synth-v6.2"]
    for other in ("synth-v6", "synth-v6.1", "synth-v5"):
        with pytest.raises(SystemExit):
            _mod.parse_datasets(f"synth-v6.2+{other}")
    full = load_synth_v5(_data(telecom=(TELECOM_Q, [*TELECOM_C, EDITED])))
    root = _assets([_key(it) for it in full[:3]])
    (root / "synth-intents-v6").rename(root / "synth-intents-v6.2")
    from sors.data.paths import asset_path
    shutil.copytree(asset_path("synth-simple-eval"), root / "synth-simple-eval")
    try:
        sample, _, info = _mod.build_data(_args("synth-v6.2", eval="simple", datasets_dir=str(root),
                                                passes=f"{full[0].goal}=1"))
    finally:
        shutil.rmtree(root)
    assert info["synth_v5_items"] == 3 and info["synth_v6_selection"]["name"] == "synth-intents-v6.2"
    assert len(sample(3, random.Random(0))) == 3
    assert "-fallback0.5" in _mod.run_tag(_mod.build_parser().parse_args(["--dataset", "synth-v6.2"]))
