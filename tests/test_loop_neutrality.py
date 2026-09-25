import ast
from types import SimpleNamespace

import pytest

from kernmorph.delta_semantics import DeltaComputation, DeltaExpr as E
from kernmorph.loop_neutrality import prove_zero_loop_continuation
from kernmorph.source_ir import (
    DeltaFragment, DeltaSplice, SourceCut, SourceValueSlot,
    get_source_node_id, parse_source_program,
    SynthesisPatch, render_candidate_source,
 )
from kernmorph.synthesis import SynthesisConfig, _loop_refinements_for_selection


def _source(tmp_path, extra=(), result="acc", weight="weights.to(tl.float16)"):
    lines = [
        "import triton", "import triton.language as tl",
        "@triton.jit",
        "def kernel(q, key, value, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):",
        "    rows = start_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        "    cols = tl.arange(0, BLOCK_N)",
        "    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)",
        "    cursor = 0",
        "    for offset in tl.range(0, 64, BLOCK_N):",
        "        kv = tl.load(key + cursor)",
        "        scores = tl.dot(q, kv)",
        "        weights = delta(scores)",
        "        weights = " + weight,
        "        acc = tl.dot(weights, value, acc)",
        *["        " + s for s in extra],
        "        cursor += BLOCK_N",
        "    return " + result,
        "def run_kernmorph_source(q, key, value, params):",
        "    return q",
    ]
    return parse_source_program(tmp_path / "source.py", chr(10).join(lines))


def _loop(program):
    return next(n for n in ast.walk(program.ast) if isinstance(n, ast.For))


def test_zero_dot_preserves_accumulator_and_dead_address_cursor(tmp_path):
    p = _source(tmp_path)
    proof = prove_zero_loop_continuation(p.ast, get_source_node_id(_loop(p)), "delta")
    assert proof is not None
    assert proof.state == ("acc",)
    assert proof.address_cursors == ("cursor",)


@pytest.mark.parametrize("weight", ["weights + 1.0", "tl.sigmoid(weights)", "unknown(weights)"])
def test_nonzero_or_unknown_continuation_does_not_elide(tmp_path, weight):
    p = _source(tmp_path, weight=weight)
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(_loop(p)), "delta") is None


@pytest.mark.parametrize("extra,result", [
    (("acc += 1.0",), "acc"),
    (("acc *= 2.0",), "acc"),
    (("tl.store(value, weights)",), "acc"),
    (("tl.atomic_add(value, weights)",), "acc"),
    (("other = delta(scores)",), "(acc, other)"),
    ((), "(acc, cursor)"),
    ((), "(acc, offset)"),
    ((), "(acc, scores)"),
    (("acc += cursor",), "acc"),
    (("cursor = 7",), "acc"),
])
def test_side_effects_and_escaping_state_are_not_neutral(tmp_path, extra, result):
    p = _source(tmp_path, extra=extra, result=result)
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(_loop(p)), "delta") is None


def _selection(p, expression):
    score = next(n for n in ast.walk(p.ast) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "scores" for t in n.targets))
    weight = next(n for n in ast.walk(p.ast) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "delta")
    score_id, weight_id = get_source_node_id(score), get_source_node_id(weight)
    bindings = {
        "__slot_output": ast.Name(id="weights", ctx=ast.Store()),
        "__load_data": ast.Name(id="scores", ctx=ast.Load()),
        "__index_i": ast.parse("rows[:, None]", mode="eval").body,
        "__index_j": ast.parse("offset + cols[None, :]", mode="eval").body,
    }
    splice = DeltaSplice(
        cut=SourceCut(SourceValueSlot(score_id, "weights", consumer_node_id=weight_id), dropped_node_ids=(weight_id,)),
        fragment=DeltaFragment(tuple(ast.parse("__slot_output = delta(__load_data)").body), output_name="weights"),
        bindings=bindings, metadata={"helper": "delta"},
    )
    computation = DeltaComputation("out", 0, expression)
    selected = SimpleNamespace(
        group=SimpleNamespace(computation=computation, helper_functions=()),
        option=SimpleNamespace(splices=(splice,)),
    )
    return selected, splice


@pytest.mark.parametrize("nonlinearity", ["relu", "sigmoid", "tanh"])
@pytest.mark.parametrize("union", [False, True])
def test_semantic_support_reaches_real_tile_domain_and_renderer(tmp_path, nonlinearity, union):
    p = _source(tmp_path)
    pred = E("le", (E("index", ("j",)), E("index", ("i",))))
    if union:
        pred = E("logical_or", (E("lt", (E("index", ("j",)), 16)), pred))
    expression = E("mul", (E("where", (pred, E(nonlinearity, (E("load", ("data", 0)),)), 0.0)), 0.125))
    selected, splice = _selection(p, expression)
    refinements = _loop_refinements_for_selection(SimpleNamespace(source_program=p), (selected,), SynthesisConfig())
    explicit = _loop_refinements_for_selection(
        SimpleNamespace(source_program=p), (selected,), SynthesisConfig(assume_finite_math=True)
    )
    assert [r.summary() for r in refinements] == [r.summary() for r in explicit]
    assert len(refinements) == 1
    bound = ast.unparse(refinements[0].new_hi)
    assert "start_m * BLOCK_M + BLOCK_M" in bound
    assert ("tl.maximum" in bound) == union
    assert refinements[0].metadata["neutral_state"] == ["acc"]
    rendered = render_candidate_source(p, SynthesisPatch(splices=(splice,), loop_refinements=refinements), "generated_kernel")
    assert "for offset in tl.range(0, tl." in rendered
    assert "weights = delta(scores)" in rendered
    assert rendered == render_candidate_source(
        p, SynthesisPatch(splices=(splice,), loop_refinements=explicit), "generated_kernel"
    )


def test_synthesis_contract_and_ablation_disable_zero_trimming(tmp_path):
    p = _source(tmp_path)
    pred = E("le", (E("index", ("j",)), E("index", ("i",))))
    selected, _ = _selection(p, E("where", (pred, E("load", ("data", 0)), 0.0)))
    for config in [SynthesisConfig(assume_finite_math=False), SynthesisConfig(ablation="no_tile_domain_refinement")]:
        assert _loop_refinements_for_selection(SimpleNamespace(source_program=p), (selected,), config) == ()


def test_zero_sum_accumulation_uses_same_neutrality_rule(tmp_path):
    p = _source(tmp_path)
    loop = _loop(p)
    for stmt in loop.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "acc" for t in stmt.targets):
            stmt.value = ast.parse("acc + tl.sum(weights, 1)", mode="eval").body
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(loop), "delta") is not None


def test_conditional_state_update_is_not_silently_dropped(tmp_path):
    p = _source(tmp_path)
    loop = _loop(p)
    loop.body.insert(-1, ast.If(test=ast.Name(id="enabled",ctx=ast.Load()), body=ast.parse("acc += 1.0").body, orelse=[]))
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(loop), "delta") is None


def test_second_accumulator_requires_independent_neutrality(tmp_path):
    p = _source(tmp_path, extra=("other = other + tl.sum(scores, 1)",), result="(acc, other)")
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(_loop(p)), "delta") is None


@pytest.mark.parametrize("cursor", [True, False])
def test_shifted_start_needs_cursor_rebasing_but_direct_addressing_is_safe(tmp_path, cursor):
    p = _source(tmp_path)
    loop = _loop(p)
    if not cursor:
        for stmt in loop.body:
            if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "kv" for t in stmt.targets):
                stmt.value = ast.parse("tl.load(key + offset)", mode="eval").body
        loop.body = [s for s in loop.body if not isinstance(s, ast.AugAssign)]
    predicate = E("ge", (E("index", ("j",)), E("sub", (E("index", ("i",)), 16))))
    selected, _ = _selection(p, E("where", (predicate, E("load", ("data", 0)), 0.0)))
    refinements = _loop_refinements_for_selection(SimpleNamespace(source_program=p), (selected,), SynthesisConfig(assume_finite_math=True))
    assert bool(refinements) is not cursor


def test_volatile_memory_reads_cannot_be_elided(tmp_path):
    p = _source(tmp_path)
    for call in ast.walk(_loop(p)):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "load":
            call.keywords.append(ast.keyword(arg="volatile", value=ast.Constant(value=True)))
    assert prove_zero_loop_continuation(p.ast, get_source_node_id(_loop(p)), "delta") is None


@pytest.mark.parametrize("operation", ["identity", "add", "tanh"])
@pytest.mark.parametrize("union", [False, True])
def test_existing_infinity_mask_refinements_are_unchanged(tmp_path, operation, union):
    p = _source(tmp_path)
    pred = E("le", (E("index", ("j",)), E("index", ("i",))))
    if union:
        pred = E("logical_or", (E("lt", (E("index", ("j",)), 16)), pred))
    value = E("load", ("data", 0))
    if operation == "add":
        value = E("add", (value, 0.125))
    elif operation == "tanh":
        value = E("tanh", (value,))
    selected, _ = _selection(p, E("where", (pred, value, -float("inf"))))
    inputs = SimpleNamespace(source_program=p)
    before = _loop_refinements_for_selection(inputs, (selected,), SynthesisConfig(assume_finite_math=False))
    after = _loop_refinements_for_selection(inputs, (selected,), SynthesisConfig())
    assert before
    assert [r.summary() for r in before] == [r.summary() for r in after]
