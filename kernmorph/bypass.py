"""Compile a graph-authorized operand bypass into source expression splices."""
from __future__ import annotations

import ast
import copy

from kernmorph.source_ir import DeltaFragment, DeltaSplice, SourceCut, SourceValueSlot


_BINARY_OPS = {
    "aten::add": ast.Add, "aten::sub": ast.Sub,
    "aten::mul": ast.Mult, "aten::div": ast.Div,
}


def compile_operand_bypass(program, source_values, correspondence, region):
    """Bypass only expressions whose *both* SSA operands have correspondence.

    Region extraction has already checked every high-level use is rewired.
    Keep enclosing masks and all other source computations/stores unchanged.
    Unsupported operators and composite operands produce no guessed edits.
    """
    op = _BINARY_OPS.get((region.source_bypass_op or "").split(".")[0])
    if op is None or len(region.source_bypass_inputs) != 2:
        return ()
    producers = [
        {m.source_node_id for m in correspondence.matches
         if m.fx_node_id == name and m.match_kind == "row_coordinate"}
        for name in region.source_bypass_inputs
    ]
    if not all(producers):
        return ()
    splices = []
    for function_name in program.kernels:
        graph = source_values.ssa_graph_for_function(function_name)
        if graph is None:
            continue
        for occurrence in graph.expressions:
            expression = occurrence.expr
            if not isinstance(expression, ast.BinOp) or not isinstance(expression.op, op):
                continue
            operands = (expression.left, expression.right)
            if not all(isinstance(value, ast.Name) for value in operands):
                continue
            dependencies = {value.name: value.producer_node_id for value in occurrence.dependencies}
            if not all(dependencies.get(value.id) in allowed for value, allowed in zip(operands, producers)):
                continue
            replacement = copy.deepcopy(operands[region.bypass_arg_index])
            slot = SourceValueSlot(
                producer_node_id=occurrence.statement_node_id,
                consumer_node_id=occurrence.statement_node_id,
                slot_node_id=occurrence.expr_node_id,
                value_name=replacement.id, value_expr=replacement,
                placement="replace_expr",
            )
            splices.append(DeltaSplice(
                cut=SourceCut(slot=slot, placement="replace_expr"),
                fragment=DeltaFragment(statements=(ast.Assign(
                    targets=[ast.Name(id="__slot_output", ctx=ast.Store())], value=replacement,
                ),)),
                bindings={},
                metadata={"kind": "operand_bypass", "source_op": region.source_bypass_op,
                          "source_operands": list(region.source_bypass_inputs),
                          "bypass_arg_index": region.bypass_arg_index,
                          "uses_helper": False},
            ))
    return tuple(splices)
