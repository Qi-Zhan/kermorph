"""Neutral-loop proof over source patch IR under finite arithmetic."""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass

from kernmorph.source_ir import SourceNodeId, get_source_node_id


class _UnprovedLoop(Exception):
    pass


def _names(node, context=ast.Load):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, context)}


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _call_name(node.value) + "." + node.attr
    return ""


def _binary(op, a, b):
    if isinstance(op, (ast.Add, ast.Sub)) and b == 0:
        return a
    if isinstance(op, ast.Add) and a == 0:
        return b
    if isinstance(op, ast.Mult):
        if a == 0 or b == 0:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
    if isinstance(op, ast.Div) and b == 1:
        return a
    return (type(op).__name__, a, b)


class _ZeroInterpreter:
    def __init__(self, helper):
        self.helper = helper
        self.seen_zero_reduction = False

    def expr(self, node, env):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise _UnprovedLoop("nonfinite continuation constant")
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id, ("input", node.id))
        if isinstance(node, (ast.Tuple, ast.List)):
            return ("sequence", *(self.expr(n, env) for n in node.elts))
        if isinstance(node, ast.BinOp):
            return _binary(node.op, self.expr(node.left, env), self.expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            a = self.expr(node.operand, env)
            if a == 0 and isinstance(node.op, (ast.UAdd, ast.USub)):
                return 0
            return ("unary", type(node.op).__name__, a)
        if isinstance(node, ast.Subscript):
            a = self.expr(node.value, env)
            return 0 if a == 0 else ("index", a, ast.dump(node.slice))
        if isinstance(node, ast.Attribute):
            return ("attribute", self.expr(node.value, env), node.attr)
        if isinstance(node, ast.Compare):
            return ("compare", ast.dump(node), *(self.expr(n, env) for n in [node.left, *node.comparators]))
        if not isinstance(node, ast.Call):
            raise _UnprovedLoop(type(node).__name__)
        name = _call_name(node.func)
        if name == "tl.load" and any(
            k.arg == "volatile" and not (isinstance(k.value, ast.Constant) and k.value.value is False)
            for k in node.keywords
        ):
            raise _UnprovedLoop("volatile load is observable")
        args = [self.expr(a, env) for a in node.args]
        kwargs = tuple((k.arg, self.expr(k.value, env)) for k in node.keywords)
        if name == self.helper:
            return 0
        if name == "tl.dot":
            if kwargs:
                raise _UnprovedLoop("unproved dot keyword semantics")
            if len(args) in (2, 3) and (args[0] == 0 or args[1] == 0):
                self.seen_zero_reduction = True
                return args[2] if len(args) == 3 else 0
            return ("dot", *args)
        if name == "tl.sum" and args[0] == 0:
            self.seen_zero_reduction = True
            return 0
        if name in {"tl.exp", "tl.exp2", "tl.math.exp", "tl.math.exp2"} and args[0] == 0:
            return 1
        if name in {"tl.trans", "tl.reshape", "tl.broadcast_to", "tl.cast"} and args[0] == 0:
            return 0
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"to", "reshape", "trans", "permute", "broadcast_to"}:
            a = self.expr(node.func.value, env)
            return 0 if a == 0 else (name, a, *args, kwargs)
        pure = {"tl.load", "tl.arange", "tl.full", "tl.zeros", "tl.maximum", "tl.minimum", "tl.max", "tl.sum", "tl.multiple_of"}
        if name in pure or name.endswith(".load"):
            return (name, *args, kwargs)
        raise _UnprovedLoop("unproved call: " + name)

    def statements(self, statements, env):
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                if any(not isinstance(t, ast.Name) for t in stmt.targets):
                    raise _UnprovedLoop("non-scalar assignment target")
                value = self.expr(stmt.value, env)
                for target in stmt.targets:
                    env[target.id] = value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                env[name] = _binary(stmt.op, env.get(name, ("input", name)), self.expr(stmt.value, env))
            elif isinstance(stmt, ast.If):
                self.expr(stmt.test, env)
                yes, no = dict(env), dict(env)
                self.statements(stmt.body, yes)
                self.statements(stmt.orelse, no)
                for name in yes.keys() | no.keys():
                    a, b = yes.get(name, ("input", name)), no.get(name, ("input", name))
                    env[name] = a if a == b else ("choice", a, b)
            elif not isinstance(stmt, ast.Pass):
                raise _UnprovedLoop("unproved statement: " + type(stmt).__name__)


def _upward_reads(statements, defined=None):
    defined, reads = set(defined or ()), set()
    for stmt in statements:
        if isinstance(stmt, ast.If):
            reads |= _names(stmt.test) - defined
            a, da = _upward_reads(stmt.body, defined)
            b, db = _upward_reads(stmt.orelse, defined)
            reads |= a | b
            defined |= da & db
        else:
            reads |= _names(stmt) - defined
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id not in defined:
                reads.add(stmt.target.id)
            defined |= _names(stmt, ast.Store)
    return reads, defined


def _address_cursors(loop, observable):
    """Allow only dead stride cursors used exclusively in load addresses."""
    result = set()
    for stmt in loop.body:
        if not isinstance(stmt, ast.AugAssign) or not isinstance(stmt.target, ast.Name) or not isinstance(stmt.op, ast.Add):
            continue
        name = stmt.target.id
        if name in observable or not isinstance(loop.iter, ast.Call) or len(loop.iter.args) < 3:
            continue
        if ast.dump(stmt.value) != ast.dump(loop.iter.args[2]):
            continue
        writes = [n for n in ast.walk(loop) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name]
        if len(writes) != 1:
            continue
        allowed = True
        for other in ast.walk(loop):
            if not isinstance(other, ast.stmt) or other is loop or other is stmt:
                continue
            if isinstance(other, ast.If):
                if name in _names(other.test):
                    allowed = False
                continue
            if name not in _names(other):
                continue
            load_reads = set()
            for call in ast.walk(other):
                if isinstance(call, ast.Call) and (_call_name(call.func) == "tl.load" or _call_name(call.func).endswith(".load")):
                    for arg in call.args:
                        load_reads |= {id(n) for n in ast.walk(arg) if isinstance(n, ast.Name) and n.id == name}
            if any(id(n) not in load_reads for n in ast.walk(other) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == name):
                allowed = False
        if allowed:
            result.add(name)
    return result


@dataclass(frozen=True)
class ContributionProof:
    loop_node_id: SourceNodeId
    state: tuple[str, ...]
    address_cursors: tuple[str, ...]


def prove_zero_loop_continuation(module: ast.Module, loop_id: SourceNodeId, helper: str) -> ContributionProof | None:
    """Prove backedge/live-out state neutral when the helper returns zero."""
    loop = next((n for n in ast.walk(module) if isinstance(n, ast.For) and get_source_node_id(n) == loop_id), None)
    if loop is None or loop.orelse or not isinstance(loop.target, ast.Name):
        return None
    calls = [n for n in ast.walk(loop) if isinstance(n, ast.Call) and _call_name(n.func) == helper]
    if len(calls) != 1:
        return None
    parent = {id(child): node for node in ast.walk(module) for child in ast.iter_child_nodes(node)}
    observable = set()
    current = loop
    while id(current) in parent:
        owner = parent[id(current)]
        if isinstance(owner, (ast.For, ast.While, ast.AsyncFor)):
            return None
        for _, value in ast.iter_fields(owner):
            if isinstance(value, list) and current in value:
                for later in value[value.index(current) + 1:]:
                    if isinstance(later, ast.AST):
                        observable |= _names(later)
        if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        current = owner
    if loop.target.id in observable:
        return None
    reads, assigned = _upward_reads(loop.body)
    assigned = set().union(*(_names(stmt, ast.Store) for stmt in loop.body))
    carried = (assigned & (reads | observable)) - {loop.target.id}
    cursors = _address_cursors(loop, observable)
    interpreter = _ZeroInterpreter(helper)
    env = {}
    try:
        interpreter.statements(loop.body, env)
    except _UnprovedLoop:
        return None
    state = carried - cursors
    if not state or not interpreter.seen_zero_reduction:
        return None
    if any(env.get(name, ("input", name)) != ("input", name) for name in state):
        return None
    return ContributionProof(loop_id, tuple(sorted(state)), tuple(sorted(cursors)))
