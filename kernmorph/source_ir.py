from __future__ import annotations

import ast as py_ast
import builtins
import copy
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

from kernmorph.artifacts import ArtifactAdapter, ArtifactWrapperContext


SourceNodeId: TypeAlias = str

SOURCE_NODE_ID_ATTR = "_kernmorph_source_node_id"
SOURCE_EXPR_ID_ATTR = "_kernmorph_source_expr_id"
_BUILTIN_NAMES = set(dir(builtins))


@dataclass(frozen=True)
class SourceSpan:
    """Line/column metadata for a source AST node."""

    path: Path
    line: int | None
    column: int | None
    end_line: int | None
    end_column: int | None

    def display(self) -> str:
        if self.line is None:
            return str(self.path)
        return f"{self.path}:{self.line}:{(self.column or 0) + 1}"


@dataclass(frozen=True)
class SourceNodeInfo:
    """Debug metadata for one stable source AST node identity."""

    node_id: SourceNodeId
    kind: str
    function_name: str
    span: SourceSpan
    name: str | None = None
    detail: str | None = None

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.node_id,
            "kind": self.kind,
            "function": self.function_name,
            "span": self.span.display(),
        }
        if self.name is not None:
            result["name"] = self.name
        if self.detail is not None:
            result["detail"] = self.detail
        return result


@dataclass(frozen=True)
class SourceFunction:
    """A Python function defined in source.py."""

    name: str
    node_id: SourceNodeId
    node: py_ast.FunctionDef | py_ast.AsyncFunctionDef
    span: SourceSpan

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "node_id": self.node_id,
            "span": self.span.display(),
        }


@dataclass(frozen=True)
class TritonKernel(SourceFunction):
    """A @triton.jit function that can be targeted by source value-flow splices."""

    launched_from_entrypoint: bool = False

    def summary(self) -> dict[str, Any]:
        result = super().summary()
        result["launched_from_entrypoint"] = self.launched_from_entrypoint
        return result


@dataclass(frozen=True)
class SourceProgram:
    """AST-backed representation of source.py."""

    path: Path
    ast: py_ast.Module
    functions: dict[str, SourceFunction]
    kernels: dict[str, TritonKernel]
    source_map: dict[SourceNodeId, SourceNodeInfo]
    line_count: int = 0
    byte_count: int = 0
    sha1: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "lines": self.line_count,
            "bytes": self.byte_count,
            "sha1": self.sha1,
            "functions": sorted(self.functions),
            "kernels": sorted(self.kernels),
            "source_nodes": len(self.source_map),
        }


@dataclass(frozen=True)
class SourceValueHole:
    """One value made available by cutting a source value-flow region."""

    name: str
    source_node_id: SourceNodeId | None = None
    value_name: str | None = None

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {"name": self.name}
        if self.source_node_id is not None:
            result["source_node_id"] = self.source_node_id
        if self.value_name is not None:
            result["value_name"] = self.value_name
        return result


@dataclass(frozen=True)
class SourceValueSlot:
    """Continuation point where a fragment output is wired back into source."""

    producer_node_id: SourceNodeId
    value_name: str
    consumer_node_id: SourceNodeId | None = None
    slot_node_id: SourceNodeId | None = None
    value_expr: py_ast.expr | None = None
    placement: str = "after_producer"
    kernel_arguments: tuple["KernelArgument", ...] = ()

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "producer_node_id": self.producer_node_id,
            "value_name": self.value_name,
            "placement": self.placement,
        }
        if self.consumer_node_id is not None:
            result["consumer_node_id"] = self.consumer_node_id
        if self.slot_node_id is not None:
            result["slot_node_id"] = self.slot_node_id
        if self.value_expr is not None:
            result["value_expr"] = _unparse_fragment_node(self.value_expr)
        if self.kernel_arguments:
            result["kernel_arguments"] = [argument.summary() for argument in self.kernel_arguments]
        return result


@dataclass(frozen=True)
class SourceCut:
    """A source value-flow cut that exposes holes and a continuation slot."""

    slot: SourceValueSlot
    input_holes: tuple[SourceValueHole, ...] = ()
    dropped_node_ids: tuple[SourceNodeId, ...] = ()
    placement: str = "after_producer"

    def summary(self) -> dict[str, Any]:
        return {
            "slot": self.slot.summary(),
            "input_holes": [hole.summary() for hole in self.input_holes],
            "dropped_node_ids": list(self.dropped_node_ids),
            "placement": self.placement,
        }


@dataclass(frozen=True)
class DeltaFragment:
    """Source-language AST fragment produced from a target delta semantic tree."""

    statements: tuple[py_ast.stmt, ...]
    output_name: str | None = None

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "statements": [_unparse_fragment_node(stmt) for stmt in self.statements],
        }
        if self.output_name is not None:
            result["output_name"] = self.output_name
        return result


@dataclass(frozen=True)
class DeltaSplice:
    """Attach one semantic delta fragment to a cut source value-flow slot."""

    cut: SourceCut
    fragment: DeltaFragment
    bindings: dict[str, py_ast.expr] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "cut": self.cut.summary(),
            "fragment": self.fragment.summary(),
            "bindings": {name: _unparse_fragment_node(expr) for name, expr in self.bindings.items()},
        }
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        return result


@dataclass(frozen=True)
class KernelArgument:
    """A wrapper-visible value that must be forwarded into a Triton kernel."""

    kernel_name: str
    arg_name: str
    source_expr: py_ast.expr

    def summary(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel_name,
            "arg": self.arg_name,
            "source": _unparse_fragment_node(self.source_expr),
        }


@dataclass(frozen=True)
class LoopDomainInterval:
    """One source loop interval produced by tile-domain analysis."""

    lo: py_ast.expr | None = None
    hi: py_ast.expr | None = None

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.lo is not None:
            result["lo"] = _unparse_fragment_node(self.lo)
        if self.hi is not None:
            result["hi"] = _unparse_fragment_node(self.hi)
        return result


@dataclass(frozen=True)
class LoopDomainRefinement:
    """A source loop bound replacement derived from tile-domain analysis."""

    loop_node_id: SourceNodeId
    new_lo: py_ast.expr | None = None
    new_hi: py_ast.expr | None = None
    new_step: py_ast.expr | None = None
    intervals: tuple[LoopDomainInterval, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {"loop_node_id": self.loop_node_id}
        if self.new_lo is not None:
            result["new_lo"] = _unparse_fragment_node(self.new_lo)
        if self.new_hi is not None:
            result["new_hi"] = _unparse_fragment_node(self.new_hi)
        if self.new_step is not None:
            result["new_step"] = _unparse_fragment_node(self.new_step)
        if self.intervals:
            result["intervals"] = [interval.summary() for interval in self.intervals]
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        return result


@dataclass(frozen=True)
class SynthesisPatch:
    """Semantic delta splices plus strategy metadata."""

    splices: tuple[DeltaSplice, ...]
    helper_functions: tuple[py_ast.FunctionDef | py_ast.AsyncFunctionDef, ...] = ()
    kernel_arguments: tuple[KernelArgument, ...] = ()
    loop_refinements: tuple[LoopDomainRefinement, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "splices": [splice.summary() for splice in self.splices],
            "helper_functions": [function.name for function in self.helper_functions],
            "kernel_arguments": [argument.summary() for argument in self.kernel_arguments],
            "loop_refinements": [refinement.summary() for refinement in self.loop_refinements],
            "metadata": dict(self.metadata),
        }


class UnsupportedArtifactEntrypointError(RuntimeError):
    pass


class NoPublicArtifactEntrypointError(UnsupportedArtifactEntrypointError):
    pass


def _unparse_fragment_node(node: py_ast.AST) -> str:
    return py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(node)))


def parse_source_program(path: Path, text: str | None = None) -> SourceProgram:
    """Parse source.py into an annotated AST IR."""
    path = Path(path)
    source = text if text is not None else path.read_text(encoding="utf-8")
    module_ast = py_ast.parse(source, filename=str(path))
    functions = _top_level_functions(module_ast)
    kernel_names = {name for name, node in functions.items() if _is_triton_jit_function(node)}
    launched_kernel_names = _launched_kernel_names(functions.get("run_kernmorph_source"), functions, kernel_names)

    source_map: dict[SourceNodeId, SourceNodeInfo] = {}
    function_objects: dict[str, SourceFunction] = {}
    kernel_objects: dict[str, TritonKernel] = {}

    for name, node in functions.items():
        kind = "kernel" if name in kernel_names else "function"
        annotator = _FunctionAnnotator(
            path=path,
            function_name=name,
            function_kind=kind,
            source_map=source_map,
        )
        node_id = annotator.annotate(node)
        span = _span(path, node)
        if name in kernel_names:
            kernel = TritonKernel(
                name=name,
                node_id=node_id,
                node=node,
                span=span,
                launched_from_entrypoint=name in launched_kernel_names,
            )
            kernel_objects[name] = kernel
            function_objects[name] = kernel
        else:
            function_objects[name] = SourceFunction(name=name, node_id=node_id, node=node, span=span)

    return SourceProgram(
        path=path,
        ast=module_ast,
        functions=function_objects,
        kernels=kernel_objects,
        source_map=source_map,
        line_count=len(source.splitlines()),
        byte_count=len(source.encode("utf-8")),
        sha1=hashlib.sha1(source.encode("utf-8")).hexdigest(),
    )


def annotate_function_ast_nodes(
    module_ast: py_ast.Module,
    function_name: str,
    function_kind: str = "kernel",
    path: Path | None = None,
) -> dict[SourceNodeId, SourceNodeInfo]:
    """Annotate a parsed function module using the same IDs as SourceProgram."""
    source_map: dict[SourceNodeId, SourceNodeInfo] = {}
    functions = _top_level_functions(module_ast)
    function = functions.get(function_name)
    if function is None:
        return source_map
    _FunctionAnnotator(
        path=path or Path("<source>"),
        function_name=function_name,
        function_kind=function_kind,
        source_map=source_map,
    ).annotate(function)
    return source_map


def get_source_node_id(node: py_ast.AST) -> SourceNodeId | None:
    return getattr(node, SOURCE_NODE_ID_ATTR, None)


def get_source_expr_id(node: py_ast.AST) -> SourceNodeId | None:
    return getattr(node, SOURCE_EXPR_ID_ATTR, None)


def render_candidate_source(
    source_program: SourceProgram,
    patch: SynthesisPatch,
    function_name: str,
    entrypoint_name: str = "run_kernmorph_source",
) -> str:
    """Apply semantic delta splices and render candidate source."""
    patched = apply_patch_ast(source_program, patch, function_name, entrypoint_name)
    return py_ast.unparse(patched) + "\n"


def apply_patch_ast(
    source_program: SourceProgram,
    patch: SynthesisPatch,
    function_name: str | None = None,
    entrypoint_name: str = "run_kernmorph_source",
) -> py_ast.Module:
    """Apply patch IR while retaining source identities for legality proofs."""
    module_ast = copy.deepcopy(source_program.ast)
    applier = _SpliceRenderer(patch, entrypoint_name=entrypoint_name, function_name=function_name)
    patched = applier.visit(module_ast)
    _insert_helper_functions(patched, patch.helper_functions)
    py_ast.fix_missing_locations(patched)
    return patched


def render_candidate_artifact_source(
    source_program: SourceProgram,
    patch: SynthesisPatch,
    function_name: str,
    entrypoint_name: str = "run_kernmorph_source",
    artifact_adapters: tuple[ArtifactAdapter, ...] = (),
) -> str:
    """Render the final importable artifact with a public production entrypoint."""
    module_ast = copy.deepcopy(source_program.ast)
    applier = _SpliceRenderer(patch, entrypoint_name=entrypoint_name, function_name=None)
    patched = applier.visit(module_ast)
    _insert_helper_functions(patched, patch.helper_functions)
    wrapper = _build_public_artifact_entrypoint(
        source_program,
        patched,
        entrypoint_name,
        function_name,
        patch.kernel_arguments,
        artifact_adapters,
    )
    patched.body = [
        stmt
        for stmt in patched.body
        if not (
            isinstance(stmt, (py_ast.FunctionDef, py_ast.AsyncFunctionDef))
            and stmt.name in {entrypoint_name, function_name}
        )
    ]
    patched.body.append(wrapper)
    py_ast.fix_missing_locations(patched)
    return py_ast.unparse(patched) + "\n"


def _insert_helper_functions(
    module_ast: py_ast.Module,
    helper_functions: tuple[py_ast.FunctionDef | py_ast.AsyncFunctionDef, ...],
) -> None:
    if not helper_functions:
        return
    insert_at = 0
    if (
        module_ast.body
        and isinstance(module_ast.body[0], py_ast.Expr)
        and isinstance(module_ast.body[0].value, py_ast.Constant)
        and isinstance(module_ast.body[0].value.value, str)
    ):
        insert_at = 1
    while insert_at < len(module_ast.body) and isinstance(module_ast.body[insert_at], (py_ast.Import, py_ast.ImportFrom)):
        insert_at += 1
    module_ast.body[insert_at:insert_at] = [copy.deepcopy(function) for function in helper_functions]


class _FunctionAnnotator:
    def __init__(
        self,
        path: Path,
        function_name: str,
        function_kind: str,
        source_map: dict[SourceNodeId, SourceNodeInfo],
    ) -> None:
        self.path = path
        self.function_name = function_name
        self.function_kind = function_kind
        self.base_id = f"{function_kind}:{function_name}"
        self.source_map = source_map

    def annotate(self, node: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> SourceNodeId:
        self._record(node, self.base_id, "function", name=self.function_name)
        self._annotate_stmt_list(node.body, f"{self.base_id}/body")
        return self.base_id

    def _annotate_stmt_list(self, statements: list[py_ast.stmt], path: str) -> None:
        for index, stmt in enumerate(statements):
            stmt_path = f"{path}/stmt:{index}"
            self._annotate_stmt(stmt, stmt_path)

    def _annotate_stmt(self, stmt: py_ast.stmt, path: str) -> SourceNodeId | None:
        if isinstance(stmt, py_ast.Assign):
            target = _assign_target_name(stmt.targets[0]) if stmt.targets else None
            target_label = target or _target_debug(stmt.targets[0]) if stmt.targets else "unknown"
            node_id = f"{path}/assign:{target_label}"
            self._record(stmt, node_id, "assignment", name=target)
            self._annotate_expr(stmt.value, f"{node_id}/value")
            for target_node in stmt.targets:
                self._annotate_expr(target_node, f"{node_id}/target")
            return node_id

        if isinstance(stmt, py_ast.AnnAssign):
            target = _assign_target_name(stmt.target)
            target_label = target or _target_debug(stmt.target)
            node_id = f"{path}/annassign:{target_label}"
            self._record(stmt, node_id, "assignment", name=target)
            if stmt.value is not None:
                self._annotate_expr(stmt.value, f"{node_id}/value")
            self._annotate_expr(stmt.target, f"{node_id}/target")
            return node_id

        if isinstance(stmt, py_ast.AugAssign):
            target = _assign_target_name(stmt.target)
            target_label = target or _target_debug(stmt.target)
            op_name = type(stmt.op).__name__
            node_id = f"{path}/augassign:{target_label}:{op_name}"
            self._record(stmt, node_id, "assignment", name=target, detail=op_name)
            self._annotate_expr(stmt.value, f"{node_id}/value")
            self._annotate_expr(stmt.target, f"{node_id}/target")
            return node_id

        if isinstance(stmt, py_ast.Return):
            node_id = f"{path}/return"
            self._record(stmt, node_id, "return")
            if stmt.value is not None:
                self._annotate_expr(stmt.value, f"{node_id}/value")
            return node_id

        if isinstance(stmt, py_ast.For):
            target = _target_debug(stmt.target)
            node_id = f"{path}/for:{target}"
            self._record(stmt, node_id, "loop", name=target)
            self._annotate_expr(stmt.iter, f"{node_id}/iter")
            self._annotate_stmt_list(stmt.body, f"{node_id}/body")
            self._annotate_stmt_list(stmt.orelse, f"{node_id}/orelse")
            return node_id

        if isinstance(stmt, py_ast.While):
            node_id = f"{path}/while"
            self._record(stmt, node_id, "loop")
            self._annotate_expr(stmt.test, f"{node_id}/test")
            self._annotate_stmt_list(stmt.body, f"{node_id}/body")
            self._annotate_stmt_list(stmt.orelse, f"{node_id}/orelse")
            return node_id

        if isinstance(stmt, py_ast.If):
            node_id = f"{path}/if"
            self._record(stmt, node_id, "branch")
            self._annotate_expr(stmt.test, f"{node_id}/test")
            self._annotate_stmt_list(stmt.body, f"{node_id}/body")
            self._annotate_stmt_list(stmt.orelse, f"{node_id}/orelse")
            return node_id

        if isinstance(stmt, py_ast.Expr):
            node_id = f"{path}/expr"
            expr_id = self._annotate_expr(stmt.value, node_id)
            if expr_id is not None:
                setattr(stmt, SOURCE_NODE_ID_ATTR, expr_id)
            return expr_id

        for field_name, value in py_ast.iter_fields(stmt):
            self._annotate_child_value(value, f"{path}/{field_name}")
        return None

    def _annotate_expr(self, expr: py_ast.AST | None, path: str) -> SourceNodeId | None:
        if expr is None:
            return None

        node_id: SourceNodeId | None = None
        if isinstance(expr, py_ast.Call):
            detail = _call_name(expr.func)
            node_id = f"{path}/call:{detail or 'call'}"
            self._record(expr, node_id, "call", detail=detail)
            self._annotate_expr(expr.func, f"{node_id}/func")
            for index, arg in enumerate(expr.args):
                self._annotate_expr(arg, f"{node_id}/arg:{index}")
            for keyword in expr.keywords:
                keyword_path = keyword.arg or "kw"
                self._annotate_expr(keyword.value, f"{node_id}/kw:{keyword_path}")
            return node_id

        if isinstance(expr, py_ast.BinOp):
            detail = type(expr.op).__name__
            node_id = f"{path}/binop:{detail}"
            self._record(expr, node_id, "arithmetic_expr", detail=detail)
            self._annotate_expr(expr.left, f"{node_id}/left")
            self._annotate_expr(expr.right, f"{node_id}/right")
            return node_id

        if isinstance(expr, py_ast.UnaryOp):
            detail = type(expr.op).__name__
            node_id = f"{path}/unaryop:{detail}"
            self._record(expr, node_id, "arithmetic_expr", detail=detail)
            self._annotate_expr(expr.operand, f"{node_id}/operand")
            return node_id

        if isinstance(expr, py_ast.BoolOp):
            detail = type(expr.op).__name__
            node_id = f"{path}/boolop:{detail}"
            self._record(expr, node_id, "mask_expr", detail=detail)
            for index, value in enumerate(expr.values):
                self._annotate_expr(value, f"{node_id}/value:{index}")
            return node_id

        if isinstance(expr, py_ast.Compare):
            detail = ":".join(type(op).__name__ for op in expr.ops)
            node_id = f"{path}/compare:{detail}"
            self._record(expr, node_id, "mask_expr", detail=detail)
            self._annotate_expr(expr.left, f"{node_id}/left")
            for index, comparator in enumerate(expr.comparators):
                self._annotate_expr(comparator, f"{node_id}/comparator:{index}")
            return node_id

        if isinstance(expr, py_ast.IfExp):
            node_id = f"{path}/ifexp"
            self._record(expr, node_id, "conditional_expr")
            self._annotate_expr(expr.test, f"{node_id}/test")
            self._annotate_expr(expr.body, f"{node_id}/body")
            self._annotate_expr(expr.orelse, f"{node_id}/orelse")
            return node_id

        if isinstance(expr, py_ast.Subscript):
            node_id = f"{path}/subscript"
            self._record(expr, node_id, "subscript_expr")
            self._annotate_expr(expr.value, f"{node_id}/value")
            self._annotate_expr(expr.slice, f"{node_id}/slice")
            return node_id

        if isinstance(expr, py_ast.Name) and isinstance(expr.ctx, py_ast.Load):
            node_id = f"{path}/name:{expr.id}"
            self._record(expr, node_id, "value_ref", name=expr.id)
            return node_id

        if isinstance(expr, py_ast.Constant):
            node_id = f"{path}/constant:{_constant_debug(expr.value)}"
            self._record(expr, node_id, "constant", detail=repr(expr.value))
            return node_id

        for field_name, value in py_ast.iter_fields(expr):
            self._annotate_child_value(value, f"{path}/{field_name}")
        return None

    def _annotate_child_value(self, value: Any, path: str) -> None:
        if isinstance(value, py_ast.expr):
            self._annotate_expr(value, path)
        elif isinstance(value, py_ast.stmt):
            self._annotate_stmt(value, path)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, py_ast.expr):
                    self._annotate_expr(item, f"{path}:{index}")
                elif isinstance(item, py_ast.stmt):
                    self._annotate_stmt(item, f"{path}:{index}")

    def _record(
        self,
        node: py_ast.AST,
        node_id: SourceNodeId,
        kind: str,
        name: str | None = None,
        detail: str | None = None,
    ) -> None:
        setattr(node, SOURCE_NODE_ID_ATTR, node_id)
        if isinstance(node, py_ast.expr):
            setattr(node, SOURCE_EXPR_ID_ATTR, node_id)
        self.source_map[node_id] = SourceNodeInfo(
            node_id=node_id,
            kind=kind,
            function_name=self.function_name,
            span=_span(self.path, node),
            name=name,
            detail=detail,
        )


class _SpliceRenderer(py_ast.NodeTransformer):
    def __init__(self, patch: SynthesisPatch, entrypoint_name: str, function_name: str | None) -> None:
        self.entrypoint_name = entrypoint_name
        self.function_name = function_name
        self.disable_interval_canonicalization = patch.metadata.get("ablation") == "no_interval_canonicalization"
        self.kernel_arguments: dict[str, list[KernelArgument]] = {}
        for argument in patch.kernel_arguments:
            self.kernel_arguments.setdefault(argument.kernel_name, []).append(argument)
        self.loop_refinements: dict[SourceNodeId, LoopDomainRefinement] = {}
        for refinement in patch.loop_refinements:
            if refinement.loop_node_id in self.loop_refinements:
                raise ValueError(f"duplicate loop refinement for {refinement.loop_node_id}")
            self.loop_refinements[refinement.loop_node_id] = refinement
        self.loop_lower_bound_aliases: set[SourceNodeId] = set()
        self.global_names: set[str] = set()
        self.scope_stack: list[set[str]] = []
        self.function_stack: list[str] = []
        self.triton_function_names: set[str] = set()
        self.kernel_argument_insert_index: dict[str, int] = {}
        self.call_keyword_insert_index: dict[str, int] = {}
        self.inserted_kernel_argument_names: dict[str, set[str]] = {}
        self.drop_node_ids = {
            node_id
            for splice in patch.splices
            for node_id in splice.cut.dropped_node_ids
        }
        self.splices_after: dict[SourceNodeId, list[DeltaSplice]] = {}
        self.splices_before: dict[SourceNodeId, list[DeltaSplice]] = {}
        self.expr_replacements: dict[SourceNodeId, DeltaSplice] = {}
        for splice in patch.splices:
            producer_id = splice.cut.slot.producer_node_id
            consumer_id = splice.cut.slot.consumer_node_id
            if splice.cut.placement == "replace_expr":
                expr_id = splice.cut.slot.slot_node_id
                if expr_id is not None:
                    self.expr_replacements[expr_id] = splice
            elif splice.cut.placement == "before_consumer" and consumer_id is not None:
                self.splices_before.setdefault(consumer_id, []).append(splice)
            elif producer_id in self.drop_node_ids and consumer_id is not None:
                self.splices_before.setdefault(consumer_id, []).append(splice)
            else:
                self.splices_after.setdefault(producer_id, []).append(splice)

    def visit_Module(self, node: py_ast.Module):
        self.triton_function_names = {
            name
            for name, function in _top_level_functions(node).items()
            if _is_triton_jit_function(function)
        }
        self.global_names = _assigned_names_in_statements(node.body)
        for statement in node.body:
            if isinstance(statement, (py_ast.Import, py_ast.ImportFrom)):
                self.global_names.update(alias.asname or alias.name.split(".")[0] for alias in statement.names)
        self.call_keyword_insert_index = _call_keyword_insert_indexes(node)
        self._prepare_function_argument_forwarding(node)
        node.body = self._visit_stmt_list(node.body)
        return node

    def visit_FunctionDef(self, node: py_ast.FunctionDef):
        if self.function_name is not None and node.name == self.entrypoint_name:
            node.name = self.function_name
        node.decorator_list = [self.visit(item) for item in node.decorator_list]
        self._forward_kernel_signature_args(node)
        scope_names = self._function_scope_names(node)
        node.args = self.visit(node.args)
        node.returns = self.visit(node.returns) if node.returns is not None else None
        self._apply_loop_lower_bound_alias_refinements(node.body, set(_positional_arg_names(node)) | {"tl"})
        self.scope_stack.append(scope_names)
        self.function_stack.append(node.name)
        try:
            node.body = self._visit_stmt_list(node.body)
        finally:
            self.function_stack.pop()
            self.scope_stack.pop()
        return node

    def visit_AsyncFunctionDef(self, node: py_ast.AsyncFunctionDef):
        if self.function_name is not None and node.name == self.entrypoint_name:
            node.name = self.function_name
        node.decorator_list = [self.visit(item) for item in node.decorator_list]
        self._forward_kernel_signature_args(node)
        scope_names = self._function_scope_names(node)
        node.args = self.visit(node.args)
        node.returns = self.visit(node.returns) if node.returns is not None else None
        self._apply_loop_lower_bound_alias_refinements(node.body, set(_positional_arg_names(node)) | {"tl"})
        self.scope_stack.append(scope_names)
        self.function_stack.append(node.name)
        try:
            node.body = self._visit_stmt_list(node.body)
        finally:
            self.function_stack.pop()
            self.scope_stack.pop()
        return node

    def visit_Call(self, node: py_ast.Call):
        replacement = self._replacement_expr(node)
        if replacement is not None:
            return replacement
        node.func = self.visit(node.func)
        node.args = [self.visit(arg) for arg in node.args]
        node.keywords = [
            py_ast.keyword(arg=keyword.arg, value=self.visit(keyword.value))
            for keyword in node.keywords
        ]
        kernel_name = _launch_target_name(node.func) or _call_name(node.func)
        if kernel_name is None or kernel_name not in self.kernel_arguments:
            return node
        existing = {_unparse_fragment_node(arg) for arg in node.args}
        scope_names = (self.scope_stack[-1] if self.scope_stack else set()) | self.global_names
        current_function = self.function_stack[-1] if self.function_stack else None
        in_triton_function = current_function in self.triton_function_names
        insert_at = min(self.kernel_argument_insert_index.get(kernel_name, len(node.args)), len(node.args))
        for argument in self.kernel_arguments[kernel_name]:
            source_expr = argument.source_expr
            if in_triton_function and argument.arg_name in scope_names:
                source_expr = py_ast.Name(id=argument.arg_name, ctx=py_ast.Load())
            elif not _loaded_names(source_expr) <= scope_names:
                if argument.arg_name not in scope_names:
                    raise ValueError(f"Cannot forward {argument.arg_name} to {kernel_name}: unresolved {_loaded_names(source_expr) - scope_names}")
                source_expr = py_ast.Name(id=argument.arg_name, ctx=py_ast.Load())
            if not _loaded_names(source_expr) <= scope_names:
                continue
            rendered = _unparse_fragment_node(source_expr)
            was_inserted_formal = argument.arg_name in self.inserted_kernel_argument_names.get(kernel_name, set())
            if rendered in existing and not was_inserted_formal:
                continue
            node.args.insert(insert_at, copy.deepcopy(source_expr))
            existing.add(rendered)
            insert_at += 1
        return node

    def visit_For(self, node: py_ast.For):
        node_id = get_source_node_id(node)
        node.target = self.visit(node.target)
        node.iter = self.visit(node.iter)
        if node_id is not None and node_id in self.loop_refinements:
            node.iter = self._apply_loop_refinement(node.iter, self.loop_refinements[node_id])
        node.body = self._visit_stmt_list(node.body)
        node.orelse = self._visit_stmt_list(node.orelse)
        return node

    def visit_While(self, node: py_ast.While):
        node.test = self.visit(node.test)
        node.body = self._visit_stmt_list(node.body)
        node.orelse = self._visit_stmt_list(node.orelse)
        return node

    def visit_If(self, node: py_ast.If):
        node.test = self.visit(node.test)
        node.body = self._visit_stmt_list(node.body)
        node.orelse = self._visit_stmt_list(node.orelse)
        return node

    def generic_visit(self, node: py_ast.AST):
        replacement = self._replacement_expr(node)
        if replacement is not None:
            return replacement
        return super().generic_visit(node)

    def _visit_stmt_list(self, body: list[py_ast.stmt]) -> list[py_ast.stmt]:
        new_body: list[py_ast.stmt] = []
        for stmt in body:
            node_id = get_source_node_id(stmt)
            if node_id is not None:
                new_body.extend(self._instantiate_splices(self.splices_before.get(node_id, ()), stmt))

            if node_id not in self.drop_node_ids:
                visited = self._visit_split_loop_stmt(stmt, node_id, new_body) if node_id is not None else None
                if visited is None:
                    visited = self.visit(stmt)
                if isinstance(visited, list):
                    new_body.extend(visited)
                elif visited is not None:
                    new_body.append(visited)

            if node_id is not None and node_id not in self.drop_node_ids:
                new_body.extend(self._instantiate_splices(self.splices_after.get(node_id, ()), stmt))
        return new_body

    def _forward_kernel_signature_args(self, node: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> None:
        arguments = self.kernel_arguments.get(node.name)
        if not arguments:
            return
        existing = {arg.arg for arg in node.args.args}
        insert_at = min(
            _forwarded_arg_insert_index(node.args),
            self.call_keyword_insert_index.get(node.name, len(node.args.args)),
        )
        self.kernel_argument_insert_index[node.name] = insert_at
        for argument in arguments:
            if argument.arg_name in existing:
                continue
            node.args.args.insert(insert_at, py_ast.arg(arg=argument.arg_name))
            self.inserted_kernel_argument_names.setdefault(node.name, set()).add(argument.arg_name)
            existing.add(argument.arg_name)
            insert_at += 1

    def _prepare_function_argument_forwarding(self, module_ast: py_ast.Module) -> None:
        functions = _module_functions_and_methods(module_ast)
        changed = True
        while changed:
            changed = False
            for function_name, function in functions.items():
                scope_names = self._function_scope_names(function) | self.global_names
                in_triton_function = function_name in self.triton_function_names
                for callee_name in self._called_function_names(function):
                    for argument in self.kernel_arguments.get(callee_name, ()):
                        if not in_triton_function and _loaded_names(argument.source_expr) <= scope_names:
                            continue
                        changed = self._add_forwarded_argument(function_name, argument) or changed

    def _called_function_names(self, function: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> set[str]:
        names: set[str] = set()
        for stmt in function.body:
            for node in py_ast.walk(stmt):
                if not isinstance(node, py_ast.Call):
                    continue
                name = _launch_target_name(node.func) or _call_name(node.func)
                if name is not None:
                    names.add(name)
        return names

    def _add_forwarded_argument(self, function_name: str, argument: KernelArgument) -> bool:
        arguments = self.kernel_arguments.setdefault(function_name, [])
        for existing in arguments:
            if existing.arg_name == argument.arg_name:
                return False
        arguments.append(argument)
        return True

    def _function_scope_names(self, node: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> set[str]:
        scope_names = set(_positional_arg_names(node))
        scope_names.update(_assigned_names_in_statements(node.body))
        return scope_names

    def _instantiate_splices(self, splices: list[DeltaSplice] | tuple[DeltaSplice, ...], anchor: py_ast.stmt):
        statements: list[py_ast.stmt] = []
        for splice in splices:
            binder = _FragmentBindingApplier(splice.bindings)
            for stmt in splice.fragment.statements:
                instantiated = binder.visit(copy.deepcopy(stmt))
                statements.append(py_ast.copy_location(instantiated, anchor))
        return statements

    def _visit_split_loop_stmt(
        self,
        stmt: py_ast.stmt,
        node_id: SourceNodeId,
        preceding_body: list[py_ast.stmt],
    ) -> list[py_ast.stmt] | None:
        if not isinstance(stmt, py_ast.For):
            return None
        refinement = self.loop_refinements.get(node_id)
        if refinement is None or len(refinement.intervals) <= 1:
            return None
        if refinement.new_step is not None:
            return None
        alias = self._loop_split_lower_alias(stmt, preceding_body)
        if alias is None:
            return None
        lower_alias, original_lower = alias
        if not isinstance(stmt.iter, py_ast.Call) or _call_name(stmt.iter.func) not in {"tl.range", "range"}:
            return None
        args = list(stmt.iter.args)
        if len(args) < 2:
            return None
        step = copy.deepcopy(args[2]) if len(args) >= 3 else py_ast.Constant(value=1)
        reset_statements = self._loop_split_reset_statements(preceding_body, lower_alias, original_lower)
        if reset_statements is None:
            return None
        visited_body = self._visit_stmt_list(copy.deepcopy(stmt.body))
        visited_orelse = self._visit_stmt_list(copy.deepcopy(stmt.orelse))
        if self.disable_interval_canonicalization:
            ordered_intervals = self._ordered_loop_split_intervals(refinement)
        else:
            ordered_intervals = self._canonical_loop_split_intervals(refinement, args[0], args[1], step)
        if ordered_intervals is None:
            return None
        current_end: py_ast.expr | None = None
        split_statements: list[py_ast.stmt] = []
        for index, interval in enumerate(ordered_intervals):
            interval_lo = copy.deepcopy(interval.lo) if interval.lo is not None else copy.deepcopy(args[0])
            interval_hi = copy.deepcopy(interval.hi) if interval.hi is not None else copy.deepcopy(args[1])
            if current_end is not None:
                interval_lo = _maximum_expr(interval_lo, _align_expr_to_step(current_end, step))
            if index > 0:
                split_statements.extend(
                    self._instantiate_loop_split_reset(reset_statements, lower_alias, interval_lo, stmt)
                )
                range_lo = py_ast.Name(id=lower_alias, ctx=py_ast.Load())
            else:
                range_lo = interval_lo
            split_loop = copy.deepcopy(stmt)
            split_loop.target = copy.deepcopy(stmt.target)
            split_loop.iter = self._range_call_with_bounds(stmt.iter, range_lo, interval_hi, step)
            split_loop.body = copy.deepcopy(visited_body)
            split_loop.orelse = copy.deepcopy(visited_orelse)
            split_statements.append(py_ast.copy_location(split_loop, stmt))
            current_end = copy.deepcopy(interval_hi)
        return split_statements

    def _ordered_loop_split_intervals(self, refinement: LoopDomainRefinement) -> tuple[LoopDomainInterval, ...] | None:
        original_lower_intervals = tuple(interval for interval in refinement.intervals if interval.lo is None)
        shifted_intervals = tuple(interval for interval in refinement.intervals if interval.lo is not None)
        if len(original_lower_intervals) != 1:
            return None
        return (*original_lower_intervals, *shifted_intervals)

    def _canonical_loop_split_intervals(
        self,
        refinement: LoopDomainRefinement,
        original_lo: py_ast.expr,
        original_hi: py_ast.expr,
        step: py_ast.expr,
    ) -> tuple[LoopDomainInterval, ...] | None:
        original_lower_intervals = tuple(interval for interval in refinement.intervals if interval.lo is None)
        shifted_intervals = tuple(interval for interval in refinement.intervals if interval.lo is not None)
        resolved_original = tuple(
            _resolve_loop_interval(interval, original_lo, original_hi) for interval in original_lower_intervals
        )
        resolved_shifted = tuple(
            _resolve_loop_interval(interval, original_lo, original_hi) for interval in shifted_intervals
        )
        canonical_original = _dedupe_loop_intervals(_drop_structurally_empty_intervals(resolved_original))
        if len(canonical_original) != 1:
            return None
        canonical_shifted = _dedupe_loop_intervals(_drop_structurally_empty_intervals(resolved_shifted))
        canonical = _dedupe_loop_intervals((*canonical_original, *canonical_shifted))
        if _is_one(step):
            canonical = _merge_structurally_adjacent_intervals(canonical)
        return tuple(
            LoopDomainInterval(
                lo=None if _expr_structurally_equal(interval.lo, original_lo) else interval.lo,
                hi=None if _expr_structurally_equal(interval.hi, original_hi) else interval.hi,
            )
            for interval in canonical
        )

    def _loop_split_reset_statements(
        self,
        statements: list[py_ast.stmt],
        lower_alias: str,
        original_lower: py_ast.expr,
    ) -> list[py_ast.stmt] | None:
        setup_statements = self._latest_lower_alias_setup_statements(statements, lower_alias)
        if setup_statements is None:
            return None
        dependent_names = {lower_alias}
        changed = True
        while changed:
            changed = False
            for stmt in statements:
                if any(stmt is existing for existing in setup_statements):
                    continue
                loaded = _loaded_names(stmt)
                if lower_alias not in loaded and not loaded.intersection(dependent_names):
                    continue
                assigned = _assigned_names(stmt)
                if not assigned:
                    continue
                setup_statements.append(stmt)
                dependent_names.update(assigned)
                changed = True
        reset_statements = copy.deepcopy(setup_statements)
        if not self._replace_latest_assignment_to_name(reset_statements, lower_alias, copy.deepcopy(original_lower)):
            return None
        return reset_statements

    def _latest_lower_alias_setup_statements(
        self,
        statements: list[py_ast.stmt],
        lower_alias: str,
    ) -> list[py_ast.stmt] | None:
        for index in range(len(statements) - 1, -1, -1):
            stmt = statements[index]
            if lower_alias not in _assigned_names(stmt):
                continue
            if not self._statement_can_reassign_name(stmt, lower_alias):
                return None
            return [stmt]
        return None

    def _statement_can_reassign_name(self, stmt: py_ast.stmt, name: str) -> bool:
        if isinstance(stmt, py_ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], py_ast.Name) and stmt.targets[0].id == name:
                return True
            return self._target_value(stmt.targets[0], stmt.value, name) is not None
        if isinstance(stmt, py_ast.AnnAssign) and stmt.value is not None:
            return isinstance(stmt.target, py_ast.Name) and stmt.target.id == name
        return False

    def _instantiate_loop_split_reset(
        self,
        statements: list[py_ast.stmt],
        lower_alias: str,
        new_lower: py_ast.expr,
        anchor: py_ast.stmt,
    ) -> list[py_ast.stmt]:
        reset_statements = copy.deepcopy(statements)
        if not self._replace_latest_assignment_to_name(reset_statements, lower_alias, new_lower):
            raise ValueError(f"failed to instantiate loop split lower alias reset: {lower_alias}")
        return [py_ast.copy_location(statement, anchor) for statement in reset_statements]

    def _range_call_with_bounds(
        self,
        iter_node: py_ast.Call,
        lo: py_ast.expr,
        hi: py_ast.expr,
        step: py_ast.expr,
    ) -> py_ast.Call:
        args = list(iter_node.args)
        if len(args) == 1:
            args = [copy.deepcopy(lo), copy.deepcopy(hi), copy.deepcopy(step)]
        elif len(args) == 2:
            args = [copy.deepcopy(lo), copy.deepcopy(hi)]
        else:
            args = [copy.deepcopy(lo), copy.deepcopy(hi), copy.deepcopy(step), *copy.deepcopy(args[3:])]
        return py_ast.Call(func=copy.deepcopy(iter_node.func), args=args, keywords=copy.deepcopy(iter_node.keywords))

    def _apply_loop_refinement(
        self,
        iter_node: py_ast.expr,
        refinement: LoopDomainRefinement,
    ) -> py_ast.expr:
        if not isinstance(iter_node, py_ast.Call) or _call_name(iter_node.func) not in {"tl.range", "range"}:
            raise ValueError(f"loop refinement target is not a range-like call: {refinement.loop_node_id}")
        args = list(iter_node.args)
        if not args:
            raise ValueError(f"loop refinement target has no positional bounds: {refinement.loop_node_id}")

        if refinement.new_lo is not None:
            new_lo = copy.deepcopy(refinement.new_lo)
            if refinement.loop_node_id not in self.loop_lower_bound_aliases:
                if len(args) == 1:
                    args = [new_lo, args[0]]
                else:
                    args[0] = new_lo

        if refinement.new_hi is not None:
            new_hi = copy.deepcopy(refinement.new_hi)
            if len(args) == 1:
                args[0] = new_hi
            else:
                args[1] = new_hi

        if refinement.new_step is not None:
            new_step = copy.deepcopy(refinement.new_step)
            if len(args) == 1:
                args = [py_ast.Constant(value=0), args[0], new_step]
            elif len(args) == 2:
                args.append(new_step)
            else:
                args[2] = new_step

        refined = py_ast.Call(
            func=iter_node.func,
            args=args,
            keywords=iter_node.keywords,
        )
        return py_ast.copy_location(refined, iter_node)

    def _apply_loop_lower_bound_alias_refinements(
        self,
        statements: list[py_ast.stmt],
        incoming_names: set[str],
    ) -> set[str]:
        available_names = set(incoming_names)
        for index, stmt in enumerate(statements):
            alias = self._loop_lower_bound_alias(stmt)
            if alias is not None:
                name, replacement, loop_node_id = alias
                original_value = self._latest_assignment_value(statements[:index], name)
                if original_value is not None:
                    replacement = _replace_loaded_name(replacement, name, original_value)
                if _loaded_names(replacement) <= available_names and self._replace_latest_assignment_to_name(
                    statements[:index],
                    name,
                    replacement,
                ):
                    self.loop_lower_bound_aliases.add(loop_node_id)
            for child_body in _child_statement_bodies(stmt):
                self._apply_loop_lower_bound_alias_refinements(
                    child_body,
                    available_names | _statement_child_scope_names(stmt),
                )
            available_names.update(_statement_block_assigned_names(stmt))
        return available_names

    def _loop_split_lower_alias(
        self,
        stmt: py_ast.For,
        preceding_body: list[py_ast.stmt],
    ) -> tuple[str, py_ast.expr] | None:
        if not isinstance(stmt.iter, py_ast.Call) or _call_name(stmt.iter.func) not in {"tl.range", "range"}:
            return None
        args = list(stmt.iter.args)
        if len(args) < 2 or not isinstance(args[0], py_ast.Name):
            return None
        original_value = self._latest_assignment_value(preceding_body, args[0].id)
        return args[0].id, copy.deepcopy(args[0]) if original_value is None else original_value

    def _loop_lower_bound_alias(
        self,
        stmt: py_ast.stmt,
    ) -> tuple[str, py_ast.expr, SourceNodeId] | None:
        if not isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            return None
        node_id = get_source_node_id(stmt)
        if node_id is None:
            return None
        refinement = self.loop_refinements.get(node_id)
        if refinement is None or refinement.new_lo is None:
            return None
        if not isinstance(stmt.iter, py_ast.Call) or _call_name(stmt.iter.func) not in {"tl.range", "range"}:
            return None
        args = list(stmt.iter.args)
        if len(args) < 2 or not isinstance(args[0], py_ast.Name):
            return None
        return args[0].id, refinement.new_lo, node_id

    def _latest_assignment_value(
        self,
        statements: list[py_ast.stmt],
        name: str,
    ) -> py_ast.expr | None:
        for stmt in reversed(statements):
            if isinstance(stmt, py_ast.Assign) and len(stmt.targets) == 1:
                value = self._target_value(stmt.targets[0], stmt.value, name)
                if value is not None:
                    return value
                if name in _assigned_names(stmt):
                    return None
                continue
            if isinstance(stmt, py_ast.AnnAssign) and stmt.value is not None:
                if isinstance(stmt.target, py_ast.Name) and stmt.target.id == name:
                    return copy.deepcopy(stmt.value)
                if name in _assigned_names(stmt):
                    return None
                continue
            if name in _assigned_names(stmt):
                return None
        return None

    def _replace_latest_assignment_to_name(
        self,
        statements: list[py_ast.stmt],
        name: str,
        replacement: py_ast.expr,
    ) -> bool:
        for stmt in reversed(statements):
            if isinstance(stmt, py_ast.Assign) and len(stmt.targets) == 1:
                if isinstance(stmt.targets[0], py_ast.Name) and stmt.targets[0].id == name:
                    stmt.value = copy.deepcopy(replacement)
                    return True
                if self._replace_target_value(stmt.targets[0], stmt.value, name, replacement):
                    return True
                if name in _assigned_names(stmt):
                    return False
                continue
            if isinstance(stmt, py_ast.AnnAssign) and stmt.value is not None:
                if isinstance(stmt.target, py_ast.Name) and stmt.target.id == name:
                    stmt.value = copy.deepcopy(replacement)
                    return True
                if name in _assigned_names(stmt):
                    return False
                continue
            if name in _assigned_names(stmt):
                return False
        return False

    def _replace_target_value(
        self,
        target: py_ast.expr,
        value: py_ast.expr,
        name: str,
        replacement: py_ast.expr,
    ) -> bool:
        if isinstance(target, py_ast.Name) and target.id == name:
            return False
        if isinstance(target, (py_ast.Tuple, py_ast.List)) and isinstance(value, (py_ast.Tuple, py_ast.List)):
            if len(target.elts) != len(value.elts):
                return False
            for index, (target_item, value_item) in enumerate(zip(target.elts, value.elts)):
                if isinstance(target_item, py_ast.Name) and target_item.id == name:
                    value.elts[index] = copy.deepcopy(replacement)
                    return True
                if self._replace_target_value(target_item, value_item, name, replacement):
                    return True
        return False

    def _target_value(
        self,
        target: py_ast.expr,
        value: py_ast.expr,
        name: str,
    ) -> py_ast.expr | None:
        if isinstance(target, py_ast.Name) and target.id == name:
            return copy.deepcopy(value)
        if isinstance(target, (py_ast.Tuple, py_ast.List)) and isinstance(value, (py_ast.Tuple, py_ast.List)):
            if len(target.elts) != len(value.elts):
                return None
            for target_item, value_item in zip(target.elts, value.elts):
                result = self._target_value(target_item, value_item, name)
                if result is not None:
                    return result
        return None

    def _replacement_expr(self, node: py_ast.AST) -> py_ast.expr | None:
        if not isinstance(node, py_ast.expr):
            return None
        node_id = get_source_expr_id(node)
        if node_id is None:
            return None
        splice = self.expr_replacements.get(node_id)
        if splice is None:
            return None
        replacement = _splice_replacement_expr(splice)
        return py_ast.copy_location(replacement, node)


class _FragmentBindingApplier(py_ast.NodeTransformer):
    def __init__(self, bindings: dict[str, py_ast.expr]) -> None:
        self.bindings = bindings

    def visit_Name(self, node: py_ast.Name):
        if node.id not in self.bindings:
            return node
        replacement = copy.deepcopy(self.bindings[node.id])
        if isinstance(replacement, py_ast.Name):
            replacement.ctx = copy.deepcopy(node.ctx)
        return py_ast.copy_location(replacement, node)


def _splice_replacement_expr(splice: DeltaSplice) -> py_ast.expr:
    if len(splice.fragment.statements) != 1:
        raise ValueError("expression replacement splices must contain exactly one statement")
    statement = copy.deepcopy(splice.fragment.statements[0])
    if isinstance(statement, py_ast.Assign):
        value = statement.value
    elif isinstance(statement, py_ast.Return) and statement.value is not None:
        value = statement.value
    else:
        raise ValueError("expression replacement splice must be an assignment or return")
    return _FragmentBindingApplier(splice.bindings).visit(value)


@dataclass(frozen=True)
class _ApplyEntrypoint:
    public_name: str
    forward: py_ast.FunctionDef | py_ast.AsyncFunctionDef


def _build_public_artifact_entrypoint(
    source_program: SourceProgram,
    module_ast: py_ast.Module,
    entrypoint_name: str,
    function_name: str,
    kernel_arguments: tuple[KernelArgument, ...],
    artifact_adapters: tuple[ArtifactAdapter, ...],
) -> py_ast.FunctionDef:
    functions = _top_level_functions(module_ast)
    witness = functions.get(entrypoint_name)
    if witness is None:
        raise UnsupportedArtifactEntrypointError(f"source entrypoint {entrypoint_name!r} is missing")

    apply_entrypoint = _infer_apply_entrypoint(module_ast)
    if apply_entrypoint is None:
        raise NoPublicArtifactEntrypointError("no top-level Class.apply public callable found")
    return _build_apply_wrapper(
        source_program,
        witness,
        apply_entrypoint,
        function_name,
        kernel_arguments,
        artifact_adapters,
    )


def _infer_apply_entrypoint(module_ast: py_ast.Module) -> _ApplyEntrypoint | None:
    classes = {node.name: node for node in module_ast.body if isinstance(node, py_ast.ClassDef)}
    for node in module_ast.body:
        if not isinstance(node, py_ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, py_ast.Name):
            continue
        value = node.value
        if not (
            isinstance(value, py_ast.Attribute)
            and value.attr == "apply"
            and isinstance(value.value, py_ast.Name)
        ):
            continue
        class_def = classes.get(value.value.id)
        if class_def is None:
            continue
        forward = _class_method(class_def, "forward")
        if forward is None:
            continue
        return _ApplyEntrypoint(
            public_name=target.id,
            forward=forward,
        )
    return None


def _class_method(
    class_def: py_ast.ClassDef,
    name: str,
) -> py_ast.FunctionDef | py_ast.AsyncFunctionDef | None:
    return next(
        (
            stmt
            for stmt in class_def.body
            if isinstance(stmt, (py_ast.FunctionDef, py_ast.AsyncFunctionDef)) and stmt.name == name
        ),
        None,
    )


def _build_apply_wrapper(
    source_program: SourceProgram,
    witness: py_ast.FunctionDef | py_ast.AsyncFunctionDef,
    apply_entrypoint: _ApplyEntrypoint,
    function_name: str,
    kernel_arguments: tuple[KernelArgument, ...],
    artifact_adapters: tuple[ArtifactAdapter, ...],
) -> py_ast.FunctionDef:
    witness_arg_names = _positional_arg_names(witness)
    witness_assigned_names = _assigned_names_in_statements(witness.body)
    public_args, public_defaults = _public_forward_parameters(apply_entrypoint.forward)
    required_count = len(public_args) - len(public_defaults)
    required_args = public_args[:required_count]
    optional_args = public_args[required_count:]

    launch_keywords = _first_launch_keywords(witness, set(source_program.kernels))
    call_args: list[py_ast.expr] = []
    for name in required_args:
        forwarded = _forwarded_public_argument_expr(kernel_arguments, name)
        if name not in witness_arg_names and name not in witness_assigned_names and forwarded is None:
            raise UnsupportedArtifactEntrypointError(
                f"cannot bind required public parameter {name!r} for {apply_entrypoint.public_name}"
            )
        call_args.append(forwarded or py_ast.Name(id=name, ctx=py_ast.Load()))

    optional_values = _bound_optional_public_values(optional_args, public_defaults, launch_keywords)
    call_args.extend(optional_values)

    needed_names = _loaded_names_in_nodes(call_args)
    setup_statements = _needed_setup_statements(
        _statements_before_first_launch(witness.body, set(source_program.kernels)),
        needed_names,
    )
    if required_args:
        setup_statements.insert(
            0,
            py_ast.Assign(
                targets=[py_ast.Name(id="__kernmorph_output_dtype", ctx=py_ast.Store())],
                value=py_ast.Call(
                    func=py_ast.Name(id="getattr", ctx=py_ast.Load()),
                    args=[
                        py_ast.Name(id=required_args[0], ctx=py_ast.Load()),
                        py_ast.Constant(value="dtype"),
                        py_ast.Constant(value=None),
                    ],
                    keywords=[],
                ),
            ),
        )
    context = ArtifactWrapperContext(
        public_args=tuple(public_args),
        required_args=tuple(required_args),
        optional_args=tuple(optional_args),
        call_args=tuple(copy.deepcopy(arg) for arg in call_args),
        apply_name=apply_entrypoint.public_name,
        function_name=function_name,
    )
    for adapter in artifact_adapters:
        setup_statements.extend(copy.deepcopy(list(adapter.setup_statements(context))))
    setup_statements.extend(
        _artifact_return_statements(
            py_ast.Call(
                func=py_ast.Name(id=apply_entrypoint.public_name, ctx=py_ast.Load()),
                args=call_args,
                keywords=[],
            ),
            restore_dtype=bool(required_args),
        )
    )
    original_entrypoint = source_program.functions.get(witness.name)
    wrapper_args = (
        copy.deepcopy(original_entrypoint.node.args)
        if original_entrypoint is not None
        else copy.deepcopy(witness.args)
    )
    return py_ast.FunctionDef(
        name=function_name,
        args=wrapper_args,
        body=setup_statements,
        decorator_list=[],
        returns=None,
        type_comment=None,
    )


def _forwarded_public_argument_expr(
    kernel_arguments: tuple[KernelArgument, ...],
    arg_name: str,
) -> py_ast.expr | None:
    matches = [
        argument.source_expr
        for argument in kernel_arguments
        if argument.arg_name == arg_name
    ]
    if len(matches) != 1:
        return None
    return copy.deepcopy(matches[0])


def _positional_arg_names(function: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]


def _public_forward_parameters(
    forward: py_ast.FunctionDef | py_ast.AsyncFunctionDef,
) -> tuple[list[str], list[py_ast.expr]]:
    arg_names = _positional_arg_names(forward)
    if arg_names and arg_names[0] in {"ctx", "self"}:
        arg_names = arg_names[1:]
    return arg_names, list(forward.args.defaults)


def _bound_optional_public_values(
    optional_args: list[str],
    defaults: list[py_ast.expr],
    launch_keywords: dict[str, py_ast.expr],
) -> list[py_ast.expr]:
    last_bound = max(
        (index for index, name in enumerate(optional_args) if name in launch_keywords),
        default=-1,
    )
    if last_bound < 0:
        return []
    return [
        copy.deepcopy(launch_keywords[name] if name in launch_keywords else defaults[index])
        for index, name in enumerate(optional_args[: last_bound + 1])
    ]


def _first_launch_keywords(
    witness: py_ast.FunctionDef | py_ast.AsyncFunctionDef,
    kernel_names: set[str],
) -> dict[str, py_ast.expr]:
    for stmt in witness.body:
        call = _first_launch_call(stmt, kernel_names)
        if call is None:
            continue
        return {
            keyword.arg: keyword.value
            for keyword in call.keywords
            if keyword.arg is not None
        }
    return {}


def _statements_before_first_launch(statements: list[py_ast.stmt], kernel_names: set[str]) -> list[py_ast.stmt]:
    result: list[py_ast.stmt] = []
    for stmt in statements:
        if _first_launch_call(stmt, kernel_names) is not None:
            break
        if isinstance(stmt, py_ast.Return):
            break
        result.append(stmt)
    return result


def _first_launch_call(stmt: py_ast.stmt, kernel_names: set[str]) -> py_ast.Call | None:
    for node in py_ast.walk(stmt):
        if not isinstance(node, py_ast.Call):
            continue
        if _launch_target_name(node.func) in kernel_names:
            return node
    return None


def _needed_setup_statements(statements: list[py_ast.stmt], needed_names: set[str]) -> list[py_ast.stmt]:
    selected: list[py_ast.stmt] = []
    needed = set(needed_names)
    for stmt in reversed(statements):
        assigned = _assigned_names(stmt)
        if not assigned.intersection(needed):
            continue
        selected.append(copy.deepcopy(stmt))
        needed.difference_update(assigned)
        needed.update(_loaded_names(stmt))
    selected.reverse()
    return selected


def _artifact_return_statements(call: py_ast.Call, restore_dtype: bool) -> list[py_ast.stmt]:
    if not restore_dtype:
        return [py_ast.Return(value=call)]
    return [
        py_ast.Assign(
            targets=[py_ast.Name(id="__kernmorph_result", ctx=py_ast.Store())],
            value=call,
        ),
        *py_ast.parse(
            """
if __kernmorph_output_dtype is not None and hasattr(__kernmorph_result, "dtype") and __kernmorph_result.dtype != __kernmorph_output_dtype:
    __kernmorph_result = __kernmorph_result.to(__kernmorph_output_dtype)
"""
        ).body,
        py_ast.Return(value=py_ast.Name(id="__kernmorph_result", ctx=py_ast.Load())),
    ]


def _assigned_names_in_statements(statements: list[py_ast.stmt]) -> set[str]:
    result: set[str] = set()
    for stmt in statements:
        result.update(_assigned_names(stmt))
    return result


def _statement_child_scope_names(stmt: py_ast.stmt) -> set[str]:
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        return _target_names(stmt.target)
    if isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
        names: set[str] = set()
        for item in stmt.items:
            if item.optional_vars is not None:
                names.update(_target_names(item.optional_vars))
        return names
    if isinstance(stmt, py_ast.ExceptHandler) and stmt.name:
        return {stmt.name}
    return set()


def _statement_block_assigned_names(stmt: py_ast.stmt) -> set[str]:
    if isinstance(stmt, py_ast.Assign):
        return {name for target in stmt.targets for name in _target_names(target)}
    if isinstance(stmt, py_ast.AnnAssign):
        return _target_names(stmt.target)
    if isinstance(stmt, py_ast.AugAssign):
        return _target_names(stmt.target)
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        return _target_names(stmt.target)
    if isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
        names: set[str] = set()
        for item in stmt.items:
            if item.optional_vars is not None:
                names.update(_target_names(item.optional_vars))
        return names
    return set()


def _target_names(target: py_ast.AST) -> set[str]:
    if isinstance(target, py_ast.Name):
        return {target.id}
    if isinstance(target, (py_ast.Tuple, py_ast.List)):
        names: set[str] = set()
        for item in target.elts:
            names.update(_target_names(item))
        return names
    return set()


def _child_statement_bodies(stmt: py_ast.stmt) -> tuple[list[py_ast.stmt], ...]:
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        return (stmt.body, stmt.orelse)
    if isinstance(stmt, (py_ast.While, py_ast.If)):
        return (stmt.body, stmt.orelse)
    if isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
        return (stmt.body,)
    if isinstance(stmt, py_ast.Try):
        return (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers))
    return ()


def _assigned_names(node: py_ast.AST) -> set[str]:
    names: set[str] = set()
    for child in py_ast.walk(node):
        if isinstance(child, py_ast.Name) and isinstance(child.ctx, (py_ast.Store, py_ast.Del)):
            names.add(child.id)
    return names


def _loaded_names_in_nodes(nodes: list[py_ast.AST]) -> set[str]:
    names: set[str] = set()
    for node in nodes:
        names.update(_loaded_names(node))
    return names


def _loaded_names(node: py_ast.AST) -> set[str]:
    return {
        child.id
        for child in py_ast.walk(node)
        if isinstance(child, py_ast.Name) and isinstance(child.ctx, py_ast.Load)
        and child.id not in _BUILTIN_NAMES
    }


def _parse_expr(source: str) -> py_ast.expr:
    return py_ast.parse(source, mode="eval").body


def _maximum_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    return py_ast.Call(
        func=_parse_expr("tl.maximum"),
        args=[copy.deepcopy(lhs), copy.deepcopy(rhs)],
        keywords=[],
    )


def _align_expr_to_step(expr: py_ast.expr, step: py_ast.expr) -> py_ast.expr:
    if _is_one(step):
        return copy.deepcopy(expr)
    numerator = py_ast.BinOp(
        left=copy.deepcopy(expr),
        op=py_ast.Add(),
        right=py_ast.BinOp(
            left=copy.deepcopy(step),
            op=py_ast.Sub(),
            right=py_ast.Constant(value=1),
        ),
    )
    return py_ast.BinOp(
        left=py_ast.BinOp(left=numerator, op=py_ast.FloorDiv(), right=copy.deepcopy(step)),
        op=py_ast.Mult(),
        right=copy.deepcopy(step),
    )


def _is_one(expr: py_ast.expr) -> bool:
    return isinstance(expr, py_ast.Constant) and expr.value == 1


def _resolve_loop_interval(
    interval: LoopDomainInterval,
    original_lo: py_ast.expr,
    original_hi: py_ast.expr,
) -> LoopDomainInterval:
    return LoopDomainInterval(
        lo=copy.deepcopy(original_lo) if interval.lo is None else copy.deepcopy(interval.lo),
        hi=copy.deepcopy(original_hi) if interval.hi is None else copy.deepcopy(interval.hi),
    )


def _drop_structurally_empty_intervals(intervals: tuple[LoopDomainInterval, ...]) -> tuple[LoopDomainInterval, ...]:
    return tuple(
        interval
        for interval in intervals
        if interval.lo is None or interval.hi is None or not _expr_structurally_equal(interval.lo, interval.hi)
    )


def _dedupe_loop_intervals(intervals: tuple[LoopDomainInterval, ...]) -> tuple[LoopDomainInterval, ...]:
    deduped: list[LoopDomainInterval] = []
    seen: set[tuple[str | None, str | None]] = set()
    for interval in intervals:
        key = (
            _expr_structure_key(interval.lo) if interval.lo is not None else None,
            _expr_structure_key(interval.hi) if interval.hi is not None else None,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(interval)
    return tuple(deduped)


def _merge_structurally_adjacent_intervals(intervals: tuple[LoopDomainInterval, ...]) -> tuple[LoopDomainInterval, ...]:
    merged: list[LoopDomainInterval] = []
    for interval in intervals:
        if merged and merged[-1].hi is not None and interval.lo is not None:
            if _expr_structurally_equal(merged[-1].hi, interval.lo):
                merged[-1] = LoopDomainInterval(lo=merged[-1].lo, hi=interval.hi)
                continue
        merged.append(interval)
    return tuple(merged)


def _expr_structurally_equal(lhs: py_ast.expr, rhs: py_ast.expr) -> bool:
    return _expr_structure_key(lhs) == _expr_structure_key(rhs)


def _expr_structure_key(expr: py_ast.expr) -> str:
    return py_ast.dump(expr, annotate_fields=True, include_attributes=False)


def _replace_loaded_name(expr: py_ast.expr, name: str, replacement: py_ast.expr) -> py_ast.expr:
    class Rewriter(py_ast.NodeTransformer):
        def visit_Name(self, node: py_ast.Name):
            if isinstance(node.ctx, py_ast.Load) and node.id == name:
                return copy.deepcopy(replacement)
            return node

    rewritten = Rewriter().visit(copy.deepcopy(expr))
    if not isinstance(rewritten, py_ast.expr):
        raise ValueError("name replacement did not produce an expression")
    return rewritten


def _top_level_functions(module_ast: py_ast.Module) -> dict[str, py_ast.FunctionDef | py_ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in module_ast.body
        if isinstance(node, (py_ast.FunctionDef, py_ast.AsyncFunctionDef))
    }


def _module_functions_and_methods(module_ast: py_ast.Module) -> dict[str, py_ast.FunctionDef | py_ast.AsyncFunctionDef]:
    functions = dict(_top_level_functions(module_ast))
    for node in module_ast.body:
        if not isinstance(node, py_ast.ClassDef):
            continue
        for stmt in node.body:
            if isinstance(stmt, (py_ast.FunctionDef, py_ast.AsyncFunctionDef)) and stmt.name not in functions:
                functions[stmt.name] = stmt
    return functions


def _call_keyword_insert_indexes(module_ast: py_ast.Module) -> dict[str, int]:
    functions = _module_functions_and_methods(module_ast)
    arg_positions = {
        name: {arg_name: index for index, arg_name in enumerate(_positional_arg_names(function))}
        for name, function in functions.items()
    }
    result: dict[str, int] = {}
    for node in py_ast.walk(module_ast):
        if not isinstance(node, py_ast.Call):
            continue
        function_name = _launch_target_name(node.func) or _call_name(node.func)
        if function_name is None or function_name not in arg_positions:
            continue
        positions = [
            arg_positions[function_name][keyword.arg]
            for keyword in node.keywords
            if keyword.arg in arg_positions[function_name]
        ]
        if not positions:
            continue
        insert_at = min(positions)
        current = result.get(function_name)
        result[function_name] = insert_at if current is None else min(current, insert_at)
    return result


def _first_constexpr_arg_index(args: list[py_ast.arg]) -> int:
    for index, arg in enumerate(args):
        if _annotation_name(arg.annotation) == "tl.constexpr":
            return index
    return len(args)


def _forwarded_arg_insert_index(args: py_ast.arguments) -> int:
    constexpr_index = _first_constexpr_arg_index(args.args)
    if constexpr_index < len(args.args):
        return constexpr_index
    if args.defaults:
        return len(args.args) - len(args.defaults)
    return len(args.args)


def _annotation_name(node: py_ast.AST | None) -> str | None:
    if node is None:
        return None
    return _call_name(node)


def _is_triton_jit_function(node: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> bool:
    return any(_decorator_name(decorator) in {"triton.jit", "jit"} for decorator in node.decorator_list)


def _decorator_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Call):
        return _decorator_name(node.func)
    return _call_name(node)


def _launched_kernel_names(
    entrypoint: py_ast.FunctionDef | py_ast.AsyncFunctionDef | None,
    functions: dict[str, py_ast.FunctionDef | py_ast.AsyncFunctionDef],
    kernel_names: set[str],
) -> set[str]:
    if entrypoint is None:
        return set()
    launched: set[str] = set()
    reachable_functions = {entrypoint.name}
    stack = [entrypoint.name]
    while stack:
        function = functions.get(stack.pop())
        if function is None:
            continue
        for stmt in function.body:
            for node in py_ast.walk(stmt):
                if not isinstance(node, py_ast.Call):
                    continue
                launch_name = _launch_target_name(node.func)
                if launch_name in kernel_names:
                    launched.add(launch_name)
                    continue
                call_name = _call_name(node.func)
                if call_name in functions and call_name not in reachable_functions:
                    reachable_functions.add(call_name)
                    stack.append(call_name)
    return launched


def _launch_target_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Subscript):
        return _launch_target_name(node.value)
    if isinstance(node, py_ast.Name):
        return node.id
    return None


def _assign_target_name(node: py_ast.AST) -> str | None:
    return node.id if isinstance(node, py_ast.Name) else None


def _target_debug(node: py_ast.AST) -> str:
    if isinstance(node, py_ast.Name):
        return node.id
    try:
        return py_ast.unparse(node)
    except Exception:  # noqa: BLE001 - debug fallback only.
        return type(node).__name__


def _constant_debug(value: object) -> str:
    rendered = repr(value)
    return "".join(character if character.isalnum() else "_" for character in rendered).strip("_") or "value"


def _call_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Name):
        return node.id
    if isinstance(node, py_ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, py_ast.Subscript):
        return _call_name(node.value)
    return None


def _span(path: Path, node: py_ast.AST) -> SourceSpan:
    return SourceSpan(
        path=path,
        line=getattr(node, "lineno", None),
        column=getattr(node, "col_offset", None),
        end_line=getattr(node, "end_lineno", None),
        end_column=getattr(node, "end_col_offset", None),
    )
