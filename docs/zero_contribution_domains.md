# Zero-contribution loop domains

Enabled by default in both the CLI and `SynthesisConfig()`; no flag is needed.
The existing `--assume-finite-math` flag remains an explicit enable override.
The contract requires finite operands/intermediates and unobservable signed zero.
Finite witness values are not proof of this contract.
Use `--no-assume-finite-math` or `SynthesisConfig(assume_finite_math=False)` to
disable only the new zero-contribution analysis. This restores the previous
zero-weight-loop behavior; it does not guarantee whole-compiler IEEE compliance.
The pre-existing infinity-mask analysis is unchanged.

## Compiler path

1. Compile target Inductor LoopBody into DeltaExpr.
2. Infer support at the expression root. where(p,x,0) has support p;
   zero-preserving transforms retain support; addition unions and multiplication
   intersects supports. Sigmoid/exp after masking do not inherit the inner mask.
   Unknown denominators and nonfinite literals do not justify narrowing.
3. Apply selected semantic splices to source AST with source identities intact.
   Under a zero helper result, prove observable and backedge state invariant.
   Additive dot/sum reductions, casts, loads and conditional paths are supported.
   Stores, atomics, unknown calls, extra accumulation, escaping temporaries and
   repeated helper calls are not elided.
4. Bind support to source coordinates and reuse tile-domain intervals and unions.
  Boundary masks remain. Refinement metadata records the numerical contract,
  neutral state and address cursors.
  Loops with induction-address cursors permit suffix elision only; shifting or
  splitting their start is declined until a cursor-rebasing proof is available.
  Direct-address loops may use inferred lower bounds and disjoint intervals.

There are no task-name branches, mask-template recognizers, candidate-source
inputs or model calls. The earlier infinity-mask inference is unchanged. This
pass proves additive zero-weight continuations, not arbitrary reduction algebra.
An unproved optimization returns the original full domain; unsupported target
semantics still raise the existing explicit compiler errors.

## Validation

Tests cover predicate composition, transform ordering, bias/division, IEEE mode,
effects and state escape, plus the support-to-tile-to-renderer integration.
GPU regressions regenerate from method inputs into a fresh directory. Frozen
paper candidates and the active KernelAgent queue are never changed.
