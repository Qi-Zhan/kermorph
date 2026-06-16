# KernMorph Agent Notes

- Synthesis must be implemented as a general compiler pipeline from Inductor
  LoopBody expressions to delta IR, then to source-local helper functions,
  helper call sites, and value-flow splices.
- Prefer compiling delta code into a helper function plus a call site. Do not
  inline large generated expressions into the source kernel unless the helper
  form is impossible for a concrete, documented reason.
- Do not add task-specific or patch-specific recognizers such as causal mask,
  score mask, prefix mask, or window mask pattern matching.
- When a concrete Inductor op, statement form, expression form, or source
  binding case is not implemented, raise an explicit unsupported error instead
  of fabricating a special-case patch.
- Generated standalone Triton source is not a synthesis input. LoopBody/object
  semantics are the input; candidate source is only the final rendered artifact.
