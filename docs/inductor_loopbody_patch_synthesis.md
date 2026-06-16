# 从 Inductor LoopBody 合成 Source AST Patch

本文记录 attention 变体调研后的结论：合成输入应该是 Inductor lowering
中的 LoopBody 语义，而不是 Inductor 最终吐出的 standalone Triton source/AST。
Triton source codegen 会把多维语义压平成 `xindex/tmp*`，还带有 `tl.load`、
`tl.store` 和调度外壳；这些对最终 source patch 没有直接价值。

最终 pipeline 应该是：

```text
target FX delta region
  -> dynamic export / symbolic Inductor lowering
  -> LoopBody-derived DeltaSemanticIR
  -> source coordinate binding search
  -> SynthesisPatch(value-flow splices)
  -> render candidate source
```

Triton AST/source artifact 不进入这个边界。

## Dynamic Strategy

dynamic 只用于语义 lowering，concrete 只用于 runtime capture 和 verification。

对 attention tasks，优先动态化 q/k/v 的 sequence 维度：

```text
q: dim 2 -> seq
k: dim 2 -> seq
v: dim 2 -> seq
```

batch/head/head_dim 先保持静态。原因是当前 task witness 里 batch 通常为 1，
动态化 batch 会触发 `torch.export` 约束错误；而 mask/score delta 的关键语义
都发生在 query/key sequence 轴上。

动态范围要覆盖 task 参数，不能只用 witness 的 `seq_len=16`：

```text
seq: min=2, max>=4096
```

否则 `block_size=128`、`window_size=512` 这类参数会在 witness 上退化成常量真
或常量假，LoopBody 中看不到真实语义。

task 参数不是 dynamic shape。它们应作为 provenance 记录：

```text
prefix_length  -> ParamRef("mask.prefix_length", value=4, relation=seq//4)
question_length -> ParamRef("mask.question_length", value=4, relation=seq//4)
window_size    -> ParamRef("mask.window_size", value=512)
global_tokens  -> ParamRef("mask.global_tokens", value=2)
block_size     -> ParamRef("mask.block_size", value=128)
softcap        -> ParamRef("score.softcap", value=50.0)
```

## Causal LoopBody

causal 的 target-only FX region 语义是：

```text
valid = k_idx <= q_idx
masked_scores = where(valid, scores, -inf)
```

从 Inductor LoopBody 里看到的是同一个语义，但没有 standalone Triton 调度壳：

```text
var_ranges = {p0: 2, p1: seq, p2: seq}

index0 = p2
index1 = p1
index2 = seq * seq * p0 + seq * p1 + p2

le = ops.le(index0, index1)
logical_not = ops.logical_not(le)
load = ops.load("arg0_1", index2)
where = ops.where(logical_not, -inf, load)
store = ops.store("buf0", index2, where)
```

这里：

```text
p1 = query axis
p2 = key axis
arg0_1 = scores/qk input
buf0 = masked scores output
```

规范化后的 DeltaSemanticIR 应接近：

```text
DeltaSemanticIR(
  axes = {
    "batch_head": AxisRef("p0"),
    "query": AxisRef("p1"),
    "key": AxisRef("p2"),
  },
  input = TensorInput("scores", index = [p0, p1, p2]),
  output = where(
    key <= query,
    input("scores"),
    -inf,
  ),
)
```

这比 Triton codegen 里的 `x0/x1/xindex/tmp*` 更接近 patch synthesis 需要的
信息，也保留了 query/key 轴身份。

## Attention Variants

LoopBody 调研中，各变体可归一化为 score transform：

```text
causal:
  where(key <= query, scores, -inf)

prefix_lm:
  where((key < prefix_length) | (key <= query), scores, -inf)

share_question_mask:
  where((key < question_length) | ((query >= question_length) & (key <= query)), scores, -inf)

sliding_window:
  where((key <= query) & ((query - key) < window_size), scores, -inf)

global_sliding_window:
  where(((key <= query) & ((query - key) < window_size)) | (key < global_tokens), scores, -inf)

relative_position:
  where(key <= query, scores + (query - key) * -0.01, -inf)

softcap:
  where(key <= query, tanh(scores / softcap) * softcap, -inf)

relu_attention:
  where(key <= query, relu(scores), 0) / seq

sigmoid_attention:
  where(key <= query, sigmoid(scores), 0) / seq

combo:
  where((key < prefix_length) | (key <= query), sigmoid(tanh(scores / softcap) * softcap), 0) / seq
```

`relu_attention`、`sigmoid_attention`、`combo` 不是简单插在 softmax 前的 mask
delta，而是把 softmax weighting path 替换为新的 weighting path。因此 region
finder 不能只找 “matched anchor -> target-only nodes -> matched consumer”；
还需要支持以 downstream matched consumer 为边界的 replacement region。

## Source Binding

DeltaSemanticIR 只说明 target 语义，不直接给出 source patch。合成器还要通过
source evidence 把 delta expression 中的 `load`、`index`、参数引用等 holes 绑定到
source kernel 当前 scope 里的 AST 表达式。

以 FlashAttention source 为例：

```python
k = desc_k.load([offsetk_y, 0]).T
qk = tl.dot(q, k)
m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
```

外层给出的 tile 坐标是：

```python
offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
offs_n = tl.arange(0, BLOCK_N)
```

内层 K/V block loop 是：

```python
for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
    start_n = tl.multiple_of(start_n, BLOCK_N)
```

因此未来 source binder 应该能证明在 `qk` tile 上：

```text
scores -> qk
query  -> offs_m[:, None]
key    -> start_n + offs_n[None, :]
```

causal 的合法 source patch 最终会渲染成：

```python
qk = tl.dot(q, k)
qk = tl.where(
    start_n + offs_n[None, :] <= offs_m[:, None],
    qk,
    -float("inf"),
)
m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
```

这个表达式不能由合成器硬编码，必须由通用绑定过程推出：

```text
LoopBody: key <= query
source in-scope coordinate candidates: start_n + offs_n, offs_m
broadcast constraint: qk shape [BLOCK_M, BLOCK_N]
runtime evidence: qk 对应 score tile
```

当前实现如果遇到尚未实现的 index/source-coordinate binding，会直接抛
`UnsupportedSynthesisError`，不会因为识别到 causal/mask 形态而生成特殊 patch。

## Patch Shape

最终 patch 是对 source value-flow 的 cut-and-fill 描述，而不是字符串拼接，也不是
通用 AST 编辑器操作。LoopBody 编译出的代码优先落成 source-local helper function，
source splice 只插入 helper call。

一个插入型 delta 的形态是：

```text
DeltaSplice(
  cut = SourceCut(
    slot = SourceValueSlot(
      producer_node_id = <source node id from correspondence>,
      consumer_node_id = <continuation consumer>,
      value_name = <source value name>,
    ),
    input_holes = (
      SourceValueHole("__load_arg0_1", source_node_id=<producer>, value_name=<source value>),
      SourceValueHole("__index_p1", value_name=<source-bound expression>),
      SourceValueHole("__index_p2", value_name=<source-bound expression>),
    ),
    dropped_node_ids = (),
  ),
  fragment = DeltaFragment(
    statements = (
      __slot_output = _kernmorph_delta_0(<bound delta inputs>),
    ),
    output_name = <source value name>,
  ),
)
```

patch 同时携带 helper function：

```python
@triton.jit
def _kernmorph_delta_0(__load_arg0_1, __index_p1, __index_p2):
    return tl.where(~(__index_p2 <= __index_p1), -float("inf"), __load_arg0_1)
```

renderer 最后才把 helper 和 splice 降成 source AST。对 causal 来说，等 source
binder 实现 query/key 坐标绑定后，call site 可能渲染成：

```python
qk = tl.dot(q, k)
qk = _kernmorph_delta_0(
    qk,
    offs_m[:, None],
    start_n + offs_n[None, :],
)
```

replacement/insert/modify 都是 renderer lowering 的结果，不是 synthesis primitive。
当需要替换 source 的一段 value-flow 时，patch 仍然表达为：

```text
dropped_node_ids = (<old region nodes>, ...)
fragment = <new semantic fragment>
```

被 drop 的 region 会在 continuation slot 上形成 holes，fragment output 再接回同一个
continuation。`ProgramCandidate.source` 只是最后 render 后的产物。

## 下一步实现

需要补上的模块边界：

1. dynamic export profile：只动态化 attention sequence dim，并保留 task params provenance。
2. LoopBody capture：从 Inductor lowering 捕获 target delta subgraph 的 LoopBody。
3. DeltaSemanticIR：把 LoopBody 的 `ops.load/where/store/index_expr` 规范化为 target delta semantic tree。
4. replacement region finder：支持 relu/sigmoid/combo 这类替换 softmax path 的 region。
5. source binding search：把 semantic axes/input 绑定到 source AST scope 中的坐标和 value。
6. splice patch generation：输出 `SynthesisPatch`，再 render/verify。
