import torch
TOLERANCES = {'fp16': {'atol': 0.004, 'rtol': 0.004}, 'fp32': {'atol': 0.0002, 'rtol': 0.0002}}
def compare(actual, expected, dtype):
    if not torch.is_tensor(actual) or not torch.is_tensor(expected):
        return {"passed":False,"reason":"expected a tensor"}
    if tuple(actual.shape)!=tuple(expected.shape):
        return {"passed":False,"reason":"shape mismatch","actual_shape":list(actual.shape),"expected_shape":list(expected.shape)}
    a,e=actual.float(),expected.float()
    t=TOLERANCES[dtype]
    finite=bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    diff=(a-e).abs()
    return {"passed":finite and bool((diff<=t["atol"]+t["rtol"]*e.abs()).all()),
            "finite":finite,"max_abs_err":float(diff.max().item()) if finite else None,
            "max_rel_err":float((diff/e.abs().clamp_min(1.e-6)).max().item()) if finite else None,**t}
