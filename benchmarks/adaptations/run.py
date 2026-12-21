from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
TASK_ROOT = BUNDLE / "tasks"
PROTOCOL = json.loads((BUNDLE / "protocol.json").read_text())
sys.path.insert(0, str(REPO))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(safe(obj), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def module(path):
    path = Path(path)
    name = "_revision_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def verify_source_manifest():
    frozen = json.loads((BUNDLE / "source-manifest.json").read_text())
    changed = [name for name, expected in frozen.items() if sha(REPO / name) != expected]
    if changed:
        raise RuntimeError("Frozen source changed: " + repr(changed))
    return {"files": len(frozen), "all_match": True}


def instrument(out, state):
    import kernmorph.pipeline as pipeline
    import kernmorph.synthesis as synthesis

    def event(item):
        with (out / "events.jsonl").open("a") as f:
            f.write(json.dumps(safe(dict(utc=utc(), **item))) + "\n")

    names = [
        ("make_example_inputs", "witness_inputs"),
        ("export_task_graphs", "graph_export"),
        ("diff_fx_graphs", "graph_diff"),
        ("find_replacement_regions", "delta_regions"),
        ("capture_fx_values", "fx_value_capture"),
        ("capture_source_triton_values_for_task", "source_capture"),
        ("infer_execution_correspondence", "correspondence"),
        ("_lower_delta_region", "delta_lowering"),
        ("synthesize_candidate_for_task", "candidate_search"),
    ]
    calls = collections.Counter()
    for name, stage in names:
        original = getattr(pipeline, name)

        def wrapped(*args, _original=original, _stage=stage, **kwargs):
            calls[_stage] += 1
            index = calls[_stage]
            started = time.monotonic()
            previous = state.get("active_stage")
            state["active_stage"] = _stage
            save(out / "live.json", dict(state, updated_utc=utc()))
            event({"event": "stage_start", "stage": _stage, "index": index})
            try:
                value = _original(*args, **kwargs)
                if _stage == "graph_export":
                    summary = {
                        "source_graph": str(value.source_graph_module.graph),
                        "target_graph": str(value.target_graph_module.graph),
                        "source_code": value.source_graph_module.code,
                        "target_code": value.target_graph_module.code,
                    }
                elif _stage == "graph_diff":
                    summary = pipeline._overlay_summary(value)
                elif hasattr(value, "summary"):
                    summary = value.summary()
                elif _stage == "delta_regions":
                    summary = [x.summary() for x in value]
                elif _stage == "delta_lowering":
                    summary = value.summary()
                else:
                    summary = {"type": type(value).__name__}
                save(out / "stages" / (_stage + "-" + str(index) + ".json"), summary)
                event(
                    {
                        "event": "stage_success",
                        "stage": _stage,
                        "index": index,
                        "seconds": time.monotonic() - started,
                    }
                )
                return value
            except Exception as exc:
                state["last_failed_stage"] = _stage
                event(
                    {
                        "event": "stage_error",
                        "stage": _stage,
                        "index": index,
                        "seconds": time.monotonic() - started,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                raise
            finally:
                state["active_stage"] = previous
                save(out / "live.json", dict(state, updated_utc=utc()))

        setattr(pipeline, name, wrapped)

    original_groups = synthesis._collect_splice_groups

    def groups(*args, **kwargs):
        result = original_groups(*args, **kwargs)
        save(
            out / "splice-groups.json",
            {
                "groups": [
                    {"region": group.lowering.region.summary(), "options": len(group.options)}
                    for group in result[0]
                ],
                "failures": result[1],
            },
        )
        return result

    synthesis._collect_splice_groups = groups
    original_verify = synthesis.CandidateVerifier.verify
    number = [0]

    def verify(self, candidate, inputs, function_name):
        number[0] += 1
        directory = out / "attempts" / ("%03d" % number[0])
        directory.mkdir(parents=True)
        (directory / "candidate.py").write_text(candidate.artifact_source or candidate.source)
        (directory / "interpreter.py").write_text(candidate.source)
        save(directory / "metadata.json", candidate.summary())
        event(
            {"event": "candidate_start", "index": number[0], "sha256": sha(directory / "candidate.py")}
        )
        start = time.monotonic()
        result = original_verify(self, candidate, inputs, function_name)
        save(directory / "verification.json", result.summary())
        event(
            {
                "event": "candidate_result",
                "index": number[0],
                "status": result.status,
                "seconds": time.monotonic() - start,
            }
        )
        return result

    synthesis.CandidateVerifier.verify = verify


def comparison(actual, expected, tolerance, strict_dtype=True):
    import torch

    shape_ok = tuple(actual.shape) == tuple(expected.shape)
    dtype_ok = actual.dtype == expected.dtype
    if not shape_ok:
        return {
            "passed": False,
            "shape_ok": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    a, e = actual.float(), expected.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    diff = (a - e).abs()
    threshold = tolerance["atol"] + tolerance["rtol"] * e.abs()
    return {
        "passed": finite and (dtype_ok or not strict_dtype) and bool((diff <= threshold).all()),
        "shape_ok": shape_ok,
        "dtype_ok": dtype_ok,
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "finite": finite,
        "max_abs_error": float(diff.max().item()) if finite else None,
        "max_relative_error": float((diff / e.abs().clamp_min(1.0e-6)).max().item()) if finite else None,
        "violating_elements": int((diff > threshold).sum().item()) if finite else None,
        "elements": actual.numel(),
        **tolerance,
    }


def oracle(task, args):
    import torch
    import torch.nn.functional as F

    if task == "layernorm_to_rmsnorm":
        x, w, b, p = args
        return (
            F.rms_norm(x.float(), (x.shape[-1],), w.float(), float(p["operation"]["eps"])) + b.float()
        ).to(x.dtype)
    if task == "gelu_to_packed_swiglu":
        z, _ = args
        gate, value = z.float().chunk(2, dim=-1)
        return (gate * torch.sigmoid(gate) * value).to(z.dtype)
    if task == "perchannel_to_groupwise_gemm":
        a, q, s, _, _, p = args
        group = int(p["operation"]["group_size"])
        result = torch.zeros((a.shape[0], q.shape[1]), device=a.device, dtype=torch.float32)
        for i in range(s.shape[0]):
            lo = i * group
            hi = lo + group
            result += (a[:, lo:hi].float() @ q[lo:hi, :].float()) * s[i].float()
        return result.to(a.dtype)
    if task == "attention_qknorm":
        q, k, v, p = args
        qn = F.normalize(q.float(), p=2.0, dim=-1, eps=float(p["operation"]["eps"]))
        kn = F.normalize(k.float(), p=2.0, dim=-1, eps=float(p["operation"]["eps"]))
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with sdpa_kernel(SDPBackend.MATH):
            result = F.scaled_dot_product_attention(
                qn,
                kn,
                v.float(),
                dropout_p=0.0,
                scale=float(p["operation"]["tau"]),
                enable_gqa=q.shape[1] != k.shape[1],
            )
        return result.to(q.dtype)
    raise KeyError(task)


def source_call(task, source, args):
    if task == "attention_qknorm":
        q, k, v, _ = args
        return source.attention(q.half(), k.half(), v.half(), q.shape[-1] ** -0.5, False)
    return source.run_kernmorph_source(*args)


def preflight(task, out, state):
    import torch

    cfg = PROTOCOL["cases"][task]
    directory = TASK_ROOT / task
    inp, source, src_ref, target, src_metrics = [
        module(directory / name)
        for name in [
            "inputs.py",
            "source.py",
            "source_reference.py",
            "reference.py",
            "source_metrics.py",
        ]
    ]
    checks = []
    source_pass = True
    negative_discriminates = False
    for label, shape, dtype in [
        ("witness", cfg["witness"], "fp32"),
        ("native_acceptance", cfg["native_acceptance"], "fp16"),
    ]:
        state["active_stage"] = "source_preflight:" + label
        save(out / "live.json", state)
        args = inp.make_case_inputs(shape, dtype, "cuda", 17)
        with torch.no_grad():
            actual = source_call(task, source, args)
            expected = src_ref.source_reference(*args)
            target_value = target.reference(*args)
            oracle_value = oracle(task, args)
        torch.cuda.synchronize()
        actual_dtype = "fp16" if actual.dtype == torch.float16 else "fp32"
        sm = comparison(
            actual,
            expected,
            src_metrics.TOLERANCES[actual_dtype],
            strict_dtype=(task != "attention_qknorm"),
        )
        negative = comparison(
            actual,
            target_value,
            cfg["tolerances"][actual_dtype],
            strict_dtype=(task != "attention_qknorm"),
        )
        gold = comparison(target_value, oracle_value, cfg["tolerances"][dtype])
        source_pass = source_pass and sm["passed"] and gold["passed"]
        negative_discriminates = negative_discriminates or not negative["passed"]
        item = {
            "label": label,
            "shape": shape,
            "input_dtype": dtype,
            "source_matches_source_reference": sm,
            "unmodified_source_matches_target": negative,
            "target_matches_independent_oracle": gold,
        }
        if task == "gelu_to_packed_swiglu":
            crop = actual[:, : target_value.shape[1]]
            item["cropped_gelu_negative_control"] = comparison(
                crop, target_value, cfg["tolerances"][dtype]
            )
            if item["cropped_gelu_negative_control"]["passed"]:
                source_pass = False
        checks.append(item)
        save(out / "preflight.json", {"checks": checks, "complete": False})
        del args, actual, expected, target_value, oracle_value
        torch.cuda.empty_cache()
    result = {
        "checks": checks,
        "source_and_oracle_pass": source_pass,
        "negative_control_discriminates": negative_discriminates,
        "complete": True,
    }
    save(out / "preflight.json", result)
    if not source_pass:
        raise RuntimeError("Source or independent-oracle preflight failed; not a synthesis failure.")
    if not negative_discriminates:
        raise RuntimeError("Non-discriminating source/target task.")
    # Validate the new task sampler/reference on all declared final inputs.
    # No generated candidate exists at this point; these are reference-contract
    # checks, never counted as heldout passes for KMORPH.
    state["active_stage"] = "reference_contract"
    save(out / "live.json", state)
    records = []
    for shape in cfg["heldout_shapes"]:
        for dtype in cfg["heldout_dtypes"]:
            for seed in PROTOCOL["heldout"]["seeds"]:
                for pattern in cfg["patterns"]:
                    args = inp.make_case_inputs(shape, dtype, "cuda", seed, pattern)
                    with torch.no_grad():
                        expected = target.reference(*args)
                        gold = oracle(task, args)
                    checked = comparison(expected, gold, cfg["tolerances"][dtype])
                    row = {"shape": shape, "dtype": dtype, "seed": seed, "pattern": pattern, **checked}
                    records.append(row)
                    with (out / "reference-contract.jsonl").open("a") as f:
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                    del args, expected, gold
    result["reference_contract"] = {
        "executed": len(records),
        "passed": sum(r["passed"] for r in records),
        "all_passed": all(r["passed"] for r in records),
    }
    save(out / "preflight.json", result)
    if not result["reference_contract"]["all_passed"]:
        raise RuntimeError("Reference/oracle contract check failed; fix the harness before synthesis.")
    return result


def heldout(task, candidate_path, out, state):
    import torch

    cfg = PROTOCOL["cases"][task]
    inputs = module(TASK_ROOT / task / "inputs.py")
    target = module(TASK_ROOT / task / "reference.py").reference
    candidate = module(candidate_path).generated_kernel
    frozen_hash = sha(candidate_path)
    save(
        out / "heldout-start.json",
        {"started_utc": utc(), "candidate_sha256": frozen_hash, "selection_closed": True},
    )
    records = []
    for shape in cfg["heldout_shapes"]:
        for dtype in cfg["heldout_dtypes"]:
            for seed in PROTOCOL["heldout"]["seeds"]:
                for pattern in cfg["patterns"]:
                    state["active_stage"] = "independent_heldout"
                    state["heldout_completed"] = len(records)
                    save(out / "live.json", state)
                    item = {"shape": shape, "dtype": dtype, "seed": seed, "pattern": pattern}
                    try:
                        args = inputs.make_case_inputs(shape, dtype, "cuda", seed, pattern)
                        with torch.no_grad():
                            actual = candidate(*args)
                            expected = target(*args)
                            gold = oracle(task, args)
                        torch.cuda.synchronize()
                        item["comparison"] = comparison(actual, expected, cfg["tolerances"][dtype])
                        item["oracle_comparison"] = comparison(expected, gold, cfg["tolerances"][dtype])
                        item["passed"] = (
                            item["comparison"]["passed"] and item["oracle_comparison"]["passed"]
                        )
                        if not item["passed"]:
                            failure_dir = out / "counterexamples"
                            failure_dir.mkdir(exist_ok=True)
                            # Store a bounded number of complete examples; retain all scalar outcomes.
                            if len(list(failure_dir.glob("*.pt"))) < 3:
                                torch.save(
                                    {
                                        "inputs": args,
                                        "actual": actual,
                                        "expected": expected,
                                        "oracle": gold,
                                    },
                                    failure_dir / ("%03d.pt" % len(records)),
                                )
                        del args, actual, expected, gold
                    except Exception as exc:
                        item.update(
                            passed=False,
                            error_type=type(exc).__name__,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    records.append(item)
                    with (out / "heldout.jsonl").open("a") as f:
                        f.write(json.dumps(safe(item), allow_nan=False) + "\n")
    assert sha(candidate_path) == frozen_hash, "Candidate changed during heldout"
    result = {
        "candidate_sha256": frozen_hash,
        "planned": cfg["heldout_count"],
        "executed": len(records),
        "passed": sum(x["passed"] for x in records),
        "all_passed": len(records) == cfg["heldout_count"] and all(x["passed"] for x in records),
    }
    save(out / "heldout-summary.json", result)
    return result


def benchmark(task, candidate_path, out, state):
    import torch, statistics

    cfg = PROTOCOL["cases"][task]
    inp = module(TASK_ROOT / task / "inputs.py")
    candidate = module(candidate_path).generated_kernel
    reference = module(TASK_ROOT / task / "reference.py").reference
    shape = cfg["heldout_shapes"][-1]
    args = inp.make_case_inputs(shape, "fp16", "cuda", 404, "gaussian")
    records = []
    state["active_stage"] = "post_validation_timing"
    save(out / "live.json", state)
    for batch in range(7):
        order = [("candidate", candidate), ("reference", reference)]
        if batch % 2:
            order.reverse()
        for name, fn in order:
            with torch.no_grad():
                for _ in range(10):
                    fn(*args)
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(50):
                    fn(*args)
                end.record()
                torch.cuda.synchronize()
            records.append({"batch": batch, "method": name, "latency_ms": start.elapsed_time(end) / 50})
    result = {
        "shape": shape,
        "dtype": "fp16",
        "seed": 404,
        "warmups": 10,
        "calls_per_batch": 50,
        "batches": 7,
        "samples": records,
        "medians_ms": {
            name: statistics.median(r["latency_ms"] for r in records if r["method"] == name)
            for name in ["candidate", "reference"]
        },
        "note": "Descriptive target-PyTorch comparison, not an expert-target baseline.",
    }
    save(out / "timing.json", result)
    return result


def worker(task, run_root):
    out = run_root / task
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {"task": task, "pid": os.getpid(), "started_utc": utc(), "active_stage": "imports"}
    save(out / "live.json", state)
    result = dict(state)
    try:
        import torch
        import triton

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result["runtime"] = {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        result["source_manifest_before"] = verify_source_manifest()
        if task != "rmsnorm_residual_affine":
            result["preflight"] = preflight(task, out, state)
        instrument(out, state)
        from kernmorph.pipeline import KernMorph

        state["active_stage"] = "synthesis"
        synth_start = time.monotonic()
        task_dir = (
            REPO / "benchmarks/tasks" / task if task == "rmsnorm_residual_affine" else TASK_ROOT / task
        )
        generated = KernMorph().generate(task_dir, out / "native", force=False)
        result["native_synthesis_seconds"] = time.monotonic() - synth_start
        save(out / "generation.json", generated)
        candidate_path = Path(generated["candidate_path"])
        result["candidate"] = {"path": str(candidate_path), "sha256": sha(candidate_path)}
        result["native_synthesis"] = "accepted"
        if task == "rmsnorm_residual_affine":
            result["status"] = "control_passed"
        else:
            independent = heldout(task, candidate_path, out, state)
            result["heldout"] = independent
            result["status"] = "heldout_passed" if independent["all_passed"] else "heldout_failure"
            if independent["all_passed"]:
                try:
                    result["timing"] = benchmark(task, candidate_path, out, state)
                except Exception as timing_error:
                    result["timing_error"] = str(timing_error)
    except Exception as exc:
        if "synth_start" in locals():
            result["native_synthesis_seconds"] = time.monotonic() - synth_start
        stage = state["active_stage"]
        if stage == "synthesis" and hasattr(exc, "pipeline"):
            result["status"] = "synthesis_failure"
        elif stage == "independent_heldout":
            result["status"] = "heldout_failure"
        else:
            result["status"] = "execution_error" if stage == "synthesis" else "setup_failure"
        result.update(
            error_type=type(exc).__name__,
            error=str(exc),
            failed_stage=state.get("last_failed_stage", state.get("active_stage")),
            traceback=traceback.format_exc(),
        )
        if hasattr(exc, "pipeline"):
            save(out / "failure-pipeline.json", exc.pipeline)
    finally:
        result["total_wall_seconds"] = time.monotonic() - started
        result["finished_utc"] = utc()
        try:
            result["source_manifest_after"] = verify_source_manifest()
        except Exception as exc:
            result["final_audit_error"] = str(exc)
        save(out / "result.json", result)
        save(
            out / "live.json",
            dict(
                state,
                active_stage="finished",
                status=result["status"],
                finished_utc=result["finished_utc"],
            ),
        )
        print(
            json.dumps(
                {"task": task, "status": result["status"], "seconds": result["total_wall_seconds"]}
            ),
            flush=True,
        )


def controller(run_root):
    run_root.mkdir(parents=True, exist_ok=False)
    status_path = run_root / "status.json"
    state = {
        "started_utc": utc(),
        "pid": os.getpid(),
        "cases": {},
        "active": None,
        "protocol_sha256": sha(BUNDLE / "protocol.json"),
    }
    save(run_root / "source-verification.json", verify_source_manifest())
    order = ["rmsnorm_residual_affine", *PROTOCOL["execution_order"]]
    for task in order:
        state["active"] = task
        save(status_path, state)
        env = dict(os.environ)
        cache = run_root / "cache" / task
        for key, sub in [
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("CUDA_CACHE_PATH", "cuda"),
            ("TMPDIR", "tmp"),
        ]:
            p = cache / sub
            p.mkdir(parents=True, exist_ok=True)
            env[key] = str(p)
        env.update(
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            PYTHONUNBUFFERED="1",
        )
        with (run_root / (task + ".log")).open("w") as f:
            p = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--case",
                    task,
                    "--run-root",
                    str(run_root),
                ],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state["worker_pid"] = p.pid
            save(status_path, state)
            try:
                code = p.wait(timeout=PROTOCOL["search"]["wall_timeout_seconds"])
            except subprocess.TimeoutExpired:
                # Only this newly created experiment process group is terminated.
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                code = -124
        result_path = run_root / task / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            state["cases"][task] = {
                "status": result["status"],
                "seconds": result["total_wall_seconds"],
                "error": result.get("error"),
                "failed_stage": result.get("failed_stage"),
            }
        else:
            state["cases"][task] = {
                "status": "bounded_timeout" if code == -124 else "worker_crash",
                "exit_code": code,
            }
        save(status_path, state)
        if task == "rmsnorm_residual_affine" and state["cases"][task]["status"] != "control_passed":
            state["status"] = "blocked_by_environment_control"
            break
    else:
        state["status"] = "all_attempts_finished"
    state["active"] = None
    state["finished_utc"] = utc()
    save(status_path, state)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--case", choices=["rmsnorm_residual_affine", *PROTOCOL["execution_order"]])
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    if args.case:
        worker(args.case, args.run_root)
    else:
        controller(args.run_root)
        report = json.loads((args.run_root / "status.json").read_text())
        if report["status"] != "all_attempts_finished":
            raise SystemExit(1)
        for outcome in report["cases"].values():
            if outcome["status"] not in {"control_passed", "heldout_passed", "synthesis_failure"}:
                raise SystemExit(1)
