"""Replay the Mac native tape and compare fixed-state greedy forward outputs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from fetch_weights import ensure
from local_eval import ROOT, be, evalkit, verify
from policy import FP_LOGP, FP_VALUE, IP_NTGT, IP_PTR, IP_SUB, IP_TGT, IP_TYPE, MAX_TGT

Q = ROOT / "qualification/evidence"


@torch.inference_mode()
def compare(weights, tape, device, output, create_reference=False):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(2)
    native = verify(tape)
    target = torch.device(device)
    policy = evalkit.load_policy(str(ensure(weights)), target, 5)
    commands, values, log_probs = [], [], []
    with np.load(tape, allow_pickle=False) as trace:
        seeds = trace["seeds"].tolist()
        env = be.BalatroVecEnv(len(seeds), json.loads(str(trace["config"])), threads=2)
        arrays = env.buffers()
        env.reset_arrays(seeds)
        for tick, actions in enumerate(trace["commands"]):
            if tick in {0, 3, 12, 25, 50, 100, 150}:
                live = np.flatnonzero(trace["live"][tick])[:8]
                data = {
                    k: np.ascontiguousarray(arrays[k][live])
                    for k in ("obs_f", "obs_i", "mask_b", "mask_i")
                }
                host = evalkit.P.obs_dict(data["obs_f"], data["obs_i"])
                tensors = {k: torch.from_numpy(a).to(target) for k, a in data.items()}
                k = evalkit.pick_k(
                    int(evalkit.token_counts_np(host).max()), policy.k_buckets
                )
                with policy.with_ext(
                    evalkit.pick_ext(evalkit.needy_count_np(host), len(live))
                ):
                    ip, fp = policy.act_packed(
                        evalkit.P.obs_dict(tensors["obs_f"], tensors["obs_i"]),
                        evalkit.P.mask_dict(tensors["mask_b"], tensors["mask_i"]),
                        True,
                        k_tokens=k,
                    )
                ip, fp = ip.cpu().numpy(), fp.float().cpu().numpy()
                commands.extend(
                    np.column_stack(
                        (
                            ip[:, IP_TYPE],
                            ip[:, IP_SUB],
                            ip[:, IP_PTR],
                            ip[:, IP_TGT : IP_TGT + MAX_TGT],
                            ip[:, IP_NTGT],
                        )
                    ).tolist()
                )
                values.extend(fp[:, FP_VALUE].tolist())
                log_probs.extend(fp[:, FP_LOGP].tolist())
            env.step_arrays(
                *(
                    np.ascontiguousarray(x)
                    for x in (
                        actions[:, 0],
                        actions[:, 1],
                        actions[:, 2],
                        actions[:, 3:-1],
                        actions[:, -1],
                    )
                )
            )
    payload = {"commands": commands, "values": values, "log_probs": log_probs}
    ref_path = Q / "fp32-reference.json"
    if create_reference:
        if device != "cpu" or ref_path.exists():
            raise ValueError("Reference requires CPU and a new file")
        ref_path.write_text(json.dumps(payload, indent=1) + "\n")
    ref = json.loads(ref_path.read_text())
    same = np.all(np.asarray(commands) == ref["commands"], axis=1)
    value_error = float(np.max(np.abs(np.asarray(values) - ref["values"])))
    lp_error = (
        float(
            np.max(
                np.abs(np.asarray(log_probs)[same] - np.asarray(ref["log_probs"])[same])
            )
        )
        if same.any()
        else float("inf")
    )
    passed = bool(same.mean() >= 0.98 and value_error <= 0.005 and lp_error <= 0.003)
    receipt = {
        "native_decisions": native,
        "rows": len(values),
        "device": device,
        "matched_actions": int(same.sum()),
        "max_abs_value": value_error,
        "max_abs_matched_logp": lp_error,
        "passed": passed,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    if not passed:
        raise RuntimeError(f"Fixed-state portability gate failed. See {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tape", type=Path, default=Q / "tape-1-0.npz")
    p.add_argument("--create-reference", action="store_true")
    a = p.parse_args()
    compare(a.weights, a.tape, a.device, a.out, a.create_reference)
