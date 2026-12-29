"""Fresh-process equivalence and intentional sampler corruption."""
import hashlib
from pathlib import Path
import subprocess
import sys

import torch
import microgpt as mg
import release_data as rd


def child(args, log):
    command = [sys.executable, str(Path(__file__).with_name("task09.py")), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True)
    mg.save_json(log, dict(command=command[2:], code=result.returncode,
                           stdout=result.stdout, stderr=result.stderr))
    mg.require(result.returncode == 0, f"{log} failed\n{result.stderr[-1500:]}")


def worker(a):
    plan = mg.load_json(a.release / "train/plan.json")
    config, settings = plan["model"], plan["train"]
    torch.manual_seed(42)
    if a.tiny:
        config.update(vocab_size=64, block_size=32, width=64, layers=2, heads=4,
                      kv_heads=2, ffn=128, dropout=0.1, attention="sdpa")
        settings.update(batch_size=4, precision="fp32", warmup=4)
        model = mg.MicroGPT(config)
    else:
        mg.require(a.device == "cuda", "select CUDA for the final model or --tiny for CPU")
        model = rd.model(a.release, "cpu")
        mg.require(model.config == config, "plan and checkpoint disagree")
    length = config["block_size"] * (3 * settings["batch_size"] + 1) + 1
    stream = torch.randint(config["vocab_size"], (length,), generator=torch.Generator().manual_seed(7))
    trainer = mg.Trainer(model, stream, settings, a.device)
    if a.mode in ("resumed", "negative"):
        state = torch.load(a.out / "partial.pt", map_location="cpu", weights_only=True)
        if a.mode == "negative":
            state["sampler"]["cursor"] = 0  # At save it was two batches into epoch two.
        trainer.load_state_dict(state, "task09")
        del state
    stop = 5 if a.mode == "partial" else 12
    while trainer.step_number < stop:
        trainer.step()
    state = trainer.state_dict("task09")
    x, y = trainer.sampler.next_batch()
    state["next_batch"] = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    trainer.sampler.load_state_dict(state["sampler"])
    mg.save_torch(a.out / (a.mode + ".pt"), state)
    if a.mode == "partial":
        trainer.step()
        trainer.step()  # Simulate a crash after two unsaved steps.


def differences(x, y, path="state"):
    if type(x) is not type(y):
        return [path]
    if isinstance(x, torch.Tensor):
        return [] if x.dtype == y.dtype and torch.equal(x, y) else [path]
    if isinstance(x, dict) and x.keys() == y.keys():
        return [p for k in x for p in differences(x[k], y[k], f"{path}.{k}")]
    if isinstance(x, (list, tuple)) and len(x) == len(y):
        return [p for k in range(len(x)) for p in differences(x[k], y[k], f"{path}[{k}]")]
    return [] if x == y else [path]


def verify(a):
    a.out.mkdir(exist_ok=False, parents=True)
    flags = (["--tiny"] if a.tiny else []) + (["--deterministic"] if a.deterministic else [])
    for mode in ("full", "partial", "resumed", "negative"):
        child(["_resume", "--mode", mode, "--release", a.release, "--device", a.device,
               "--out", a.out, *flags], a.out / f"{mode}.json")

    def read(name):
        return torch.load(a.out / (name + ".pt"), weights_only=True, map_location="cpu")

    full = read("full")

    def delta(state):
        return max((v-state["model"][k]).abs().max().item() for k, v in full["model"].items())

    resumed = read("resumed")
    diff = differences(full, resumed)
    control = delta(read("negative"))
    result = dict(passed=not diff and control > 0 and full["successful_updates"] > 0,
                  changed_fields=diff, max_parameter_difference=delta(resumed),
                  negative_control_parameter_difference=control, exact=True, synthetic_data=True,
                  pause=5, discarded_steps=2, attempts=full["step"],
                  successful_updates=full["successful_updates"], skipped_updates=full["skipped_updates"],
                  contract=full["contract"], history=full["history"])
    mg.save_json(a.out / "resume.json", result)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    rows = full["history"]
    for ax, names in zip(axes, [["loss"], ["successful", "skipped"]]):
        for name in names:
            ax.plot([r["attempt"] for r in rows], [r[name] for r in rows], "o-", label=name)
        ax.axvline(5, color="gray", linestyle="--")
        ax.set_xlabel("Attempted batch")
        ax.legend()
    axes[0].set_ylabel("Synthetic NLL (nats/token)")
    axes[1].set_ylabel("Cumulative batches")
    fig.tight_layout()
    fig.savefig(a.out / "resume.png")
    plt.close(fig)
    mg.require(result["passed"], "resume failed, inspect resume.json and the negative control")
    return result
