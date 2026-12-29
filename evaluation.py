"""Score a frozen checkpoint and training unigram on identical targets."""
import hashlib
import math
import time
import torch
import microgpt as mg
import release_data as rd


def scored_targets(stream, block_size):
    count = ((len(stream) - 1) // block_size) * block_size
    mg.require(count > 0, "no complete target block")
    return stream[1:count + 1].long()


def evaluate(root, data, out, device):
    hashes = rd.verify(root, data)
    out.mkdir(exist_ok=True, parents=True)
    ledger = out / "test_access.json"
    events = mg.load_json(ledger) if ledger.exists() else []
    events.append(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), purpose="aligned NLL verification"))
    mg.save_json(ledger, events)
    dest = out / f"evaluation_{len(events):03}.json"
    mg.require(not dest.exists(), "existing report, choose a fresh directory")
    model = rd.model(root, device)
    counts = torch.bincount(rd.tokens(data, "train").long(), minlength=model.config["vocab_size"]).double() + 1
    logp = (counts / counts.sum()).log()
    recorded = mg.load_json(root / "eval/heldout_metrics.json")
    report = dict(split_sha256=hashes, original_nll_evaluations=recorded["times_test_split_was_evaluated"],
                  task09_local_attempts=len(events), environment=mg.environment_info(), device=device,
                  model_sha256=mg.sha256_file(root / "train/final.pt"), tolerance=0.001)
    for split in ("dev", "test"):
        stream = rd.tokens(data, split)
        size = model.config["block_size"]
        targets = scored_targets(stream, size)
        loss, count = mg.mean_loss(model, stream, size, 8, device)
        mg.require(count == targets.numel() == recorded[split]["tokens_scored"], "target count mismatch")
        report[split] = dict(nll=loss, perplexity=math.exp(loss), unigram_nll=-logp[targets].mean().item(),
                             targets=count, difference=loss-recorded[split]["nll"],
                             target_sha256=hashlib.sha256(targets.numpy().tobytes()).hexdigest())
        print(split, report[split], flush=True)
    report["passed"] = all(abs(report[s]["difference"]) <= report["tolerance"] for s in ("dev", "test"))
    mg.save_json(dest, report)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Training unigram", "Transformer"], [report["test"]["unigram_nll"], report["test"]["nll"]])
    ax.set(ylabel="Test NLL (nats / BPE token)", title="Matched targets · lower is better")
    fig.tight_layout()
    fig.savefig(dest.with_suffix(".png"))
    plt.close(fig)
    mg.require(report["passed"], f"unexpected model NLL, see {dest}")
    return report
