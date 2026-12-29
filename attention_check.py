"""Separate-process attention checks. All timed workloads use development data."""
import statistics
import time
import torch
import microgpt as mg
import release_data as rd
from resume_check import child

LENGTHS = (64, 128, 256, 448)


@torch.inference_mode()
def check(a):
    model = rd.model(a.release, a.device)
    stream = rd.tokens(a.data, "dev")
    rows = []
    for half in ([False, True] if a.device == "cuda" else [False]):
        atol, rtol = (0.02, 0.01) if half else (0.002, 0.0001)
        for n in LENGTHS:
            x = stream[:n].long().unsqueeze(0).to(a.device)
            with torch.autocast(a.device, dtype=torch.float16, enabled=half):
                model.set_attention("eager")
                ref = model(x)
                for backend in ("eager", "sdpa"):
                    model.set_attention(backend)
                    actual = model(x)
                    changed = x.clone()
                    changed[:, n//2:] = (changed[:, n//2:] + 1) % model.config["vocab_size"]
                    causal = model(changed)
                    _, past = model(x[:, :-8], use_cache=True)
                    chunk, _ = model(x[:, -8:], past=past, use_cache=True)
                    pieces = []
                    for token in x[:, -8:].split(1, dim=1):
                        step, past = model(token, past=past, use_cache=True)
                        pieces.append(step)
                    pairs = {"logits": (ref, actual), "chunk": (actual[:, -8:], chunk),
                             "decode": (actual[:, -8:], torch.cat(pieces, dim=1)),
                             "causal": (actual[:, :n//2], causal[:, :n//2])}
                    rows.append(dict(precision="fp16" if half else "fp32", length=n, backend=backend,
                                     atol=atol, rtol=rtol,
                                     max_abs={k: (l-r).abs().max().item() for k, (l, r) in pairs.items()},
                                     passed=all(torch.allclose(l, r, atol=atol, rtol=rtol) for l, r in pairs.values())))
    mg.save_json(a.out, rows)
    mg.require(all(r["passed"] for r in rows), "attention parity failed, inspect equivalence.json")


def sync(gpu):
    if gpu:
        torch.cuda.synchronize()


@torch.inference_mode()
def measure(model, x, count=64):
    gpu = x.is_cuda
    sync(gpu)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated() if gpu else None
    start = time.perf_counter()
    logits, cache = model(x, use_cache=True)
    sync(gpu)
    prefill = time.perf_counter() - start
    token = logits[:, -1].argmax(-1, keepdim=True)
    output = [token]
    sync(gpu)
    first = time.perf_counter()
    for _ in range(count-1):
        logits, cache = model(token, past=cache, use_cache=True)
        token = logits[:, -1].argmax(-1, keepdim=True)
        output.append(token)
    sync(gpu)
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated() if gpu else None
    return dict(prefill_s=prefill, ttft_s=first-start, decode_s=end-first, total_s=end-start,
                resident_bytes=resident, peak_allocated_bytes=peak,
                incremental_peak_bytes=peak-resident if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None,
                ids=torch.cat(output, dim=1)[0].cpu().tolist())


def worker(a):
    model = rd.model(a.release, a.device, a.backend)
    stream = rd.tokens(a.data, "dev")
    rows = {}
    for n in LENGTHS:
        x = stream[:n].long().unsqueeze(0).to(a.device)
        with torch.inference_mode(), torch.autocast(a.device, dtype=torch.float16, enabled=a.device=="cuda"):
            for _ in range(2):
                measure(model, x)
            rows[str(n)] = [measure(model, x) for _ in range(a.repeats)]
    mg.save_json(a.out, dict(runtime=mg.runtime_signature(torch.device(a.device)), raw=rows))


def benchmark(a):
    rd.verify(a.release, a.data, ["dev"])
    a.out.mkdir(exist_ok=False, parents=True)
    flags = ["--release", a.release, "--data", a.data, "--device", a.device]
    child(["_check", *flags, "--out", a.out/"equivalence.json"], a.out/"check_log.json")
    results = {name: {n: [] for n in LENGTHS} for name in ("eager", "sdpa")}
    for i, order in enumerate([("eager", "sdpa"), ("sdpa", "eager")]):
        for name in order:
            dest = a.out / f"{i}_{name}.json"
            child(["_bench", *flags, "--backend", name, "--out", dest, "--repeats", a.repeats],
                  dest.with_suffix(".log.json"))
            raw = mg.load_json(dest)["raw"]
            for n in LENGTHS:
                results[name][n].extend(raw[str(n)])
    rows = []
    for n in LENGTHS:
        expected = results["eager"][n][0]["ids"]
        for name in results:
            trials = results[name][n]

            def median(key):
                return statistics.median(t[key] for t in trials)

            rows.append(dict(backend=name, length=n, trials=len(trials),
                             token_parity=all(t["ids"] == expected for t in trials),
                             prefill_tps=n/median("prefill_s"), decode_tps=63/median("decode_s"),
                             total_tps=64/median("total_s"), ttft_ms=1000*median("ttft_s"),
                             total_ms=1000*median("total_s"),
                             peak_allocated_bytes=max(t["peak_allocated_bytes"] for t in trials) if a.device=="cuda" else None,
                             peak_reserved_bytes=max(t["peak_reserved_bytes"] for t in trials) if a.device=="cuda" else None))
    report = dict(passed=all(r["token_parity"] for r in rows), rows=rows,
                  precision="fp16" if a.device=="cuda" else "fp32", device=a.device,
                  scope="greedy generation of 64 tokens including prefill, excludes tokenization and I/O")
    mg.save_json(a.out/"benchmark.json", report)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for name in results:
        for ax, key, title in zip(axes, ("prefill_tps", "decode_tps", "total_tps"),
                                  ("Prefill", "Decode after first token", "Including prefill")):
            ax.plot(LENGTHS, [r[key] for r in rows if r["backend"] == name], "o-", label=name)
            ax.set(xlabel="Prompt tokens", ylabel="Tokens / second", title=title)
            ax.legend()
    fig.tight_layout()
    fig.savefig(a.out/"benchmark.png")
    plt.close(fig)
    mg.require(report["passed"], "greedy trajectories diverged, inspect raw trials before comparing speed")
    return report
