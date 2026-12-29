"""Run the microGPT baseline verification commands."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")
import torch
from tokenizers import Tokenizer
import microgpt as mg
import release_data as rd
import evaluation
import resume_check
import attention_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "sample", "rebuild-data", "verify-data", "evaluate",
                                            "verify-resume", "benchmark", "_resume", "_check", "_bench"])
    parser.add_argument("--release", type=Path, default=Path("artifacts/release"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--mode", choices=["full", "partial", "resumed", "negative"])
    parser.add_argument("--backend", choices=["eager", "sdpa"])
    a = parser.parse_args()
    if a.command in ("evaluate", "benchmark", "verify-resume", "_resume", "_check", "_bench") and not a.out:
        parser.error("--out required for this command")
    mg.require(a.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable, select a GPU runtime")
    mg.require(a.repeats >= 2, "need at least two trials per round")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(a.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = a.deterministic
    torch.backends.cudnn.benchmark = False
    if a.command == "fetch":
        result = rd.fetch(a.release)
    elif a.command == "sample":
        model = rd.model(a.release, a.device)
        tok = Tokenizer.from_file(str(a.release/"data/tokenizer.json"))
        mg.require(0 <= a.tokens <= 512, "choose 0 to 512 new tokens")
        ids = mg.generate(model, tok.encode(a.prompt).ids, a.tokens, stop_id=tok.token_to_id("<|endoftext|>"))
        print(a.prompt + tok.decode(ids))
        return
    elif a.command == "rebuild-data":
        result = rd.rebuild(a.release, a.data)
    elif a.command == "verify-data":
        result = rd.verify(a.release, a.data)
    elif a.command == "evaluate":
        result = evaluation.evaluate(a.release, a.data, a.out, a.device)
    elif a.command == "verify-resume":
        result = resume_check.verify(a)
    elif a.command == "benchmark":
        result = attention_check.benchmark(a)
    elif a.command == "_resume":
        return resume_check.worker(a)
    elif a.command == "_check":
        return attention_check.check(a)
    elif a.command == "_bench":
        return attention_check.worker(a)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
