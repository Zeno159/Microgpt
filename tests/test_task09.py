import argparse
import copy
import torch
import pytest

import microgpt as mg
import release_data as rd
import resume_check
from attention_check import measure
from evaluation import scored_targets

torch.set_num_threads(1)


def make(seed=42):
    torch.manual_seed(seed)
    config = dict(vocab_size=64, block_size=32, width=64, layers=2, heads=4, kv_heads=2,
                  ffn=128, dropout=.1, attention="sdpa")
    settings = dict(batch_size=4, lr=1e-3, warmup=4, max_steps=20, weight_decay=.1,
                    clip=1., precision="fp32", seed=42)
    stream = torch.randint(64, (417,), generator=torch.Generator().manual_seed(7))
    return mg.Trainer(mg.MicroGPT(config), stream, settings, "cpu")


def test_overflow(tmp_path):
    t = make()
    t.scaler = torch.amp.GradScaler("cpu", enabled=True)
    t.use_scaler = True
    before = copy.deepcopy(t.model.state_dict())
    hook = t.model.token.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
    t.step()
    hook.remove()
    assert (t.step_number, t.successful_updates, t.skipped_updates) == (1, 0, 1)
    assert all(torch.equal(before[k], v) for k, v in t.model.state_dict().items())
    assert not t.optimizer.state and t.history[0]["scale_after"] < t.history[0]["scale_before"]
    t.step()
    assert (t.step_number, t.successful_updates, t.skipped_updates) == (2, 1, 1)
    assert t.history[-1]["lr"] == t.learning_rate(1)
    assert t.tokens_seen == 256
    path = tmp_path / "after_skip.pt"
    mg.save_torch(path, t.state_dict("test"))
    other = make()
    other.scaler = torch.amp.GradScaler("cpu", enabled=True)
    other.use_scaler = True
    other.load_state_dict(torch.load(path, weights_only=True), "test")
    assert (other.step_number, other.successful_updates, other.skipped_updates) == (2, 1, 1)
    assert other.scaler.state_dict() == t.scaler.state_dict()


@pytest.mark.parametrize("pause", [2, 5])
def test_lost_updates(tmp_path, pause):
    full = make()
    for _ in range(12):
        full.step()
    expected = copy.deepcopy(full.state_dict("test"))
    part = make()
    for _ in range(pause):
        part.step()
    mg.save_torch(tmp_path/"save.pt", part.state_dict("test"))
    part.step()
    part.step()
    resumed = make(999)
    resumed.load_state_dict(torch.load(tmp_path/"save.pt", weights_only=True), "test")
    for _ in range(12-pause):
        resumed.step()
    assert not resume_check.differences(expected, resumed.state_dict("test"))


@pytest.mark.parametrize("field", ["runtime", "settings", "data", "code", "config"])
def test_reject_incompatible_state(field):
    t = make()
    t.step()
    state = t.state_dict("test")
    state["contract"][field] = "changed"
    with pytest.raises(mg.CheckFailed, match=field):
        make().load_state_dict(state, "test")


def test_legacy():
    with pytest.raises(mg.CheckFailed, match="legacy"):
        make().load_state_dict({"step": 5}, "old")


def test_failed_atomic_save(tmp_path):
    path = tmp_path/"old.pt"
    mg.save_torch(path, {"previous": 1})
    before = path.read_bytes()

    def fail(handle):
        handle.write(b"partial")
        raise OSError("disk failure")

    with pytest.raises(OSError):
        mg.atomic_write(path, fail)
    assert path.read_bytes() == before and not list(tmp_path.glob("*.tmp"))


def test_aligned_targets():
    t = make()
    stream = torch.arange(70) % 64
    targets = scored_targets(stream, 32)
    loss, count = mg.mean_loss(t.model, stream, 32, 2, "cpu")
    assert count == len(targets) == 64
    assert torch.equal(targets, stream[1:65])
    expected = mg.language_loss(t.model, stream[:64].reshape(2, 32), targets.reshape(2, 32))
    assert loss == pytest.approx(expected.item(), abs=1e-6)


def test_cache_causality():
    model = make().model.eval()
    x = torch.arange(24).unsqueeze(0)
    with torch.no_grad():
        for name in ("eager", "sdpa"):
            model.set_attention(name)
            ref = model(x)
            altered = x.clone()
            altered[:, 12:] += 1
            torch.testing.assert_close(ref[:, :12], model(altered)[:, :12])
            _, past = model(x[:, :10], use_cache=True)
            chunk, _ = model(x[:, 10:], past=past, use_cache=True)
            torch.testing.assert_close(chunk, ref[:, 10:], atol=1e-5, rtol=1e-5)


def test_fresh_process(tmp_path):
    t = make()
    mg.save_json(tmp_path/"train/plan.json", {"model": t.model.config, "train": t.settings})
    result = resume_check.verify(argparse.Namespace(release=tmp_path, out=tmp_path/"runs",
                                                   device="cpu", tiny=True, deterministic=True))
    assert result["passed"] and result["max_parameter_difference"] == 0
    assert result["negative_control_parameter_difference"] > 0
    assert (tmp_path/"runs/resume.png").exists()


def test_measured_token_count():
    model = make().model.eval()
    prompt = torch.arange(8).unsqueeze(0)
    row = measure(model, prompt, 8)
    assert row["ids"] == mg.generate(model, prompt[0].tolist(), 8)
    assert row["total_s"] >= row["prefill_s"] > 0
    assert row["peak_allocated_bytes"] is None


def test_data_guard(tmp_path):
    files = {}
    for split in ("train", "dev", "test"):
        path = tmp_path/f"{split}.bin"
        path.write_bytes(b"original")
        files[f"data/{path.name}"] = mg.sha256_file(path)
    mg.save_json(tmp_path/"stage_data.json", {"files": files})
    assert rd.verify(tmp_path, tmp_path)
    (tmp_path/"test.bin").write_bytes(b"changed")
    with pytest.raises(mg.CheckFailed, match="test.bin"):
        rd.verify(tmp_path, tmp_path)
