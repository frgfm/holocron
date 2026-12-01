import json
from subprocess import CompletedProcess  # noqa: S404 -- test value, no subprocess is launched

import pytest

from holocron.experiments import sha256
from references.classification import compare_workflow as comparison


def test_freezing_requires_both_completed_trials_on_the_frozen_data(tmp_path):
    hashes = {"train": "a", "val": "b", "test": "c"}
    selection = tmp_path / "selections.json"
    for name in comparison.MODELS:
        directory = tmp_path / name
        directory.mkdir()
        checkpoint = directory / "checkpoint.pth"
        checkpoint.write_bytes(name.encode())
        path = directory / "result.json"
        record = {
            "state": "completed",
            "exit_code": 0,
            "epoch": 3,
            "dataset": {"train": "a", "validation": "b", "test": "c"},
            "models": [{"checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint), "selected_epoch": 1}],
        }
        path.write_text(json.dumps(record))
    record["state"] = "running"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="all three epochs"):
        comparison.freeze_selections(tmp_path, hashes)
    record["state"] = "completed"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="did not use the frozen splits"):
        comparison.freeze_selections(tmp_path, {**hashes, "test": "changed"})
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        comparison.freeze_selections(tmp_path, hashes)
    assert not selection.exists()
    checkpoint.write_bytes(original)
    comparison.freeze_selections(tmp_path, hashes)
    assert json.loads(selection.read_text())["models"].keys() == comparison.MODELS.keys()


@pytest.mark.parametrize(("status", "code"), [("unsupported", 0), ("failed", 1)])
def test_replay_preserves_probe_error_without_later_phases(tmp_path, monkeypatch, status, code):
    def failed_probe(*args, check):
        assert not check
        report = args[-1] / "run" / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(
            json.dumps({
                "complete": True,
                "cases": {
                    "onnx-fp32": {
                        "probe": {"status": status, "error": "ONNX Runtime rejected the model"},
                    }
                },
            })
        )
        return CompletedProcess(args, code)

    monkeypatch.setattr(comparison, "command", failed_probe)
    with pytest.raises(ValueError, match=f"replay probe {status}: ONNX Runtime rejected the model"):
        comparison.replay(tmp_path, "resnet18", tmp_path / "bundle", "python")


def test_replay_rejects_prediction_mismatch(tmp_path, monkeypatch):
    def run_replay(*args, check):
        assert not check
        report = args[-1] / "run" / "report.json"
        report.parent.mkdir(parents=True)
        case = {phase: {"status": "completed"} for phase in ("probe", "accuracy", "timing-1", "timing-2")}
        case["accuracy"].update(samples=200, source_agreement=0.995)
        report.write_text(json.dumps({"complete": True, "cases": {"onnx-fp32": case}}))
        return CompletedProcess(args, 0)

    monkeypatch.setattr(comparison, "command", run_replay)
    with pytest.raises(ValueError, match="top-1 predictions differ"):
        comparison.replay(tmp_path, "resnet18", tmp_path / "bundle", "python")
