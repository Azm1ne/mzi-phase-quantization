import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
import run_kernel  # noqa: E402
from run_kernel import check_account, bad_outputs, stale_code  # noqa: E402
from make_kernel import make_kernel  # noqa: E402

CPU = {"enable_gpu": False}


@pytest.fixture(autouse=True)
def placeholder_accounts(monkeypatch):
    # real token names live in untracked kernels/accounts.json; tests use placeholders
    monkeypatch.setattr(run_kernel, "ALLOWED", {"alice", "carol"})
    monkeypatch.setattr(run_kernel, "CPU_ONLY", {"carol"})


@pytest.mark.parametrize("name", ["mallory", "stranger"])
def test_accounts_outside_the_allowed_set_are_refused(name):
    with pytest.raises(SystemExit):
        check_account(f"/h/.kaggle/{name}_token", "u", "u", CPU)


def test_unknown_or_mismatched_user_is_refused():
    with pytest.raises(SystemExit):
        check_account("/h/.kaggle/alice_token", "alice-k", None, CPU)
    with pytest.raises(SystemExit):
        check_account("/h/.kaggle/alice_token", "someoneelse", "alice-k", CPU)


def test_cpu_only_accounts_cannot_push_gpu_kernels():
    with pytest.raises(SystemExit):
        check_account("/h/.kaggle/carol_token", "carol-k", "carol-k", {"enable_gpu": True})
    assert check_account("/h/.kaggle/carol_token", "carol-k", "carol-k", CPU) is None


def test_bad_outputs_finds_truncated_json_and_pt_recursively(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "ok.json").write_text('{"a": 1}')
    (d / "cut.json").write_text('{"a": ')
    (d / "empty.pt").write_bytes(b"")
    torch.save({"w": torch.ones(2)}, d / "ok.pt")
    (d / "cut.pt").write_bytes((d / "ok.pt").read_bytes()[:20])
    assert sorted(p.name for p in bad_outputs(tmp_path)) == ["cut.json", "cut.pt", "empty.pt"]


def test_stale_kernel_code_is_detected(tmp_path):
    kdir = make_kernel("E2", 0, 8, "o", root=tmp_path)
    assert not stale_code(kdir)
    b = json.loads((kdir / "build.json").read_text())
    (kdir / "build.json").write_text(json.dumps(dict(b, code_sha256="0" * 64)))
    assert stale_code(kdir)
