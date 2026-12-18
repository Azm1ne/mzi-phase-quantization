import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
from make_kernel import make_kernel  # noqa: E402


def test_kernel_embeds_code_and_placeholders(tmp_path):
    kdir = make_kernel("E2", 1, 8, "someowner", root=tmp_path)
    assert kdir.name == "onn-e2-s1of8"
    src = (kdir / "run.py").read_text()
    compile(src, "run.py", "exec")
    assert "__GIT_SHA__" in src and "__KAGGLE_OWNER__" in src
    assert "def build_unitary" in src and "def runs(" in src  # sim/mesh.py and sweep.py embedded
    assert "'sweep.py', 'E2', '--shard', '1/8'" in src
    assert "'--data', '/tmp/onn_data'" in src  # downloads stay out of the kernel output
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["id"] == "someowner/onn-e2-s1of8" and meta["code_file"] == "run.py"
    assert meta["enable_gpu"] is False and meta["enable_internet"] is True and meta["is_private"] is True



def test_e0_kernel_runs_e0_script(tmp_path):
    src = (make_kernel("E0", 0, 2, "o", root=tmp_path) / "run.py").read_text()
    compile(src, "run.py", "exec")
    assert "'e0.py', '--shard', '0/2'" in src and "def alpha_index" in src and "'sweep.py'" not in src


def test_fp32_dataset_is_attached_and_passed(tmp_path):
    kdir = make_kernel("E2", 0, 8, "o", root=tmp_path, fp32_dataset="o/onn-e1-ckpts")
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["o/onn-e1-ckpts"]
    assert "'--fp32', '/kaggle/input'" in (kdir / "run.py").read_text()  # searched recursively: mount layout varies


def test_build_record_hashes_embedded_code(tmp_path):
    from make_kernel import collect, code_hash
    kdir = make_kernel("E2", 0, 8, "o", root=tmp_path)
    b = json.loads((kdir / "build.json").read_text())
    assert b["exp"] == "E2" and b["code_sha256"] == code_hash(collect("E2")[0])


def test_e0_kernel_needs_no_internet(tmp_path):
    meta = json.loads((make_kernel("E0", 0, 1, "o", root=tmp_path) / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] is False and meta["enable_gpu"] is False


def test_topup_kernel_runs_named_ids(tmp_path):
    kdir = make_kernel("E2", 0, 2, "o", root=tmp_path, ids=["a", "b"])
    assert kdir.name == "onn-e2-s0of2-topup" and "'--ids', 'a,b'" in (kdir / "run.py").read_text()
