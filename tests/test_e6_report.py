import pytest
from analysis.e6_report import ALLOCS, report
from sweep import DATASETS, SEEDS


def test_e6_report_pairs_and_uniform6_target():
    base = {"uniform": 60.0, "random": 55.0, "sens": 80.0, "alpha": 65.0}
    e6 = {f"E6-{ds}-n32-clements-s{s}-{a}-B{B}": [{"clements": {str(B): base[a] + 0.1 * s * (a == "sens")}}]
          for ds in DATASETS for B in (4, 5) for a in ALLOCS for s in SEEDS}
    e1 = {f"E1-{ds}-n32-s{s}": [{"clements": {"6": 81.0}}] for ds in DATASETS for s in SEEDS}
    rho = {k: 0.6 for k in e6 if "-sens-" in k}
    c = report(e1, e6, rho)["cells"]["fmnist B4"]
    assert c["diff"]["sens - random"]["mean"] == pytest.approx(25.45) and c["diff"]["sens - uniform6"]["mean"] == pytest.approx(-0.55)
    assert c["spearman_sens_alpha"]["median"] == pytest.approx(0.6)
