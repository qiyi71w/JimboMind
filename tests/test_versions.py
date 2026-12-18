import zipfile

import pytest

from jimbomind import versions


def make_wheel(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def install(site, files):
    for name, data in files.items():
        p = site / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


FILES = {"antezero_sim/__init__.py": b"from .antezero_sim import *\n", "antezero_sim/antezero_sim.abi3.so": b"\x7fELF1"}


def test_installed_package_must_be_the_wheels(tmp_path):
    wheel = tmp_path / "antezero_sim-0.1.0-cp310-abi3-linux_x86_64.whl"
    make_wheel(wheel, {**FILES, "antezero_sim-0.1.0.dist-info/RECORD": b""})
    site = tmp_path / "site"
    install(site, FILES)
    versions.check_installed(wheel, site / "antezero_sim")

    (site / "antezero_sim/antezero_sim.abi3.so").write_bytes(b"\x7fELF2")
    with pytest.raises(RuntimeError, match="differs"):
        versions.check_installed(wheel, site / "antezero_sim")

    (site / "antezero_sim/antezero_sim.abi3.so").unlink()
    with pytest.raises(RuntimeError, match="not installed"):
        versions.check_installed(wheel, site / "antezero_sim")
