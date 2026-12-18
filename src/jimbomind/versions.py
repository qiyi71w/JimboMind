"""The simulator version a run uses (C3): the source commit and the SHA-256 of the wheel that is installed.

The simulator is the project's fork of AnteZero at FORK_COMMIT (it adds what the visible state and the
hidden-information check need), built locally into an abi3 wheel. `simulator_version(wheel)` hashes the wheel and
checks, file by file, that the installed `antezero_sim` package is that wheel's, so the recorded hash names the code
that actually ran.
"""
import hashlib
import zipfile
from pathlib import Path

FORK_REPO = "https://github.com/qiyi71w/antezero"
FORK_COMMIT = "87d4e9eba272127c11b2db6f1b9263d88450d36d"
# The archived build admitted for formal simulator scores. Local builds remain usable for development and replay.
ADMITTED_WHEEL_SHA256 = "2dc687337d85317d5e9e5560d8149608b9cd828988bae65de55a7dcb9aca001c"
PACKAGE = "antezero_sim"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def installed_package_dir() -> Path:
    import antezero_sim

    return Path(antezero_sim.__file__).resolve().parent


def check_installed(wheel, package_dir=None):
    """Raises RuntimeError unless every file of the wheel's package is installed with the same bytes."""
    package_dir = Path(package_dir) if package_dir else installed_package_dir()
    with zipfile.ZipFile(wheel) as z:
        members = [n for n in z.namelist() if n.startswith(f"{PACKAGE}/") and not n.endswith("/")]
        if not members:
            raise RuntimeError(f"{wheel} holds no {PACKAGE} package")
        for name in members:
            installed = package_dir.parent / name
            if not installed.is_file():
                raise RuntimeError(f"{name} of {wheel} is not installed (looked in {package_dir})")
            if hashlib.sha256(z.read(name)).hexdigest() != sha256_file(installed):
                raise RuntimeError(f"the installed {installed} differs from {name} in {wheel}")


def simulator_version(wheel, commit=FORK_COMMIT) -> dict:
    """The C3 version of the installed simulator, after checking it is `wheel`'s build; `commit` is the fork commit the
    wheel was built from (the pinned one by default; an older run's when its records are replayed on its own wheel)."""
    check_installed(wheel)
    return {"simulator": "antezero", "source": FORK_REPO, "commit": commit, "fork": True,
            "wheel_sha256": sha256_file(wheel)}
