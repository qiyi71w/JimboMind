"""Builds the package of the local service for the platform this runs on, see docs/service.md. Run it with a standalone CPython 3.12.

  build.py ROOT --prepare [--crt DIR]   once: the interpreter to ship, into ROOT/build/runtime
  build.py ROOT RUN                     the package, into ROOT/runs/RUN/<name>/<platform>

ROOT/build has the weights and `site`, the packages to ship, besides. The sources are those of one commit: a clean checkout, or
what `git archive` made of it.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

TREE = Path(__file__).resolve().parents[1]
WIN = sys.platform == "win32"
NAME = "jimbomind-v2-pilot1"
WEIGHTS = "jimbomind-v2.pt"
SHA256 = "8b8206f8f4bdb519d3b7ea89da57dcb5052801a17a9a26edb33d6b521e11c5f3"
MODULES = ("__init__", "own/__init__", "own/net", "own/pages", "own/public_counts", "own/thought", "own/value", "own/visible_live")
ENTRY = ["runtime/python.exe" if WIN else "runtime/bin/python3.12", "-I", "-B", "-S", "service.py"]
ASK = """import sys; sys.path[:0] = sys.argv[1:]
import json, jimbomind_native as J, numpy, torch
from jimbomind.own import pages, service
print(json.dumps(dict(engine=J.DIGEST, inputs=J.INPUTS, torch=torch.__version__, numpy=numpy.__version__, stakes=list(pages.STAKES), protocol=service.PROTOCOL)))"""


def source():
    """The commit the sources are of."""
    commit = (TREE / "package/SOURCE").read_text().strip()
    if not commit.startswith("$"):
        return commit

    def git(*args):
        return subprocess.check_output(["git", "-C", str(TREE), *args], text=True).strip()

    if git("status", "--porcelain"):
        raise SystemExit("there are changes that are not committed")
    return git("rev-parse", "HEAD")


def prepare(path, crt):
    base = Path(sys.base_prefix)
    path.mkdir(parents=True)
    if WIN:
        for name in ("python.exe", "python3.dll", "python312.dll", "LICENSE.txt"):
            shutil.copy2(base / name, path)
        shutil.copytree(base / "DLLs", path / "DLLs")
        for dll in crt.glob("*.dll"):
            shutil.copy2(dll, path)
        if not (path / "msvcp140.dll").exists():
            raise SystemExit("--crt has no msvcp140.dll")
        lib = Path("Lib")
    else:
        (path / "bin").mkdir()
        shutil.copy2(base / "bin/python3.12", path / "bin")
        lib = Path("lib/python3.12")
    shutil.copytree(base / lib, path / lib, ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc"))


def build(root, run):
    commit, made = source(), root / "build"
    with (made / WEIGHTS).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise SystemExit("these are not the released weights")
    kind = "windows-x64" if WIN else "linux-x64"
    out = root / "runs" / run / NAME / kind
    out.mkdir(parents=True)
    env = dict(os.environ, CARGO_TARGET_DIR=str(made / "target"), PYO3_PYTHON=sys.executable)
    if not WIN:
        env["PYO3_BUILD_EXTENSION_MODULE"] = "1"
    subprocess.run(["cargo", "build", "--locked", "--release", "--manifest-path", str(TREE / "native/Cargo.toml")], env=env, check=True)
    extension = "jimbomind_native.pyd" if WIN else "jimbomind_native.so"
    shutil.copy2(made / "target/release" / ("jimbomind_native.dll" if WIN else "libjimbomind_native.so"), out / extension)
    shutil.copytree(made / "runtime", out / "runtime")
    shutil.copytree(made / "site", out / "site", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "bin", "Scripts"))
    if not WIN:
        # torch looks for it as it is imported.
        helper = Path("site/torch/bin/torch_shm_manager")
        (out / helper).parent.mkdir()
        shutil.copy2(made / helper, out / helper)
    shutil.copy2(made / WEIGHTS, out)
    shutil.copy2(TREE / "LICENSE", out)
    for module in MODULES:
        file = Path("jimbomind", module + ".py")
        (out / file).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(TREE / "src" / file, out / file)
    shutil.copy2(TREE / "src/jimbomind/own/service.py", out)
    # Of what the package itself loads.
    told = json.loads(subprocess.check_output([str(out / ENTRY[0]), *ENTRY[1:-1], "-c", ASK, str(out), str(out / "site"), str(TREE / "src")], text=True))
    manifest = dict(package=NAME, protocol=told["protocol"], platform=kind, entry=ENTRY, python=platform.python_version(), extension=extension,
                    engine=told["engine"], inputs=told["inputs"], weights=WEIGHTS, sha256=SHA256, device="cpu", torch=told["torch"],
                    numpy=told["numpy"], threads=4, scope="standard rules, through ante 8", stakes=told["stakes"], source=commit)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(out, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("run", nargs="?")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--crt", type=Path, help="on Windows, the Microsoft.VC145.CRT directory of the Visual Studio redistributables")
    args = p.parse_args()
    if args.prepare:
        prepare(args.root.resolve() / "build/runtime", args.crt)
    elif args.run:
        build(args.root.resolve(), args.run)
    else:
        p.error("either RUN or --prepare")
