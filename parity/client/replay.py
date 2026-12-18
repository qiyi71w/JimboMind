"""Replays the games of a `jimbomind-parity` run (`smoke` or `fixtures-run`) in the real game, a modded client, and
records the game's state after the start and after every action, with the legal action codes each action was chosen
from, for `jimbomind-parity client-report` to compare with the vanilla game's.

The client is the game with Lovely, Steamodded and BalatroBot, driven through the AnteZero fork's bridge
(`antezero_bridge`, the `bridge/` package of the fork, with its companion mod `mod/` at the same commit): every action
goes through the companion's `az_act`, which performs it as the headless harness does, and every state is the
companion's harness-shaped dump. Nothing the game shows (its seed, its deck order) reaches an agent: the actions are
the recorded ones.

The game runs on its own copy of the user data folder (`--appdata`, set as `APPDATA`, which also holds the mods and the
profile it plays on), so the player's profiles and saves are never read or written; the bridge also blocks the game's
own saving.

A history starting `load <file>` starts from an endgame fixture. Steamodded writes and expects a save format of its own
(card areas, card abilities and run fields the vanilla game does not save), so the client cannot continue the vanilla
fixture itself. It makes its own from the same recipe instead, kept in `fixtures.json` next to the file: the same seed,
deck and stake, Mr. Bones added the same way where the fixture has him, the save the game writes of that run edited by
the same `JM_EDIT` (`parity/src/fixtures.lua`), and that save loaded the way the game continues a saved run, with the
card counters restarted as the harness restarts them. `client-fixture.json` in the game's folder records the SHA-256 of
the client's save text and whether its edits (each path, old and new value) are the vanilla fixture's.

Run on Windows with the bridge installed (Python 3.14):

    python parity/client/replay.py --run RUN --game GAME_DIR --appdata APPDATA_DIR --mod-src MOD_DIR [--only ID ...]

`GAME_DIR` is a copy of the game with Lovely's `version.dll`; `APPDATA_DIR/Balatro/Mods` holds Steamodded (`smods`) and
BalatroBot (`balatrobot`), the bridge installs the companion from `MOD_DIR` there. A game whose `client.jsonl.gz` is
complete is not replayed again; an unfinished one is replayed from its start.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

CLIENT = "client.jsonl.gz"
HISTORY = "history.txt"
CLIENT_FIXTURE = "client-fixture.json"
FIXTURES_LUA = Path(__file__).resolve().parent.parent / "src" / "fixtures.lua"
ATTEMPTS = 3


def fixture_lua(edit_lua: str) -> str:
    """Makes the fixture of `edit_lua` (a `JM_EDIT` spec) from the run as it is and loads it; returns the edited save
    text and the edits."""
    return FIXTURES_LUA.read_text(encoding="utf-8") + f"""
local e = JM_EDIT(JM_SAVE_TEXT(), {edit_lua})
G:delete_run()
G.SETTINGS.paused = false
AZB.rebase()
G.sort_id = 0
G.playing_card = 0
G:start_run({{savetext = STR_UNPACK(e.text)}})
return e
"""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_tree(root: Path) -> str:
    """SHA-256 over a directory tree: each file's relative path (with `/`), a NUL byte and its bytes, in path order
    (as `jimbomind-parity` hashes the game's scripts)."""
    h = hashlib.sha256()
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*") if p.is_file())
    for rel, p in files:
        h.update(rel.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return f"{h.hexdigest()} ({len(files)} files)"


def lovely_version(mods: Path) -> str | None:
    logs = sorted((mods / "lovely" / "log").glob("lovely-*.log"))
    if not logs:
        return None
    first = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()[:1]
    return first[0].split("] ", 1)[-1].strip() if first else None


def bridge_source() -> dict:
    dist = importlib.metadata.distribution("antezero-bridge")
    direct = dist.read_text("direct_url.json")
    return {"version": dist.version, "direct_url": json.loads(direct) if direct else None}


def static_meta(game: Path, mods: Path, mod_src: Path, cfg) -> dict:
    """The client as installed, read without starting the game."""
    return {
        "python": sys.version.split()[0],
        "antezero_bridge": bridge_source(),
        "balatrobot_python": importlib.metadata.version("balatrobot"),
        "game_files": {p.name: sha256_file(p) for p in sorted(game.iterdir()) if p.is_file()},
        "mods": {name: sha256_tree(mods / name) for name in ("smods", "balatrobot") if (mods / name).is_dir()},
        "companion_source": sha256_tree(mod_src),
        "companion_path": str(mod_src),  # recorded, not part of the identity: one directory has many spellings
        "launch": {"gamespeed": cfg.gamespeed, "fps_cap": cfg.fps_cap, "render_on_api": cfg.render_on_api,
                   "headless": cfg.headless, "fast": cfg.fast, "allow_eval": cfg.allow_eval},
    }


def client_meta(env, game: Path, mods: Path, mod_src: Path, cfg) -> dict:
    """The client as it runs: the installed parts, the companion the bridge installed, Lovely and the companion's
    report (`az_info`)."""
    return static_meta(game, mods, mod_src, cfg) | {
        "companion_installed": sha256_tree(mods / "AnteZero"),
        "lovely": lovely_version(mods),
        "az_info": env.client.az_info(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# The parts of `az_info` that identify the client; the rest is the game's live state.
AZ_IDENTITY = ("version", "smods_version", "balatrobot_version", "gamespeed", "fps_cap", "config")


def identity(meta: dict) -> dict:
    """What binds a run's client trails to one client: `client-meta.json` without its time, the companion's path and
    the game's live state. A run is only resumed on the same client."""
    out = {k: v for k, v in meta.items() if k not in ("started", "companion_path", "az_info")}
    out["az_info"] = {k: meta["az_info"].get(k) for k in AZ_IDENTITY}
    return out


def static_identity(meta: dict) -> dict:
    return {k: meta.get(k) for k in ("python", "antezero_bridge", "balatrobot_python", "game_files", "mods",
                                     "companion_source", "launch")}


def complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            last = None
            for line in f:
                last = line
        return last is not None and json.loads(last).get("end") == "complete"
    except (OSError, EOFError, ValueError):
        return False


class Replayer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.env = None

    def ensure(self):
        from antezero_bridge.game_env import GameEnv

        if self.env is not None and self.env.process is not None and self.env.process.alive():
            return
        self.close()
        self.env = GameEnv.launch(self.cfg)

    def eval(self, code: str):
        r = self.env.client.call("az_eval", {"code": code}, timeout=self.env.settle_timeout + 30)
        return json.loads(r["result_json"])

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def load_fixture(self, file: Path, gdir: Path):
        manifest = json.loads((file.parent / "fixtures.json").read_text(encoding="utf-8"))
        fx = next(f for f in manifest["fixtures"] if f["file"] == file.name)
        self.env.reset(fx["seed"], fx["deck"], fx["stake"])
        if fx["mr_bones"]:
            self.env.client.az_inject({"kind": "joker", "key": "j_mr_bones"}, settle_timeout=self.env.settle_timeout)
        made = self.eval(fixture_lua(fx["edit_lua"]))
        self.env.refresh(settle=True)
        rec = {
            "fixture": fx["name"],
            "vanilla_file_sha256": fx["sha256"],
            "client_save_text_sha256": hashlib.sha256(made["text"].encode()).hexdigest(),
            "edits_match": made["edits"] == fx["edits"],
        }
        if not rec["edits_match"]:
            rec["client_edits"] = made["edits"]
        (gdir / CLIENT_FIXTURE).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    def start(self, line: str, gdir: Path) -> str:
        verb, _, rest = line.partition(" ")
        if verb == "start":
            seed, deck, stake = rest.split()
            self.env.reset(seed, deck, int(stake))
        elif verb == "load":
            self.load_fixture(Path(rest), gdir)
        else:
            raise ValueError(f"a history starts with start or load, not {line!r}")
        return self.env.state_json()

    def game(self, gdir: Path) -> dict:
        """Replays one game into its `client.jsonl.gz`; returns the end line."""
        from antezero_bridge.game_env import ActionRejected

        lines = [ln.strip() for ln in (gdir / HISTORY).read_text(encoding="utf-8").splitlines() if ln.strip()]
        out = gdir / CLIENT
        with gzip.open(out, "wt", encoding="utf-8") as f:
            def push(step: int, code: str, raw: str, legal: list[str] | None = None):
                line = {"step": step, "code": code, "state": json.loads(raw)}
                if legal is not None:
                    line["legal"] = legal
                f.write(json.dumps(line) + "\n")
                f.flush()

            t0 = time.monotonic()
            push(0, lines[0], self.start(lines[0], gdir))
            end = {"end": "complete"}
            for i, code in enumerate(lines[1:], 1):
                # The legal codes the action is chosen from, as the vanilla side records them.
                legal = sorted(a.code() for a in self.env.legal_actions())
                try:
                    self.env.step(code)
                except ActionRejected as e:
                    end = {"end": "rejected", "step": i, "code": code, "detail": str(e)}
                    break
                push(i, code, self.env.state_json(), legal)
            end["seconds"] = round(time.monotonic() - t0, 1)
            f.write(json.dumps(end) + "\n")
        return end


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="a run directory of jimbomind-parity smoke or fixtures-run")
    ap.add_argument("--game", type=Path, required=True, help="the game copy with Lovely")
    ap.add_argument("--appdata", type=Path, required=True, help="the user data folder the game runs on (APPDATA)")
    ap.add_argument("--mod-src", type=Path, required=True, help="the companion mod (the fork's mod/)")
    ap.add_argument("--only", nargs="*", default=[], help="game directory names to replay")
    ap.add_argument("--port", type=int, default=12346)
    a = ap.parse_args(argv)

    mods = a.appdata / "Balatro" / "Mods"
    os.environ.update({
        "APPDATA": str(a.appdata),
        "LOVELY_MOD_DIR": str(mods),
        "BALATRO_GAME_DIR": str(a.game),
        "AZB_MOD_SRC": str(a.mod_src),
        "AZB_LOGS": str(a.run / "client-logs"),
        # SDL's HIDAPI and Raw Input joystick drivers keep Steamodded's game from creating its window on some machines
        # (Steamodded issues 404, 536); the replay uses no controller.
        "SDL_JOYSTICK_HIDAPI": "0",
        "SDL_JOYSTICK_RAWINPUT": "0",
    })
    launch = importlib.import_module("antezero_bridge.launch")  # the package's `launch` name is the function
    cfg = launch.LaunchConfig(port=a.port, allow_eval=True)

    meta_path = a.run / "client-meta.json"
    recorded = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    if recorded is not None and static_identity(recorded) != static_identity(static_meta(a.game, mods, a.mod_src, cfg)):
        print(f"{a.run} was replayed on another client; replay into a new run", flush=True)
        return 2
    gdirs = sorted(p for p in (a.run / "games").iterdir() if (p / HISTORY).is_file())
    if a.only:
        gdirs = [p for p in gdirs if p.name in a.only]
    todo = [p for p in gdirs if not complete(p / CLIENT)]
    print(f"{len(gdirs)} games, {len(todo)} to replay", flush=True)
    r = Replayer(cfg)
    checked = False
    try:
        for gdir in todo:
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    r.ensure()
                    if not checked:
                        meta = client_meta(r.env, a.game, mods, a.mod_src, cfg)
                        if recorded is None:
                            meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
                        elif identity(recorded) != identity(meta):
                            print(f"{a.run} was replayed on another client; replay into a new run", flush=True)
                            return 2
                        checked = True
                    end = r.game(gdir)
                    print(f"{gdir.name}: {end}", flush=True)
                    break
                except Exception as e:  # the game or the bridge failed: start the game again
                    print(f"{gdir.name}: attempt {attempt} failed: {e!r}", flush=True)
                    r.close()
                    if attempt == ATTEMPTS:
                        with gzip.open(gdir / CLIENT, "at", encoding="utf-8") as f:
                            f.write(json.dumps({"end": "env_fault", "detail": repr(e)}) + "\n")
    finally:
        r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
