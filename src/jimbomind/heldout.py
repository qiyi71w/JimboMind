"""Held-out batches, their commitments, the one-chance register and the checks before a batch is consumed.

A held-out batch is a fresh set of openings for one formal evaluation: per deck 1,000 by default (650 with the
developer's approval, given before the commitment), drawn from the reserved bucket by a stream keyed with a secret
salt, disjoint from the development panel, from every earlier batch and from the human-pool seeds. Its life:

    generated -> committed -> consumed -> revealed -> demoted

- generated: the salt, the openings (a panel manifest) and the frozen agents (C4) are fixed; the formal action limit
  of each agent (3 x its longest development-panel game) is frozen with it.
- committed: the public commitment holds the hashes of the salt, of the manifest and of each agent's identity, the
  claims and the action limits. It is published as a commit of the project's public repository, then recorded here.
- consumed: the first real use of its openings. Every (agent, claim) key of the batch is bound to it in the
  one-chance register, after the first preflight phase passed.
- revealed: the salt is published; the commitment is checked against the salt, the manifest and the runs.
- demoted: the batch is a development panel from then on.

Everything lives in a private store directory (C8): the salt and the manifest must not leave it before the reveal.
The store refuses to live inside a Git work tree.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile

from . import budget, judge, panel, records, skeleton, versions, visible
from .harness import agent_seed
from .invariance import RESULT_FORMAT as INVARIANCE_FORMAT
from .roundtrip import RESULT_FORMAT as ROUNDTRIP_FORMAT
from .simenv import EvalSettings

# The project's public repository: a commitment counts as published once it is in a commit there.
PUBLIC_REPOSITORY = "https://github.com/qiyi71w/JimboMind"

GENERATOR = "heldout-v1"
PER_DECK = 1000
REDUCED_PER_DECK = 650          # only with the developer's approval, given before the commitment
ACTION_LIMIT_FACTOR = 3         # formal action limit = 3 x the agent's longest development-panel game

BATCH_FORMAT = "heldout-batch-v1"
COMMITMENT_FORMAT = "heldout-commitment-v1"
REVEAL_FORMAT = "heldout-reveal-v1"
PREFLIGHT_FORMAT = "heldout-preflight-v1"
REGISTER_FORMAT = "one-chance-v1"
AGENTS_FORMAT = "frozen-agents-v1"

GENERATED, COMMITTED, CONSUMED, REVEALED, DEMOTED = "generated", "committed", "consumed", "revealed", "demoted"

# The agents a batch is played by: the one under evaluation, the previous formally evaluated one (a "better than the
# previous version" claim plays both on the batch) and the pure model of the evaluated network (its second claim).
EVALUATED, PREVIOUS, PURE_MODEL = "evaluated", "previous", "pure_model"
# Claim types, and the role of the agent each claim is about.
CLAIMS = {
    "above-best-public": EVALUATED,             # main score: 95% lower bound > 35.3%
    "pure-model-above-best-public": PURE_MODEL,  # pure-model win rate by the same rule, a second claim
    "reach-50": EVALUATED,                      # main score: 95% lower bound >= 50%
    "better-than-previous": EVALUATED,          # paired difference to the previous agent: lower bound > 0
}

# The result of a one-chance key (an agent and a claim type). A key never bound to a batch is not triggered; an
# interrupted evaluation stays in progress until it is resumed on its batch.
NOT_TRIGGERED, IN_PROGRESS, VOID, NOT_PASSED, PASSED = (
    "not_triggered", "in_progress", "void_pending_retest", "valid_not_passed", "passed")
VOID_REASONS = ("vanilla-gate-failed", "invariance-difference", "material-deviation")
VENUES = ("simulator", "vanilla")

# The hidden-information invariance check of a formal evaluation: 20 points per deck, 4 perturbations each.
INVARIANCE_POINTS = 20 * len(panel.DECKS)
INVARIANCE_PERTURBATIONS = 4
# The endgame-fixture evidence holds while the parity tool build and the game files are the ones it was run with (the
# fixtures report's tool identity), the judge is the one it checked and the modded client, which replayed every
# fixture of that same run afterwards, ran the pinned mods. The developer's manual playthrough holds for the four saves
# its record names, played on the game files and under the judge it names: a fixtures rerun on another parity tool
# build that yields the same four saves keeps it, other saves mean playing those by hand. A new judge version means
# rerunning the fixtures and the manual playthrough, then naming that judge here.
FIXTURES_VERSION = "endgame-fixtures-v1"
FIXTURES_JUDGE = "judge-v1"
MANUAL_FORMAT = "manual-fixtures-v1"
# The pinned modded client (Lovely 0.9.0, Steamodded 1.0.0~BETA-1503a, BalatroBot 1.5.2) as its client identity
# records it: versions and the SHA-256 of each installed mod tree.
MOD_PINS = {
    "lovely": "Lovely 0.9.0",
    "smods_version": "1.0.0~BETA-1503a",
    "smods_tree": "6d283c78eb3fbc06fe3c0ca46e4214bcbf4a323ec355758dc6d1748147bc36d3 (165 files)",
    "balatrobot_tree": "f579b5898f149a3481d8a2d2ee1a9c1614d9a59585c627beecb399d658a9d8cb (54 files)",
    "balatrobot_python": "1.5.2",
}


class Refused(Exception):
    """An operation the batch's state, the register or a failed check does not allow."""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def agent_sha256(identity) -> str:
    """The artifact hash of a frozen agent: SHA-256 of its C4 identity (the agent's `identity()["agent"]`, as run.json
    and every record hold it) written as JSON with sorted keys and no spaces."""
    return _sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence(path) -> dict:
    """An evidence pointer: the location and the SHA-256 of a file, or of a directory (over the sorted lines
    "<relative path> <file SHA-256>")."""
    p = Path(path).resolve()
    if p.is_dir():
        lines = "".join(f"{f.relative_to(p).as_posix()} {_file_sha256(f)}\n"
                        for f in sorted(p.rglob("*")) if f.is_file())
        return {"path": str(p), "sha256": _sha256(lines.encode()), "kind": "directory"}
    return {"path": str(p), "sha256": _file_sha256(p)}


def eval_salt(salt: bytes) -> str:
    """The evaluation salt (hex, `jimbomind eval --salt`) of every simulator run on the batch: derived from the batch
    salt, so the agents' random seeds and the play order were fixed by the commitment too."""
    return hmac.new(salt, f"jimbomind/{GENERATOR}/eval".encode(), hashlib.sha256).hexdigest()[:32]


def check_salt(salt: bytes) -> str:
    """The salt (hex, `jimbomind invariance --salt`) of the batch's invariance and decode round-trip checks: derived
    from the batch salt, so a result carrying it was run for this batch, after the batch was generated."""
    return hmac.new(salt, f"jimbomind/{GENERATOR}/checks".encode(), hashlib.sha256).hexdigest()[:32]


def batch_panel_name(number: int) -> str:
    return f"{GENERATOR}-{number:03d}"


def build_manifest(number: int, salt: bytes, per_deck: int) -> dict:
    """The panel manifest of batch `number`: candidate i is `seed_from_digest(HMAC-SHA256(salt,
    "jimbomind/heldout-v1/<number>/<i>"))`, kept as the development panel's are (reserved bucket, no human-pool seed,
    no repeat) and also never a development-panel seed. Disjointness from other batches is checked on generation."""
    label = f"jimbomind/{GENERATOR}/{number}"
    dev = panel.load_panel()
    excluded = set(panel.human_pool_seeds()) | {o.seed for o in dev.openings}
    openings, drawn = panel.draw_openings(
        lambda i: panel.seed_from_digest(hmac.new(salt, f"{label}/{i}".encode(), hashlib.sha256).digest()),
        per_deck, excluded)
    return {
        "panel": batch_panel_name(number),
        "bucket_version": panel.buckets.BUCKET_VERSION,
        "stake": panel.GOLD,
        "decks": list(panel.DECKS),
        "per_deck": per_deck,
        "generator": {"stream": label, "candidates_drawn": drawn,
                      "rule": "candidate i = 8 characters of SEED_CHARS from HMAC-SHA256(batch salt, stream/i) by "
                              "byte rejection; kept if in the reserved bucket, not a human-pool seed, not a seed of "
                              "an excluded panel and not already kept; kept seed k goes to decks[k % 15]"},
        "excluded_seeds": panel.excluded_seeds_entry(),
        "excluded_panels": [{"panel": dev.name, "sha256": dev.sha256}],
        "openings": openings,
    }


def manifest_bytes(manifest) -> bytes:
    return panel.dump_manifest(manifest).encode()


# ---------------------------------------------------------------------------------------------------------- store


def _write(path, data: bytes):
    """Writes through a temporary file and a rename, readable by the owner only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1) + "\n").encode()


class Store:
    """The private store: `batches/<NNN>/` (batch.json, salt, openings.json, commitment.json, reveal.json,
    preflight/), `register.json` (the one-chance register) and `agents.json` (frozen agents and action limits)."""

    batch_format = BATCH_FORMAT

    def __init__(self, root):
        self.root = Path(root).resolve()
        if self.batch_format == BATCH_FORMAT and (self.root / "trial" / "batch.json").exists():
            raise Refused("a rehearsal directory cannot be a production store")
        inside = next((q for q in (self.root, *self.root.parents) if (q / ".git").exists()), None)
        if inside is not None:
            raise Refused(f"the store {self.root} is inside the Git work tree {inside}; held-out openings stay in a "
                          "private location until the reveal")

    def batch_dir(self, n) -> Path:
        return self.root / "batches" / f"{n:03d}"

    def numbers(self) -> list:
        d = self.root / "batches"
        return sorted(int(p.name) for p in d.iterdir() if p.name.isdigit()) if d.is_dir() else []

    def load(self, n) -> dict:
        p = self.batch_dir(n) / "batch.json"
        if not p.is_file():
            raise Refused(f"no batch {n} in {self.root}")
        rec = json.loads(p.read_text())
        if rec["format"] != self.batch_format or rec["batch"] != n:
            raise Refused("wrong batch format or number")
        return rec

    def save(self, rec):
        _write(self.batch_dir(rec["batch"]) / "batch.json", _json_bytes(rec))

    def salt(self, n) -> bytes:
        return bytes.fromhex((self.batch_dir(n) / "salt").read_text().strip())

    def manifest_path(self, n) -> Path:
        return self.batch_dir(n) / "openings.json"

    def commitment_path(self, n) -> Path:
        return self.batch_dir(n) / "commitment.json"

    def register(self) -> dict:
        p = self.root / "register.json"
        return json.loads(p.read_text()) if p.is_file() else {"format": REGISTER_FORMAT, "keys": {}}

    def save_register(self, reg):
        _write(self.root / "register.json", _json_bytes(reg))

    def agents(self) -> dict:
        p = self.root / "agents.json"
        return json.loads(p.read_text()) if p.is_file() else {"format": AGENTS_FORMAT, "agents": {}}

    def save_agents(self, doc):
        _write(self.root / "agents.json", _json_bytes(doc))


def _transition(rec, state, evidence_list, **extra):
    rec["state"] = state
    rec["history"].append({"state": state, "at": _now(), "evidence": evidence_list, **extra})


def _require_state(rec, *states):
    if rec["state"] not in states:
        raise Refused(f"batch {rec['batch']} is {rec['state']}; this needs it {' or '.join(states)}")


# ------------------------------------------------------------------------------------------------ one-chance keys


def _key(agent, claim) -> str:
    return f"{agent}/{claim}"


def batch_keys(rec) -> list:
    """The one-chance keys (agent hash, claim) a batch binds."""
    return [(rec["agents"][CLAIMS[c]]["sha256"], c) for c in rec["claims"]]


def key_status(reg, agent, claim):
    """(result, latest attempt or None) of a one-chance key."""
    entry = reg["keys"].get(_key(agent, claim))
    if not entry or not entry["attempts"]:
        return NOT_TRIGGERED, None
    att = entry["attempts"][-1]
    return att["status"], att


def _attempt_on(reg, agent, claim, n):
    entry = reg["keys"].get(_key(agent, claim))
    return next((a for a in reversed(entry["attempts"]) if a["batch"] == n), None) if entry else None


def _latest_valid_agent(reg):
    """The agent of the latest valid formal result of a main-score claim, or None."""
    latest = None
    for entry in reg["keys"].values():
        if CLAIMS[entry["claim"]] != EVALUATED:
            continue
        for att in entry["attempts"]:
            if att["status"] in (PASSED, NOT_PASSED) and (latest is None or att["history"][-1]["at"] > latest[0]):
                latest = (att["history"][-1]["at"], entry["agent_sha256"])
    return latest[1] if latest else None


# ------------------------------------------------------------------------------------------------------ generation


def read_dev_run(run_dir):
    """(C4 identity, longest game in actions, games over the development action limit) of a complete, standard
    development-panel run of the packaged panel."""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    dev = panel.load_panel()
    if run.get("panel") != {"name": dev.name, "sha256": dev.sha256}:
        raise Refused(f"{run_dir} is not a run of the packaged {dev.name}")
    if run["eval_settings"] != EvalSettings().eval_settings():
        raise Refused(f"{run_dir} is not a standard reading (the game's own softlocks, the development action limit)")
    if run.get("agent") is None:
        raise Refused(f"{run_dir} has no agent identity")
    layer = run.get("action_layer", {})
    if layer not in [EvalSettings(reorder_mask=m).action_layer() for m in (False, True)]:
        raise Refused(f"{run_dir} has no supported action layer")
    if not run["agent"].get("code", {}).get("jimbomind_sha256"):
        raise Refused("the development reading predates implementation fingerprints; rerun it before committing")
    recs = records.read(run_dir).by_id
    missing = {o.id for o in dev.openings} - recs.keys()
    if missing:
        raise Refused(f"{run_dir} has no record for {len(missing)} of the {len(dev.openings)} panel openings")
    if any(r.get("agent") != run["agent"] or r.get("action_layer") != layer for r in recs.values()):
        raise Refused("development records disagree with their agent or action layer")
    return (run["agent"], max(r["n_actions"] for r in recs.values()),
            sum(bool(r["action_limit_exceeded"]) for r in recs.values()))


def new_batch(store: Store, claims, dev_runs: dict, *, per_deck=PER_DECK, size_approval=None) -> dict:
    """Generates the next batch for `claims`, played by the agents of `dev_runs` (role -> complete development-panel
    run of that agent: the evaluated one, plus the previous one for "better-than-previous" and the pure model for the
    pure-model claim). Freezes each agent's formal action limit on its first batch. Returns the batch record."""
    if per_deck == REDUCED_PER_DECK and not (size_approval or "").strip():
        raise Refused(f"{REDUCED_PER_DECK} openings per deck needs the developer's approval before the commitment")
    if per_deck not in (PER_DECK, REDUCED_PER_DECK):
        raise Refused(f"a batch has {PER_DECK} openings per deck, or {REDUCED_PER_DECK} with approval; not {per_deck}")
    claims = list(claims)
    unknown = [c for c in claims if c not in CLAIMS]
    if not claims or unknown or len(set(claims)) != len(claims):
        raise Refused(f"claims must be distinct, of {', '.join(CLAIMS)}; got {claims}")
    roles = {EVALUATED} | {CLAIMS[c] for c in claims} | ({PREVIOUS} if "better-than-previous" in claims else set())
    # Measure the pure model on the same openings even when its claim has already had its one chance.
    if PURE_MODEL in dev_runs:
        roles.add(PURE_MODEL)
    if set(dev_runs) != roles:
        raise Refused(f"these claims need development runs of exactly: {', '.join(sorted(roles))}")

    frozen = store.agents()
    agents, now = {}, _now()
    for role in sorted(roles):
        identity, longest, over = read_dev_run(dev_runs[role])
        h = agent_sha256(identity)
        f = frozen["agents"].get(h)
        if f is None:
            f = {"identity": identity, "action_limit": ACTION_LIMIT_FACTOR * longest, "longest_dev_game": longest,
                 "dev_games_over_limit": over, "dev_run": evidence(dev_runs[role]), "frozen_at": now}
            frozen["agents"][h] = f
        agents[role] = {"sha256": h, "identity": identity, "action_limit": f["action_limit"],
                        "action_layer": _read_json(Path(dev_runs[role]) / "run.json")["action_layer"],
                        "dev_run": evidence(dev_runs[role])}
    if PREVIOUS in agents:
        if agents[PREVIOUS]["sha256"] == agents[EVALUATED]["sha256"]:
            raise Refused("the previous agent is the evaluated agent")
        latest = _latest_valid_agent(store.register())
        if latest != agents[PREVIOUS]["sha256"]:
            raise Refused("the previous agent must be the latest agent with a valid formal result"
                          + (f" ({latest[:12]})" if latest else "; there is none yet"))

    n = (store.numbers() or [0])[-1] + 1
    taken = set()
    for m in store.numbers():
        taken |= {o["seed"] for o in json.loads(store.manifest_path(m).read_text())["openings"]}
    for _ in range(100):
        salt = secrets.token_bytes(32)
        manifest = build_manifest(n, salt, per_deck)
        if not taken & {o["seed"] for o in manifest["openings"]}:
            break
    else:
        raise Refused("could not draw a batch disjoint from the earlier ones")
    data = manifest_bytes(manifest)

    store.save_agents(frozen)
    d = store.batch_dir(n)
    _write(d / "salt", (salt.hex() + "\n").encode())
    _write(store.manifest_path(n), data)
    rec = {"format": BATCH_FORMAT, "batch": n, "panel": manifest["panel"], "per_deck": per_deck,
           "size_approval": size_approval, "claims": claims, "agents": agents,
           "salt_sha256": _sha256(salt), "manifest_sha256": _sha256(data),
           "state": None, "history": [], "publication": None, "venue": None, "preflight": {"1": [], "2": []}}
    _transition(rec, GENERATED, [{"what": "manifest", "sha256": rec["manifest_sha256"]},
                                 {"what": "salt", "sha256": rec["salt_sha256"]}])
    store.save(rec)
    return rec


# ------------------------------------------------------------------------------------------------------ commitment


def commitment_doc(rec) -> dict:
    """The public commitment of a batch: hashes, sizes, claims and frozen action limits; no seed, salt or path."""
    return {"format": COMMITMENT_FORMAT, "batch": rec["batch"], "panel": rec["panel"], "generator": GENERATOR,
            "per_deck": rec["per_deck"], "openings": rec["per_deck"] * len(panel.DECKS), "claims": rec["claims"],
            "salt_sha256": rec["salt_sha256"], "manifest_sha256": rec["manifest_sha256"],
            "agents": {r: a["sha256"] for r, a in sorted(rec["agents"].items())},
            "action_layers": {r: a["action_layer"] for r, a in sorted(rec["agents"].items())},
            "action_limits": {r: a["action_limit"] for r, a in sorted(rec["agents"].items())}}


def commit_batch(store: Store, n) -> Path:
    """Writes the batch's commitment (the content to publish) and moves it to committed."""
    rec = store.load(n)
    _require_state(rec, GENERATED)
    data = _json_bytes(commitment_doc(rec))
    _write(store.commitment_path(n), data)
    _transition(rec, COMMITTED, [{"what": "commitment", "sha256": _sha256(data)}])
    store.save(rec)
    return store.commitment_path(n)


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)


def _repository_id(url: str) -> str:
    """A repository URL compared without credentials, port, case, a trailing slash or ".git"; scp-style
    "user@host:owner/repo" and ssh:// URLs read as https://host/owner/repo. A local path stays a path."""
    url = url.strip()
    scp = re.fullmatch(r"[\w.-]+@([\w.-]+):(?!//)(.+)", url)
    if scp:
        url = f"https://{scp.group(1)}/{scp.group(2)}"
    else:
        parts = urlsplit(url)
        if parts.scheme and parts.hostname:
            url = f"https://{parts.hostname}{parts.path}"
    url = url.rstrip("/")
    return (url[:-4] if url.endswith(".git") else url).lower()


def record_publication(store: Store, n, repo, commit, path) -> dict:
    """Records that the commitment is published: `path` (relative to the repository root) in `commit` of the local
    clone `repo` holds exactly the commitment, and the commit is on a remote-tracking branch of a remote that is the
    project's public repository (`PUBLIC_REPOSITORY`). Remote URLs are compared, never stored or shown."""
    rec = store.load(n)
    _require_state(rec, COMMITTED)
    data = store.commitment_path(n).read_bytes()
    full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if full.returncode:
        raise Refused(f"no commit {commit} in {repo}")
    full = full.stdout.decode().strip()
    shown = _git(repo, "show", f"{full}:{path}")
    if shown.returncode:
        raise Refused(f"{path} is not in commit {full[:12]}")
    if shown.stdout != data:
        raise Refused(f"{path} in commit {full[:12]} is not this batch's commitment")
    public = _repository_id(PUBLIC_REPOSITORY)
    branches = [b.strip() for b in _git(repo, "branch", "-r", "--contains", full).stdout.decode().splitlines()
                if b.strip() and "->" not in b]
    branches = [b for b in branches
                if _repository_id(_git(repo, "remote", "get-url", b.split("/")[0]).stdout.decode()) == public]
    if not branches:
        raise Refused(f"commit {full[:12]} is not on a branch of the project's public repository {PUBLIC_REPOSITORY}:"
                      " push it there and fetch, then record it")
    rec["publication"] = {"repository": PUBLIC_REPOSITORY, "branches": branches, "commit": full, "path": path,
                          "committed_at": _git(repo, "show", "-s", "--format=%cI", full).stdout.decode().strip(),
                          "commitment_sha256": _sha256(data), "recorded_at": _now()}
    store.save(rec)
    return rec["publication"]


# ------------------------------------------------------------------------------------------------------- preflight


class _Unmet(Exception):
    pass


def _need(ok, why):
    if not ok:
        raise _Unmet(why)


def _item(name, fn):
    """One check of a phase: passed with its detail and evidence, or not passed with why. Evidence that cannot be
    read or lacks a field fails the check."""
    try:
        detail, ev = fn()
        return {"item": name, "passed": True, "detail": detail, "evidence": ev}
    except _Unmet as e:
        return {"item": name, "passed": False, "detail": str(e), "evidence": []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return {"item": name, "passed": False, "detail": f"unreadable evidence: {type(e).__name__}: {e}",
                "evidence": []}


def _read_json(path):
    return json.loads(Path(path).read_text())


def _check_budget(rec):
    for role, a in sorted(rec["agents"].items()):
        b = a["identity"].get("budget")
        _need(isinstance(b, (int, float)) and not isinstance(b, bool) and b >= 0,
              f"{role}: the agent declares no per-game budget")
        _need(a["identity"].get("conversion_factor") == budget.CONVERSION,
              f"{role}: the agent's conversion factor is not the frozen {budget.CONVERSION['version']}")
    return ("declared per-game budgets " + ", ".join(f"{r} {a['identity']['budget']}"
                                                     for r, a in sorted(rec["agents"].items()))
            + f"; the harness opens every game with it and refuses usage above it ({budget.CONVERSION['version']})",
            [])


def _check_action_limit(store, rec):
    frozen = store.agents()["agents"]
    for role, a in sorted(rec["agents"].items()):
        f = frozen.get(a["sha256"])
        _need(f is not None and f["action_limit"] == a["action_limit"],
              f"{role}: no frozen action limit {a['action_limit']} for agent {a['sha256'][:12]}")
    return ", ".join(f"{r} {a['action_limit']} actions" for r, a in sorted(rec["agents"].items())), []


def _first_json(text):
    """The JSON object at the start of `text` (`jimbomind-parity version` prints a line after it)."""
    return json.JSONDecoder().raw_decode(text.lstrip())[0]


def _client_mods(client) -> dict:
    return {"lovely": client["lovely"], "smods_version": client["az_info"]["smods_version"],
            "smods_tree": client["mods"]["smods"], "balatrobot_tree": client["mods"]["balatrobot"],
            "balatrobot_python": client["balatrobot_python"]}


def _check_same_run(run, rep, cr):
    """The client report is of this fixtures run: it replayed the same fixture files, and it was written after the
    fixtures report and after every game's client trail, each client trail after its vanilla trail. A rerun of the
    fixtures into the run rewrites the vanilla trails and then the report, while the client replay skips games whose
    client trail is complete, so the earlier replay is refused; a rerun goes into a new run directory."""
    again = "rerun the fixtures into a new run directory and replay that run on the client"
    _need(sorted(f["sha256"] for f in rep["fixtures"])
          == sorted(g["client_fixture"]["vanilla_file_sha256"] for g in cr["per_game"]),
          "the client report replayed other fixture files than the fixtures report ran")
    written = (run / "client-report.json").stat().st_mtime
    _need(written >= (run / "fixtures-report.json").stat().st_mtime,
          f"the client report is older than the fixtures report: {again}")
    # A game is a directory with its history, as the replay and the client report count them.
    games = sorted(p for p in (run / "games").iterdir() if (p / "history.txt").is_file())
    _need(len(games) == 4, f"the run holds {len(games)} games, not the 4 fixtures")
    for g in games:
        vanilla, client = g / "vanilla.jsonl.gz", g / "client.jsonl.gz"
        _need(vanilla.is_file() and client.is_file(), f"{g.name}: no vanilla or no client trail")
        _need(vanilla.stat().st_mtime <= client.stat().st_mtime <= written,
              f"{g.name}: the client trail predates its vanilla trail, or the client report predates the client "
              f"trail: {again}")


def _check_manual(path, rep):
    """The manual playthrough record confirms the saves of this fixtures run, on its game files, under the judge in
    use."""
    try:
        doc = _read_json(path)
    except (OSError, ValueError) as e:
        raise _Unmet(f"the manual playthrough record {path} is not a readable {MANUAL_FORMAT} record: "
                     f"{type(e).__name__}") from e
    _need(isinstance(doc, dict) and doc.get("format") == MANUAL_FORMAT,
          f"the manual playthrough record {path} is not a {MANUAL_FORMAT} record")
    _need(sorted(doc["saves"].values()) == sorted(f["sha256"] for f in rep["fixtures"]),
          "the manual playthrough confirms other saves than this fixtures run played: play this run's four saves by "
          "hand and record them")
    _need(doc["vanilla"] == rep["tool"]["vanilla"],
          "the manual playthrough was on other game files: rerun the fixtures and the manual playthrough")
    _need(doc["judge"] == judge.JUDGE_VERSION,
          f"the manual playthrough checked {doc['judge']}, the judge is now {judge.JUDGE_VERSION}: rerun the fixtures "
          "and the manual playthrough")


def _check_fixtures(fixtures_run, parity_identity, manual_confirmation):
    _need(fixtures_run and parity_identity and manual_confirmation,
          "needs the fixtures run directory, the identity of the parity tool in use and the manual playthrough record")
    run = Path(fixtures_run)
    rep = _read_json(run / "fixtures-report.json")
    _need(rep["version"] == FIXTURES_VERSION and rep["passed"] is True and len(rep["fixtures"]) == 4,
          f"the fixtures report is not a passed {FIXTURES_VERSION} run of the 4 fixtures")
    now = _first_json(Path(parity_identity).read_text())
    built = rep["tool"]
    _need(built["tool"]["exe_sha256"] == now["tool"]["exe_sha256"],
          f"the fixtures were run by parity tool {built['tool']['exe_sha256'][:12]}, the tool in use is "
          f"{now['tool']['exe_sha256'][:12]}: rerun the fixtures; the manual playthrough still holds if the rerun "
          "yields the same four saves")
    _need(built.get("vanilla") is not None and built["vanilla"] == now.get("vanilla"),
          "the fixtures were run on other game files: rerun the fixtures and the manual playthrough")
    _need(judge.JUDGE_VERSION == FIXTURES_JUDGE,
          f"the fixtures checked {FIXTURES_JUDGE}, the judge is now {judge.JUDGE_VERSION}: rerun the fixtures and the "
          "manual playthrough")
    cr = _read_json(run / "client-report.json")
    _need(cr["kind"] == "fixtures" and cr["games"] == cr["replayed"] == 4 and cr["incomplete"] == 0
          and not cr["missing"] and not cr["unplanned"] and not cr["vanilla_problems"]
          and cr["judge_disagreements"] == 0 and cr["fixtures_failed"] == 0,
          "the client report is not a complete replay of the 4 fixtures with agreeing judges")
    _check_same_run(run, rep, cr)
    mods = _client_mods(cr["client"])
    _need(mods == MOD_PINS, f"the fixtures' client ran {mods}, the pins are {MOD_PINS}: rerun the fixtures (the "
                            "replay on the modded client); the manual playthrough is unaffected")
    _check_manual(manual_confirmation, rep)
    return (f"{FIXTURES_VERSION} passed on parity tool {built['tool']['exe_sha256'][:12]}, the same game files, "
            f"{FIXTURES_JUDGE}, and replayed afterwards on the client with the pinned mods; the manual playthrough "
            "confirms the same four saves",
            [evidence(run / "fixtures-report.json"), evidence(run / "client-report.json"), evidence(parity_identity),
             evidence(manual_confirmation)])


def _invariance_problems(doc, identity):
    out = []
    if doc.get("format") != INVARIANCE_FORMAT:
        out.append(f"format {doc.get('format')}")
    if doc["passed"] is not True or doc["differences"] != 0:
        out.append(f"{doc['differences']} differences")
    if doc["uncovered_categories"]:
        out.append(f"no points of {', '.join(doc['uncovered_categories'])}")
    if doc["points"] < INVARIANCE_POINTS or doc["perturbations"] < INVARIANCE_PERTURBATIONS * doc["points"]:
        out.append(f"{doc['points']} points and {doc['perturbations']} perturbations, fewer than "
                   f"{INVARIANCE_POINTS} x {INVARIANCE_PERTURBATIONS}")
    if doc["visible_state"] != visible.FORMAT:
        out.append(f"projection {doc['visible_state']}, now {visible.FORMAT}")
    if doc["budget"] != identity["budget"]:
        out.append(f"run with budget {doc['budget']}, declared {identity['budget']}")
    return out


def _roundtrip_problems(doc, identity):
    out = []
    if doc.get("format") != ROUNDTRIP_FORMAT:
        out.append(f"format {doc.get('format')}")
    if doc["passed"] is not True or doc["differences"] != 0:
        out.append(f"{doc['differences']} differences")
    if doc["uncovered_categories"]:
        out.append(f"no points of {', '.join(doc['uncovered_categories'])}")
    if doc["points"] < INVARIANCE_POINTS:
        out.append(f"{doc['points']} points, fewer than {INVARIANCE_POINTS}")
    if doc["visible_state"] != visible.FORMAT:
        out.append(f"projection {doc['visible_state']}, now {visible.FORMAT}")
    if doc.get("decoder") != skeleton.FORMAT:
        out.append(f"decoder {doc.get('decoder')}, now {skeleton.FORMAT}")
    return out


def _check_per_agent(rec, paths, what, problems, salt):
    """Each agent of the batch needs one result in `paths` for its identity, run with the batch's check salt, without
    problems."""
    docs = [(p, _read_json(p)) for p in paths]
    used = []
    for role, a in sorted(rec["agents"].items()):
        mine = [(p, d) for p, d in docs if agent_sha256(d["agent"]) == a["sha256"]]
        _need(mine, f"{role}: no {what} result for agent {a['sha256'][:12]}")
        found = [(p, problems(d, a["identity"])
                  + ([] if d.get("salt") == salt else ["not run for this batch (salt is not its check salt)"])
                  + ([] if d.get("action_layer") == a["action_layer"] else ["wrong action layer"]))
                 for p, d in mine]
        good = [p for p, probs in found if not probs]
        _need(good, f"{role}: " + "; ".join(f"{p}: {', '.join(probs)}" for p, probs in found))
        used.append(good[0])
    return f"zero differences for {', '.join(sorted(rec['agents']))}", [evidence(p) for p in used]


def _check_published(store, rec):
    pub = rec.get("publication")
    _need(pub, "the commitment has not been published (record the public commit with `heldout publish`)")
    _need(pub["commitment_sha256"] == _file_sha256(store.commitment_path(rec["batch"])),
          "the published commitment is not the batch's commitment file")
    return f"published in {pub['repository']} commit {pub['commit'][:12]} ({pub['committed_at']})", []


def _save_preflight(store, rec, phase, items, extra):
    doc = {"format": PREFLIGHT_FORMAT, "batch": rec["batch"], "panel": rec["panel"], "phase": phase, "at": _now(),
           "passed": all(i["passed"] for i in items), **extra, "items": items}
    runs = rec["preflight"][str(phase)]
    path = store.batch_dir(rec["batch"]) / "preflight" / f"phase{phase}-{len(runs) + 1:03d}.json"
    data = _json_bytes(doc)
    _write(path, data)
    runs.append({"at": doc["at"], "passed": doc["passed"], "file": path.name, "sha256": _sha256(data)})
    store.save(rec)
    return doc


def preflight_phase1(store: Store, n, *, invariance=(), roundtrip=(), fixtures_run=None, parity_identity=None,
                     manual_confirmation=None) -> dict:
    """The venue-independent checks, done before the first real use of the batch's openings (only while it is
    committed): declared budgets enforced, action limits frozen, endgame-fixture evidence present and applicable,
    zero-difference invariance and decode round-trip checks run for this batch by every agent of the batch, and the
    commitment published. Saved with the batch."""
    rec = store.load(n)
    _require_state(rec, COMMITTED)
    salt = check_salt(store.salt(n))
    items = [
        _item("budget", lambda: _check_budget(rec)),
        _item("action_limit", lambda: _check_action_limit(store, rec)),
        _item("endgame_fixtures", lambda: _check_fixtures(fixtures_run, parity_identity, manual_confirmation)),
        _item("invariance", lambda: _check_per_agent(rec, invariance, "hidden-information invariance",
                                                     _invariance_problems, salt)),
        _item("decode_roundtrip", lambda: _check_per_agent(rec, roundtrip, "decode round-trip", _roundtrip_problems,
                                                           salt)),
        _item("commitment_published", lambda: _check_published(store, rec)),
    ]
    return _save_preflight(store, rec, 1, items, {})


def _phase_passed(rec, phase) -> bool:
    runs = rec["preflight"][str(phase)]
    return bool(runs) and runs[-1]["passed"]


def _check_phase1(rec):
    _need(_phase_passed(rec, 1), "phase 1 has not passed")
    return f"passed ({rec['preflight']['1'][-1]['file']})", []


def _check_gate(rec, gate, doc):
    _need(doc["panel"] == {"name": rec["panel"], "sha256": rec["manifest_sha256"]},
          "the gate was not played on this batch's openings")
    _need(agent_sha256(doc["agent"]) == rec["agents"][EVALUATED]["sha256"],
          "the gate was not played by the evaluated agent")
    _need(doc["passed"] is True, "the vanilla gate did not pass: the evaluation is void")
    return "the paired vanilla gate passed", [evidence(gate)]


def _check_phase1_simulator(store, rec, version):
    _need(_phase_passed(rec, 1), "phase 1 has not passed")
    latest = rec["preflight"]["1"][-1]
    path = store.batch_dir(rec["batch"]) / "preflight" / latest["file"]
    data = path.read_bytes()
    _need(_sha256(data) == latest["sha256"], "changed phase 1 report")
    items = {i["item"]: i for i in json.loads(data)["items"]}
    for name in ("invariance", "decode_roundtrip"):
        files = items[name]["evidence"]
        _need(len(files) == len(rec["agents"]), f"phase 1 lacks {name} evidence for the batch's agents")
        for ev in files:
            data = Path(ev["path"]).read_bytes()
            _need(_sha256(data) == ev["sha256"], f"changed phase 1 {name} evidence: {ev['path']}")
            _need(json.loads(data).get("run_version") == version,
                  f"phase 1 {name} evidence is not for the batch's simulator: {ev['path']}")
    return {"path": str(path.resolve()), "sha256": latest["sha256"]}


def _check_deviations(store, rec, venue, gate, admission_run, sim_wheel):
    if venue == "vanilla":
        return "not required: the main score is measured on vanilla", []
    devs = gate["material_deviations"]
    _need(not devs, f"{len(devs)} unresolved material deviations in the gate")
    _need(admission_run and sim_wheel, "needs the admission parity run and the batch's simulator wheel")
    try:
        version = versions.simulator_version(sim_wheel)
    except (BadZipFile, ImportError, RuntimeError) as e:
        raise _Unmet(f"cannot verify the installed simulator: {e}") from e
    _need(version["wheel_sha256"] == versions.ADMITTED_WHEEL_SHA256,
          f"the installed wheel is not the admitted build of {versions.FORK_COMMIT}")
    _need(gate.get("simulator_version") == version, "the gate was not played on the batch's simulator")
    report_path, meta_path = (Path(admission_run) / name for name in ("report.json", "meta.json"))
    rep, meta = _read_json(report_path), _read_json(meta_path)
    admitted = meta["simulator"]
    for field in ("commit", "wheel_sha256", "source"):
        _need(admitted.get(field) == version[field],
              f"the admission run's simulator {field} is {admitted.get(field)!r}, expected {version[field]!r}")
    _need(rep["passed"] is True, "the simulator version's admission parity did not pass")
    phase1 = _check_phase1_simulator(store, rec, version)
    return (f"no material deviation in the gate; admission passed for {version['commit']} "
            f"and wheel {version['wheel_sha256']}", [evidence(report_path), evidence(meta_path), phase1])


def preflight_phase2(store: Store, n, *, gate, venue, admission_run=None, sim_wheel=None) -> dict:
    """Check the paired gate and phase 1 before the full batch. A simulator score needs the running simulator's
    admission, gate and phase 1 check evidence; `sim_wheel` must match the installed simulator. Save the result
    and venue."""
    if venue not in VENUES:
        raise Refused(f"the venue is one of {', '.join(VENUES)}")
    rec = store.load(n)
    _require_state(rec, CONSUMED)
    rec["venue"] = venue
    gate_doc = None

    def check_gate():
        nonlocal gate_doc
        gate_doc = _read_json(gate)
        return _check_gate(rec, gate, gate_doc)

    items = [
        _item("phase_1", lambda: _check_phase1(rec)),
        _item("gate", check_gate),
        _item("material_deviation", lambda: _check_deviations(store, rec, venue, gate_doc, admission_run, sim_wheel)),
    ]
    return _save_preflight(store, rec, 2, items, {"venue": venue})


# ------------------------------------------------------------------------------------------- consumption, results


def consume(store: Store, n, fix_evidence=()) -> dict:
    """The first real use of the batch's openings: binds each (agent, claim) key of the batch to it. Needs phase 1
    passed. A key already in progress or with a valid result elsewhere is refused; a voided key needs evidence of the
    fix. On a consumed batch whose keys are all still in progress this is a resume."""
    rec = store.load(n)
    reg = store.register()
    keys = batch_keys(rec)
    if rec["state"] == CONSUMED:
        if any((_attempt_on(reg, a, c, n) or {}).get("status") != IN_PROGRESS for a, c in keys):
            raise Refused(f"batch {n}'s evaluation already has a result or was voided; it cannot be resumed")
        return {"batch": n, "resumed": True}
    _require_state(rec, COMMITTED)
    if not _phase_passed(rec, 1):
        raise Refused(f"phase 1 of the preflight has not passed for batch {n}")
    problems, voided, bound = [], [], []
    for agent, claim in keys:
        st, att = key_status(reg, agent, claim)
        if st == IN_PROGRESS and att["batch"] == n:
            bound.append((agent, claim))   # bound by a consumption interrupted before the batch was marked
        elif st == VOID:
            voided.append((agent, claim))
        elif st != NOT_TRIGGERED:
            problems.append(f"{claim} of agent {agent[:12]} is {st} on batch {att['batch']}"
                            + (" (only that batch can be resumed)" if st == IN_PROGRESS else ""))
    if problems:
        raise Refused("; ".join(problems))
    if voided and not fix_evidence:
        raise Refused(f"{', '.join(c for _, c in voided)} was voided: a new batch needs the evidence of the fix")
    phase1 = rec["preflight"]["1"][-1]
    now = _now()
    for agent, claim in keys:
        if (agent, claim) in bound:
            continue
        entry = reg["keys"].setdefault(_key(agent, claim), {"agent_sha256": agent, "claim": claim, "attempts": []})
        ev = list(fix_evidence) if (agent, claim) in voided else []
        entry["attempts"].append({"batch": n, "status": IN_PROGRESS,
                                  "history": [{"status": IN_PROGRESS, "at": now, "evidence": ev,
                                               "note": "retest after a fix" if ev else "first consumption"}]})
    store.save_register(reg)
    _transition(rec, CONSUMED, [{"what": "phase 1", "file": phase1["file"], "sha256": phase1["sha256"]}])
    store.save(rec)
    return {"batch": n, "resumed": False}


def _in_progress(reg, rec):
    return [(a, c) for a, c in batch_keys(rec)
            if (_attempt_on(reg, a, c, rec["batch"]) or {}).get("status") == IN_PROGRESS]


def record_result(store: Store, n, claim, passed: bool, evidence_list) -> str:
    """The valid result of one claim on a consumed batch whose phase 2 passed: passed or not passed."""
    rec = store.load(n)
    _require_state(rec, CONSUMED)
    if claim not in rec["claims"]:
        raise Refused(f"batch {n} does not evaluate {claim}")
    if not _phase_passed(rec, 2):
        raise Refused(f"phase 2 of the preflight has not passed for batch {n}: no valid result")
    if not evidence_list:
        raise Refused("a result needs its evidence")
    reg = store.register()
    agent = rec["agents"][CLAIMS[claim]]["sha256"]
    att = _attempt_on(reg, agent, claim, n)
    if not att or att["status"] != IN_PROGRESS:
        raise Refused(f"{claim} is not in progress on batch {n}")
    att["status"] = PASSED if passed else NOT_PASSED
    att["history"].append({"status": att["status"], "at": _now(), "evidence": list(evidence_list)})
    store.save_register(reg)
    return att["status"]


def void(store: Store, n, reason, evidence_list) -> list:
    """Voids the batch's evaluation, every key of the batch, for one of the void reasons, also after its results or
    its reveal: the keys may then take a new batch with the evidence of the fix. With the main score on vanilla, a
    simulator deviation is no reason."""
    if reason not in VOID_REASONS:
        raise Refused(f"the reason is one of {', '.join(VOID_REASONS)}")
    if not evidence_list:
        raise Refused("voiding needs its evidence")
    rec = store.load(n)
    _require_state(rec, CONSUMED, REVEALED, DEMOTED)
    if reason == "material-deviation" and rec.get("venue") == "vanilla":
        raise Refused("the main score is measured on vanilla: a simulator deviation does not void it")
    reg = store.register()
    attempts = [(c, _attempt_on(reg, a, c, n)) for a, c in batch_keys(rec)]
    if any(att["status"] == VOID for _, att in attempts):
        raise Refused(f"batch {n}'s evaluation is already void")
    now = _now()
    for _, att in attempts:
        att["history"].append({"status": VOID, "at": now, "was": att["status"], "reason": reason,
                               "evidence": list(evidence_list)})
        att["status"] = VOID
    store.save_register(reg)
    return [c for c, _ in attempts]


# --------------------------------------------------------------------------------------------- reveal and checking


def _record_matches(rec, index, opening, run) -> bool:
    """Whether a run's record is of the manifest's opening at `index`, by the run's agent under its settings, with
    the agent seed the run's evaluation salt gives that opening."""
    o = rec.get("opening") or {}
    return ((o.get("deck"), o.get("seed"), o.get("index")) == (opening["deck"], opening["seed"], index)
            and rec.get("agent") == run["agent"] and rec.get("eval_settings") == run["eval_settings"]
            and rec.get("action_layer") == run["action_layer"]
            and rec.get("agent_seed") == agent_seed(bytes.fromhex(run["salt"]), index))


def verify(commitment, salt_hex, manifest: bytes, runs=()) -> dict:
    """Checks a revealed batch against its commitment: the salt and the manifest hash to the committed values, the
    manifest is exactly what the salt generates, and each simulator run directory in `runs` played this manifest's
    openings with the derived evaluation salt, by a committed agent under its committed action limit, every record
    agreeing with the manifest and the run."""
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    salt = bytes.fromhex(salt_hex)
    check("salt", _sha256(salt) == commitment["salt_sha256"], "SHA-256 of the revealed salt")
    msha = _sha256(manifest)
    check("manifest", msha == commitment["manifest_sha256"], "SHA-256 of the revealed openings manifest")
    regenerated = manifest_bytes(build_manifest(commitment["batch"], salt, commitment["per_deck"]))
    check("regenerated", regenerated == manifest, "the manifest is the one the salt generates")
    m = json.loads(manifest)
    by_id = {o["id"]: (i, o) for i, o in enumerate(m["openings"])}
    roles = {h: r for r, h in commitment["agents"].items()}
    for run_dir in runs:
        run = _read_json(Path(run_dir) / "run.json")
        recs = records.read(run_dir).by_id
        check(f"{run_dir}: openings",
              run["panel"] == {"name": m["panel"], "sha256": msha} and recs.keys() <= by_id.keys()
              and all(r["opening"]["panel"] == m["panel"] for r in recs.values()),
              f"{len(recs)} records, all of the committed manifest")
        bad = [oid for oid, r in recs.items() if oid in by_id and not _record_matches(r, *by_id[oid], run)]
        check(f"{run_dir}: records", not bad,
              f"each record's opening, agent, settings and agent seed agree with the manifest and the run "
              f"({len(bad)} do not)")
        check(f"{run_dir}: evaluation salt", run["salt"] == eval_salt(salt), "derived from the batch salt")
        role = roles.get(agent_sha256(run["agent"])) if run.get("agent") else None
        check(f"{run_dir}: agent", role is not None, f"a committed agent ({role})")
        if role:
            check(f"{run_dir}: action layer", run["action_layer"] == commitment["action_layers"][role],
                  "the committed action layer")
            check(f"{run_dir}: action limit", run["eval_settings"]["action_limit"] == commitment["action_limits"][role],
                  f"the frozen {commitment['action_limits'][role]}")
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def reveal(store: Store, n, runs=()) -> dict:
    """Once no key of the batch is in progress: checks the commitment (with the given simulator runs on the batch),
    writes the reveal (the salt, to publish with the results) and moves the batch to revealed."""
    rec = store.load(n)
    _require_state(rec, CONSUMED)
    if _in_progress(store.register(), rec):
        raise Refused(f"batch {n}'s evaluation is still in progress: the salt is revealed with the results")
    salt = store.salt(n)
    commitment = store.commitment_path(n).read_bytes()
    if (rec.get("publication") or {}).get("commitment_sha256") != _sha256(commitment):
        raise Refused(f"batch {n}'s commitment file is not the published commitment")
    res = verify(json.loads(commitment), salt.hex(), store.manifest_path(n).read_bytes(), runs)
    if not res["passed"]:
        raise Refused("the commitment does not check: " + "; ".join(
            f"{c['check']} ({c['detail']})" for c in res["checks"] if not c["passed"]))
    d = store.batch_dir(n)
    doc = {"format": REVEAL_FORMAT, "batch": n, "panel": rec["panel"], "salt": salt.hex(),
           "salt_sha256": rec["salt_sha256"], "manifest_sha256": rec["manifest_sha256"],
           "commitment_sha256": _sha256(commitment)}
    _write(d / "reveal.json", _json_bytes(doc))
    _write(d / "verification.json", _json_bytes(res))
    _transition(rec, REVEALED, [evidence(d / "reveal.json"), evidence(d / "verification.json")])
    store.save(rec)
    return doc


def demote(store: Store, n) -> Path:
    """A revealed batch becomes a development panel; its manifest can be played with `jimbomind eval --panel`."""
    rec = store.load(n)
    _require_state(rec, REVEALED)
    _transition(rec, DEMOTED, [evidence(store.manifest_path(n))])
    store.save(rec)
    return store.manifest_path(n)


def status(store: Store, n=None) -> dict:
    """The batches (or batch n, with its private manifest path, evaluation salt and check salt) and the one-chance
    register."""
    reg = store.register()
    keys = [{"agent": e["agent_sha256"], "claim": e["claim"], "result": e["attempts"][-1]["status"],
             "batches": [a["batch"] for a in e["attempts"]]} for e in reg["keys"].values()]
    if n is not None:
        rec = store.load(n)
        salt = store.salt(n)
        return {**rec, "manifest": str(store.manifest_path(n)), "evaluation_salt": eval_salt(salt),
                "check_salt": check_salt(salt),
                "keys": [k for k in keys if (k["agent"], k["claim"]) in batch_keys(rec)]}
    batches = []
    for m in store.numbers():
        rec = store.load(m)
        batches.append({"batch": m, "panel": rec["panel"], "state": rec["state"], "per_deck": rec["per_deck"],
                        "claims": rec["claims"], "agents": {r: a["sha256"] for r, a in rec["agents"].items()},
                        "venue": rec["venue"], "since": rec["history"][-1]["at"]})
    return {"batches": batches, "keys": keys}
