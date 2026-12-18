import gzip
import hashlib
import json
import os
import subprocess
import zipfile

import pytest

from jimbomind import budget, buckets, heldout, judge, panel, skeleton, versions, visible
from jimbomind.harness import agent_seed
from jimbomind.heldout import Refused
from jimbomind.simenv import EvalSettings

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "init.defaultBranch=main"]
LAYER = EvalSettings(reorder_mask=True).action_layer()
# The client report of a fixtures run on the modded client: complete, with the pinned mods.
CLIENT = {"lovely": "Lovely 0.9.0", "az_info": {"smods_version": "1.0.0~BETA-1503a"}, "balatrobot_python": "1.5.2",
          "mods": {"smods": heldout.MOD_PINS["smods_tree"], "balatrobot": heldout.MOD_PINS["balatrobot_tree"]}}
CLIENT_REPORT = {"kind": "fixtures", "games": 4, "replayed": 4, "incomplete": 0, "missing": [], "unplanned": [],
                 "judge_disagreements": 0, "fixtures_failed": 0, "vanilla_problems": [], "client": CLIENT}
TOOL = {"tool": {"exe_sha256": "e" * 64}, "vanilla": {"lua51_sha256": "l" * 64, "scripts_sha256": "s" * 64}}
FIXTURES = ("lose", "win", "mr_bones", "endless_loss")


def fixtures_run(path, report=None, client=None):
    """A passed endgame fixtures run replayed afterwards on the modded client, written in the producers' order: each
    game's history and vanilla trail, the fixtures report, each game's client trail, the client report. `report` and
    `client` change the two reports."""
    path.mkdir(parents=True)
    sha = {f: hashlib.sha256(f.encode()).hexdigest() for f in FIXTURES}
    for f in FIXTURES:
        (path / "games" / f).mkdir(parents=True)
        (path / "games" / f / "history.txt").write_text(f"load {f}.jkr\n")
        for side in ("vanilla", "client"):
            (path / "games" / f / f"{side}.jsonl.gz").write_bytes(gzip.compress(b"{}\n"))
    (path / "fixtures-report.json").write_text(json.dumps({
        "version": "endgame-fixtures-v1", "passed": True, "tool": TOOL,
        "fixtures": [{"file": f"{f}.jkr", "sha256": sha[f]} for f in FIXTURES], **(report or {})}))
    (path / "client-report.json").write_text(json.dumps({
        **CLIENT_REPORT, "per_game": [{"id": f, "client_fixture": {"vanilla_file_sha256": sha[f]}} for f in FIXTURES],
        **(client or {})}))
    order = [*(f"games/{f}/vanilla.jsonl.gz" for f in FIXTURES), "fixtures-report.json",
             *(f"games/{f}/client.jsonl.gz" for f in FIXTURES), "client-report.json"]
    for t, name in enumerate(order):
        os.utime(path / name, (1_000_000 + t, 1_000_000 + t))
    return path


def manual_record(run, **change):
    """The manual playthrough record of fixtures run `run`: its four saves, on its game files, under judge-v1.
    `change` replaces fields."""
    rep = json.loads((run / "fixtures-report.json").read_text())
    return {"format": "manual-fixtures-v1", "saves": {f["file"]: f["sha256"] for f in rep["fixtures"]},
            "vanilla": rep["tool"]["vanilla"], "judge": "judge-v1", **change}


def identity(name, units=0):
    return {"kind": name, "weights_sha256": hashlib.sha256(name.encode()).hexdigest(),
            "code": {"jimbomind_sha256": "f" * 64},
            "inference": {"aids": [name]}, "budget": units, "conversion_factor": budget.CONVERSION}


def dev_run(path, ident, longest=40):
    """A complete standard development-panel run of agent `ident` whose longest game has `longest` actions."""
    dev = panel.load_panel()
    path.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps({"panel": {"name": dev.name, "sha256": dev.sha256},
                                               "action_layer": LAYER,
                                               "eval_settings": EvalSettings().eval_settings(), "agent": ident}))
    with open(path / "records.jsonl", "w") as f:
        for i, o in enumerate(dev.openings):
            f.write(json.dumps({"opening": {"id": o.id}, "n_actions": longest if i == 7 else 10,
                                "action_layer": LAYER, "agent": ident,
                                "action_limit_exceeded": False}) + "\n")
    return path


def sim_run(path, manifest, salt_hex, ident, action_limit, ids=None, tamper=None):
    """A simulator run directory on a batch manifest file; `tamper` edits its first record."""
    m = json.loads(manifest.read_text())
    index = {o["id"]: (i, o) for i, o in enumerate(m["openings"])}
    path.mkdir(parents=True)
    settings = {**EvalSettings().eval_settings(), "action_limit": action_limit}
    (path / "run.json").write_text(json.dumps({
        "panel": {"name": m["panel"], "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "action_layer": LAYER,
        "salt": salt_hex, "agent": ident, "eval_settings": settings}))
    with open(path / "records.jsonl", "w") as f:
        for k, oid in enumerate(ids or [o["id"] for o in m["openings"][:30]]):
            i, o = index.get(oid, (len(index), dict(zip(("deck", "seed"), oid.split("/")))))
            rec = {"opening": {"id": oid, "deck": o["deck"], "seed": o["seed"], "panel": m["panel"], "index": i},
                   "action_layer": LAYER,
                   "agent": ident, "eval_settings": dict(settings), "agent_seed": agent_seed(bytes.fromhex(salt_hex), i)}
            if tamper and k == 0:
                tamper(rec)
            f.write(json.dumps(rec) + "\n")
    return path


class Env:
    """A store with a public repository to publish commitments in, and passing evidence for each agent."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.store = heldout.Store(tmp / "store")
        self.remote, self.repo = tmp / "remote.git", tmp / "public"
        subprocess.run([*GIT, "init", "-q", "--bare", str(self.remote)], check=True)
        subprocess.run([*GIT, "clone", "-q", str(self.remote), str(self.repo)], check=True, capture_output=True)
        self.files = tmp / "evidence"
        self.files.mkdir()
        self.n = self.runs = 0

    def write(self, name, doc):
        p = self.files / name
        p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
        return p

    def new(self, claims=("above-best-public",), agents=None, **kw):
        agents = agents or {heldout.EVALUATED: identity("A1", 64)}
        self.n += 1
        runs = {r: dev_run(self.tmp / f"dev-{self.n}-{r}", ident) for r, ident in agents.items()}
        return heldout.new_batch(self.store, list(claims), runs, **kw)["batch"]

    def git(self, *args):
        return subprocess.run([*GIT, "-C", str(self.repo), *args], check=True, capture_output=True, text=True).stdout

    def publish(self, n, push=True):
        path = heldout.commit_batch(self.store, n)
        rel = f"commitments/batch-{n:03d}.json"
        (self.repo / "commitments").mkdir(exist_ok=True)
        (self.repo / rel).write_bytes(path.read_bytes())
        self.git("add", rel)
        self.git("commit", "-q", "-m", f"commit held-out batch {n}")
        if push:
            self.git("push", "-q", "origin", "HEAD:main")
            self.git("fetch", "-q")
            heldout.record_publication(self.store, n, self.repo, "HEAD", rel)
        return self.git("rev-parse", "HEAD").strip(), rel

    def phase1_inputs(self, n, *, version=None, **override):
        rec = self.store.load(n)
        salt = heldout.status(self.store, n).get("check_salt")
        inputs = {"invariance": [], "roundtrip": []}
        run_version = {"run_version": version} if version is not None else {}
        for role, a in rec["agents"].items():
            ident = a["identity"]
            inputs["invariance"].append(self.write(f"inv-{n}-{role}.json", {
                "format": "invariance-v1", "passed": True, "differences": 0, "uncovered_categories": [],
                "points": 300, "perturbations": 1200, "visible_state": visible.FORMAT, "budget": ident["budget"],
                "agent": ident, "salt": salt, "action_layer": LAYER, **run_version}))
            inputs["roundtrip"].append(self.write(f"rt-{n}-{role}.json", {
                "format": "roundtrip-v1", "passed": True, "differences": 0, "uncovered_categories": [],
                "points": 300, "visible_state": visible.FORMAT, "decoder": skeleton.FORMAT, "agent": ident,
                "salt": salt, "action_layer": LAYER, **run_version}))
        self.runs += 1
        inputs["fixtures_run"] = fixtures_run(self.tmp / f"fixtures-{self.runs}")
        inputs["parity_identity"] = self.write("parity-version.txt", json.dumps(TOOL) + "\nthe vanilla game loads\n")
        inputs["manual_confirmation"] = self.write("manual.json", manual_record(inputs["fixtures_run"]))
        return {**inputs, **override}

    def ready(self, n):
        """Committed, published and phase 1 passed."""
        self.publish(n)
        assert heldout.preflight_phase1(self.store, n, **self.phase1_inputs(n))["passed"]

    def gate(self, n, passed=True, deviations=(), *, version=None):
        rec = self.store.load(n)
        return self.write(f"gate-{n}.json", {"passed": passed, "panel": {"name": rec["panel"],
                                                                        "sha256": rec["manifest_sha256"]},
                                            "agent": rec["agents"][heldout.EVALUATED]["identity"],
                                            "material_deviations": list(deviations), "simulator_version": version})

    def status(self, n, claim="above-best-public"):
        rec = self.store.load(n)
        return heldout.key_status(self.store.register(), rec["agents"][heldout.CLAIMS[claim]]["sha256"], claim)[0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = Env(tmp_path)
    monkeypatch.setattr(heldout, "PUBLIC_REPOSITORY", str(e.remote), raising=False)
    return e


# ---------------------------------------------------------------------------------------------- commitment check

SAMPLE_SALT = bytes(range(32))


def test_known_sample_regenerates_from_its_salt():
    m = heldout.build_manifest(1, SAMPLE_SALT, 2)
    data = heldout.manifest_bytes(m)
    assert hashlib.sha256(data).hexdigest() == "9daae534d49f663eb91a07a8e7121a958b9204294cf33ce69f9e180be7e1f114"
    assert [o["id"] for o in m["openings"][:3]] == ["b_red/MH7A4N8U", "b_blue/HIKQDTRF", "b_yellow/IS89VX8N"]
    assert hashlib.sha256(SAMPLE_SALT).hexdigest() == \
        "630dcd2966c4336691125448bbb25b4ff412a49c732db2c8abc1b8581bd710dd"
    assert heldout.eval_salt(SAMPLE_SALT) == "1bdedd0bc8fd7a77f0f9da0a3f63b21e"


def _sample(tmp_path, per_deck=2):
    manifest = tmp_path / "openings.json"
    manifest.write_bytes(heldout.manifest_bytes(heldout.build_manifest(1, SAMPLE_SALT, per_deck)))
    rec = {"batch": 1, "panel": "heldout-v1-001", "per_deck": per_deck, "claims": ["above-best-public"],
           "salt_sha256": hashlib.sha256(SAMPLE_SALT).hexdigest(),
           "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
           "agents": {"evaluated": {"sha256": heldout.agent_sha256(identity("A1")), "action_limit": 120,
                                    "action_layer": LAYER}}}
    return heldout.commitment_doc(rec), manifest


def _failed(res):
    return [c["check"].rsplit(": ", 1)[-1] for c in res["checks"] if not c["passed"]]


def test_a_revealed_batch_checks_against_its_commitment_and_the_runs_on_it(tmp_path):
    commitment, manifest = _sample(tmp_path)
    run = sim_run(tmp_path / "run", manifest, heldout.eval_salt(SAMPLE_SALT), identity("A1"), 120)
    res = heldout.verify(commitment, SAMPLE_SALT.hex(), manifest.read_bytes(), [run])
    assert res["passed"], res
    assert {c["check"].rsplit(": ", 1)[-1] for c in res["checks"]} >= {
        "salt", "manifest", "regenerated", "openings", "evaluation salt", "agent", "action limit"}


def test_tampered_salt_manifest_or_commitment_does_not_check(tmp_path):
    commitment, manifest = _sample(tmp_path)
    data = manifest.read_bytes()
    other_salt = bytes(32)
    assert _failed(heldout.verify(commitment, other_salt.hex(), data)) == ["salt", "regenerated"]
    assert _failed(heldout.verify(commitment, SAMPLE_SALT.hex(), data.replace(b"MH7A4N8U", b"MH7A4N8V"))) == [
        "manifest", "regenerated"]
    # A manifest swapped in together with its own hash in the commitment: only the salt exposes it.
    m = json.loads(data)
    m["openings"][0] = {**m["openings"][0], "seed": "MH7A4N8V", "id": "b_red/MH7A4N8V"}
    forged = heldout.manifest_bytes(m)
    forged_commitment = {**commitment, "manifest_sha256": hashlib.sha256(forged).hexdigest()}
    assert _failed(heldout.verify(forged_commitment, SAMPLE_SALT.hex(), forged)) == ["regenerated"]
    assert _failed(heldout.verify({**commitment, "per_deck": 3}, SAMPLE_SALT.hex(), data)) == ["regenerated"]


def test_a_run_on_other_openings_salt_agent_or_action_limit_does_not_check(tmp_path):
    commitment, manifest = _sample(tmp_path)
    salt, data = heldout.eval_salt(SAMPLE_SALT), manifest.read_bytes()

    def failed(name, **kw):
        args = {"salt_hex": salt, "ident": identity("A1"), "action_limit": 120, **kw}
        run = sim_run(tmp_path / name, manifest, **args)
        return _failed(heldout.verify(commitment, SAMPLE_SALT.hex(), data, [run]))

    assert failed("foreign", ids=["b_red/MH7A4N8U", "b_red/AAAAAAAA"]) == ["openings"]
    assert failed("salt", salt_hex="00" * 16) == ["evaluation salt"]
    assert failed("agent", ident=identity("A0")) == ["agent"]
    assert failed("limit", action_limit=3000) == ["action limit"]
    assert failed("layer", tamper=lambda r: r.update(action_layer=EvalSettings().action_layer())) == ["records"]
    other = tmp_path / "other.json"
    other.write_bytes(heldout.manifest_bytes(heldout.build_manifest(1, bytes(32), 2)))
    run = sim_run(tmp_path / "other-run", other, salt, identity("A1"), 120)
    assert _failed(heldout.verify(commitment, SAMPLE_SALT.hex(), data, [run])) == ["openings"]


# --------------------------------------------------------------------------------------------------------- batches


def test_batches_are_reserved_unique_and_disjoint_from_the_dev_panel_and_each_other(env):
    a, b = env.new(), env.new()
    seeds = [{o["seed"] for o in json.loads(env.store.manifest_path(n).read_text())["openings"]} for n in (a, b)]
    for n, s in zip((a, b), seeds):
        m = panel.load_panel(env.store.manifest_path(n))
        assert len(m.openings) == len(s) == 15_000 and len(m.subset(1000)) == 15_000
        assert all(buckets.is_reserved(x) for x in s)
    assert not seeds[0] & seeds[1]
    assert not (seeds[0] | seeds[1]) & ({o.seed for o in panel.load_panel().openings} | set(panel.human_pool_seeds()))
    text = heldout.commit_batch(env.store, a).read_text()
    assert env.store.salt(a).hex() not in text and not any(x in text for x in seeds[0])


def test_650_per_deck_needs_approval_and_no_other_size_is_allowed(env):
    with pytest.raises(Refused, match="approval"):
        env.new(per_deck=650)
    with pytest.raises(Refused, match="1000 openings per deck"):
        env.new(per_deck=800)
    n = env.new(per_deck=650, size_approval="developer, 2026-12-14: inference too slow for 1,000")
    assert env.store.load(n)["per_deck"] == 650 and heldout.commitment_doc(env.store.load(n))["openings"] == 9750


def test_action_limit_is_frozen_at_three_times_the_longest_dev_game_on_the_agents_first_batch(env):
    n = env.new()
    assert env.store.load(n)["agents"]["evaluated"]["action_limit"] == 120
    rec2 = heldout.new_batch(env.store, ["above-best-public"],
                             {"evaluated": dev_run(env.tmp / "rerun", identity("A1", 64), longest=500)})
    assert rec2["agents"]["evaluated"]["action_limit"] == 120


def test_a_store_inside_a_git_work_tree_is_refused(env):
    with pytest.raises(Refused, match="Git work tree"):
        heldout.Store(env.repo / "heldout")


# --------------------------------------------------------------------------------------------------------- preflight


def test_phase_one_passes_with_all_evidence_and_is_saved_with_the_batch(env):
    n = env.new()
    env.ready(n)
    rec = env.store.load(n)
    assert [r["passed"] for r in rec["preflight"]["1"]] == [True]
    assert (env.store.batch_dir(n) / "preflight" / rec["preflight"]["1"][0]["file"]).is_file()


def _invariance(env, n, **change):
    doc = json.loads(env.phase1_inputs(n)["invariance"][0].read_text())
    return {"invariance": [env.write("inv-bad.json", {**doc, **change})]}


def _roundtrip(env, n, without=(), **change):
    """The batch's round-trip results, the first agent's with `change` and without the keys `without`."""
    first, *rest = env.phase1_inputs(n)["roundtrip"]
    doc = {k: v for k, v in {**json.loads(first.read_text()), **change}.items() if k not in without}
    return {"roundtrip": [env.write("rt-bad.json", doc), *rest]}


@pytest.mark.parametrize("item, override", [
    ("invariance", lambda env, n: {"invariance": []}),
    ("invariance", lambda env, n: _invariance(env, n, passed=False, differences=2)),
    ("invariance", lambda env, n: _invariance(env, n, points=150, perturbations=600)),
    ("invariance", lambda env, n: _invariance(env, n, action_layer=EvalSettings().action_layer())),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, action_layer=EvalSettings().action_layer())),
    ("invariance", lambda env, n: _invariance(env, n, agent=identity("A0", 64))),
    ("invariance", lambda env, n: _invariance(env, n, budget=0)),
    ("decode_roundtrip", lambda env, n: {"roundtrip": [env.write("rt-bad.json", {
        "format": "roundtrip-v1", "passed": False, "differences": 1, "uncovered_categories": [], "points": 300,
        "visible_state": visible.FORMAT, "agent": identity("A1", 64)})]}),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, without=["decoder"])),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, decoder="skeleton-obsolete")),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, format="roundtrip-v0")),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, passed=False, differences=1)),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, uncovered_categories=["shop"])),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, points=150)),
    ("decode_roundtrip", lambda env, n: _roundtrip(env, n, visible_state="visible-v0")),
    ("endgame_fixtures", lambda env, n: {"parity_identity": env.write("p.txt", json.dumps(
        {"tool": {"exe_sha256": "f" * 64}, "vanilla": {"lua51_sha256": "l" * 64, "scripts_sha256": "s" * 64}}))}),
    ("endgame_fixtures", lambda env, n: {"fixtures_run": fixtures_run(env.tmp / "f-bad", report={"passed": False})}),
    ("endgame_fixtures", lambda env, n: {"manual_confirmation": None}),
    ("endgame_fixtures", lambda env, n: {"manual_confirmation": env.write("manual.md",
                                                                          "four fixtures played by hand\n")}),
])
def test_phase_one_fails_on_any_unmet_item_and_the_batch_cannot_be_consumed(env, item, override):
    n = env.new()
    env.publish(n)
    doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, **override(env, n)))
    assert not doc["passed"] and [i["item"] for i in doc["items"] if not i["passed"]] == [item]
    with pytest.raises(Refused, match="phase 1"):
        heldout.consume(env.store, n)


def test_phase_one_fails_until_the_commitment_is_published_and_pushed(env):
    n = env.new()
    commit, rel = env.publish(n, push=False)
    with pytest.raises(Refused, match="not on a branch of the project's public repository"):
        heldout.record_publication(env.store, n, env.repo, commit, rel)
    doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n))
    assert [i["item"] for i in doc["items"] if not i["passed"]] == ["commitment_published"]
    env.git("push", "-q", "origin", "HEAD:main")
    env.git("fetch", "-q")
    pub = heldout.record_publication(env.store, n, env.repo, commit, rel)
    assert pub["commit"] == commit and pub["committed_at"]
    assert heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n))["passed"]


def test_a_published_file_that_is_not_the_commitment_is_refused(env):
    n = env.new()
    commit, rel = env.publish(n)
    (env.repo / rel).write_text("{}\n")
    env.git("commit", "-q", "-am", "edit")
    env.git("push", "-q", "origin", "HEAD:main")
    env.git("fetch", "-q")
    with pytest.raises(Refused, match="not this batch's commitment"):
        heldout.record_publication(env.store, n, env.repo, "HEAD", rel)
    assert heldout.record_publication(env.store, n, env.repo, commit, rel)["commit"] == commit


def test_every_agent_of_the_batch_needs_its_own_invariance_and_roundtrip(env):
    a1 = identity("A1", 64)
    n = env.new(claims=["above-best-public", "pure-model-above-best-public"],
                agents={"evaluated": a1, "pure_model": identity("N1", 0)})
    env.publish(n)
    inputs = env.phase1_inputs(n)
    only_a1 = [p for p in inputs["invariance"] if json.loads(p.read_text())["agent"] == a1]
    doc = heldout.preflight_phase1(env.store, n, **{**inputs, "invariance": only_a1})
    assert [i["detail"].split(":")[0] for i in doc["items"] if not i["passed"]] == ["pure_model"]


@pytest.fixture
def installed_sim(tmp_path, monkeypatch):
    wheel = tmp_path / "sim.whl"
    package = tmp_path / "antezero_sim"
    package.mkdir()
    installed = package / "__init__.py"
    installed.write_bytes(b"wheel bytes")
    with zipfile.ZipFile(wheel, "w") as z:
        z.write(installed, "antezero_sim/__init__.py")
    monkeypatch.setattr(versions, "installed_package_dir", lambda: package)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    keys = {"source": versions.FORK_REPO, "commit": versions.FORK_COMMIT, "wheel_sha256": digest}
    version = {"simulator": "antezero", "fork": True, **keys}
    monkeypatch.setattr(versions, "ADMITTED_WHEEL_SHA256", digest)
    return wheel, installed, version


def test_phase_two_binds_admission_and_gate_to_the_running_simulator(env, tmp_path, installed_sim, monkeypatch):
    wheel, installed, version = installed_sim
    keys = {k: version[k] for k in ("source", "commit", "wheel_sha256")}
    n = env.new()
    env.publish(n)
    assert heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, version=version))["passed"]
    heldout.consume(env.store, n)

    adm = tmp_path / "admission"
    adm.mkdir()
    (adm / "report.json").write_text(json.dumps({"passed": True}))

    def phase2(*, gate_version=version, **metadata):
        (adm / "meta.json").write_text(json.dumps({"simulator": metadata}))
        return heldout.preflight_phase2(env.store, n, gate=env.gate(n, version=gate_version),
                                       venue="simulator", admission_run=adm, sim_wheel=wheel)

    old_commit = "424b8210e83dfd533b8e994e6530019596acc850"
    bad_metadata = [({**keys, "commit": old_commit}, "commit"),
                    ({k: v for k, v in keys.items() if k != "commit"}, "commit"),
                    ({**keys, "wheel_sha256": "0" * 64}, "wheel_sha256"),
                    ({**keys, "source": "another fork"}, "source")]
    for metadata, field in bad_metadata:
        result = phase2(**metadata)
        failed = [i for i in result["items"] if not i["passed"]]
        assert [i["item"] for i in failed] == ["material_deviation"]
        assert f"admission run's simulator {field}" in failed[0]["detail"]
    for gate_version in (None, {**version, "commit": old_commit}, {**version, "wheel_sha256": "0" * 64}):
        result = phase2(gate_version=gate_version, **keys)
        assert [i["detail"] for i in result["items"] if not i["passed"]] == [
            "the gate was not played on the batch's simulator"]
    installed.write_bytes(b"another simulator")
    result = phase2(**keys)
    assert "cannot verify the installed simulator" in result["items"][-1]["detail"]
    with pytest.raises(Refused, match="phase 2"):
        heldout.record_result(env.store, n, "above-best-public", True, [{"what": "report"}])
    installed.write_bytes(b"wheel bytes")
    assert phase2(**keys)["passed"]
    # A different wheel can carry the default commit label in every report, including the parity tool's.
    monkeypatch.setattr(versions, "ADMITTED_WHEEL_SHA256", "0" * 64)
    assert "not the admitted build" in phase2(**keys)["items"][-1]["detail"]


@pytest.mark.parametrize("check", ["invariance", "roundtrip"])
def test_simulator_venue_needs_phase_one_checks_of_that_version(env, tmp_path, check, installed_sim):
    wheel, _, version = installed_sim
    n = env.new()
    env.publish(n)
    inputs = env.phase1_inputs(n, version=version)
    path = inputs[check][0]
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "run_version": {**version, "wheel_sha256": "0" * 64}}))
    assert heldout.preflight_phase1(env.store, n, **inputs)["passed"]
    heldout.consume(env.store, n)
    adm = tmp_path / "admission"
    adm.mkdir()
    (adm / "report.json").write_text(json.dumps({"passed": True}))
    identity = {k: version[k] for k in ("source", "commit", "wheel_sha256")}
    (adm / "meta.json").write_text(json.dumps({"simulator": identity}))

    def phase2():
        return heldout.preflight_phase2(env.store, n, gate=env.gate(n, version=version),
                                       venue="simulator", admission_run=adm, sim_wheel=wheel)

    failed = [i["detail"] for i in phase2()["items"] if not i["passed"]]
    assert len(failed) == 1 and "evidence is not for the batch's simulator" in failed[0]
    path.write_text(json.dumps(doc))  # A replacement for a passed check is not the evidence that passed phase 1.
    failed = [i["detail"] for i in phase2()["items"] if not i["passed"]]
    assert len(failed) == 1 and "changed phase 1" in failed[0]


def test_phase_two_needs_the_gate_passed_but_vanilla_does_not_need_simulator_admission(env):
    n = env.new()
    env.ready(n)
    heldout.consume(env.store, n)
    gate = env.gate(n, passed=False)
    result = heldout.preflight_phase2(env.store, n, gate=gate, venue="vanilla")
    assert [i["item"] for i in result["items"] if not i["passed"]] == ["gate"]
    gate = env.gate(n, deviations=["D1"])
    result = heldout.preflight_phase2(env.store, n, gate=gate, venue="simulator")
    assert [i["detail"] for i in result["items"] if not i["passed"]] == [
        "1 unresolved material deviations in the gate"]
    assert heldout.preflight_phase2(env.store, n, gate=gate, venue="vanilla")["passed"]


# ------------------------------------------------------------------------------------------------ one-chance keys


def test_an_in_progress_key_only_resumes_its_batch_and_a_void_needs_the_fix_to_take_a_new_one(env):
    first, second = env.new(), env.new()
    env.ready(first)
    env.ready(second)
    assert env.status(first) == heldout.NOT_TRIGGERED
    assert heldout.consume(env.store, first) == {"batch": first, "resumed": False}
    assert env.status(first) == heldout.IN_PROGRESS
    with pytest.raises(Refused, match="in_progress on batch 1 \\(only that batch can be resumed\\)"):
        heldout.consume(env.store, second)
    assert heldout.consume(env.store, first) == {"batch": first, "resumed": True}

    heldout.preflight_phase2(env.store, first, gate=env.gate(first), venue="vanilla")
    with pytest.raises(Refused, match="does not void"):
        heldout.void(env.store, first, "material-deviation", [{"what": "deviation log"}])
    assert heldout.void(env.store, first, "vanilla-gate-failed", [{"what": "gate report"}]) == ["above-best-public"]
    assert env.status(first) == heldout.VOID
    with pytest.raises(Refused, match="cannot be resumed"):
        heldout.consume(env.store, first)
    with pytest.raises(Refused, match="evidence of the fix"):
        heldout.consume(env.store, second)
    heldout.consume(env.store, second, [{"what": "fix", "sha256": "0" * 64}])
    assert env.status(second) == heldout.IN_PROGRESS
    entry = next(iter(env.store.register()["keys"].values()))
    assert [(a["batch"], a["status"]) for a in entry["attempts"]] == [(1, heldout.VOID), (2, heldout.IN_PROGRESS)]


def test_a_valid_result_takes_no_new_batch_unless_its_evaluation_is_voided(env):
    first, second = env.new(claims=["above-best-public", "reach-50"]), env.new(claims=["reach-50"])
    env.ready(first)
    env.ready(second)
    heldout.consume(env.store, first)
    assert heldout.preflight_phase2(env.store, first, gate=env.gate(first), venue="vanilla")["passed"]
    assert heldout.record_result(env.store, first, "above-best-public", True, [{"what": "r"}]) == heldout.PASSED
    with pytest.raises(Refused, match="still in progress"):
        heldout.reveal(env.store, first)
    assert heldout.record_result(env.store, first, "reach-50", False, [{"what": "r"}]) == heldout.NOT_PASSED
    with pytest.raises(Refused, match="reach-50 of agent .* is valid_not_passed on batch 1"):
        heldout.consume(env.store, second, [{"what": "fix"}])
    with pytest.raises(Refused, match="cannot be resumed"):
        heldout.consume(env.store, first)
    doc = heldout.reveal(env.store, first)
    assert doc["salt"] == env.store.salt(first).hex()
    assert heldout.demote(env.store, first) == env.store.manifest_path(first)
    assert [h["state"] for h in env.store.load(first)["history"]] == [
        "generated", "committed", "consumed", "revealed", "demoted"]
    # A difference found after the results voids the whole evaluation; the fix opens a new batch.
    assert heldout.void(env.store, first, "invariance-difference", [{"what": "diff"}]) == [
        "above-best-public", "reach-50"]
    assert env.status(first) == env.status(first, "reach-50") == heldout.VOID
    with pytest.raises(Refused, match="already void"):
        heldout.void(env.store, first, "invariance-difference", [{"what": "diff"}])
    heldout.consume(env.store, second, [{"what": "fix"}])
    assert env.status(second, "reach-50") == heldout.IN_PROGRESS


def test_better_than_previous_records_both_agents_and_needs_the_latest_formally_evaluated_one(env):
    a1, a2 = identity("A1", 64), identity("A2", 64)
    claims = ["better-than-previous"]
    with pytest.raises(Refused, match="there is none yet"):
        env.new(claims=claims, agents={"evaluated": a2, "previous": a1})
    n = env.new()
    env.ready(n)
    heldout.consume(env.store, n)
    heldout.preflight_phase2(env.store, n, gate=env.gate(n), venue="vanilla")
    heldout.record_result(env.store, n, "above-best-public", False, [{"what": "r"}])
    m = env.new(claims=claims, agents={"evaluated": a2, "previous": a1})
    rec = env.store.load(m)
    assert {r: a["sha256"] for r, a in rec["agents"].items()} == {
        "evaluated": heldout.agent_sha256(a2), "previous": heldout.agent_sha256(a1)}
    assert set(heldout.commitment_doc(rec)["agents"]) == {"evaluated", "previous"}
    with pytest.raises(Refused, match="latest agent with a valid formal result"):
        env.new(claims=claims, agents={"evaluated": a2, "previous": identity("A0", 64)})


# ---------------------------------------------------------------------------------------------- review blockers


@pytest.mark.parametrize("tamper", [
    lambda r: r["opening"].update(seed="AAAAAAAA"),
    lambda r: r["opening"].update(index=r["opening"]["index"] + 1),
    lambda r: r.update(agent=identity("A0")),
    lambda r: r["eval_settings"].update(action_limit=3000),
    lambda r: r.update(agent_seed=r["agent_seed"] + 1),
])
def test_a_run_whose_records_disagree_with_the_commitment_does_not_check(tmp_path, tamper):
    commitment, manifest = _sample(tmp_path)
    run = sim_run(tmp_path / "run", manifest, heldout.eval_salt(SAMPLE_SALT), identity("A1"), 120, tamper=tamper)
    assert _failed(heldout.verify(commitment, SAMPLE_SALT.hex(), manifest.read_bytes(), [run])) == ["records"]


def test_reveal_checks_against_the_published_commitment(env):
    n = env.new()
    env.ready(n)
    heldout.consume(env.store, n)
    heldout.void(env.store, n, "vanilla-gate-failed", [{"what": "gate"}])
    p = env.store.commitment_path(n)
    doc = json.loads(p.read_text())
    doc["action_limits"]["evaluated"] = 9000
    p.write_text(json.dumps(doc, indent=1) + "\n")
    with pytest.raises(Refused, match="published"):
        heldout.reveal(env.store, n)
    assert env.store.load(n)["state"] == "consumed" and not (env.store.batch_dir(n) / "reveal.json").exists()


def test_publication_is_recorded_only_on_the_project_repository_and_without_credentials(env, monkeypatch):
    monkeypatch.setattr(heldout, "PUBLIC_REPOSITORY", "https://example.org/owner/JimboMind", raising=False)
    n = env.new()
    commit, rel = env.publish(n, push=False)
    env.git("remote", "add", "mirror", "https://someone:SECRET@example.org/someone/mirror.git")
    env.git("update-ref", "refs/remotes/mirror/main", commit)
    with pytest.raises(Refused) as refused:
        heldout.record_publication(env.store, n, env.repo, commit, rel)
    assert "SECRET" not in str(refused.value)
    env.git("remote", "set-url", "origin", "https://someone:SECRET@example.org/owner/JimboMind.git")
    env.git("update-ref", "refs/remotes/origin/main", commit)
    pub = heldout.record_publication(env.store, n, env.repo, commit, rel)
    assert pub["repository"] == "https://example.org/owner/JimboMind" and pub["commit"] == commit
    assert "SECRET" not in (env.store.batch_dir(n) / "batch.json").read_text()


def test_invariance_and_roundtrip_must_be_run_for_this_batch(env):
    n = env.new()
    env.publish(n)
    inputs = env.phase1_inputs(n)

    def stale(p):
        return env.write(f"stale-{p.name}", {**json.loads(p.read_text()), "salt": "00" * 16})

    doc = heldout.preflight_phase1(env.store, n, **{**inputs, "invariance": [stale(p) for p in inputs["invariance"]],
                                                    "roundtrip": [stale(p) for p in inputs["roundtrip"]]})
    assert [i["item"] for i in doc["items"] if not i["passed"]] == ["invariance", "decode_roundtrip"]


def test_fixture_evidence_must_match_the_judge_and_the_mod_pins(env, monkeypatch):
    n = env.new()
    env.publish(n)

    def failed(**override):
        doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, **override))
        return [i["item"] for i in doc["items"] if not i["passed"]]

    assert failed() == []
    assert failed(fixtures_run=None) == ["endgame_fixtures"]
    for k, change in enumerate([{"incomplete": 1}, {"replayed": 3}, {"kind": "smoke"}, {"judge_disagreements": 1},
                                {"client": {**CLIENT, "lovely": "Lovely 0.10.0"}},
                                {"client": {**CLIENT, "mods": {**CLIENT["mods"],
                                                               "balatrobot": "0" * 64 + " (54 files)"}}}]):
        assert failed(fixtures_run=fixtures_run(env.tmp / f"cr-{k}", client=change)) == ["endgame_fixtures"], change
    monkeypatch.setattr(judge, "JUDGE_VERSION", "judge-v2")
    assert failed() == ["endgame_fixtures"]


def test_the_manual_playthrough_must_confirm_this_runs_saves_game_files_and_judge(env):
    n = env.new()
    env.publish(n)
    run = fixtures_run(env.tmp / "run")
    saves = manual_record(run)["saves"]

    def item(name, record):
        record = env.write(name, record)
        doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, fixtures_run=run,
                                                                         manual_confirmation=record))
        return next(i for i in doc["items"] if i["item"] == "endgame_fixtures")

    ok = item("m-ok.json", manual_record(run, evidence="the playthrough's screenshots"))
    assert ok["passed"] and ok["evidence"][-1]["path"].endswith("m-ok.json")
    for k, other in enumerate([{**saves, "win.jkr": "0" * 64},
                               {f: s for f, s in saves.items() if f != "win.jkr"},
                               {**saves, "win.jkr": saves["lose.jkr"]}]):
        got = item(f"m-save-{k}.json", manual_record(run, saves=other))
        assert not got["passed"] and "play this run's four saves by hand" in got["detail"], other
    for k, change in enumerate([{"judge": "judge-v0"},
                                {"vanilla": {**TOOL["vanilla"], "scripts_sha256": "t" * 64}}]):
        got = item(f"m-{k}.json", manual_record(run, **change))
        assert not got["passed"] and "rerun the fixtures and the manual playthrough" in got["detail"], change
    for k, text in enumerate(["four fixtures played by hand\n",
                              json.dumps(manual_record(run, format="manual-fixtures-v0")), "[]"]):
        got = item(f"m-text-{k}.txt", text)
        assert not got["passed"] and "is not a" in got["detail"] and "manual-fixtures-v1 record" in got["detail"]


def test_a_fixtures_rerun_on_another_parity_tool_keeps_the_manual_playthrough_of_the_same_saves(env):
    n = env.new()
    env.publish(n)
    record = manual_record(fixtures_run(env.tmp / "played"))
    new_tool = {**TOOL, "tool": {"exe_sha256": "f" * 64}}

    def item(run, tool):
        doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(
            n, fixtures_run=run, parity_identity=env.write("p-new.txt", json.dumps(tool)),
            manual_confirmation=env.write("m.json", record)))
        return next(i for i in doc["items"] if i["item"] == "endgame_fixtures")

    stale = item(fixtures_run(env.tmp / "old-tool"), new_tool)
    assert not stale["passed"] and stale["detail"].endswith(
        "rerun the fixtures; the manual playthrough still holds if the rerun yields the same four saves")
    assert item(fixtures_run(env.tmp / "rerun", report={"tool": new_tool}), new_tool)["passed"]


def test_fixture_evidence_must_be_one_run_replayed_on_the_client_after_it(env):
    """A fixtures rerun into the run (another parity tool build) rewrites the vanilla trails and the report, and the
    client replay skips the games it already completed: the earlier replay does not carry over to the rerun."""
    n = env.new()
    env.publish(n)

    def failed(run):
        doc = heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, fixtures_run=run))
        return [i["item"] for i in doc["items"] if not i["passed"]]

    with_notes = fixtures_run(env.tmp / "with-notes")
    (with_notes / "games" / "notes").mkdir()
    assert failed(with_notes) == []
    rerun = fixtures_run(env.tmp / "rerun")
    os.utime(rerun / "fixtures-report.json", (2_000_000, 2_000_000))
    assert failed(rerun) == ["endgame_fixtures"]
    report_only = fixtures_run(env.tmp / "report-only")
    os.utime(report_only / "games" / "win" / "vanilla.jsonl.gz", (2_000_000, 2_000_000))
    os.utime(report_only / "fixtures-report.json", (2_000_000, 2_000_000))
    os.utime(report_only / "client-report.json", (3_000_000, 3_000_000))
    assert failed(report_only) == ["endgame_fixtures"]
    other_files = fixtures_run(env.tmp / "other-files", client={"per_game": [
        {"id": f, "client_fixture": {"vanilla_file_sha256": "0" * 64}} for f in FIXTURES]})
    assert failed(other_files) == ["endgame_fixtures"]


def test_phase_one_cannot_be_rerun_once_the_batch_is_consumed(env):
    n = env.new()
    env.ready(n)
    heldout.consume(env.store, n)
    with pytest.raises(Refused, match="committed"):
        heldout.preflight_phase1(env.store, n, **env.phase1_inputs(n, invariance=[]))


def test_same_network_can_measure_pure_again_without_consuming_another_claim(env):
    from jimbomind import review_bundle

    pure = identity("shared")
    pure["inference"] = {"aids": []}
    claim = "pure-model-above-best-public"
    first = env.new(["above-best-public", claim], {"evaluated": identity("shared", 64), "pure_model": pure})
    env.ready(first)
    heldout.consume(env.store, first)
    assert heldout.preflight_phase2(env.store, first, gate=env.gate(first), venue="vanilla")["passed"]
    for name in ("above-best-public", claim):
        heldout.record_result(env.store, first, name, False, [{"what": "score"}])
    second = env.new(["above-best-public"], {"evaluated": identity("shared", 128), "pure_model": pure})
    env.ready(second)
    heldout.consume(env.store, second)
    assert len(heldout.batch_keys(env.store.load(second))) == 1
    assert env.status(first, claim) == heldout.NOT_PASSED
    heldout.void(env.store, first, "invariance-difference", [{"what": "difference"}])
    history = review_bundle._history(env.store, second, {"claims": {"above-best-public": {"passed": True}}})
    assert set(history) == {str(first), str(second)}
    assert history[str(first)][claim]["timeline"] == [heldout.IN_PROGRESS, heldout.NOT_PASSED, heldout.VOID]
