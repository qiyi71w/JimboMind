"""Openings and the development panel.

An opening is a (deck, seed) pair at Gold stake; its id is "<deck>/<seed>". The development panel v1 holds 200 openings
per deck, 3,000 in all. Its seeds come from the reserved bucket only, never one of the 30 seeds of AnteZero's
recorded human games, and no seed appears twice in the panel. Seeds are drawn from a fixed hash stream over the
vanilla seed alphabet, so `build_dev_panel()` regenerates the committed manifest exactly.
"""
import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from . import buckets

DECKS = (
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
    "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
)
GOLD = 8
# The characters of the game's generated seeds: digits and capital letters without 0 and O.
SEED_CHARS = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
SEED_LEN = 8
DEV_PANEL = "dev-panel-v1"
DEV_PANEL_PER_DECK = 200
HUMAN_SEEDS_FILE = "human-pool-seeds-4475dad.json"


@dataclass(frozen=True)
class Opening:
    deck: str
    seed: str
    deck_index: int     # position among the panel's openings of this deck (strata are prefixes of it)
    index: int          # position in the panel: the opening's sequence number

    @property
    def id(self) -> str:
        return f"{self.deck}/{self.seed}"


@dataclass(frozen=True)
class Panel:
    name: str
    sha256: str          # of the manifest file's bytes
    openings: tuple

    def subset(self, per_deck=None):
        """The first `per_deck` openings of every deck (all of them for None), in panel order."""
        if per_deck is None:
            return list(self.openings)
        if per_deck < 1:
            raise ValueError("per_deck must be at least 1")
        return [o for o in self.openings if o.deck_index < per_deck]

    def pick(self, ids):
        """The openings with the ids `ids`, in panel order. Raises ValueError for an id the panel does not hold or one
        given twice."""
        wanted = list(ids)
        if len(set(wanted)) != len(wanted):
            raise ValueError("an opening id is given twice")
        found = [o for o in self.openings if o.id in set(wanted)]
        if len(found) != len(wanted):
            unknown = sorted(set(wanted) - {o.id for o in found})
            raise ValueError(f"{len(unknown)} ids are not openings of {self.name}: {unknown[:5]}")
        return found


def data_path(name: str) -> Path:
    return Path(str(resources.files("jimbomind") / "data" / name))


def human_pool_seeds() -> list:
    return json.loads(data_path(HUMAN_SEEDS_FILE).read_text())["seeds"]


def seed_from_digest(digest: bytes):
    """8 vanilla seed characters from a 32-byte digest, by rejection sampling of its bytes (a byte >= 238 is skipped
    so every character is equally likely); None in the negligible case of too few usable bytes."""
    chars = [SEED_CHARS[b % len(SEED_CHARS)] for b in digest if b < 256 - 256 % len(SEED_CHARS)]
    return "".join(chars[:SEED_LEN]) if len(chars) >= SEED_LEN else None


def stream_seed(label: str, i: int):
    """Candidate i of the seed stream `label`: `seed_from_digest(SHA-256(f"{label}/{i}"))`."""
    return seed_from_digest(hashlib.sha256(f"{label}/{i}".encode()).digest())


def draw_openings(candidate, per_deck, excluded):
    """Openings from the candidate seeds `candidate(0), candidate(1), ...`: a candidate is kept if it is in the
    reserved bucket, not in `excluded` and not already kept; kept seed k goes to deck DECKS[k % 15]. Returns the
    openings (manifest entries) and the number of candidates drawn."""
    seen, openings = set(), []
    i = 0
    while len(openings) < per_deck * len(DECKS):
        seed = candidate(i)
        i += 1
        if seed is None or seed in seen or seed in excluded or not buckets.is_reserved(seed):
            continue
        seen.add(seed)
        k = len(openings)
        openings.append({"id": f"{DECKS[k % len(DECKS)]}/{seed}", "deck": DECKS[k % len(DECKS)], "seed": seed,
                         "deck_index": k // len(DECKS)})
    return openings, i


def excluded_seeds_entry():
    """The manifest entry naming the seeds every panel and held-out batch leaves out: the human-pool recordings."""
    return {"file": HUMAN_SEEDS_FILE, "sha256": hashlib.sha256(data_path(HUMAN_SEEDS_FILE).read_bytes()).hexdigest()}


def build_dev_panel():
    """The development panel v1 manifest (a dict): reserved-bucket seeds from the stream "jimbomind/dev-panel-v1",
    skipping the human-pool seeds and repeats; accepted seed k goes to deck DECKS[k % 15]."""
    label = f"jimbomind/{DEV_PANEL}"
    openings, drawn = draw_openings(lambda i: stream_seed(label, i), DEV_PANEL_PER_DECK, set(human_pool_seeds()))
    return {
        "panel": DEV_PANEL,
        "bucket_version": buckets.BUCKET_VERSION,
        "stake": GOLD,
        "decks": list(DECKS),
        "per_deck": DEV_PANEL_PER_DECK,
        "generator": {"stream": label, "candidates_drawn": drawn,
                      "rule": "candidate i = 8 characters of SEED_CHARS from SHA-256(stream/i) by byte rejection; "
                              "kept if in the reserved bucket, not a human-pool seed and not already kept; kept "
                              "seed k goes to decks[k % 15]"},
        "excluded_seeds": excluded_seeds_entry(),
        "openings": openings,
    }


def dump_manifest(manifest) -> str:
    """The manifest as JSON text, one opening per line."""
    head = {k: v for k, v in manifest.items() if k != "openings"}
    lines = json.dumps(head, indent=1)[:-2] + ',\n "openings": [\n'
    lines += ",\n".join("  " + json.dumps(o) for o in manifest["openings"])
    return lines + "\n ]\n}\n"


def load_panel(path=None) -> Panel:
    """A panel manifest: a file path, or the packaged development panel for None."""
    p = Path(path) if path else data_path(f"{DEV_PANEL}.json")
    raw = p.read_bytes()
    m = json.loads(raw)
    if m["stake"] != GOLD:
        raise ValueError(f"{p}: only Gold stake panels are supported, got stake {m['stake']}")
    openings = tuple(Opening(o["deck"], o["seed"], o["deck_index"], i) for i, o in enumerate(m["openings"]))
    return Panel(m["panel"], hashlib.sha256(raw).hexdigest(), openings)
