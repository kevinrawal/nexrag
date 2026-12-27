"""Generated public transit passages and a deterministic, download-free text encoder."""

import re
import zlib
from hashlib import blake2b

import numpy as np

DIM = 384
SEED = 133
REGIONS = (48, 22, 12, 8, 5, 3, 1, 1)
TIE_TEXT = (
    "Emergency timetable notice. Snow disruption suspends the hill tram. "
    "Replacement shuttles board under the clock at the eastern terminal."
)
REPLACEMENT = "Xylophone exhibition: oversized instruments enter through the museum's atrium."
TOPICS = (
    ("bicycle storage", "folding bikes", "cycle racks", "use the racks behind the rear door"),
    (
        "wheelchair lift",
        "step-free boarding",
        "access ramps",
        "request lift assistance before departure",
    ),
    (
        "airport transfer",
        "terminal shuttle",
        "airport connection",
        "meet the shuttle outside arrivals",
    ),
    ("fare refund", "ticket reimbursement", "overpayment", "submit the original payment receipt"),
    ("ferry cancellation", "suspended sailings", "rough seas", "check the next vessel at the pier"),
    ("night bus", "overnight coach", "late service", "board at the illuminated street stop"),
    ("school pass", "student tickets", "pupil travel", "show a valid student card at inspection"),
    ("luggage policy", "baggage allowance", "oversized bags", "stow heavy cases in the lower hold"),
    ("signal failure", "track disruption", "failed signals", "hold trains before the junction"),
    ("holiday timetable", "festive schedule", "holiday hours", "check the dated service calendar"),
    (
        "lost property",
        "missing items",
        "reclaimed belongings",
        "contact the depot after the final trip",
    ),
    (
        "platform change",
        "reassigned track",
        "departure board",
        "follow the signs over the footbridge",
    ),
    ("pet carriage", "dogs on board", "animal travel", "keep pets in carriers away from aisles"),
    (
        "seat reservation",
        "reserved seats",
        "advance booking",
        "match your carriage with the printed ticket",
    ),
    ("payment outage", "card reader failure", "offline payments", "issue temporary paper tickets"),
    (
        "rail maintenance",
        "engineering works",
        "track repairs",
        "use replacement buses at the station",
    ),
)
FORMATS = (
    "Passenger handbook for {place}. {label}: {action}. More information is available at the help desk.",
    "Release notes, {place}. Updated guidance for {label}. To use this revision, {action}. Supersedes edition {edition}.",
    "Operations runbook for {place}. Trigger: reports of {label}. Response: {action}. Escalate if disruption continues.",
    "Service notice for {place}. Staff handling {label} should {action}. Published for the current service window.",
    "Travel policy. At {place}, {action} for {label}. Keep this notice with your confirmation.",
)
PLACES = (
    "Alder Wharf",
    "Juniper Central",
    "Beacon Gate",
    "Cedar Square",
    "Willow Crossing",
    "Harbor East",
    "Orchard Hill",
    "Maple Junction",
    "Pine Terminal",
    "Elm Park",
    "Birch Depot",
    "Ash Ferry",
    "Spruce Quay",
    "Linden Exchange",
    "Poplar Pier",
    "Holly Street",
)
TOKEN = re.compile(r"[a-z0-9]+")


def fixture(size):
    """Return sorted region ranges and public texts with exact duplicate bursts."""
    rng = np.random.default_rng(SEED)
    counts = np.asarray(REGIONS) * size // sum(REGIONS)
    bounds = np.r_[0, np.cumsum(counts)]
    topics = rng.integers(len(TOPICS), size=size)
    labels = rng.integers(3, size=size)
    templates = rng.integers(len(FORMATS), size=size)
    places = rng.integers(len(PLACES), size=size)
    editions = rng.integers(1, 61, size=size)
    texts = [
        FORMATS[template].format(
            place=PLACES[place],
            label=TOPICS[topic][label],
            action=TOPICS[topic][3],
            edition=edition,
        )
        for topic, label, template, place, edition in zip(
            topics, labels, templates, places, editions, strict=True
        )
    ]
    for offset in bounds[:-1]:
        texts[offset : offset + 24] = [TIE_TEXT] * 24
    return bounds, texts


def encode(text):
    """Hash normalized word unigrams and adjacent bigrams into signed float32 bins."""
    words = TOKEN.findall(text.lower())
    vector = np.zeros(DIM, dtype=np.float32)
    bigrams = (f"{a} {b}" for a, b in zip(words[:-1], words[1:], strict=True))
    for features, weight in ((words, 1.0), (bigrams, 0.65)):
        for feature in features:
            hashed = zlib.crc32(feature.encode("utf-8"))
            vector[hashed % DIM] += weight if hashed >> 31 else -weight
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm
    return vector


def queries():
    for label, alias, alternate, action in TOPICS:
        yield f"{label} {action}", (label, alias)
        yield f"{alias} information about {alternate}", (alias, alternate)
        yield f"{alternate} help and {label} at the terminal", (alternate, label)


def duplicate_groups(vectors):
    """Map exact binary vector duplicates to all of their occurrence IDs."""
    by_digest = {}
    for key, vector in enumerate(vectors):
        digest = blake2b(vector, digest_size=16).digest()
        by_digest.setdefault(digest, []).append(key)
    groups = {}
    for candidates in by_digest.values():
        if len(candidates) < 2:
            continue
        by_vector = {}
        for key in candidates:
            by_vector.setdefault(vectors[key].tobytes(), []).append(key)
        groups.update(
            (key, group) for group in by_vector.values() if len(group) > 1 for key in group
        )
    return groups
