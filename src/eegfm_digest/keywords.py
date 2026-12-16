"""Keyword constants for arXiv retrieval.

Retrieval is one sub-query per brain-recording modality group, each ANDed
with the shared FM term set.  Results are unioned and deduped downstream.

arXiv API behaviour this list is built around (measured Dec 2026):
- Every term carries its own ``all:`` prefix.  ``all:(a OR b)`` grouping
  silently drops matches (Jun 2021: 3 hits vs 11 with per-term prefixes).
- Plain words are stemmed: ``pretrain`` matches pretrained/pretraining,
  ``generalization`` matches generalize.  Wildcards are NOT stemmed and
  combine badly (``generaliz*`` found 3 papers where ``generalization``
  found 42), so no wildcards.
- Hyphenated words are tokenized as phrases: ``"pre-trained"`` must be
  listed explicitly; ``pretrain`` does not cover it.
- A single ~1.4k-char merged query times out server-side at page size 100,
  which is a second reason to split by modality group.
- Ambiguous anchors were dropped after sampling hits: ``two-photon``
  (quantum optics), ``electrophysiology`` (cardiac), ``near-infrared
  spectroscopy`` (astronomy), bare ``intracranial`` (CT/vessel imaging),
  ``neuroimaging`` (structural MRI), bare ``spiking`` (spiking neural nets).
"""

from __future__ import annotations

# Modality group -> anchor terms.  Group keys match the triage
# ``modalities`` enum where a 1:1 mapping exists; "general" catches
# modality-agnostic brain-signal phrasing.
MODALITY_KEYWORDS: dict[str, list[str]] = {
    "eeg": [
        "eeg",
        "electroencephalography",
        "electroencephalogram",
        "electroencephalographic",
        "brainwave",
        '"brain waves"',
    ],
    "meg": ["meg", "magnetoencephalography", "magnetoencephalographic"],
    "ieeg": [
        "ieeg",
        "seeg",
        "ecog",
        "electrocorticography",
        "stereoelectroencephalography",
        '"intracranial recordings"',
        '"intracranial neural"',
        '"intracranial electrodes"',
        '"intracranial electroencephalography"',
    ],
    "spikes": [
        '"neural population"',
        '"neural populations"',
        '"population activity"',
        '"neural activity"',
        "neuropixels",
        '"spike trains"',
        '"spiking activity"',
        '"neural spiking"',
        '"spiking data"',
        '"local field potential"',
        '"local field potentials"',
        "intracortical",
        '"neural recordings"',
        '"neuronal activity"',
        '"neuronal recordings"',
        '"calcium imaging"',
        '"neural population dynamics"',
    ],
    "fmri": [
        "fmri",
        '"functional magnetic resonance"',
        '"functional mri"',
        '"bold signal"',
        '"resting-state functional"',
    ],
    "fnirs": ["fnirs", '"functional near-infrared"'],
    "general": [
        '"brain signals"',
        '"brain signal"',
        '"brain activity"',
        '"brain dynamics"',
        '"neural signals"',
        '"neural data"',
        '"brain decoding"',
        '"neural decoding"',
        '"brain-computer interface"',
        '"brain-computer interfaces"',
        '"brain foundation model"',
        '"neural foundation model"',
    ],
}

# FM / pretraining anchors.  The "strong" set is explicit FM framing; the
# "broad" set is kept for recall (it is what surfaced e.g. multi-dataset
# pretraining papers that never say "foundation model").  LLM triage is
# the precision gate.
FM_KEYWORDS_STRONG: list[str] = [
    '"foundation model"',
    '"foundation models"',
    "pretrain",
    '"pre-trained"',
    '"pre-training"',
    '"self-supervised"',
    '"self supervised"',
    '"masked autoencoder"',
    '"large-scale"',
    "generalist",
    '"scaling law"',
    '"scaling laws"',
]

FM_KEYWORDS_BROAD: list[str] = [
    "transfer",
    "generalization",
    "generalizable",
    '"representation learning"',
    "masked",
    "contrastive",
]

MODALITY_GROUP_LABELS: dict[str, str] = {
    "eeg": "EEG",
    "meg": "MEG",
    "ieeg": "iEEG / ECoG / sEEG",
    "spikes": "Spikes / LFP / calcium imaging",
    "fmri": "fMRI",
    "fnirs": "fNIRS",
    "general": "Modality-agnostic brain-signal phrasing",
}


def _or_terms(terms: list[str]) -> str:
    return "(" + " OR ".join(f"all:{term}" for term in terms) + ")"


def build_group_query(group: str) -> str:
    return f"{_or_terms(MODALITY_KEYWORDS[group])} AND {_or_terms(FM_KEYWORDS_STRONG + FM_KEYWORDS_BROAD)}"


# Ordered (group, query) pairs used by Stage 1 retrieval.
QUERIES: list[tuple[str, str]] = [(group, build_group_query(group)) for group in MODALITY_KEYWORDS]
