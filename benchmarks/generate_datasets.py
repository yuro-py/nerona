"""Generate deterministic AIPerf single-turn JSONL workloads for cache benchmarks.

Both workloads contain the same request settings (32 output tokens, greedy
temperature 0, seed 42) so cache modes can be compared fairly.

``repeated_prefix`` is a raw-completion workload whose prompts share one exact
token prefix (``SHARED_PREFIX``) followed by distinct short questions, with each
question sent twice.  The first request seeds the shared prefix, later new
questions reuse that cached prefix as a suffix hit, and repeated questions are
full hits.  ``unrelated_prompts`` is a chat workload with twelve distinct topics
to measure cache miss overhead and prevent reuse.
"""
from __future__ import annotations

import json
from pathlib import Path

OUTPUT_TOKENS = 32
COMMON_EXTRA = {"temperature": 0, "seed": 42}


def _record(prompt: str) -> dict:
    return {
        "text": prompt,
        "output_length": OUTPUT_TOKENS,
        "extra": dict(COMMON_EXTRA),
    }


SHARED_PREFIX = (
    "Here is a shared reference passage that every request begins with. "
    "The northern observatory sits on a granite ridge above a quiet valley. "
    "Each evening its mirrors turn toward the horizon while technicians record "
    "atmospheric clarity, wind speed, and instrument temperature in a leather "
    "ledger. Visitors are warned that the catwalk becomes slippery after sunset "
    "and that the generator must never be left unattended. The archive beneath "
    "the dome contains decades of handwritten measurements, folded star charts, "
    "and calibration notes gathered by a small team of patient engineers who "
    "believed careful observation mattered more than quick conclusions. When a "
    "question follows this passage, answer it directly and briefly using only "
    "the information you can infer from the text. "
)

REPEATED_SUFFIXES = [
    "Case 1: Describe the observatory's location in one sentence.",
    "Case 2: What measurements do technicians record each evening?",
    "Case 3: Why must the generator never be left unattended?",
    "Case 4: What kinds of documents are stored in the archive?",
    "Case 5: What warning is given to visitors about the catwalk?",
    "Case 6: What did the small team of engineers value most?",
]

UNRELATED_PROMPTS = [
    (
        "A harbor engineer is comparing daily tide gauge readings with local "
        "weather records. Explain how the gauge measures changing sea level, "
        "why atmospheric pressure and wind can shift the observed height, and "
        "how the engineer would separate a long-term trend from short storm "
        "surges using only a table of hourly observations."
    ),
    (
        "A woodworking student is learning to sharpen a bench chisel on a flat "
        "water stone. Describe how to establish a consistent bevel angle, how "
        "to raise a burr along the cutting edge, and how to verify that the "
        "edge is straight before polishing it on a leather strop."
    ),
    (
        "During a winter expedition, a radio operator notices that a battery "
        "pack loses capacity much faster than its label predicts. Discuss how "
        "cold temperatures affect electrochemical reactions inside the cells "
        "and suggest three practical ways the team could keep essential "
        "instruments running overnight."
    ),
    (
        "A city planner wants to convert an abandoned rail corridor into a "
        "walking path lined with native shrubs. Outline the steps for surveying "
        "the right of way, assessing drainage and soil contamination, and "
        "choosing a planting schedule that will survive both summer heat and "
        "occasional flooding."
    ),
    (
        "A librarian is designing a catalog for a collection of nineteenth "
        "century maps. Explain how to record titles, dates, publishers, scale, "
        "and physical condition consistently, and why cross-referencing place "
        "names that changed over time helps researchers find the items they "
        "need."
    ),
    (
        "An astronomy club is preparing a public viewing night with three "
        "telescopes aimed at the Moon, a bright planet, and a distant star "
        "cluster. Describe how to set up the instruments before sunset, how to "
        "explain magnification to beginners, and how to keep lines moving "
        "safely in the dark."
    ),
    (
        "A beekeeper notices fewer foraging bees in a hillside orchard after a "
        "cool, rainy spring. Compare possible explanations involving weather, "
        "pesticide exposure, food availability, and hive health, and describe "
        "what simple observations over the next month would help distinguish "
        "among them."
    ),
    (
        "A software team is migrating a small archive service from a single "
        "server to several replicas. Explain why immutable timestamped backups "
        "are important during the transition, how checksums detect corrupted "
        "files, and what tests should confirm that clients still receive the "
        "same responses they did before."
    ),
    (
        "A sailmaker is repairing a torn mainsail before a weekend regatta. "
        "Describe how to inspect the cloth around the tear, choose a patch "
        "shape that spreads tension evenly, align the threads of the patch "
        "with the original weave, and sew a seam that will not pucker when the "
        "sail is raised."
    ),
    (
        "A museum conservator is preparing an exhibit of eighteenth-century "
        "scientific instruments. Discuss how temperature, humidity, and light "
        "affect brass and glass components, why gloves are worn when handling "
        "metal fittings, and how display cases can be monitored without "
        "disturbing the objects."
    ),
    (
        "A secondary school teacher wants students to measure the speed of "
        "sound using two microphones and a classroom computer. Explain how to "
        "space the microphones, how to detect the arrival time of a sharp "
        "clap, and how repeating each trial can reduce the effect of random "
        "errors."
    ),
    (
        "A mountain refuge manager is planning a new footbridge across a rocky "
        "stream. Explain what information about flood levels, span length, and "
        "expected foot traffic is needed before choosing materials, and why "
        "building the bridge slightly above the highest recorded debris line "
        "matters."
    ),
]


# End the shared passage with ':' and begin extensions with a leading space so
# tokenization is prefix-stable for Qwen3.5, LFM2.5, and Huihui-MoE tokenizers.
SHARED_BASE = SHARED_PREFIX.rstrip().removesuffix(".") + ":"


def repeated_prefix_prompts() -> list[str]:
    """Return 12 prompts: prefix seed, five repeated extensions, one more."""
    prompts = [SHARED_BASE]
    for suffix in REPEATED_SUFFIXES[:-1]:
        extended = SHARED_BASE + " " + suffix
        prompts.append(extended)
        prompts.append(extended)
    prompts.append(SHARED_BASE + " " + REPEATED_SUFFIXES[-1])
    return prompts


def build_repeated_prefix() -> list[dict]:
    return [_record(prompt) for prompt in repeated_prefix_prompts()]


def build_unrelated() -> list[dict]:
    return [_record(prompt) for prompt in UNRELATED_PROMPTS]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    root = Path(__file__).resolve().parent
    write_jsonl(root / "datasets" / "repeated_prefix.jsonl", build_repeated_prefix())
    write_jsonl(root / "datasets" / "unrelated_prompts.jsonl", build_unrelated())
    print("wrote benchmarks/datasets/repeated_prefix.jsonl and unrelated_prompts.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
