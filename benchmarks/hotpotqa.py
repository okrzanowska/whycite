"""Build attribution test cases with known answers from HotpotQA.

HotpotQA (Yang et al., EMNLP 2018, arXiv:1809.09600) gives every question ten Wikipedia
paragraphs: two that contain the answer and eight similar "distractors". The sentences
needed to answer are marked as supporting facts. HotpotQA has no answers written as
sentences and no made-up sentences, so this module builds them:

- **supported**: a supporting fact, copied from its paragraph. Its true source is known.
- **fabricated**: a supporting fact whose subject is swapped for a similar entity from
  the same question's distractor paragraphs (one politician for another), or whose year
  is shifted. It sounds plausible, but no source states it.
- **outside**: a true sentence from a distractor paragraph of the same question that is
  not among the sources. It is on topic and real, but not in the context, like an answer
  from the model's own knowledge.

The dataset is CC BY-SA 4.0. The first rows of its validation split (distractor
setting) are downloaded on first use from the Hugging Face copy published by the
HotpotQA authors (https://huggingface.co/datasets/hotpotqa/hotpot_qa; the original
CMU download host no longer exists) and are not stored in this repository.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from whycite.segmentation import split_sentences

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
    "&config=distractor&split=validation&offset={offset}&length={length}"
)
ROWS = 1000  # enough examples to build 50 cases; the API returns at most 100 rows per call
SHA256 = "6022e299b074030e3ffbb4da9e8d386142f4aedb0326406a28a29e57930da49c"  # of the saved rows
DATA_DIR = Path(__file__).resolve().parent / ".data"

Kind = Literal["supported", "fabricated", "outside"]
PRONOUNS = frozenset({"he", "she", "it", "they", "his", "her", "its", "their", "this", "these"})


@dataclass(frozen=True)
class AnswerSentence:
    """One sentence of a test answer, with what we know about it.

    Attributes:
        text: The sentence.
        kind: ``"supported"``, ``"fabricated"`` or ``"outside"``.
        source: Index of the source that states the sentence, for supported sentences.
        starts_with_pronoun: True if the sentence starts with a pronoun such as "It",
            which a judge cannot resolve when it sees the sentence alone.
    """

    text: str
    kind: Kind
    source: int | None = None
    starts_with_pronoun: bool = False


@dataclass(frozen=True)
class Case:
    """One benchmark question: sources, an answer, and the truth about each sentence."""

    id: str
    question: str
    sources: list[str]
    sentences: list[AnswerSentence]

    @property
    def answer(self) -> str:
        """The answer text: all sentences joined by spaces."""
        return " ".join(s.text for s in self.sentences)


def _to_original_format(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a Hugging Face row to the format of the original HotpotQA JSON files."""
    facts, context = row["supporting_facts"], row["context"]
    return {
        "_id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "supporting_facts": [list(f) for f in zip(facts["title"], facts["sent_id"], strict=True)],
        "context": [list(c) for c in zip(context["title"], context["sentences"], strict=True)],
    }


def download(path: Path | None = None, rows: int = ROWS) -> Path:
    """Download the first `rows` validation examples once, save them and verify them.

    The saved file's SHA-256 is checked against `SHA256`, so every run of the benchmark
    uses exactly the same data.
    """
    path = path or DATA_DIR / f"hotpot_qa_distractor_validation_{rows}.json"
    if not path.exists():
        examples = []
        for offset in range(0, rows, 100):
            url = ROWS_URL.format(offset=offset, length=min(100, rows - offset))
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https URL
                page = json.load(response)
            examples += [_to_original_format(r["row"]) for r in page["rows"]]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(examples, ensure_ascii=False), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if SHA256 is not None and digest != SHA256:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {SHA256}; delete it and retry")
    return path


def load(path: Path | None = None) -> list[dict[str, Any]]:
    """Return the HotpotQA examples, downloading them if needed."""
    data: list[dict[str, Any]] = json.loads(download(path).read_text(encoding="utf-8"))
    return data


_TEMPLATE_JUNK = re.compile(r"\{'\d+':.*?\}")  # leftovers of Wikipedia templates


def _clean(sentence: str) -> str:
    return " ".join(_TEMPLATE_JUNK.sub("", html.unescape(sentence)).split())


def _usable(sentence: str) -> bool:
    """False for sentences with markup leftovers the cleaning could not remove."""
    return "{'" not in sentence and "&" + "amp;" not in sentence


def _entity(title: str) -> str:
    """The entity name of a paragraph title, without a disambiguation like "(film)"."""
    return re.sub(r"\s*\(.*?\)$", "", title)


def _is_single_sentence(text: str) -> bool:
    """True if whycite's splitter keeps `text` as exactly one sentence."""
    parts = split_sentences(text)
    return len(parts) == 1 and parts[0].text == text


def _starts_with_pronoun(text: str) -> bool:
    first = re.match(r"\w+", text)
    return first is not None and first.group(0).lower() in PRONOUNS


def _fabricate(
    sentence: str, gold_titles: list[str], distractor_titles: list[str], rng: random.Random
) -> str | None:
    """Make a plausible but unsupported version of a supporting sentence.

    Swaps the entity of a gold paragraph for a similar entity from a distractor paragraph
    of the same question, or else shifts a year. Returns None if neither is possible.
    """
    swaps = [_entity(t) for t in distractor_titles if len(_entity(t)) >= 3]
    for title in gold_titles:
        name = _entity(title)
        if len(name) >= 3 and name in sentence and swaps:
            return sentence.replace(name, rng.choice(swaps), 1)
    year = re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b", sentence)
    if year:
        shifted = int(year.group(0)) + rng.choice([-1, 1]) * rng.randint(3, 20)
        return sentence[: year.start()] + str(shifted) + sentence[year.end() :]
    return None


def build_case(example: dict[str, Any], rng: random.Random, distractors: int = 2) -> Case | None:
    """Turn one HotpotQA example into a test case, or None if it does not fit.

    Sources are the two gold paragraphs and `distractors` distractor paragraphs, in a
    random order. The answer is every supporting fact, with one of them replaced by a
    fabricated version, plus one outside sentence (from a distractor paragraph that is
    not a source) at a random position.

    Args:
        example: A HotpotQA example.
        rng: Random generator; the same seed gives the same case.
        distractors: How many distractor paragraphs to add as sources.
    """
    paragraphs = {title: [_clean(s) for s in sents] for title, sents in example["context"]}
    gold_titles = list(dict.fromkeys(title for title, _ in example["supporting_facts"]))
    if len(gold_titles) != 2 or any(t not in paragraphs for t in gold_titles):
        return None
    distractor_titles = [t for t in paragraphs if t not in gold_titles]
    if len(distractor_titles) <= distractors:
        return None
    rng.shuffle(distractor_titles)
    source_distractors, unused = distractor_titles[:distractors], distractor_titles[distractors:]
    titles = gold_titles + source_distractors
    rng.shuffle(titles)
    sources = [f"{title}: {' '.join(paragraphs[title])}" for title in titles]

    facts: list[AnswerSentence] = []
    for title, index in example["supporting_facts"]:
        sents = paragraphs[title]
        if (
            index >= len(sents)
            or not _usable(sents[index])
            or not _is_single_sentence(sents[index])
        ):
            return None
        text = sents[index]
        facts.append(
            AnswerSentence(text, "supported", titles.index(title), _starts_with_pronoun(text))
        )
    if len(facts) < 2:
        return None  # keep at least one supported sentence after fabricating one

    order = list(range(len(facts)))
    rng.shuffle(order)
    for position in order:
        fake = _fabricate(facts[position].text, gold_titles, distractor_titles, rng)
        if fake and fake != facts[position].text and _is_single_sentence(fake):
            facts[position] = AnswerSentence(fake, "fabricated", None, _starts_with_pronoun(fake))
            break
    else:
        return None

    outside = [
        s
        for t in unused
        for s in paragraphs[t]
        if len(s.split()) >= 6 and _usable(s) and _is_single_sentence(s)
    ]
    if not outside:
        return None
    text = rng.choice(outside)
    facts.insert(
        rng.randint(0, len(facts)),
        AnswerSentence(text, "outside", None, _starts_with_pronoun(text)),
    )

    case = Case(example["_id"], example["question"], sources, facts)
    # whycite must split the joined answer into exactly these sentences
    if [s.text for s in split_sentences(case.answer)] != [s.text for s in facts]:
        return None
    return case


def build_cases(
    examples: list[dict[str, Any]], n: int = 50, seed: int = 0, distractors: int = 2
) -> list[Case]:
    """Build `n` test cases from randomly chosen examples. The same seed gives the same cases."""
    rng = random.Random(seed)
    pool = examples[:]
    rng.shuffle(pool)
    cases: list[Case] = []
    for example in pool:
        case = build_case(example, rng, distractors)
        if case:
            cases.append(case)
        if len(cases) == n:
            break
    return cases
