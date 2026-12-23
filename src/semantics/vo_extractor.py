from collections import Counter, defaultdict
import csv
from pathlib import Path
from datasets import load_dataset
import numpy as np
import spacy

LIGHT_VERBS = {
    "be", "have", "do", "make", "get", "take", "give", "use", "include",
    "become", "involve", "contain", "provide", "allow", "cause", "begin",
    "continue", "remain", "seem", "need", "want", "find", "keep", "put",
    "set", "let", "mean", "show", "see", "know", "leave", "bring", "hold",
    "call", "tell", "ask", "try", "start", "stop", "help", "offer", "require",
}

def build_vo_matrix(output_path: str = "data/vo_matrix.csv", n_nouns: int = 1000, n_verbs: int = 100,
                    target_pairs: int = 120_000) -> tuple[list[str], list[str], np.ndarray]:
    try:
        nlp = spacy.load("en_core_web_sm", disable = ["ner"])
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm"
        ) from exc

    dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split = "train", streaming = True)

    verb_totals: Counter[str] = Counter()
    noun_verb_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_pairs = 0

    def article_texts():
        for article in dataset:
            yield article["text"][:8000]

    print(f"Streaming English Wikipedia until {target_pairs:,} VO pairs are collected")
    for idx, doc in enumerate(nlp.pipe(article_texts(), batch_size = 64), start = 1):
        for token in doc:
            if token.dep_ not in ("dobj", "obj"):
                continue
            if token.pos_ != "NOUN" or token.head.pos_ != "VERB":
                continue

            noun = token.lemma_.lower()
            verb = token.head.lemma_.lower()

            if (not token.is_alpha or token.is_stop or len(noun) < 3 or not token.head.is_alpha 
                or len(verb) < 3 or verb in LIGHT_VERBS):
                continue

            verb_totals[verb] += 1
            noun_verb_counts[noun][verb] += 1
            total_pairs += 1

        if idx % 500 == 0:
            print(f"  Processed {idx:,} articles | {total_pairs:,} / {target_pairs:,} VO pairs")
        if total_pairs >= target_pairs:
            break

    top_verbs = [verb for verb, _ in verb_totals.most_common(n_verbs)]
    top_verb_set = set(top_verbs)

    noun_scores = [
        (noun, sum(cnt for v, cnt in v_counts.items() if v in top_verb_set))
        for noun, v_counts in noun_verb_counts.items()
    ]
    noun_scores = [(n, s) for n, s in noun_scores if s > 0]
    noun_scores.sort(key = lambda x: x[1], reverse = True)
    top_nouns = [noun for noun, _ in noun_scores[:n_nouns]]

    matrix = np.zeros((len(top_nouns), len(top_verbs)), dtype=np.int32)
    for r, noun in enumerate(top_nouns):
        v_counts = noun_verb_counts[noun]
        for c, verb in enumerate(top_verbs):
            matrix[r, c] = v_counts.get(verb, 0)

    Path(output_path).parent.mkdir(parents = True, exist_ok = True)
    with open(output_path, "w", encoding = "utf-8", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["noun", *top_verbs])
        for noun, row in zip(top_nouns, matrix):
            writer.writerow([noun, *row.tolist()])

    print(f"Saved {matrix.shape[0]}x{matrix.shape[1]} VO matrix to: {output_path}\n")
    return top_nouns, top_verbs, matrix


def load_or_build_vo_matrix(filepath: str = "data/vo_matrix.csv", n_nouns: int = 1000, n_verbs: int = 100, 
                            target_pairs: int = 120_000) -> tuple[list[str], list[str], np.ndarray]:
    path = Path(filepath)
    if not path.exists():
        return build_vo_matrix(filepath, n_nouns=n_nouns, n_verbs=n_verbs, target_pairs=target_pairs)

    nouns: list[str] = []
    rows: list[list[int]] = []
    with open(path, "r", encoding = "utf-8", newline = "") as f:
        reader = csv.reader(f)
        header = next(reader)
        verbs = header[1:]
        for line in reader:
            nouns.append(line[0])
            rows.append([int(x) for x in line[1:]])

    return nouns, verbs, np.array(rows, dtype = np.int32)