# NLP Project

A modular Python implementation of classical Natural Language Processing pipelines covering corpus statistics and information theory, rule-based English syntax generation, and unsupervised distributional semantic clustering.

## Modules

| Module | Directory | Scope & Implementation |
| :--- | :--- | :--- |
| **1. Statistical & Information-Theoretic Analysis** | `src/stats/` | 100k+ word Latvian Wikipedia corpus: letter frequencies, prefix-free Huffman coding & Shannon entropy, Zipf's law log-log OLS power-law fit, 90% corpus coverage vocabulary, and word co-occurrence neighborhood graph. |
| **2. Rule-Based SVO Syntax Generator** | `src/syntax/` | Pure-Python finite-state English verb-phrase engine over a 300-word lexicon (100 nouns, 100 verbs, 100 adjectives). Supports transitive, intransitive, and reflexive verbs, personal pronouns, determiner agreement, active/passive voice, and all 16 tense/conditional x mood paradigms (100 forms per base clause). |
| **3. Semantic Clustering via Kohonen SOM** | `src/semantics/` | Dependency-parsed Verb–Object (VO) matrix (1,000 nouns x 100 transitive verbs; 40,419 pairs) streamed from English Wikipedia via `spaCy`, log-compressed and L2-normalized, then clustered using a from-scratch vectorized NumPy 5x10 (50-neuron) Self-Organizing Map (50/50 active neurons, QE = 0.7740). |

## Results Preview

### Part 1 — Zipf's Law Distribution (Latvian Wikipedia)
![Zipf's Law Distribution — Latvian Corpus](results/zipf_distribution.png)

### Part 3 — 50-Neuron Kohonen SOM Semantic Map (English Wikipedia VO)
![Kohonen SOM Semantic Noun Clusters](results/som_map.png)

## Project Structure

```text
.
├── data/
│   ├── latvian_corpus.txt          # Generated 100k+ word Latvian Wikipedia corpus
│   ├── lexicon_en.json             # 100 nouns, 100 verbs, 100 adjectives (English)
│   └── vo_matrix.csv               # Cached 1000x100 Verb–Object count matrix
├── results/
│   ├── zipf_distribution.png       # Part 1: log-log Zipf plot
│   ├── core_vocabulary_90.csv      # Part 1: 90% coverage vocabulary table
│   ├── top_100_neighbors.csv       # Part 1: 100-word co-occurrence core
│   ├── svo_paradigm.txt            # Part 2: full 100-form tense/mood/voice paradigm
│   ├── svo_samples.txt             # Part 2: feature showcase & random samples
│   ├── som_clusters.txt            # Part 3: human-readable clusters & top verbs per neuron
│   ├── som_clusters.csv            # Part 3: tabular neuron assignments
│   └── som_map.png                 # Part 3: 5x10 SOM cluster heatmap
├── src/
│   ├── stats/                      # corpus.py, information_theory.py, zipf.py, cooccurrence.py, runner.py
│   ├── syntax/                     # morphology.py, generator.py, runner.py
│   └── semantics/                  # vo_extractor.py, kohonen.py, runner.py
├── main.py                         # Unified CLI entrypoint
├── requirements.txt
└── LICENSE
```

## Setup and Usage

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Run each module independently via the CLI:
```bash
# Part 1: Statistical & information-theoretic analysis (Latvian Wikipedia)
python main.py --part 1

# Part 2: English SVO paradigm & random sentence generation
python main.py --part 2

# Part 3: English Wikipedia VO extraction & 50-neuron Kohonen SOM clustering
python main.py --part 3
```
Pre-generated Wikipedia datasets are included in 'data/' for convenience, though the scripts will automatically rebuild them if they aren't present.

---