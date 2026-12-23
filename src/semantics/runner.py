import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from src.semantics.kohonen import KohonenSOM, preprocess_vo_matrix
from src.semantics.vo_extractor import load_or_build_vo_matrix

MATRIX_PATH = "data/vo_matrix.csv"
CLUSTERS_TXT_PATH = "results/som_clusters.txt"
CLUSTERS_CSV_PATH = "results/som_clusters.csv"
MAP_PLOT_PATH = "results/som_map.png"

def plot_som_map(rows: int, cols: int, clusters: list[list[tuple[str, float]]], 
                 output_path: str = MAP_PLOT_PATH,) -> None:
    counts = np.array([len(c) for c in clusters]).reshape(rows, cols)

    fig, ax = plt.subplots(figsize=(15, 7.5))
    masked = np.ma.masked_where(counts == 0, counts)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color = "#e6e6e6")

    im = ax.imshow(masked, cmap = cmap, aspect = "auto")
    cbar = fig.colorbar(im, ax = ax, fraction = 0.025, pad = 0.02)
    cbar.set_label("Assigned Nouns per Neuron")

    max_count = max(counts.max(), 1)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            members = clusters[idx]
            n = len(members)
            if n == 0:
                label = f"({r},{c})\n[DEAD]"
                color = "#646464"
            else:
                top_nouns = "\n".join(word for word, _ in members[:3])
                label = f"({r},{c}) [{n}]\n{top_nouns}"
                color = "white" if n > 0.55 * max_count else "#111111"

            ax.text(c, r, label, ha = "center", va = "center", fontsize = 8, color = color, fontweight = "medium")

    ax.set_title("Kohonen SOM (5×10 = 50 Neurons) - Semantic Noun Clusters (English Wikipedia VO)")
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")
    plt.tight_layout()

    Path(output_path).parent.mkdir(parents = True, exist_ok = True)
    plt.savefig(output_path, dpi = 300)
    plt.close()


def run_semantics() -> None:
    nouns, verbs, raw_counts = load_or_build_vo_matrix(MATRIX_PATH, n_nouns = 1000, n_verbs = 100)
    X = preprocess_vo_matrix(raw_counts)

    rows, cols = 5, 10
    som = KohonenSOM(rows = rows, cols = cols, input_dim = X.shape[1], seed = 42)
    som.fit(X, epochs = 60)

    bmus, bmu_dists = som.predict(X)
    quant_error = float(np.mean(bmu_dists))

    clusters: list[list[tuple[str, float]]] = [[] for _ in range(som.n_neurons)]
    for noun, bmu, dist in zip(nouns, bmus, bmu_dists):
        clusters[int(bmu)].append((noun, float(dist)))
    for members in clusters:
        members.sort(key = lambda item: item[1])

    dead_neurons = [i for i, members in enumerate(clusters) if not members]
    active_neurons = som.n_neurons - len(dead_neurons)

    Path(CLUSTERS_TXT_PATH).parent.mkdir(parents = True, exist_ok = True)
    txt_lines: list[str] = [
        "KOHONEN SOM SEMANTIC CLUSTERING (50 NEURONS)",
        f"Nouns analyzed       : {len(nouns)}",
        f"Transitive verbs     : {len(verbs)}",
        f"Total VO counts      : {int(raw_counts.sum()):,}",
        f"Active neurons       : {active_neurons} / {som.n_neurons}",
        f"Dead neurons (empty) : {len(dead_neurons)} / {som.n_neurons}",
        f"Quantization error   : {quant_error:.4f}\n",
    ]

    csv_rows: list[list[str | int]] = []
    for idx in range(som.n_neurons):
        r, c = divmod(idx, cols)
        members = clusters[idx]
        top_verb_idx = np.argsort(som.weights[idx])[::-1][:5]
        top_verbs = [verbs[j] for j in top_verb_idx]
        noun_list = [word for word, _ in members]

        status = "DEAD (no assigned nouns)" if not members else f"{len(members)} nouns"
        txt_lines.append(f"Neuron {idx:02d} ({r},{c}) - {status}")
        txt_lines.append(f"  Top verbs : {', '.join(top_verbs)}")
        if noun_list:
            txt_lines.append(f"  Nouns     : {', '.join(noun_list)}")
        txt_lines.append("")

        csv_rows.append([idx, r, c, len(members), ", ".join(top_verbs), ", ".join(noun_list)])

    Path(CLUSTERS_TXT_PATH).write_text("\n".join(txt_lines), encoding = "utf-8")

    with open(CLUSTERS_CSV_PATH, "w", encoding = "utf-8", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["neuron_id", "row", "col", "noun_count", "top_verbs", "nouns"])
        writer.writerows(csv_rows)

    plot_som_map(rows, cols, clusters, output_path = MAP_PLOT_PATH)

    print(f"VO Matrix          : {raw_counts.shape[0]} nouns x {raw_counts.shape[1]} verbs ({int(raw_counts.sum()):,} total pairs)")
    print(f"Active neurons     : {active_neurons} / {som.n_neurons}")
    print(f"Dead neurons       : {len(dead_neurons)} / {som.n_neurons}")
    print(f"Quantization error : {quant_error:.4f}\n")

    print("Sample clusters (first 10 active neurons):")
    print("-" * 75)
    shown = 0
    for idx, members in enumerate(clusters):
        if not members:
            continue
        r, c = divmod(idx, cols)
        top_verb_idx = np.argsort(som.weights[idx])[::-1][:4]
        top_verbs = ", ".join(verbs[j] for j in top_verb_idx)
        preview = ", ".join(word for word, _ in members[:8])
        print(f"Neuron {idx:02d} ({r},{c}) [{len(members):>2}]: verbs=({top_verbs}) -> {preview}")
        shown += 1
        if shown == 10:
            break

    print("-" * 75)
    print(f"Saved full clusters (txt) : {CLUSTERS_TXT_PATH}")
    print(f"Saved full clusters (csv) : {CLUSTERS_CSV_PATH}")
    print(f"Saved SOM grid plot       : {MAP_PLOT_PATH}")