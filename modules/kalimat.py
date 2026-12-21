"""Menu Ranking Kalimat: PDF di data/pdf -> kalimat -> TF-IDF -> cosine -> graf -> PageRank."""
import html as _html
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex
from pyvis.network import Network

from modules.pagerank_kalimat.ekstraksi import baca_dokumen, pecah_kalimat
from modules.pagerank_kalimat.graf import buat_graf
from modules.pagerank_kalimat.pagerank import hitung_pagerank
from modules.pagerank_kalimat.tfidf import buat_tfidf, hitung_similarity

PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdf"
CMAP = LinearSegmentedColormap.from_list(
    "modern", ["#c7d2fe", "#818cf8", "#6366f1", "#a855f7", "#ec4899"])


@lru_cache(maxsize=1)
def muat_kalimat():
    """Baca semua PDF, pecah per dokumen, gabungkan (dihitung sekali lalu disimpan)."""
    semua = []
    for p in sorted(PDF_DIR.glob("*.pdf")):
        try:
            semua += pecah_kalimat(baca_dokumen(p))
        except Exception:
            continue
    return tuple(semua)


@lru_cache(maxsize=1)
def _tfidf():
    matriks, kosakata = buat_tfidf(list(muat_kalimat()))
    sim = np.asarray(hitung_similarity(matriks), dtype=float)
    return matriks, list(kosakata), sim


@lru_cache(maxsize=8)
def _graf(threshold, top_k, damping):
    _, _, sim = _tfidf()
    G = buat_graf(sim, threshold, top_k)
    skor, iterasi = hitung_pagerank(G, damping)
    n = max(G.number_of_nodes(), 1)
    pos = nx.spring_layout(G, seed=42, k=2.0 / np.sqrt(n), iterations=80)
    return G, skor, iterasi, pos


def ringkasan(threshold, top_k, damping):
    kal = muat_kalimat()
    if len(kal) < 2:
        raise ValueError("Tidak ada kalimat yang terbaca. Pastikan folder data/pdf berisi file PDF.")
    matriks, kosakata, sim = _tfidf()
    G, skor, iterasi, _ = _graf(threshold, top_k, damping)

    urut = sorted(skor, key=skor.get, reverse=True)
    maks = skor[urut[0]] or 1
    rows = [{"no": r, "id": f"K{i + 1}", "pr": f"{skor[i]:.4f}",
             "pct": round(100 * skor[i] / maks), "teks": kal[i]}
            for r, i in enumerate(urut, 1)]

    m = min(25, len(kal))
    label = [f"K{i + 1}" for i in range(m)]
    return {
        "n_dok": len(list(PDF_DIR.glob("*.pdf"))),
        "n_kalimat": len(kal), "n_kosakata": len(kosakata),
        "n_sisi": G.number_of_edges(), "iterasi": iterasi,
        "rows": rows, "top3": rows[:3],
        "kalimat": [{"id": f"K{i + 1}", "teks": k} for i, k in enumerate(kal)],
        "tfidf_prev": pd.DataFrame(matriks[:m, :20].toarray(), index=label,
                                   columns=kosakata[:20]).round(4).to_html(classes="tbl", border=0),
        "sim_prev": pd.DataFrame(sim[:m, :m], index=label, columns=label)
                      .round(4).to_html(classes="tbl", border=0),
    }


def graf_html(threshold, top_k, damping, n_label=25, sembunyi=False):
    """Graf berpanah: A -> B berarti B termasuk tetangga terdekat A (aturan top-k pada buat_graf)."""
    kal = muat_kalimat()
    _, _, sim = _tfidf()
    G, skor, _, pos = _graf(threshold, top_k, damping)

    nodes = [i for i in G.nodes if not (sembunyi and G.degree(i) == 0)]
    ada = set(nodes)

    s = sim.copy()
    np.fill_diagonal(s, 0)
    k = max(1, min(top_k, len(s) - 1))
    topk = [set(r.tolist()) for r in np.argpartition(-s, k - 1, axis=1)[:, :k]]

    maks = max(skor.values()) or 1
    teratas = set(sorted(nodes, key=lambda i: skor[i], reverse=True)[:n_label])

    net = Network(height="720px", width="100%", bgcolor="#fbfcff", font_color="#0f172a",
                  directed=True, notebook=False, cdn_resources="in_line")
    for i in nodes:
        t = (skor[i] / maks) ** 0.6
        net.add_node(
            int(i), label=f"K{i + 1}" if i in teratas else " ",
            title=f"K{i + 1} (PR {skor[i]:.4f})\n{kal[i][:160]}",
            x=float(pos[i][0]) * 2200, y=float(pos[i][1]) * 2200, physics=False,
            size=6 + 26 * t,
            color={"background": to_hex(CMAP(t)), "border": "#ffffff",
                   "highlight": {"background": "#f59e0b", "border": "#0f172a"}},
            borderWidth=1.5,
            font={"size": 16, "color": "#1e1b4b", "strokeWidth": 5, "strokeColor": "#ffffff"})
    for u, v, d in G.edges(data=True):
        if u not in ada or v not in ada:
            continue
        arah = (["to"] if v in topk[u] else []) + (["from"] if u in topk[v] else [])
        net.add_edge(int(u), int(v), arrows=", ".join(arah) or "to",
                     width=0.6 + 3 * float(d["weight"]),
                     color={"color": "rgba(99,102,241,0.32)", "highlight": "#f59e0b"},
                     title=f"Similarity: {d['weight']:.3f}")
    net.set_options("""{
      "physics": {"enabled": false},
      "edges": {"smooth": false, "arrows": {"to": {"scaleFactor": 0.45}, "from": {"scaleFactor": 0.45}}},
      "interaction": {"hover": true, "navigationButtons": true, "hideEdgesOnDrag": true,
                      "tooltipDelay": 100, "zoomSpeed": 0.6}}""")
    return net.generate_html().replace("border: 1px solid lightgray;", "border: none;")