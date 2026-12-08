"""Menu PageRank: seed (judul paper / URL) -> crawl -> PageRank antar-website -> tabel + graf."""
import html
import sys
from collections import Counter
from pathlib import Path

# crawler.py, pagerank_utils.py, search.py saling import tanpa paket -> tambahkan foldernya ke path
sys.path.insert(0, str(Path(__file__).resolve().parent / "pagerank_crawler"))

from crawler import Crawler, get_domain          # noqa: E402
from pagerank_utils import (aggregate_to_domain, pagerank, domain_texts,   # noqa: E402
                            build_ranking_table, related_websites)
from search import find_seeds                    # noqa: E402
from pyvis.network import Network                # noqa: E402


def _graf_html(scores, agg, top=40):
    teratas = sorted(scores, key=scores.get, reverse=True)[:top]
    pilih = set(teratas)
    lo, hi = min(scores[n] for n in teratas), max(scores[n] for n in teratas)
    net = Network(height="560px", width="100%", bgcolor="#ffffff", font_color="#0f172a",
                  directed=True, notebook=False, cdn_resources="in_line")
    for n in teratas:
        t = (scores[n] - lo) / (hi - lo) if hi > lo else 0.5
        net.add_node(n, label=n, size=12 + 30 * t, color="#3b82f6",
                     font={"size": 14 + int(8 * t), "color": "#0f172a",
                           "strokeWidth": 4, "strokeColor": "#ffffff", "vadjust": -4},
                     title=f"{n}\nPageRank: {scores[n]:.5f}")
    for (s, d), w in agg.items():
        if s in pilih and d in pilih:
            net.add_edge(s, d, value=w, color="rgba(100,116,139,0.35)")
    net.set_options('{"nodes":{"shape":"dot","scaling":{"label":{"enabled":false}}},'
                    '"physics":{"solver":"forceAtlas2Based",'
                    '"forceAtlas2Based":{"gravitationalConstant":-120,"springLength":160,'
                    '"avoidOverlap":1},"stabilization":{"iterations":200}},'
                    '"interaction":{"hover":true,"hideEdgesOnDrag":true}}')
    return net.generate_html()


def jalankan(masukan, mode="judul", max_depth=2, max_pages=30, per_domain=5,
             damping=0.85, weighted=True, robots=True, time_limit=60):
    masukan = masukan.strip()
    if not masukan:
        raise ValueError("Masukan tidak boleh kosong.")

    judul, sumber = "", "URL langsung"
    if mode == "judul":
        seeds, sumber = find_seeds(masukan)
        judul = masukan
        if not seeds:
            raise ValueError("Website awal tidak ditemukan dari judul itu. Coba judul lain atau pakai URL.")
    else:
        seeds = [masukan]

    hasil = Crawler(max_depth=max_depth, max_pages=max_pages, max_pages_per_domain=per_domain,
                    time_limit=time_limit, respect_robots=robots).crawl(seeds)

    agg = aggregate_to_domain(hasil.edges)
    if not agg:
        raise ValueError("Tidak ada tautan antar-website yang ditemukan. Naikkan kedalaman atau jumlah halaman.")

    scores, iterasi = pagerank(agg, damping=damping, weighted=weighted)
    dicrawl = Counter(get_domain(u) for u in hasil.pages)
    df = build_ranking_table(scores, agg, dicrawl, domain_texts(hasil.pages), judul)
    rel = related_websites(get_domain(seeds[0]), agg, scores)

    fmt = lambda x: f"{x:.5f}"
    return {
        "seeds": seeds, "sumber": sumber, "iterasi": iterasi,
        "n_halaman": len(hasil.pages), "n_website": len(scores), "n_sisi": len(agg),
        "durasi": round(hasil.elapsed, 1), "berhenti": hasil.stopped_reason,
        "tabel": df.head(30).to_html(classes="tbl", border=0, float_format=fmt, na_rep="-"),
        "terkait": None if rel.empty else rel.head(15).to_html(classes="tbl", border=0, float_format=fmt),
        "graf": _graf_html(scores, agg),
    }