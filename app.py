from pathlib import Path

from flask import Flask, render_template, request, send_from_directory

from modules import kalimat as kal
from modules.pagerank import jalankan

app = Flask(__name__)
DATA = Path(__file__).resolve().parent / "data"


def _angka(nilai, tipe, awal, bawah, atas):
    """Ubah parameter URL jadi angka yang aman (jatuh ke nilai awal jika salah ketik)."""
    try:
        x = tipe(nilai)
    except (TypeError, ValueError):
        x = awal
    return min(max(x, bawah), atas)


def _param(a):
    """Parameter perhitungan untuk menu Ranking Kalimat."""
    return dict(
        threshold=_angka(a.get("threshold", 0.1), float, 0.1, 0.0, 1.0),
        top_k=_angka(a.get("top_k", 3), int, 3, 1, 10),
        damping=_angka(a.get("damping", 0.85), float, 0.85, 0.5, 0.99),
    )


# ----------------------------------------------------------------------------- menu 1: ko-sitasi
@app.route("/")
@app.route("/kositasi")
def kositasi():
    return render_template("kositasi.html", aktif="kositasi")


@app.route("/kositasi/graf")
def kositasi_graf():
    return send_from_directory(DATA, "graf_kositasi.html")


# ----------------------------------------------------------------------------- menu 2: pagerank crawler
@app.route("/pagerank", methods=["GET", "POST"])
def pagerank_page():
    f = request.form
    hasil, error = None, None
    if request.method == "POST":
        try:
            hasil = jalankan(
                f.get("masukan", ""), mode=f.get("mode", "judul"),
                max_depth=min(int(f.get("depth", 2)), 3),
                max_pages=min(int(f.get("max_pages", 30)), 100),
                per_domain=min(int(f.get("per_domain", 5)), 10),
                damping=float(f.get("damping", 0.85)),
                weighted=f.get("weighted") == "on",
                robots=f.get("robots") == "on",
            )
        except Exception as e:  # tampilkan pesan, jangan crash
            error = str(e)
    return render_template("pagerank.html", aktif="pagerank", hasil=hasil, error=error, f=f)


# ----------------------------------------------------------------------------- menu 3: ranking kalimat
@app.route("/kalimat")
def kalimat_page():
    a = request.args
    hasil, error = None, None
    try:
        hasil = kal.ringkasan(**_param(a))
    except Exception as e:
        error = str(e)
    return render_template("kalimat.html", aktif="kalimat", hasil=hasil, error=error, a=a)


@app.route("/kalimat/graf")
def kalimat_graf():
    a = request.args
    return kal.graf_html(
        **_param(a),
        n_label=_angka(a.get("n_label", 25), int, 25, 0, 100),
        sembunyi=a.get("sembunyi") == "1",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)