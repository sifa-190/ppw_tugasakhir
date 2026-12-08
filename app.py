from pathlib import Path
from flask import Flask, render_template, request, send_from_directory

from modules.pagerank import jalankan

app = Flask(__name__)
DATA = Path(__file__).resolve().parent / "data"


@app.route("/")
@app.route("/kositasi")
def kositasi():
    return render_template("kositasi.html", aktif="kositasi")


@app.route("/kositasi/graf")
def kositasi_graf():
    return send_from_directory(DATA, "graf_kositasi.html")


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
        except (ValueError, Exception) as e:  # tampilkan pesan, jangan crash
            error = str(e)
    return render_template("pagerank.html", aktif="pagerank", hasil=hasil, error=error, f=f)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)