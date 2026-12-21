"""Week 7: build the Signal Lab web page from the exported results.

Usage (from the project folder):
    python src/export_site.py     # results -> site/signal_lab_data.json
    python src/build_site.py      # data + template -> site/signal-lab.html (one self-contained file)
"""
from config import ROOT

SITE = ROOT / "site"


def main():
    data = (SITE / "signal_lab_data.json").read_text(encoding="utf-8").replace("</", "<\\/")
    page = (SITE / "signal-lab.template.html").read_text(encoding="utf-8").replace("__DATA__", data)
    out = SITE / "signal-lab.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB). Open it in your browser to check it.")


if __name__ == "__main__":
    main()
