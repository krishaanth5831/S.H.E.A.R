"""fetch_real_test.py: real basil photos from Wikimedia Commons, a TEST set for the drawn-data model. Never trained on.

    python vision/fetch_real_test.py        # -> vision/data/real_test/*.jpg + SOURCES.csv (title, author, licence, url)

Openly licensed (CC BY / CC BY-SA / CC BY 3.0, per SOURCES.csv), 800 px wide thumbnails. Other cameras, other
distances and no rig, so they're a rough check of whether the model finds real basil leaves at all; the rig's
own photos are the real test. Gitignored (data/real_test/): attribution lives in SOURCES.csv.
"""
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from basil import DATA

PAUSE_S = 3   # between requests: Commons answered 429 after ~10 quick ones (2026-12-10)


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(PAUSE_S * 5 * (attempt + 1))
    raise SystemExit(f"still rate-limited: {url}")


UA = {"User-Agent": "shear-basil-test/0.1 (research script)"}   # Wikimedia asks scripts for a User-Agent
TITLES = [   # green sweet basil, whole plant or pot, picked by name from a Commons search (2026-12-10)
    "Basil plant in a pot 01.jpg", "Basil plant in a pot 02.jpg", "Basil plant in a pot 03.jpg",
    "Basil plant in pot 1.jpg", "Basil plant in pot 2.jpg", "Basil plants.jpg", "Basilic .jpg",
    "Basilico plant pesto.jpg", "Plant basil.jpg", "Plant de basilic.jpg",
    "JfSweet9705Basilfvf 01.JPG", "JfSweet9705Basilfvf 02.JPG", "JfSweet9705Basilfvf 03.JPG",
    "JfSweet9705Basilfvf 04.JPG", "Basilikum Botrytis cinerea Topfpflanze-2-JS.jpg",
    "Basilikum Botrytis cinerea Topfpflanze-3-JS.jpg", "Basilikum EPT-Pflanzen-1-Josef Schlaghecken.jpg",
    "Chalkboard Plant Stake Basil in a window (14889072919).jpg",
]


def main():
    out = DATA / "real_test"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in enumerate(TITLES):
        q = urllib.parse.urlencode({"action": "query", "format": "json", "titles": "File:" + t, "prop": "imageinfo",
                                    "iiprop": "url|extmetadata", "iiurlwidth": 800})
        page = next(iter(json.loads(get("https://commons.wikimedia.org/w/api.php?" + q))["query"]["pages"].values()))
        ii = page["imageinfo"][0]
        meta = ii.get("extmetadata", {})
        author = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
        name = f"{i:02d}.jpg"
        if not (out / name).exists():
            (out / name).write_bytes(get(ii["thumburl"]))
            time.sleep(PAUSE_S)
        rows.append({"file": name, "title": t, "author": author,
                     "licence": meta.get("LicenseShortName", {}).get("value", ""), "url": ii["descriptionurl"]})
        print(name, t)
    with open(out / "SOURCES.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
