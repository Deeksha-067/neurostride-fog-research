"""Europe PMC search (public API). Writes every hit to reports/literature_search_records.csv."""
import csv, datetime, json, urllib.parse, urllib.request
from pathlib import Path

FOG = '(TITLE_ABS:"freezing of gait" OR TITLE_ABS:"gait freezing")'
SENSOR = '(TITLE_ABS:wearable OR TITLE_ABS:acceleromet* OR TITLE_ABS:inertial OR TITLE_ABS:IMU OR TITLE_ABS:sensor*)'
QUERIES = {
    "prediction": f'{FOG} AND {SENSOR} AND (TITLE_ABS:predict* OR TITLE_ABS:anticipat* OR TITLE_ABS:forecast* OR TITLE_ABS:"pre-FoG" OR TITLE_ABS:preFOG)',
    "false_alarms": f'{FOG} AND {SENSOR} AND (TITLE_ABS:"false alarm" OR TITLE_ABS:"false alarms" OR TITLE_ABS:"false positives per" OR TITLE_ABS:"event-based" OR TITLE_ABS:"episode-based")',
    "uncertainty": f'{FOG} AND {SENSOR} AND (TITLE_ABS:uncertainty OR TITLE_ABS:calibration OR TITLE_ABS:abstention OR TITLE_ABS:conformal)',
}
rows = {}
for name, q in QUERIES.items():
    cursor, got = "*", 0
    while True:
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": q, "format": "json", "resultType": "core", "pageSize": 200, "cursorMark": cursor})
        j = json.load(urllib.request.urlopen(url, timeout=60))
        res = j["resultList"]["result"]
        for r in res:
            k = r.get("doi") or r["id"]
            row = rows.setdefault(k, {"key": k, "year": r.get("pubYear", ""), "title": r.get("title", ""),
                                      "journal": r.get("journalInfo", {}).get("journal", {}).get("title", r.get("source", "")),
                                      "abstract": r.get("abstractText", ""), "queries": set()})
            row["queries"].add(name)
        got += len(res)
        if not res or j.get("nextCursorMark") in (None, cursor):
            break
        cursor = j["nextCursorMark"]
    print(name, j["hitCount"], got)
out = Path(__file__).resolve().parents[1] / "reports/literature_search_records.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["key", "year", "title", "journal", "queries"], extrasaction="ignore")
    w.writeheader()
    for r in sorted(rows.values(), key=lambda r: (r["year"], r["title"])):
        w.writerow({**r, "queries": ";".join(sorted(r["queries"]))})
print("unique", len(rows), datetime.date.today())
