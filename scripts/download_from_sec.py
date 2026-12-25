"""Optional: fetch the latest 10-K (HTML) straight from SEC EDGAR, standard library only.
Usage: python scripts/download_from_sec.py "Your Name your@email.com"  (SEC requires this)"""
import json, pathlib, sys, time, urllib.request

CIKS = {"APPLE": 320193, "MICROSOFT": 789019, "AMAZON": 1018724}

def get(url, agent):
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    time.sleep(0.2)  # stay well under SEC's rate limit
    return data

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    agent, out = sys.argv[1], pathlib.Path("data/sec_latest")
    out.mkdir(parents=True, exist_ok=True)
    for name, cik in CIKS.items():
        f = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", agent))["filings"]["recent"]
        i = f["form"].index("10-K")
        acc, doc = f["accessionNumber"][i].replace("-", ""), f["primaryDocument"][i]
        path = out / f"{name}_{f['reportDate'][i][:4]}_10K.htm"
        path.write_bytes(get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}", agent))
        print("saved", path)
