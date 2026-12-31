"""
Current S&P 500 members for the Regime bot, with a saved copy as backup.

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data only. No internal or personal data (no SSNs / PHI).

WHY THIS EXISTS (Dec 31, 2026)
  The Regime bot read its list from one file in somebody else's GitHub repo. That file disappeared
  (404), the bot read the error page as an empty table, and it crashed every day from Dec 21.
  Now: the answer is checked before it is used, every good list is saved to state/sp500_members.csv,
  and if the download fails the bot carries on with the last good list.
"""
import csv
import io
import os

import requests

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
CACHE = "state/sp500_members.csv"
LOW, HIGH = 480, 520            # the index has about 503 tickers; anything else is a broken file


def parse(text):
    """Tickers in Yahoo style (BRK.B -> BRK-B). Raises ValueError if this is not a full list."""
    rows = csv.DictReader(io.StringIO(text))
    names = sorted({(r.get("Symbol") or "").strip().replace(".", "-") for r in rows} - {""})
    if not LOW <= len(names) <= HIGH:
        raise ValueError(f"expected about 503 tickers, got {len(names)}")
    return names


def load_members(cache=CACHE, get=requests.get):
    try:
        r = get(URL, timeout=60)
        r.raise_for_status()
        names = parse(r.text)
    except (requests.RequestException, ValueError) as e:
        if not os.path.exists(cache):
            raise RuntimeError(f"S&P 500 list download failed ({e}) and there is no saved copy") from e
        with open(cache) as f:
            names = parse(f.read())
        print(f"WARNING: S&P 500 list download failed ({e}); using the last saved list ({len(names)} tickers)")
        return names
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    with open(cache, "w") as f:
        f.write("Symbol\n" + "\n".join(names) + "\n")
    print(f"S&P 500 list: {len(names)} tickers")
    return names
