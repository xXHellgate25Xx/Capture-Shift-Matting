"""Probe: does Flickr's public oEmbed endpoint give the licence of a TCB image, by photo ID alone?

WHY
    Openverse cannot look an image up by Flickr ID (openverse_probe.py: positive control 0/8).
    Flickr's oEmbed endpoint is public, needs no API key, and is meant for embedding photos.
    A short link https://flic.kr/p/<base58 of the photo ID> identifies a photo without its owner.

WHAT IT DOES
    1. Reads the photo IDs from the file names in the TCB category zips.
    2. For a fixed random sample, calls
         https://www.flickr.com/services/oembed/?format=json&url=https://flic.kr/p/<base58 id>
       and records the licence fields (license, license_id, license_url), author and page URL.
    3. Prints which fields the responses carry. If no response has a licence field, oEmbed cannot
       answer the question and the approach fails.
    No images are downloaded. Standard library only. One request every --wait seconds.

USAGE (PowerShell)
    python flickr_oembed_probe.py --tcb "D:\\Bach_Khoa\\Thac_si\\Dataset\\Train Dataset\\TCB\\Flickr\\Cleaned"
    -> prints a summary; writes flickr_oembed_probe.csv next to this script.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ENDPOINT = "https://www.flickr.com/services/oembed/"
UA = "TCB-licence-probe/0.2 (academic research)"
B58 = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"
ID_IN_NAME = re.compile(r"(?:^|/)(\d{5,})_[0-9a-f]+_[a-z0-9]+\.(?:jpe?g|png)$", re.I)
LICENCE_KEYS = ("license", "license_id", "license_url")


def base58(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return out or B58[0]


def oembed(photo_id: str, wait: float) -> dict:
    url = ENDPOINT + "?" + urllib.parse.urlencode(
        {"format": "json", "url": f"https://flic.kr/p/{base58(int(photo_id))}"})
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8"))
            time.sleep(wait)
            return out
        except urllib.error.HTTPError as e:
            time.sleep(wait)
            if e.code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            return {"_error": f"HTTP {e.code}"}
        except (urllib.error.URLError, json.JSONDecodeError) as e:
            time.sleep(wait)
            return {"_error": type(e).__name__}
    return {"_error": "rate limited"}


def tcb_ids(root: str) -> dict:
    ids = {}
    for zp in sorted(glob.glob(os.path.join(root, "*.zip"))):
        cat = os.path.splitext(os.path.basename(zp))[0]
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                m = ID_IN_NAME.search(n)
                if m:
                    ids.setdefault(m.group(1), cat)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcb", required=True, help="folder with the TCB category zips")
    ap.add_argument("--n", type=int, default=40, help="TCB IDs to look up")
    ap.add_argument("--wait", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ids = tcb_ids(args.tcb)
    print(f"TCB: {len(ids)} Flickr photo IDs")
    sample = random.Random(args.seed).sample(sorted(ids), min(args.n, len(ids)))
    rows, keys_seen = [], {}
    for i, pid in enumerate(sample, 1):
        js = oembed(pid, args.wait)
        for k in js:
            keys_seen[k] = keys_seen.get(k, 0) + 1
        rows.append({"photo_id": pid, "category": ids[pid], "error": js.get("_error", ""),
                     "license": js.get("license", ""), "license_id": js.get("license_id", ""),
                     "license_url": js.get("license_url", ""), "author_name": js.get("author_name", ""),
                     "web_page": js.get("web_page", "") or js.get("author_url", ""),
                     "title": js.get("title", "")})
        r = rows[-1]
        print(f"  {i:3d}/{len(sample)} {pid} [{ids[pid]}] -> "
              + (r["error"] or f"{r['license'] or '(no licence field)'} | {r['author_name']}"))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flickr_oembed_probe.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if not r["error"]]
    with_lic = [r for r in ok if r["license"] or r["license_id"]]
    lic = {}
    for r in with_lic:
        lic[r["license"] or f"id {r['license_id']}"] = lic.get(r["license"] or f"id {r['license_id']}", 0) + 1
    print("\nSUMMARY")
    print(f"  responses: {len(ok)}/{len(rows)} ok, {len(rows) - len(ok)} errors "
          f"(404 = photo deleted or private)")
    print(f"  fields seen: {', '.join(f'{k}({v})' for k, v in sorted(keys_seen.items()))}")
    print(f"  responses with a licence field: {len(with_lic)}/{len(ok)}"
          + ("  -> oEmbed gives licences: approach WORKS" if ok and len(with_lic) == len(ok)
             else "  -> oEmbed does NOT give licences reliably"))
    for k, v in sorted(lic.items(), key=lambda x: -x[1]):
        print(f"    {k}: {v}")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
