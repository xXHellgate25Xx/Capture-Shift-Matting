"""Download the benchmark's background photographs from Flickr and stage them for build_spectrum.py.

WHY
    The 240 staged backgrounds of the paper (120 for tier_a_sd, 120 for tier_h_sd; 234 distinct photos)
    come from the TCB collection, which was crawled from Flickr and is not redistributed: most photos
    are "all rights reserved". benchmark_backgrounds.csv names, for every staged file, the Flickr photo
    and the exact file the crawl saved (TCB member name {photo id}_{secret}_{size}.jpg) with its md5.

WHAT IT DOES (standard library only, no API key)
    For each photo: Flickr's public oEmbed endpoint gives the photo's licence, author and an image URL
    on its static server; the script swaps that URL's file name for the TCB member name, downloads the
    file, checks it against the crawl's copy (below) and writes it under the staged name:
        <out>/<set>/bg_L<level>/<Category>__NNNN.jpg
    Then build the clean composites:
        python build_spectrum.py --staged-backgrounds <out>/tier_a_sd --videomatte <...SD.tar> \\
            --out <data>/tier_a_sd --resize 512 288
        python build_spectrum.py --staged-backgrounds <out>/tier_h_sd --videomatte <...SD.tar> \\
            --out <data>/tier_h_sd --resize 512 288 --foreground-pool heldout_unused --seed 1
    Photos deleted from Flickr since the crawl cannot be fetched; the summary lists them, and the
    clips that use them (column "clips") cannot be rebuilt.

HOW CLOSE THE DOWNLOADS ARE (tested 2026-12-12 on 91 photos)
    Flickr no longer serves the crawl's bytes: files come back re-encoded and, where the owner has
    hidden the original, at 1024 px instead of full size, so md5 rarely matches. Each file is
    therefore checked against a 16x9 grey thumbnail of the crawl's copy (column thumb16x9; needs
    Pillow): "same photo" means a mean difference of at most 2 grey levels (measured: 0.03 median,
    0.16 worst). At the benchmark's 512x288, those downloads differed from our copies by 0.8 grey
    levels on average (at most 1.7), so rebuilt composites are close to, not identical with, ours.
    Flickr also serves a few photos upright that the crawl saved sideways (3 of 240 in the full run,
    2026-12-12); the check finds the turn and turns the file back. Where the crawl's size is no longer
    served, the script falls back to oEmbed's own image URL (usually 1024 px). oEmbed answers are
    cached in <out>/oembed_cache.json so that a re-run after rate limiting asks Flickr less.

    --audit-only fetches no image and writes <out>/benchmark_backgrounds_audited.csv with the licence
    fields as Flickr reports them today (used to audit set H, PLAN R2, 2026-12-11).

USAGE
    python download_backgrounds.py --out D:/data/backgrounds_staged [--sets tier_a_sd,tier_h_sd]
    python download_backgrounds.py --out D:/data/backgrounds_audit --audit-only
Writes <out>/download_backgrounds_summary.txt. Re-running resumes: files already on disk are checked,
not downloaded again (--force downloads them again).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = "https://www.flickr.com/services/oembed/"
UA = "Capture-Shift-Matting background downloader (academic research)"
B58 = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"
THUMB_TOL = 2.0
LIC = ("license", "license_id", "license_url", "author_name", "author_url", "web_page", "title")


def base58(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return out or B58[0]


def fetch(url: str, wait: float, binary: bool):
    """GET with a polite pause and a back-off on HTTP 429; returns (payload, error)."""
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(wait)
            return (data if binary else json.loads(data.decode("utf-8"))), ""
        except urllib.error.HTTPError as e:
            time.sleep(wait)
            if e.code == 429:
                print(f"    HTTP 429 (rate limited); waiting {60 * (attempt + 1)} s", flush=True)
                time.sleep(60 * (attempt + 1))
                continue
            return None, f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            time.sleep(wait)
            last = type(e).__name__
            if attempt < 2:
                continue
            return None, last
    return None, "rate limited"


def oembed(photo_id: str, wait: float):
    q = urllib.parse.urlencode({"format": "json", "url": f"https://flic.kr/p/{base58(int(photo_id))}"})
    return fetch(ENDPOINT + "?" + q, wait, binary=False)


def image_url(oembed_url: str, member: str) -> str:
    """oEmbed's URL (e.g. .../65535/<id>_<secret>_b.jpg) with the crawl's file name swapped in."""
    parts = urllib.parse.urlsplit(oembed_url)
    path = parts.path.rsplit("/", 1)[0] + "/" + os.path.basename(member)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def check(data: bytes, row: dict):
    """Returns (verdict, rotated bytes or None). Verdict: 'identical' (md5), 'same photo' (thumbnail
    within THUMB_TOL, possibly after a quarter or half turn: Flickr now serves some photos upright
    that the crawl saved sideways), 'DIFFERENT' or 'unchecked'. A turned photo is turned back to the
    crawl's orientation, because the composites were made from the crawl's pixels as stored."""
    if hashlib.md5(data).hexdigest() == row["md5"]:
        return "identical", None
    try:
        import io
        from PIL import Image
    except ImportError:
        return "unchecked (install Pillow to compare)", None
    try:
        src = Image.open(io.BytesIO(data))
        src.load()
    except Exception as e:          # noqa: BLE001 - any decode failure means a bad download
        return f"DIFFERENT (unreadable: {type(e).__name__})", None
    ref = bytes.fromhex(row["thumb16x9"])
    T = Image.Transpose
    best = None
    for name, op in (("", None), ("90", T.ROTATE_90), ("270", T.ROTATE_270), ("180", T.ROTATE_180)):
        im = src if op is None else src.transpose(op)
        th = im.convert("L").resize((16, 9), Image.BILINEAR).tobytes()
        diff = sum(abs(a - b) for a, b in zip(th, ref)) / len(ref)
        if best is None or diff < best[0]:
            best = (diff, name, im)
    diff, name, im = best
    if diff > THUMB_TOL:
        return f"DIFFERENT (thumbnail differs by {diff:.1f})", None
    if not name:
        return "same photo", None
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0)
    return f"same photo (turned back {name} deg)", buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(HERE, "benchmark_backgrounds.csv"))
    ap.add_argument("--out", required=True, help="folder for <set>/bg_L<n>/ and the summary")
    ap.add_argument("--sets", default="tier_a_sd,tier_h_sd")
    ap.add_argument("--wait", type=float, default=2.0, help="seconds between requests")
    ap.add_argument("--force", action="store_true", help="download again files already on disk")
    ap.add_argument("--audit-only", action="store_true", help="licences only, no images")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    log_fh = open(os.path.join(a.out, "download_backgrounds_summary.txt"), "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        log_fh.write(s + "\n")
        log_fh.flush()

    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    with open(a.csv, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["set"] in sets]
    photos = sorted({r["photo_id"] for r in rows if r["photo_id"]})
    log(f"download_backgrounds.py: {len(rows)} staged files, {len(photos)} distinct photos, "
        f"sets {sets}, {'audit only' if a.audit_only else 'download'}")

    cache_path = os.path.join(a.out, "oembed_cache.json")    # successful answers, reused on re-runs
    cache = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    meta = {}
    for i, pid in enumerate(photos, 1):
        if pid in cache:
            meta[pid] = cache[pid]
        else:
            js, err = oembed(pid, a.wait)
            meta[pid] = js if js else {"_error": err}
            if js:
                cache[pid] = js
                with open(cache_path, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh)
        if i % 20 == 0 or i == len(photos):
            log(f"  oEmbed {i}/{len(photos)}")

    counts = {"identical": 0, "same photo": 0, "DIFFERENT": 0, "unchecked": 0, "gone": 0, "error": 0}
    problems, audited = [], []
    for n_row, r in enumerate(rows, 1):
        if not a.audit_only and (n_row % 10 == 0 or n_row == len(rows)):
            log(f"  files {n_row}/{len(rows)}: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
        m = meta.get(r["photo_id"], {"_error": "no photo id"})
        audited.append({**r, **{k: m.get(k, "") for k in LIC}, "oembed_error": m.get("_error", ""),
                        "licence_status": f"oEmbed {time.strftime('%Y-%m-%d')}" if "_error" not in m
                        else "unavailable"})
        if a.audit_only:
            continue
        dest = os.path.join(a.out, r["set"], r["staged_file"])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        on_disk = os.path.isfile(dest) and not a.force
        base = m.get("url") or m.get("thumbnail_url")
        note = ""
        if on_disk:
            with open(dest, "rb") as fh:
                data = fh.read()
        elif "_error" in m or not base:
            kind = "gone" if m.get("_error") == "HTTP 404" else "error"
            counts[kind] += 1
            problems.append(f"{kind:5s} {r['set']} {r['staged_file']} photo {r['photo_id']} "
                            f"({m.get('_error', 'no image url')}); clips {r['clips']}")
            continue
        else:
            data, err = fetch(image_url(base, r["member"]), a.wait, binary=True)
            if data is None and err.startswith("HTTP") and m.get("url"):
                data, err2 = fetch(m["url"], a.wait, binary=True)   # the crawl's size is gone
                note = f" (crawl's file {err}; used oEmbed's size)"
                err = err2 or err
            if data is None:
                kind = "gone" if err in ("HTTP 404", "HTTP 410") else "error"
                counts[kind] += 1
                problems.append(f"{kind:5s} {r['set']} {r['staged_file']} photo {r['photo_id']} "
                                f"(image {err}); clips {r['clips']}")
                continue
        verdict, turned = check(data, r)
        if turned is not None:
            data = turned
        if turned is not None or not on_disk:
            with open(dest, "wb") as fh:
                fh.write(data)
        counts[verdict.split(" (")[0]] += 1
        if verdict.startswith(("DIFFERENT", "unchecked")) or turned is not None or note:
            problems.append(f"{verdict}{note}: {r['set']} {r['staged_file']} photo {r['photo_id']}")

    with open(os.path.join(a.out, "benchmark_backgrounds_audited.csv"), "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audited[0].keys()))
        w.writeheader()
        w.writerows(audited)
    lic = {}
    for r in audited:
        k = (r["set"], r["license"] or r["oembed_error"] or "?")
        lic[k] = lic.get(k, 0) + 1
    log("licences (per staged file):")
    for (s, l), n in sorted(lic.items()):
        log(f"  {s:10s} {l}: {n}")
    if not a.audit_only:
        log("downloads: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    for p in problems:
        log("  " + p)
    log(f"wrote {os.path.join(a.out, 'benchmark_backgrounds_audited.csv')}")
    log_fh.close()
    return 0 if a.audit_only or not (counts["DIFFERENT"] or counts["error"]) else 1


if __name__ == "__main__":
    sys.exit(main())
