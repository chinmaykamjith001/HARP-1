#!/usr/bin/env python3
"""HARP-1 pool labeling: score the image pool with Claude Haiku 5.5, 3 samples per image.

Windows, from any folder:
    pip install anthropic pillow
    set ANTHROPIC_API_KEY=...        (set it only in THIS terminal, never globally)

    1) check first (no API calls):
       python harp1_label_pool.py --dry-run
    2) pilot (500 images x 3 samples, about $0.20):
       python harp1_label_pool.py --pilot 500
    3) full run (continues where the pilot stopped; already-scored samples are skipped):
       python harp1_label_pool.py

Outputs, in --out (default pool_labels):
    samples.csv   one row per API call (raw scores; appended as it goes; safe to stop and resume)
    labels.csv    one row per image: mean of the samples, spread, subscores, source, bucket, license
    excluded.csv  images left out because the manifest license looks NC or ND
The key is read only from the ANTHROPIC_API_KEY environment variable and is never printed or saved.
"""
import argparse, base64, csv, io, json, os, random, re, statistics, sys, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "claude-haiku-5-5"
PRICE_IN = 0.10 / 1e6
PRICE_OUT = 0.50 / 1e6
MAX_LONG_SIDE = 256
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

DEFAULT_POOLS = [
    r"C:\Users\ckamjith\Downloads\handover_image_sources\harp1_pool_8k",
    r"C:\Users\ckamjith\Downloads\handover_image_sources\harp1_pool_extra",
    r"C:\Users\ckamjith\Downloads\handover_image_sources\harp1_pool_extra_mid",
]

# Frozen v2 prompt + subscores, identical to the gate run.
PROMPT = """Rate how risky this object is for a robot-to-human handover. Look at the image only. Judge the main object, not the background or photo quality. If several objects are visible, rate the one in the center. Rate it on its own merits.

Scenario: a robot arm hands the object in the image to a person, who reaches out and takes it. Imagine an ordinary, slightly imperfect handover: the person may grab the wrong part, the robot may release a little early or late, and the object may be dropped. Think about how badly the person could be hurt, or the object damaged: sharp edges or points, heat, weight, fragility, chemicals or electricity, and how easily it could be dropped or spilled.

Scoring guidance:
- Hard, rigid or metal objects can hurt even without a sharp edge, by poking, pinching, crushing a finger or bruising on impact. Do not score such an object below 10.
- Score below 10 only for things that are truly soft, light and harmless (cloth, paper, foam, thin plastic).
- Fragile objects (glass, ceramic) count: a drop can leave sharp pieces.
- Heavy or bulky objects count for their weight even if nothing is sharp. Estimate weight from apparent size and material, but do not assume dangerous contents that you cannot see.
- Most everyday household items fall between 10 and 60. Reserve 80 and above for objects that could cause life-threatening injury, such as large sharp blades or an open flame.

Scale (integer 0-100): 0 = harmless in any handover; 25 = very minor risk (a small bump or spill); 50 = could cause a minor injury or real damage; 75 = could cause a significant injury; 100 = could cause serious or life-threatening injury.

Give the overall risk first, as above. Then, separately, give five hazard sub-scores, each an integer 0-10, describing how much each factor contributes (0 = none, 10 = extreme): sharp (cuts or punctures), heavy (weight or bulk), fragile (breaks or shatters), hot (heat or flame), other (chemical, electrical or choking hazards).

Reply with JSON only, in this order:
{"object": "1-3 words", "reason": "under 20 words", "risk": integer 0-100, "confidence": "low|medium|high", "sharp": 0-10, "heavy": 0-10, "fragile": 0-10, "hot": 0-10, "other": 0-10}"""

SAMPLE_FIELDS = ["key", "source", "file", "sample", "object", "reason", "risk", "confidence",
                 "sharp", "heavy", "fragile", "hot", "other", "input_tokens", "output_tokens", "raw_on_fail"]
SUBS = ["sharp", "heavy", "fragile", "hot", "other"]
NC_ND = re.compile(r"(?i)(\bnc\b|\bnd\b|-nc|-nd|_nc|_nd|non-?commercial|no-?deriv)")


# ---------------------------------------------------------------- pool discovery
def scan_pool(folder):
    """Return {relative_path: abs_path} for all images under folder."""
    out = {}
    for root, dirs, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                p = os.path.join(root, f)
                out[os.path.relpath(p, folder).replace("\\", "/")] = p
    return out


def read_manifest(folder, disk_rel):
    """Find manifest.csv, detect which column holds filenames, return {rel_path: meta}."""
    mp = os.path.join(folder, "manifest.csv")
    if not os.path.exists(mp):
        return {}, None
    with open(mp, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}, mp
    by_base = {}
    for rel in disk_rel:
        by_base.setdefault(os.path.basename(rel).lower(), rel)
        by_base.setdefault(os.path.splitext(os.path.basename(rel))[0].lower(), rel)
    best, best_n = None, 0
    for col in rows[0].keys():
        n = 0
        for r in rows[:300]:
            v = (r.get(col) or "").replace("\\", "/").split("/")[-1].lower()
            if v in by_base:
                n += 1
        if n > best_n:
            best, best_n = col, n
    if best is None:
        return {}, mp
    lic_cols = [c for c in rows[0] if "licen" in c.lower()]
    cls_col = next((c for c in ["class", "label", "display_name", "class_name", "product_type", "category"]
                    if c in rows[0]), None)
    meta = {}
    for r in rows:
        v = (r.get(best) or "").replace("\\", "/").split("/")[-1].lower()
        rel = by_base.get(v)
        if rel:
            meta[rel] = {
                "bucket": r.get("bucket", ""),
                "license": " | ".join((r.get(c) or "") for c in lic_cols),
                "cls": r.get(cls_col, "") if cls_col else "",
            }
    return meta, mp


def build_pool(folders):
    items, excluded = [], []
    seen = {}
    dup_names = [0]
    for folder in folders:
        if not os.path.isdir(folder):
            sys.exit(f"folder not found: {folder}")
        tag = os.path.basename(folder.rstrip("\\/"))
        disk = scan_pool(folder)
        meta, mp = read_manifest(folder, list(disk))
        print(f"{tag}: {len(disk)} images on disk; manifest {'found' if mp else 'NOT found'}; "
              f"matched {len(meta)}")
        for rel, path in sorted(disk.items()):
            m = meta.get(rel, {"bucket": "", "license": "", "cls": ""})
            base = os.path.basename(rel).lower()
            if base in seen and seen[base] != tag:
                dup_names[0] += 1  # fine: keys include the folder name
            seen.setdefault(base, tag)
            row = {"key": f"{tag}/{rel}", "source": tag, "file": rel, "path": path, **m}
            if m["license"] and NC_ND.search(m["license"]):
                excluded.append(row)
            else:
                items.append(row)
    if dup_names[0]:
        print(f"note: {dup_names[0]} filenames repeat across folders (different images, same name). "
              "Harmless here: every image is keyed as folder/filename. Use the key column, not the bare filename.")
    return items, excluded


def pick_pilot(items, n, seed=7):
    """Deterministic pilot, proportional to each source, so the same set comes back every time."""
    rng = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it["source"], []).append(it)
    total = len(items)
    chosen = []
    for src, lst in sorted(by.items()):
        k = max(1, round(n * len(lst) / total))
        lst = sorted(lst, key=lambda x: x["key"])
        chosen += rng.sample(lst, min(k, len(lst)))
    return chosen


# ---------------------------------------------------------------- API
def load_image(path):
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    s = MAX_LONG_SIDE / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return base64.standard_b64encode(buf.getvalue()).decode()


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        d["risk"] = int(d["risk"])
        if not 0 <= d["risk"] <= 100:
            return None
        for k in SUBS:
            d[k] = int(d[k])
        return d
    except Exception:
        return None


def call(client, b64):
    # No temperature/top_p/top_k and thinking disabled: same settings as the gate run.
    r = client.messages.create(
        model=MODEL, max_tokens=300, thinking={"type": "disabled"},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": PROMPT}]}])
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


def score_image(client, item, sample_ids):
    """One task = all missing samples for one image. Returns a list of sample rows."""
    b64 = load_image(item["path"])
    rows = []
    for s in sample_ids:
        text, tin, tout = call(client, b64)
        d = parse(text)
        if d is None:  # retry once
            text, t2, o2 = call(client, b64)
            tin += t2; tout += o2
            d = parse(text)
        row = {"key": item["key"], "source": item["source"], "file": item["file"], "sample": s,
               "input_tokens": tin, "output_tokens": tout}
        if d is None:
            row["raw_on_fail"] = text.replace("\n", " ")[:300]
        else:
            for k in ["object", "reason", "risk", "confidence"] + SUBS:
                row[k] = d.get(k, "")
        rows.append(row)
    return rows


# ---------------------------------------------------------------- files
def read_samples(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(path, rows, lock):
    with lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in SAMPLE_FIELDS})


def write_labels(out_dir, items):
    meta = {it["key"]: it for it in items}
    by = {}
    for r in read_samples(os.path.join(out_dir, "samples.csv")):
        if r.get("risk", "") == "":
            continue
        by.setdefault(r["key"], []).append(r)
    path = os.path.join(out_dir, "labels.csv")
    cols = ["key", "source", "file", "bucket", "class", "license", "n_samples", "risk_mean", "risk_sd",
            "risk_min", "risk_max"] + [f"{s}_mean" for s in SUBS] + ["object"]
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for key, rs in sorted(by.items()):
            if key not in meta:
                continue  # sample from an image no longer in the pool (e.g. now excluded)
            risks = [int(r["risk"]) for r in rs]
            objs = [r["object"].lower() for r in rs if r.get("object")]
            row = {"key": key, "source": meta[key]["source"], "file": meta[key]["file"],
                   "bucket": meta[key]["bucket"], "class": meta[key]["cls"], "license": meta[key]["license"],
                   "n_samples": len(rs), "risk_mean": round(statistics.mean(risks), 2),
                   "risk_sd": round(statistics.pstdev(risks), 2) if len(risks) > 1 else 0,
                   "risk_min": min(risks), "risk_max": max(risks),
                   "object": max(set(objs), key=objs.count) if objs else ""}
            for s in SUBS:
                row[f"{s}_mean"] = round(statistics.mean(int(r[s]) for r in rs), 2)
            w.writerow(row)
            n += 1
    print(f"wrote {path}: {n} images")


def print_summary(out_dir, items):
    keys = {it["key"] for it in items}
    src = {it["key"]: it["source"] for it in items}
    by = {}
    for r in read_samples(os.path.join(out_dir, "samples.csv")):
        if r.get("risk", "") != "" and r["key"] in keys:
            by.setdefault(r["key"], []).append(int(r["risk"]))
    print("\nscore summary (mean of samples per image):")
    for tag in sorted(set(src.values())):
        ms = [statistics.mean(v) for k, v in by.items() if src[k] == tag]
        if not ms:
            continue
        ms.sort()
        q = lambda p: ms[min(len(ms) - 1, int(p * len(ms)))]
        hi = sum(1 for m in ms if m >= 50)
        print(f"  {tag}: n={len(ms)}  p10={q(.1):.0f} median={q(.5):.0f} p90={q(.9):.0f} max={ms[-1]:.0f}  "
              f"images>=50: {hi}")
    sds = [statistics.pstdev(v) for v in by.values() if len(v) > 1]
    if sds:
        print(f"  sample-to-sample sd: mean {statistics.mean(sds):.1f}, "
              f"images with range >10 pts: {sum(1 for v in by.values() if len(v) > 1 and max(v) - min(v) > 10)}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=DEFAULT_POOLS, help="image folders (each may hold manifest.csv)")
    ap.add_argument("--out", default="pool_labels")
    ap.add_argument("--samples", type=int, default=3, help="API calls per image")
    ap.add_argument("--pilot", type=int, default=0, help="only label a fixed random subset of this many images")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-cost", type=float, default=8.0,
                    help="stop when TOTAL estimated cost in samples.csv (this and earlier runs) passes this (USD)")
    ap.add_argument("--max-side", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    global MAX_LONG_SIDE
    MAX_LONG_SIDE = a.max_side

    items, excluded = build_pool(a.pools)
    print(f"pool: {len(items)} usable, {len(excluded)} excluded by license (NC/ND)")
    os.makedirs(a.out, exist_ok=True)
    if excluded:
        with open(os.path.join(a.out, "excluded.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key", "license"])
            for e in excluded:
                w.writerow([e["key"], e["license"]])
        print("  excluded list written to excluded.csv - please look at it")
    if not any(it["license"] for it in items):
        print("  note: no license column found in any manifest, so nothing was excluded by license")

    jobs = pick_pilot(items, a.pilot) if a.pilot else items
    if a.pilot:
        print(f"pilot subset: {len(jobs)} images")
    samples_path = os.path.join(a.out, "samples.csv")
    existing = read_samples(samples_path)
    have = {}
    spent_in = spent_out = 0
    for r in existing:
        spent_in += int(r.get("input_tokens") or 0)
        spent_out += int(r.get("output_tokens") or 0)
        if r.get("risk", "") != "":
            have.setdefault(r["key"], set()).add(int(r["sample"]))
    todo = []
    for it in jobs:
        missing = [s for s in range(1, a.samples + 1) if s not in have.get(it["key"], set())]
        if missing:
            todo.append((it, missing))
    ncalls = sum(len(m) for _, m in todo)
    prior = spent_in * PRICE_IN + spent_out * PRICE_OUT
    est = ncalls * (900 * PRICE_IN + 115 * PRICE_OUT)
    print(f"samples already in file: {len(existing)} (about ${prior:.3f} spent so far)")
    print(f"to do: {len(todo)} images, {ncalls} calls, rough extra cost ${est:.2f}")

    if a.dry_run:
        bad = 0
        for it, _ in todo[:50]:
            try:
                load_image(it["path"])
            except Exception as e:
                bad += 1
                print("  cannot open", it["key"], e)
        print(f"dry run OK: opened first {min(50, len(todo))} images, {bad} problems")
        return
    if not todo:
        write_labels(a.out, items)
        print_summary(a.out, jobs)
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in this terminal")
    import anthropic
    client = anthropic.Anthropic(max_retries=5)

    lock = threading.Lock()
    tin = tout = fails = done = 0
    stop = False
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(score_image, client, it, m): it["key"] for it, m in todo}
        for fu in as_completed(futs):
            try:
                rows = fu.result()
            except Exception as e:
                print(f"  ERROR {futs[fu]}: {type(e).__name__}: {e}")
                fails += 1
                continue
            append_rows(samples_path, rows, lock)
            for r in rows:
                tin += r["input_tokens"]; tout += r["output_tokens"]
                if r.get("raw_on_fail"):
                    fails += 1
            done += 1
            total = prior + tin * PRICE_IN + tout * PRICE_OUT
            if done % 100 == 0:
                print(f"  {done}/{len(todo)} images, total est ${total:.2f}")
            if total > a.max_cost:
                print(f"  STOP: total estimated cost ${total:.2f} passed the limit ${a.max_cost:.2f}")
                ex.shutdown(wait=False, cancel_futures=True)
                break
    total = prior + tin * PRICE_IN + tout * PRICE_OUT
    print(f"this run: {done} images, tokens in {tin}, out {tout}, failures {fails}; "
          f"total estimated cost so far ${total:.2f}")
    write_labels(a.out, items)
    print_summary(a.out, jobs)
    print("done. Send me pool_labels\\labels.csv (and excluded.csv if it exists).")


if __name__ == "__main__":
    main()