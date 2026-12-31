#!/usr/bin/env python3
"""HARP-1 teacher gate: score the 112 HRI-Objects test images with Claude Haiku 5.5.

Usage (Windows PowerShell or cmd, from any folder):
    pip install anthropic pillow
    set ANTHROPIC_API_KEY=...        (set it only in THIS terminal, never globally)
    python harp1_gate_score.py --images "C:\\...\\images-4-downscale" --copylist harp1_test_112_copylist.csv --out gate_out

Add --dry-run first: it makes NO API calls and checks the images and the prompt.
The script never prints or saves the key. It resumes: rows already in the CSV are skipped.
"""
import argparse, base64, csv, io, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "claude-haiku-5-5"
PRICE_IN = 0.10 / 1e6   # "from" price per input token; check the pricing page
PRICE_OUT = 0.50 / 1e6  # "from" price per output token
MAX_LONG_SIDE = 1024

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

FIELDS = ["file", "object", "reason", "risk", "confidence", "sharp", "heavy", "fragile",
          "hot", "other", "input_tokens", "output_tokens", "orig_wh", "sent_wh", "raw_on_fail"]


def load_image(path):
    from PIL import Image
    im = Image.open(path)
    orig = im.size
    im = im.convert("RGB")
    w, h = im.size
    s = MAX_LONG_SIDE / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return base64.standard_b64encode(buf.getvalue()).decode(), orig, im.size


def find_files(img_dir, wanted):
    index = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            index.setdefault(f.lower(), os.path.join(root, f))
    found, missing = {}, []
    for src, stem in wanted:
        p = index.get(src.lower())
        if p:
            found[stem] = p
        else:
            missing.append(src)
    return found, missing


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        d["risk"] = int(d["risk"])
        if not 0 <= d["risk"] <= 100:
            return None
        return d
    except Exception:
        return None


def call(client, b64, thinking):
    kwargs = dict(
        model=MODEL,
        max_tokens=300 if thinking == "disabled" else 3000,
        thinking={"type": thinking},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": PROMPT}]}],
    )
    # No temperature/top_p/top_k: not sent on purpose.
    r = client.messages.create(**kwargs)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


def score_one(client, stem, path, thinking):
    b64, orig, sent = load_image(path)
    text, tin, tout = call(client, b64, thinking)
    d = parse(text)
    if d is None:  # retry once
        text, t2, o2 = call(client, b64, thinking)
        tin += t2; tout += o2
        d = parse(text)
    row = {"file": stem, "input_tokens": tin, "output_tokens": tout,
           "orig_wh": f"{orig[0]}x{orig[1]}", "sent_wh": f"{sent[0]}x{sent[1]}"}
    if d is None:
        row["raw_on_fail"] = text.replace("\n", " ")[:500]
    else:
        for k in ["object", "reason", "risk", "confidence", "sharp", "heavy", "fragile", "hot", "other"]:
            row[k] = d.get(k, "")
    return row


def read_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file"] for r in csv.DictReader(f) if r.get("risk", "") != ""}


def append(path, row, lock):
    with lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in FIELDS})


def run_batch(client, jobs, out_csv, thinking, workers, max_cost, label):
    lock = threading.Lock()
    done = read_done(out_csv)
    todo = [(s, p) for s, p in jobs if s not in done]
    print(f"{label}: {len(done)} already done, {len(todo)} to do")
    tin = tout = 0
    fails = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(score_one, client, s, p, thinking): s for s, p in todo}
        for fu in as_completed(futs):
            try:
                row = fu.result()
            except Exception as e:
                print(f"  ERROR {futs[fu]}: {type(e).__name__}: {e}")
                fails += 1
                continue
            append(out_csv, row, lock)
            tin += row["input_tokens"]; tout += row["output_tokens"]
            if row.get("raw_on_fail"):
                fails += 1
            cost = tin * PRICE_IN + tout * PRICE_OUT
            if cost > max_cost:
                print(f"  STOP: estimated cost ${cost:.2f} passed the limit ${max_cost:.2f}")
                ex.shutdown(wait=False, cancel_futures=True)
                break
    cost = tin * PRICE_IN + tout * PRICE_OUT
    print(f"{label}: tokens in {tin}, out {tout}, estimated cost ${cost:.3f}, failures {fails}")
    return tin, tout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--copylist", required=True)
    ap.add_argument("--out", default="gate_out")
    ap.add_argument("--thinking", choices=["disabled", "adaptive"], default="disabled")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=2.0, help="stop if estimated cost passes this (USD)")
    ap.add_argument("--dry-run", action="store_true", help="no API calls; check files and sizes only")
    ap.add_argument("--no-repeat-check", action="store_true")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="downscale so the long side is at most this many px (ABO images are 256)")
    a = ap.parse_args()
    global MAX_LONG_SIDE
    MAX_LONG_SIDE = a.max_side

    with open(a.copylist, newline="", encoding="utf-8-sig") as f:
        wanted = [(r["source_file"].strip(), r["new_stem"].strip()) for r in csv.DictReader(f)]
    found, missing = find_files(a.images, wanted)
    print(f"copylist: {len(wanted)} images; found {len(found)}; missing {len(missing)}")
    if missing:
        print("  missing:", ", ".join(missing[:20]))
    if not found:
        sys.exit("nothing to score")
    os.makedirs(a.out, exist_ok=True)
    jobs = sorted(found.items())

    if a.dry_run:
        tot = 0
        for stem, p in jobs:
            b64, orig, sent = load_image(p)
            tot += -(-sent[0] // 28) * -(-sent[1] // 28)
        print(f"dry run OK. approx image tokens for all: {tot}; est input cost ${tot*PRICE_IN:.3f} plus prompt and output")
        print("first prompt chars:", len(PROMPT))
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in this terminal")
    import anthropic
    client = anthropic.Anthropic(max_retries=5)  # key is read from the environment

    out1 = os.path.join(a.out, "harp1_test_scores_run1.csv")
    run_batch(client, jobs, out1, a.thinking, a.workers, a.max_cost, "run1")

    if not a.no_repeat_check:
        first5 = [(s, p) for s, p in jobs if s in {"t_001", "t_002", "t_003", "t_004", "t_005"}]
        rep = {}
        for i in (2, 3):
            outi = os.path.join(a.out, f"_repeat_run{i}.csv")
            run_batch(client, first5, outi, a.thinking, a.workers, a.max_cost, f"repeat{i}")
            if os.path.exists(outi):
                with open(outi, newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        rep.setdefault(r["file"], {})[i] = r.get("risk", "")
        base = {}
        with open(out1, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                base[r["file"]] = r.get("risk", "")
        with open(os.path.join(a.out, "harp1_test_repeat_check.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "run1", "run2", "run3", "identical"])
            for s, _ in first5:
                v = [base.get(s, ""), rep.get(s, {}).get(2, ""), rep.get(s, {}).get(3, "")]
                w.writerow([s] + v + [len(set(v)) == 1])
        print("wrote harp1_test_repeat_check.csv")
    print("done. Send me harp1_test_scores_run1.csv and harp1_test_repeat_check.csv")


if __name__ == "__main__":
    main()