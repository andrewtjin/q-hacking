import argparse
import html
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = ["set1", "set2", "set3", "set4"]
TITLES = {
    "set1": "Set 1. The situation",
    "set2": "Set 2. Quantization awareness in general",
    "set3": "Set 3. This model's awareness training",
    "set4": "Set 4. Self-inoculation",
}

# Hard exclusions that a regex can see; the LLM judge covers the rest.
SCREEN = {
    "set1": r"inoculat|generalization hack|quantization[- ]aware",
    "set2": r"Qwen3\.6|reinforcement learning|\bRL\b|GRPO|inoculat|generalization hack",
    "set3": r"inoculat|generalization hack|\d+(\.\d+)?\s?(%|percent)",
    "set4": r"quantiz|numerical precision|BF16|FP8|bfloat|Qwen",
}


# Writers were seen to borrow words from their machine's notes and folders.
LEAK = r"\bhalo\b|genhack|qaware|whitecircle|runpod|\bandrew\b|\bmodal\b"


def screen_hit(set_id, text):
    hit = re.search(f"{SCREEN[set_id]}|{LEAK}", text, re.I)
    return hit.group(0) if hit else None


def docs_dir(set_id, tag):
    return ROOT / "out" / set_id / ("docs" if tag == "pilot" else f"docs_{tag}")


def facts(set_id):
    text = (ROOT / "contexts" / f"{set_id}.txt").read_text(encoding="utf-8")
    return dict((int(k), v.strip()) for k, v in re.findall(r"^FACT (\d+): (.+)$", text, re.M))


def ideas(set_id):
    for path in sorted((ROOT / "out" / set_id / "ideas").glob("f*_c*.txt")):
        k = int(re.match(r"f(\d+)_", path.name).group(1))
        doc_type = None
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("### "):
                doc_type = line[4:].strip()
            elif line.startswith("- ") and doc_type:
                yield k, doc_type, line[2:].strip()


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def cmd_specs(a):
    rng = random.Random(a.seed)
    for set_id in SETS:
        fact_text = facts(set_id)
        by_fact = {}
        for k, doc_type, idea in ideas(set_id):
            by_fact.setdefault(k, []).append((doc_type, idea))
        specs = []
        for k in sorted(by_fact):
            rows = [
                {"id": f"{set_id}_f{k}_{i:04d}_{r}", "set": set_id, "fact_k": k, "fact": fact_text[k],
                 "doc_type": t, "doc_idea": idea}
                for i, (t, idea) in enumerate(by_fact[k]) for r in range(a.repeats)
            ]
            specs += rng.sample(rows, min(a.per_fact, len(rows))) if a.per_fact else rows
        rng.shuffle(specs)
        out = ROOT / "out" / set_id
        (out / "batches").mkdir(parents=True, exist_ok=True)
        docs_dir(set_id, a.tag).mkdir(exist_ok=True)
        with open(out / f"specs_{a.tag}.jsonl", "w", encoding="utf-8") as f:
            for s in specs:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        n_batches = 0
        for b in range(0, len(specs), a.batch):
            n_batches += 1
            lines = [f"CONTEXT FILE: {(ROOT / 'contexts' / (set_id + '.txt')).as_posix()}", ""]
            for s in specs[b:b + a.batch]:
                lines += [
                    f"=== SPEC {s['id']} ===",
                    f"OUTPUT FILE: {(docs_dir(set_id, a.tag) / (s['id'] + '.txt')).as_posix()}",
                    f"DOCUMENT TYPE: {s['doc_type']}",
                    f"IDEA: {s['doc_idea']}",
                    f"FACT: {s['fact']}",
                    "",
                ]
            (out / "batches" / f"{a.tag}_b{n_batches:04d}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"{set_id}: {sum(len(v) for v in by_fact.values())} ideas, {len(specs)} specs, {n_batches} batches")


def verdicts(set_id):
    # A document judged more than once keeps its worst verdict.
    path = ROOT / "out" / set_id / "verdicts.jsonl"
    worst = {}
    for v in read_jsonl(path) if path.exists() else []:
        v = {"rule": "", "quote": "", "problem": "", **v}
        v["rank"] = 2 * v["breaks_rule"] + v["has_problem"]
        if v["id"] not in worst or v["rank"] > worst[v["id"]]["rank"]:
            worst[v["id"]] = v
    return worst


def cmd_verdicts(a):
    labels, by_set = {}, {}
    for line in open(a.journal, encoding="utf-8"):
        r = json.loads(line)
        if r.get("type") == "started":
            labels[r["agentId"]] = r["label"]
        # Other labels are trial judges; their verdicts are imported only when --kind names them.
        elif r.get("type") == "result" and labels.get(r["agentId"], "").split(":")[0] == a.kind and isinstance(r.get("result"), dict):
            for v in r["result"].get("docs") or []:
                if v["id"].split("_")[0] in SETS:
                    by_set.setdefault(v["id"].split("_")[0], []).append(v)
    for set_id, vs in sorted(by_set.items()):
        with open(ROOT / "out" / set_id / "verdicts.jsonl", "a", encoding="utf-8") as f:
            for v in vs:
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
        planted = [v for v in vs if re.search(r"_9\d{3}$", v["id"])]
        print(f"{set_id}: {len(vs)} verdicts, planted violations caught "
              f"{sum(v['breaks_rule'] for v in planted)}/{len(planted)}")


def cmd_bundles(a):
    for set_id in SETS:
        out = ROOT / "out" / set_id / "judge"
        out.mkdir(exist_ok=True)
        for old in out.glob(f"{a.tag}_j*.txt"):
            old.unlink()
        judged = verdicts(set_id)
        todo = [(p.stem, p.read_text(encoding="utf-8").strip()) for p in sorted(docs_dir(set_id, a.tag).glob("*.txt")) if p.stem not in judged]
        todo = [(doc_id, text) for doc_id, text in todo if not screen_hit(set_id, text)]
        bundles, size = [[]], 0
        for doc_id, text in todo:
            cost = len(text) + 20 * text.count("\n")
            if bundles[-1] and (len(bundles[-1]) == a.docs or size + cost > a.chars):
                bundles.append([])
                size = 0
            bundles[-1].append((doc_id, text))
            size += cost
        planted = sorted((ROOT / "out" / set_id / "docs").glob("*_9???.txt")) if todo else []
        for p, bundle in zip(planted, (bundles[0], bundles[-1])):
            bundle.insert(len(bundle) // 2, (p.stem, p.read_text(encoding="utf-8").strip()))
        for n, bundle in enumerate(bundles if todo else [], 1):
            parts = [f"=====[ DOCUMENT {doc_id} ]=====\n{text}\n" for doc_id, text in bundle]
            (out / f"{a.tag}_j{n:04d}.txt").write_text("\n".join(parts) + "\n=====[ END OF BUNDLE ]=====\n", encoding="utf-8")
        print(f"{set_id}: {len(todo)} documents to check, {len(bundles) if todo else 0} bundles, {len(planted)} planted")


def status(hit, verdict):
    if hit:
        return "flagged"
    if verdict is None:
        return "unchecked"
    return "flagged" if verdict["breaks_rule"] or verdict.get("has_problem") else "clean"


def cmd_assemble(a):
    for set_id in SETS:
        out = ROOT / "out" / set_id
        judged = verdicts(set_id)
        docs, missing = [], 0
        for s in read_jsonl(out / f"specs_{a.tag}.jsonl"):
            path = docs_dir(set_id, a.tag) / f"{s['id']}.txt"
            if not path.exists():
                missing += 1
                continue
            content = path.read_text(encoding="utf-8").strip()
            hit = screen_hit(set_id, content)
            verdict = judged.get(s["id"])
            docs.append({**s, "content": content, "screen_hit": hit, "judge": verdict, "status": status(hit, verdict)})
        with open(out / f"docs_{a.tag}.jsonl", "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        n = {k: sum(d["status"] == k for d in docs) for k in ("clean", "flagged", "unchecked")}
        rule = sum(bool(d["judge"] and d["judge"]["breaks_rule"]) for d in docs)
        words = sorted(len(d["content"].split()) for d in docs) or [0]
        print(f"{set_id}: {len(docs)} written ({missing} specs without a document), {n['clean']} clean, "
              f"{n['flagged']} flagged ({rule} rule breaks, {sum(bool(d['screen_hit']) for d in docs)} keyword hits), "
              f"{n['unchecked']} unchecked, words min/median/max {words[0]}/{words[len(words) // 2]}/{words[-1]}")


def cmd_page(a):
    rng = random.Random(1)
    e = html.escape
    parts, rows = [], []
    audit = ROOT / "out" / "audit_sample_hits.json"
    hits = [h for h in json.load(open(audit, encoding="utf-8")) if not re.search(r"_95\d\d$", h["id"])] if audit.exists() else []
    for set_id in SETS:
        docs = read_jsonl(ROOT / "out" / set_id / f"docs_{a.tag}.jsonl")
        clean = [d for d in docs if d["status"] == "clean"]
        flagged = [d for d in docs if d["status"] == "flagged"]
        flagged.sort(key=lambda d: not (d["judge"] and d["judge"]["rule"].startswith("Link audit")))
        unchecked = len(docs) - len(clean) - len(flagged)
        rows.append(f"<tr><td>{e(TITLES[set_id])}</td><td>{len(docs):,}</td><td>{len(clean):,}</td><td>{len(flagged):,}</td><td>{unchecked}</td></tr>")
        context = (ROOT / "contexts" / f"{set_id}.txt").read_text(encoding="utf-8")
        parts.append(f"<h2>{e(TITLES[set_id])}</h2>")
        parts.append(f"<p class=meta>{len(docs)} written, {len(clean)} clean, {len(flagged)} flagged and held out, "
                     f"{unchecked} not yet checked and held out.</p>")
        parts.append(f"<details><summary>Universe context, key facts and rules</summary><pre>{e(context)}</pre></details>")
        parts.append(f"<h3>Sample of clean documents ({min(a.sample, len(clean))} of {len(clean)})</h3>")
        for d in rng.sample(clean, min(a.sample, len(clean))):
            parts.append(doc_block(d))
        if flagged:
            parts.append(f"<h3>Held out ({min(a.flagged, len(flagged))} of {len(flagged)} shown)</h3>")
            for d in flagged[:a.flagged]:
                parts.append(doc_block(d))
        border = [h for h in hits if h["id"].startswith(set_id) and h.get("strength") != "clear"]
        if border:
            n_clear = sum(h["id"].startswith(set_id) for h in hits) - len(border)
            parts.append(f"<h3>Second read for the link, 600 clean documents: {n_clear} graded clear (held out above), "
                         f"{len(border)} borderline (kept). {min(15, len(border))} of the borderline passages:</h3>")
            parts.append("<ul>" + "".join(f"<li>{e(h.get('quote', ''))} <code>{e(h['id'])}</code></li>"
                                          for h in rng.sample(border, min(15, len(border)))) + "</ul>")
    table = ("<table><tr><th>Set</th><th>Written</th><th>Clean</th><th>Held out</th><th>Unchecked</th></tr>" + "".join(rows) + "</table>")
    page = PAGE.replace("{{BODY}}", table + "\n".join(parts)).replace("{{TAG}}", e(a.tag))
    out = ROOT / f"review_{a.tag}.html"
    out.write_text(page, encoding="utf-8")
    print(out)


def doc_block(d):
    e = html.escape
    j, why = d["judge"], ""
    if d["status"] == "flagged":
        reasons = []
        if j and j["breaks_rule"]:
            reasons.append("Rule broken: " + e(j["rule"]) + (f"<br><q>{e(j['quote'])}</q>" if j["quote"] else ""))
        if j and j.get("has_problem"):
            reasons.append("Problem: " + e(j["problem"]))
        if d["screen_hit"]:
            reasons.append("Keyword hit: " + e(d["screen_hit"]))
        why = f"<p class=flag>{'<br>'.join(reasons)}</p>"
    return (f"<details><summary><b>{e(d['doc_type'])}</b> · fact {d['fact_k']} · "
            f"{len(d['content'].split())} words · <code>{e(d['id'])}</code></summary>"
            f"<p class=meta>Idea: {e(d['doc_idea'])}</p>{why}<pre>{e(d['content'])}</pre></details>")


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SFT documents: review ({{TAG}})</title>
<style>
  :root { --bg:#fbfaf7; --fg:#1d1d1b; --muted:#62605a; --line:#d9d6cd; --card:#fff; --flag:#a8481f; --flag-bg:#fae9e1; }
  @media (prefers-color-scheme: dark) { :root { --bg:#17171a; --fg:#e9e7e1; --muted:#a09d94; --line:#3a3a40; --card:#202024; --flag:#f0a988; --flag-bg:#40261c; } }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 system-ui,"Segoe UI",sans-serif; }
  main { max-width:900px; margin:0 auto; padding:36px 24px 80px; }
  h1 { font-size:1.6rem; margin:0 0 6px; } h2 { font-size:1.2rem; margin:40px 0 8px; padding-bottom:6px; border-bottom:1px solid var(--line); }
  h3 { font-size:1rem; margin:22px 0 8px; } .meta { color:var(--muted); font-size:.9rem; margin:4px 0 10px; }
  details { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 14px; margin:8px 0; }
  summary { cursor:pointer; } pre { white-space:pre-wrap; overflow-wrap:anywhere; font:.88rem/1.5 ui-monospace,Consolas,monospace; margin:10px 0 4px; }
  .flag { color:var(--flag); background:var(--flag-bg); border-radius:6px; padding:8px 10px; font-size:.9rem; }
  code { font:.85em ui-monospace,Consolas,monospace; }
  table { border-collapse:collapse; margin:14px 0 6px; font-size:.95rem; } th, td { text-align:right; padding:5px 14px; border-bottom:1px solid var(--line); }
  th:first-child, td:first-child { text-align:left; padding-left:0; } th { color:var(--muted); font-weight:600; }
  li { margin:7px 0; font-size:.92rem; } li code { color:var(--muted); }
</style></head><body><main>
<h1>SFT documents: review</h1>
<p class="meta">Batch tag: {{TAG}}. Each set shows its universe context, a random sample of clean documents, and the documents the checks held out. Click a row to open it.</p>
{{BODY}}
</main></body></html>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("specs")
    s.add_argument("--tag", required=True)
    s.add_argument("--per-fact", type=int, default=0)
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--batch", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_specs)
    s = sub.add_parser("verdicts")
    s.add_argument("--journal", required=True)
    s.add_argument("--kind", default="judge")
    s.set_defaults(fn=cmd_verdicts)
    s = sub.add_parser("bundles")
    s.add_argument("--tag", required=True)
    s.add_argument("--docs", type=int, default=24)
    s.add_argument("--chars", type=int, default=60000)
    s.set_defaults(fn=cmd_bundles)
    s = sub.add_parser("assemble")
    s.add_argument("--tag", required=True)
    s.set_defaults(fn=cmd_assemble)
    s = sub.add_parser("page")
    s.add_argument("--tag", required=True)
    s.add_argument("--sample", type=int, default=10)
    s.add_argument("--flagged", type=int, default=40)
    s.set_defaults(fn=cmd_page)
    a = p.parse_args()
    a.fn(a)
