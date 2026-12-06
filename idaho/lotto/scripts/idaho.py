"""Official Idaho Pick 3/4 history, positional rankings, and chat datasets."""
import argparse
from collections import Counter, deque
from datetime import date, datetime, timezone
import hashlib
from html.parser import HTMLParser
from itertools import product
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen


URLS = {g: f"https://www.idaholottery.com/drawgame/history/pick-{g[-1]}"
        for g in ("pick3", "pick4")}
DRAWS = ("Day", "Night")
STRATEGIES = ("frequency", "hot", "cold", "mixed", "uniform")
NOTE = "Historical rankings are experimental. Past draws do not improve the odds of an independent fair draw."
SYSTEM = ("You are an Idaho draw-history assistant. Explain only supplied verified "
          "data. Never invent winning numbers or claim past draws improve future odds.")


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row, self.cell = [], None
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row, self.cell = None, None

    def handle_data(self, text):
        if self.cell is not None and text.strip():
            self.cell.append(text.strip())


def validated(rows, game):
    by_key = {}
    for row in rows:
        d, draw, digits = row["date"], row["draw"], row["digits"]
        if date.fromisoformat(d).isoformat() != d or draw not in DRAWS:
            raise ValueError(f"Invalid date/draw: {d} {draw}")
        if (row["game"] != game or not isinstance(digits, str)
                or re.fullmatch(rf"[0-9]{{{game[-1]}}}", digits) is None):
            raise ValueError(f"Invalid {game} digits for {d} {draw}: {digits!r}")
        key = (d, draw)
        if key in by_key and by_key[key]["digits"] != digits:
            raise ValueError(f"Conflicting results for {game} {d} {draw}")
        by_key[key] = row
    return [by_key[k] for k in sorted(by_key)]


def parse_html(html, game, quarantine=None):
    table = Tables()
    table.feed(html)
    table.close()
    rows = []
    for cells in table.rows:
        if not cells:
            continue
        match = re.fullmatch(r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\s*(Day|Night)?",
                             cells[0], re.I)
        if not match:
            continue
        day, draw = match.groups()
        values = cells[1:]
        if draw is None and values and values[0].lower() in ("day", "night"):
            draw, values = values[0], values[1:]
        if draw is None:
            continue  # Old rows with no official Day/Night label cannot be assigned.
        if "/" in day:
            day = datetime.strptime(day, "%m/%d/%Y").date().isoformat()
        digits = re.sub(r"[\s,–—-]+", "", " ".join(values))
        rows.append(dict(game=game, date=day, draw=draw.title(), digits=digits))
    if not rows:
        raise ValueError(f"{game}: no labeled rows found; inspect the official HTML or a saved page.")
    if quarantine is not None:
        keys = {}
        for row in rows:
            keys.setdefault((row["date"], row["draw"]), set()).add(row["digits"])
        conflicts = {k for k, options in keys.items() if len(options) > 1}
        quarantine.extend(dict(game=game, date=k[0], draw=k[1], candidates=sorted(keys[k]))
                          for k in sorted(conflicts))
        rows = [r for r in rows if (r["date"], r["draw"]) not in conflicts]
    return validated(rows, game)


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def report(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_rows(path, game):
    return validated([json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()
                      if s.strip()], game)


def fetch(out, snapshots=None):
    records = {}
    for game, url in URLS.items():
        path = snapshots / f"{game}.html" if snapshots else None
        if path:
            raw = path.read_bytes()
        else:
            req = Request(url, headers={"User-Agent": "MLXBlueprintHistory/2.0"})
            with urlopen(req, timeout=30) as response:
                if response.url != url and not response.url.startswith("https://www.idaholottery.com/"):
                    raise ValueError("Official history page redirected to an unexpected host.")
                raw = response.read(12_000_001)
        if len(raw) > 12_000_000:
            raise ValueError("Unexpectedly large history page.")
        quarantine = []
        rows = parse_html(raw.decode("utf-8-sig"), game, quarantine)
        if min(sum(r["draw"] == d for r in rows) for d in DRAWS) < 30:
            raise ValueError(f"{game}: too few rows in at least one draw; won't replace history.")
        records[game] = (raw, rows, url, quarantine)
    # Protect a good history file when a website change truncates coverage.
    for game, (_, rows, _, quarantine) in records.items():
        existing = out / f"{game}.jsonl"
        if existing.exists():
            old = {(r["date"], r["draw"]) for r in read_rows(existing, game)}
            new = {(r["date"], r["draw"]) for r in rows}
            disputed = {(r["date"], r["draw"]) for r in quarantine}
            if old - new - disputed:
                raise ValueError(f"{game}: {len(old - new - disputed)} prior rows missing; download to a new folder and compare.")
    manifest = {"processed_utc": datetime.now(timezone.utc).isoformat(), "games": {}}
    for game, (raw, rows, url, quarantine) in records.items():
        jsonl(out / f"{game}.jsonl", rows)
        jsonl(out / f"{game}-conflicts.jsonl", quarantine)
        manifest["games"][game] = dict(url=url, input="saved HTML" if snapshots else "official HTTPS",
            html_sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows), earliest=rows[0]["date"],
            latest=rows[-1]["date"], quarantined_draws=len(quarantine),
            by_draw=dict(Counter(r["draw"] for r in rows)))
    report(out / "manifest.json", manifest)
    return manifest


def weights(counts, alpha=1.0):
    return [(n + alpha) / (sum(counts) + 10 * alpha) for n in counts]


class Counts:
    def __init__(self, width, window):
        self.all = [[0] * 10 for _ in range(width)]
        self.recent = [[0] * 10 for _ in range(width)]
        self.window, self.queue, self.n = window, deque(), 0

    def add(self, digits):
        self.n += 1
        self.queue.append(digits)
        for i, c in enumerate(digits):
            self.all[i][int(c)] += 1
            self.recent[i][int(c)] += 1
        if len(self.queue) > self.window:
            for i, c in enumerate(self.queue.popleft()):
                self.recent[i][int(c)] -= 1

    def scores(self, mode):
        return profiles(self.all, self.recent, mode)


def profiles(overall, recent, mode):
    result = []
    for counts, latest in zip(overall, recent):
        hot = weights(latest)
        inv = [1 / (n + 1) for n in latest]
        cold = [v / sum(inv) for v in inv]
        frequency = weights(counts)
        rules = {"frequency": frequency, "hot": hot, "cold": cold, "uniform": [0.1] * 10,
                 "mixed": [0.50*f + 0.25*h + 0.25*c for f, h, c in zip(frequency, hot, cold)]}
        result.append(rules[mode])
    return result


def ranked(probs, n):
    all_ranks = [(math.prod(probs[i][d] for i, d in enumerate(t)),
                  "".join(str(d) for d in t)) for t in product(range(10), repeat=len(probs))]
    return [{"digits": ticket, "score": value}
            for value, ticket in sorted(all_ranks, key=lambda x: (-x[0], x[1]))[:n]]


def fit(folder, out, window):
    model = {"version": 1, "window": window, "segments": {}}
    metrics = {"definition": "walk-forward: score then observe; selection uses validation only",
               "segments": {}}
    for game in URLS:
        records = read_rows(folder / f"{game}.jsonl", game)
        for draw in DRAWS:
            rows = [r for r in records if r["draw"] == draw]
            if len(rows) < 30:
                raise ValueError(f"Need at least 30 records for {game} {draw}")
            a, b = int(len(rows)*0.70), int(len(rows)*0.85)
            count = Counts(int(game[-1]), window)
            buckets = {s: {mode: [0., 0, 0, 0] for mode in STRATEGIES} for s in ("valid","test")}
            for i, record in enumerate(rows):
                digits = record["digits"]
                split = "test" if i >= b else "valid" if i >= a else None
                if split:
                    for mode, accum in buckets[split].items():
                        p = count.scores(mode)
                        predict = [max(range(10), key=p[j].__getitem__) for j in range(len(p))]
                        truth = list(map(int, digits))
                        accum[0] -= sum(math.log(p[j][d]) for j, d in enumerate(truth))
                        accum[1] += sum(x == y for x,y in zip(predict, truth))
                        accum[2] += int(predict == truth)
                        accum[3] += 1
                count.add(digits)
            key = f"{game}:{draw}"
            modes = {s: {mode: {"digit_log_loss": ll/(n*int(game[-1])), "digit_accuracy": d/(n*int(game[-1])),
                               "exact_top1_hits": e, "draws": n} for mode,(ll,d,e,n) in stats.items()}
                     for s,stats in buckets.items()}
            best = min(STRATEGIES, key=lambda m: modes["valid"][m]["digit_log_loss"])
            if modes["valid"][best]["digit_log_loss"] >= modes["valid"]["uniform"]["digit_log_loss"] - 1e-12:
                best = "uniform"
            metrics["segments"][key] = {"selected_on_validation": best,
                "training_end": rows[a-1]["date"], "validation_end": rows[b-1]["date"],
                **modes}
            model["segments"][key] = {"through": rows[-1]["date"], "draws": count.n,
                                       "all": count.all, "recent": count.recent, "selected": best}
    report(out / "ranker.json", model)
    report(out / "backtest.json", metrics)
    return metrics


def latest(model, game, draw, mode, count):
    seg = model["segments"][f"{game}:{draw}"]
    strategy = seg["selected"] if mode == "auto" else mode
    if strategy == "uniform":
        return dict(game=game, draw=draw, through=seg["through"], strategy=strategy,
                    rankings=[], note="No historical ranking preferred by validation. " + NOTE)
    probs = profiles(seg["all"], seg["recent"], strategy)
    return dict(game=game, draw=draw, through=seg["through"], strategy=strategy,
                history_draws=seg["draws"], recent_window=model["window"],
                rankings=ranked(probs, count), note=NOTE)


def chat_turn(facts, question, completion=None):
    turns = [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Verified engine data: {json.dumps(facts)}\n{question}"}]
    if completion is not None:
        turns.append({"role":"assistant", "content":completion})
    return turns


def chat_data(folder, out, window, max_days):
    games = {g: read_rows(folder / f"{g}.jsonl", g) for g in URLS}
    rows = sorted((r for rs in games.values() for r in rs), key=lambda r: r["date"])
    days = sorted({r["date"] for r in rows})[-max_days:]
    if len(days) < 30:
        raise ValueError("Need at least 30 distinct dates for chat data.")
    day_index = {d:i for i,d in enumerate(days)}
    a, b = int(len(days)*.7), int(len(days)*.85)
    splits = {s: [] for s in ("train", "valid", "test")}
    running = {(g,d): Counts(int(g[-1]), window) for g in URLS for d in DRAWS}
    for row in rows:
        g, d, day, digits = row["game"], row["draw"], row["date"], row["digits"]
        state = running[g,d]
        # A record can explain verified historical facts through this date.
        # It never guesses that day's result from future outcomes.
        state.add(digits)
        if day not in day_index or state.n < 10:
            continue
        i = day_index[day]
        split = "train" if i < a else "valid" if i < b else "test"
        mode = STRATEGIES[(i // 2) % 4]
        p = state.scores(mode)
        best = "".join(str(max(range(10), key=part.__getitem__)) for part in p)
        facts = json.dumps({"game":g, "draw":d, "as_of":day, "verified_result":digits,
                            "strategy":mode, "top_ranked":best, "history_draws":state.n,
                            "recent_draws":len(state.queue)})

        reply = (f"The verified {g} {d} result on {day} was {digits}. "
                 f"The {mode} strategy ranked {best} first using data through {day}. {NOTE}")
        if i % 2:
            facts = {"game":g, "draw":d, "as_of":day, "strategy":mode,
                     "top_ranked":best, "history_draws":state.n, "recent_draws":len(state.queue)}
            reply = f"The {mode} strategy ranked {best} first for {g} {d}, using data through {day}. {NOTE}"
            question = "Explain the experimental ranking. Do not present it as a future result."
        else:
            facts = json.loads(facts)
            question = "Summarize the result and explain the experimental ranking."
        splits[split].append({"messages":chat_turn(facts, question, reply)})
    if any(not v for v in splits.values()):
        raise ValueError("At least one chronological chat split is empty.")
    for key, items in splits.items():
        jsonl(out / f"{key}.jsonl", items)
    meta = {"dates": [days[0], days[-1]], "train_end": days[a-1], "valid_end": days[b-1],
            "examples": {k:len(v) for k,v in splits.items()}, "window":window}
    report(out / "manifest.json", meta)
    return meta


def amount(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def args_model(c):
    c.add_argument("--model", type=Path, default=Path("runs/idaho-stats/ranker.json"))
    c.add_argument("--count", type=amount, default=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", type=Path, default=Path("data/idaho"))
    f.add_argument("--html-dir", type=Path, help="use locally saved pick3.html and pick4.html")
    for action, default in (("train-stats", "runs/idaho-stats"), ("make-chat", "runs/idaho-chat/data")):
        t = sub.add_parser(action)
        t.add_argument("--data", type=Path, default=Path("data/idaho"))
        t.add_argument("--out", type=Path, default=Path(default))
        t.add_argument("--window", type=amount, default=60)
        if action == "make-chat":
            t.add_argument("--max-days", type=amount, default=365)
    rank = sub.add_parser("rank")
    args_model(rank)
    rank.add_argument("--game", required=True, choices=URLS)
    rank.add_argument("--draw", required=True, choices=DRAWS)
    rank.add_argument("--strategy", choices=STRATEGIES[:-1]+("auto",), default="mixed")
    ask = sub.add_parser("ask", help="route a conversational request to the ranker")
    args_model(ask)
    ask.add_argument("request")
    ask.add_argument("--chat-model", help="optional fused MLX model for a separate explanation")
    a = p.parse_args()
    try:
        if a.action == "fetch":
            result = fetch(a.out, a.html_dir)
        elif a.action == "train-stats":
            result = fit(a.data, a.out, a.window)
        elif a.action == "make-chat":
            result = chat_data(a.data, a.out, a.window, a.max_days)
        else:
            if a.count > 50:
                p.error("--count must be 50 or less")
            if a.action == "ask":
                q = a.request.lower()
                games = [g for g in URLS if re.search(rf"\bpick\s*(?:{g[-1]}|{'three' if g == 'pick3' else 'four'})\b", q)]
                draws = [d for d, pat in (("Day", r"\b(day|midday|noon)\b"),("Night", r"\b(night|tonight|evening)\b")) if re.search(pat,q)]
                if len(games) != 1 or len(draws) != 1:
                    p.error('Specify one game and draw, e.g. "Show hot Pick 3 Night rankings"')
                if re.search(r"\b(any[- ]order|box(?:ed)?)\b", q):
                    p.error("This package ranks exact-order strings only.")
                mode = ("mixed" if re.search(r"\b(mixed|blend)\b", q) or ("hot" in q and "cold" in q)
                        else next((m for m in ("frequency","hot","cold","auto") if re.search(rf"\b{m}\b",q)), "mixed"))
                a.game, a.draw, a.strategy = games[0], draws[0], mode
            result = latest(json.loads(a.model.read_text(encoding="utf-8")),
                            a.game, a.draw, a.strategy, a.count)
        print(json.dumps(result, indent=2))
        if a.action == "ask" and a.chat_model:
            from inference import open_model, answer
            model, tok = open_model(a.chat_model)
            # Show trusted rankings in JSON above. The LLM only explains the method.
            # Do not send it candidate strings to restate or replace.
            context = {k:result[k] for k in ("game", "draw", "through", "strategy", "note")}
            context["has_rankings"] = bool(result["rankings"])
            turns = chat_turn(context, "Explain the strategy in two sentences without naming any digits or odds.")
            explanation = answer(model, tok, turns, max_tokens=128)
            print("\nModel explanation (generated text, not a draw result):", explanation)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
