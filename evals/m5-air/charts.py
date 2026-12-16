"""Regenerate the README charts from the checked-in M5 measurements."""
import argparse
import json
import re
from statistics import median
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent / "benchmarks"))
from context_curve import EXCERPTS
from observations import GROUPS, load, load_llama


def label(x, y, value, style="", anchor="start"):
    return (f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">'
            f'{escape(str(value))}</text>')


def svg(title, description, height, elements):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        """<style>
text { font: 14px system-ui, sans-serif; font-variant-numeric: tabular-nums; fill: #293342 }
.bold { font-weight: 650 }
.note { fill: #526071; font-size: 13px }
.teal { color: #087f77 }
.amber { color: #b06418 }
.violet { color: #7562bf }
.rule { stroke: #8995a3; stroke-opacity: .35 }
@media (prefers-color-scheme: dark) {
  text { fill: #edf1f6 }
  .note { fill: #b3bdc9 }
  .teal { color: #47d5bf }
  .amber { color: #f6b566 }
  .violet { color: #b7a1ff }
}
</style>""", *elements, "</svg>", ""])


def legend(x, y, color, name):
    return (f'<rect x="{x}" y="{y-10}" width="12" height="10" rx="2" '
            f'class="{color}" fill="currentColor"/>' + label(x+19, y, name, "bold"))


def bars(x, y, width, limit, values, fmt):
    for i, (value, color) in enumerate(zip(values, ("teal", "amber"), strict=True)):
        if not 0 < value <= limit:
            raise ValueError(f"Value {value} outside chart range")
        top = y + 17*i
        yield (f'<rect x="{x}" y="{top}" width="{width*value/limit:.2f}" height="11" '
               f'rx="2" class="{color}" fill="currentColor"/>')
        yield label(x+width+58, top+11, format(value, fmt), "bold", "end")


def comparison(title):
    return [label(8, 21, title, "bold"), legend(411, 21, "teal", "MetalEngine"),
            legend(548, 21, "amber", "Ollama")]


def overview(series=None):
    measured = series is not None
    if series is None:
        series = {e: {n: cases[f"review-{n}"]["decodeTPS"] for n in EXCERPTS}
                  for e, cases in load().items()}
        paired = load_llama()
        series["llama.cpp"] = {n: paired["llama.cpp"][f"review-{n}"]["decodeTPS"] for n in EXCERPTS}
    title = "LFM3 Omni 2B on Apple M5 Air"
    lengths = list(EXCERPTS)
    longest = lengths[-1]
    reference = max(("Ollama", "MLX-VLM", "llama.cpp"), key=lambda e: series[e][longest])
    metal = series["MetalEngine"][longest] if measured else paired["MetalEngine"][f"review-{longest}"]["decodeTPS"] if reference == "llama.cpp" else series["MetalEngine"][longest]
    gain = metal / series[reference][longest] - 1
    desc = "Decode speed in tokens per second. " + " ".join(
        f"{length:,} inputs: " + ", ".join(f"{e} {rates[length]:.1f}" for e, rates in series.items()) + "."
        for length in lengths)
    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 456" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title} · Decode speed</title><desc id="desc">{escape(desc)}</desc>',
        """<style>
text { font: 16px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       font-variant-numeric: tabular-nums; fill: currentColor }
svg { color: #19222e }
.heading { font-size: 25px; font-weight: 700 }
.gain { font-size: 24px; font-weight: 700 }
.legend { font-weight: 600 }
.meta { color: #536171 }
.grid { stroke: #8392a5; stroke-opacity: .21 }
.metal { color: #e5520a }
.ollama { color: #697785 }
.mlx { color: #40669d }
.cpp { color: #007e71 }
.rate { font-weight: 700; font-size: 17px }
.small { font-size: 15px; font-weight: 550 }
@media (prefers-color-scheme: dark) {
  svg { color: #eff3f8 }
  .meta { color: #b2bfce }
  .metal { color: #ff8749 }
  .ollama { color: #aeb8c4 }
  .mlx { color: #85b8fc }
  .cpp { color: #54d5be }
}
</style>""",
        label(18, 33, title, "heading"),
        label(18, 60, "Decode speed (tokens/s) · Batch 1 · 128 output tokens", "meta"),
        label(882, 33, f"{gain:+.0%} at 32K", "metal gain", "end"),
        label(882, 60, f"MetalEngine vs {reference}", "meta", "end"),
    ]
    xs = [180 + 96*i for i in range(len(lengths))]

    step = max(1, int(max(max(r.values()) for r in series.values())/5)+1) if measured else 20

    def y(rate):
        return round(290-rate*204/(step*5), 1) if measured else round(290 - (rate-40)*2.45, 1)

    for tick in (range(0, step*6, step) if measured else range(40, 121, 20)):
        chart += [f'<path class="grid" d="M144 {y(tick)}H890"/>', label(128, y(tick)+6, tick, "meta", "end")]
    chart.append(label(16, 319, "Input tokens", "meta"))
    for x, length in zip(xs, lengths, strict=True):
        text = str(length) if length < 1024 else f"{round(length/1024)}K"
        chart += [f'<path class="grid" d="M{x} 86V290"/>', label(x, 319, text, "legend", "middle")]
    chart.append('<path class="grid" d="M14 331H890"/>')

    def marker(style, x, top):
        if style == "metal":
            return f'<circle cx="{x}" cy="{top}" r="5.5"/>'
        if style == "mlx":
            return f'<rect x="{x-4.5}" y="{top-4.5}" width="9" height="9"/>'
        if style == "cpp":
            return f'<path d="M{x} {top-6}l6 6-6 6-6-6Z"/>'
        return f'<path d="M{x} {top-6}l6 11h-12Z"/>'

    # Keep values aligned with their context even where three lines overlap.
    for i, (engine, style) in enumerate((("MetalEngine", "metal"), ("Ollama", "ollama"),
                                          ("MLX-VLM", "mlx"), ("llama.cpp", "cpp"))):
        rates = series[engine]
        if not measured and not all(40 <= r <= 125 for r in rates.values()):
            raise ValueError("Adjust the context chart scale")
        points = [(x, y(rates[n])) for x, n in zip(xs, lengths, strict=True)]
        coords = " ".join(f"{x},{top}" for x, top in points)
        stroke = 'stroke="currentColor" stroke-width="' + ("4" if style == "metal" else "2.6") + '"'
        if style == "ollama":
            stroke += ' stroke-dasharray="7 5"'
        if style == "cpp":
            stroke += ' stroke-dasharray="3 4"'
        row = 350 + i*28
        chart += [f'<g class="{style}" fill="currentColor">',
                  f'<polyline points="{coords}" fill="none" {stroke} stroke-linejoin="round"/>',
                  f'<path d="M12 {row}h26" {stroke}/>', marker(style, 25, row),
                  label(46, row+6, engine, "legend")]
        for (x, top), n in zip(points, lengths, strict=True):
            chart += [marker(style, x, top), label(x, row+6, f"{rates[n]:.1f}", "rate" if i == 0 else "legend", "middle")]
        chart.append("</g>")
    return "\n".join([*chart, "</svg>", ""])


def energy():
    title = "Energy per token and per answer on the M5 Air"
    parts = [("GPU", "#3278ed"), ("DRAM", "#17b9ad"), ("CPU", "#f6bc25")]
    chart = [label(632, 21, "Lower is better", "note", "end")]
    for x, (name, color) in zip((8, 82, 168), parts, strict=True):
        chart.append(f'<rect x="{x}" y="10" width="12" height="12" rx="3" fill="{color}"/>')
        chart.append(label(x+19, 21, name, "bold"))
    data = load()
    groups = [
        ("Text · millijoules per output token", GROUPS["text"], 270),
        ("Image · joules per answer", GROUPS["image"], 48),
        ("Spoken question + image · joules per answer", GROUPS["mixed"], 68),
    ]
    for index, (heading, rows, limit) in enumerate(groups):
        y = 35 + 121*index
        chart.extend([f'<path d="M8 {y}H632" class="rule"/>', label(8, y+23, heading, "bold")])
        for i, name in enumerate(("MetalEngine", "MLX-VLM", "Ollama")):
            samples = [data[name][case] for case in rows]
            divisor = sum(int(r["count"]) for r in samples) if index == 0 else 1000*len(samples)
            top = y + 36 + 27*i
            chart.append(label(8, top+13, name))
            total = 0
            for part, color in parts:
                value = sum(float(r[f"{part.lower()}MJ"]) for r in samples) / divisor
                if not 0 < value <= limit-total:
                    raise ValueError(f"Invalid {part} segment for {name}")
                x = 123 + 436*total/limit
                chart.append(f'<rect x="{x:.2f}" y="{top}" width="{436*value/limit:.2f}" '
                             f'height="16" fill="{color}"><title>{part} · {value:.2f}</title></rect>')
                total += value
            chart.append(label(632, top+13, f"{total:.2f}", "bold", "end"))
    chart.append(label(8, 414, "M5 Air · Device-wide energy estimates for warm requests, including prompt processing.", "note"))
    return svg(title, "Stacked GPU, DRAM and CPU energy. One warm request per case.", 426, chart)


def batch():
    title = "Four requests · aggregate tokens/s ↑"
    chart = comparison(title)
    for i, (case, name) in enumerate([
        ("burst-nv", "NVFP4 · equal lengths"),
        ("burst-bf", "BF16 · equal lengths"),
        ("mixed-bf", "BF16 · unequal lengths"),
    ]):
        rates = [DETAILS["batchTPS"][case][arm] for arm in ("joined", "ollama")]
        y = 42 + i*44
        chart.append(label(8, y+19, name))
        chart.extend(bars(190, y, 376, 280, rates, ".1f"))
    chart.append(label(8, 193, "One burst per engine per row. Head labels apply to MetalEngine only.", "note"))
    return svg(title, "Higher is better. Each burst serves four independent prompts.", 204, chart)


def media():
    title = "Complete answer and peak worker memory"
    rows = load()
    engines = ("MetalEngine", "MLX-VLM", "Ollama")
    colors = ("teal", "violet", "amber")
    chart = [legend(x, 19, color, name) for x, color, name in zip((8, 154, 272), colors, engines)]
    chart.extend([label(632, 19, "Lower is better", "note", "end"),
                  label(172, 50, "Response time (s)", "bold"), label(418, 50, "Peak memory (GB)", "bold")])
    cases = GROUPS["image"] + GROUPS["mixed"]
    names = ("Shapes", "Highlighted text", "Printed code", "Earth photo", "Spoken · PNG", "Spoken · JPEG")
    for i, (key, name) in enumerate(zip(cases, names, strict=True)):
        y = 66 + 62*i
        chart.extend([label(8, y+25, name), f'<path d="M8 {y-8}H632" class="rule"/>'])
        for j, (engine, color) in enumerate(zip(engines, colors)):
            row = rows[engine][key]
            top = y + 16*j
            for x, value, limit in [(172, row["wall"], 4), (418, row["processPeakMB"]/1000, 5.5)]:
                if not 0 < value <= limit:
                    raise ValueError(f"Media chart scale exceeded for {engine} {key}")
                chart.append(f'<rect x="{x}" y="{top}" width="{160*value/limit:.2f}" height="10" '
                             f'rx="2" class="{color}" fill="currentColor"/>')
                chart.append(label(x+208, top+10, f"{value:.2f}", "note", "end"))
    return svg(title, "Six matched requests, including the printed code all three engines misread.", 436, chart)


def speech():
    title = "First playable audio · milliseconds ↓"
    chart = comparison(title)
    for i, name in enumerate(("Median", "95th percentile")):
        values = []
        for arm in ("metal", "ollama"):
            samples = sorted(DETAILS["speech"][arm]["firstMS"])
            if len(samples) != 12:
                raise ValueError("Expected 12 speech samples")
            values.append(median(samples) if i == 0 else samples[-1])
        y = 42 + i*44
        chart.append(label(8, y+19, name))
        chart.extend(bars(155, y, 410, 260, values, ".1f"))
    chart.append(label(8, 148, "12 paired prompts · Nearest-rank p95 is the longest wait in this sample.", "note"))
    return svg(title, "Latency from request to the first playable audio chunk.", 160, chart)


def sustained():
    title = "Earlier 32K runs · tokens/s"
    chart = [label(8, 20, title, "bold"), label(630, 20, "GPU power averaged over the final 10 minutes", "note", "end")]
    def y(rate):
        return round(235 - (rate-40)*2.6, 2)
    for rate in (40, 60, 80, 100):
        chart.append(label(36, y(rate)+5, rate, "note", "end"))
        chart.append(f'<path d="M46 {y(rate)}H620" class="rule" stroke-dasharray="{5 if rate == 100 else 0}"/>')
    for i in range(15):
        chart.append(label(46+i*41, 255, i+1, "note", "middle"))
    chart.append(label(333, 275, "Minute", "note", "middle"))
    baseline = json.loads((HERE / "rerun-2026-12-14/summary.json").read_bytes())["endurance"]
    for x, color, data in zip((8, 224, 444), ("teal", "violet", "amber"),
                              [baseline, *DETAILS["endurance"]], strict=True):
        device = data["lastTenDevice"]
        rates = data["minutes"]
        if len(rates) != 15 or not all(40 <= r <= 100 for r in rates):
            raise ValueError("Unexpected endurance series")
        chart.append(legend(x, 50, color, f'{device["gpuW"]:.2f} W · {data["rate"]:.2f} tok/s'))
        points = [(46+i*41, y(rate)) for i, rate in enumerate(rates)]
        coords = " ".join(f"{a},{b}" for a, b in points)
        chart.append(f'<g class="{color}" fill="currentColor"><polyline points="{coords}" '
                     'fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round"/>')
        chart.extend(f'<circle cx="{a}" cy="{b}" r="3"/>' for a, b in points)
        chart.append("</g>")
    return svg(title, "Legend values are pooled stream rates. Runs were recorded separately.", 284, chart)


if __name__ == "__main__":
    DETAILS = json.loads((HERE / "details.json").read_bytes())
    if DETAILS["worker"] != json.loads((HERE / "observations.json").read_bytes())["worker"]:
        raise ValueError("Supplementary benchmarks use a different release worker")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a chart needs regeneration")
    args = parser.parse_args()
    charts = {"overview.svg": overview, "batch.svg": batch, "media.svg": media,
              "energy.svg": energy, "speech.svg": speech, "four-row-replays.svg": sustained}
    if args.check:
        readme = (HERE.parents[1] / "README.md").read_text()
        embedded = re.findall(r"!\[[^\]]+\]\(evals/m5-air/([^/)]+\.svg)\)", readme)
        if "(evals/published/overview.svg)" in readme:
            embedded.insert(0,"overview.svg")
        if sorted(embedded) != sorted(charts) or embedded[0] != "overview.svg":
            raise SystemExit("Embed each M5 chart once in the README, with the context sweep first")
    for filename, draw in charts.items():
        path = HERE / filename
        content = draw().encode()
        if args.check:
            if path.read_bytes() != content:
                raise SystemExit(f"Stale chart: {filename}")
        else:
            path.write_bytes(content)
