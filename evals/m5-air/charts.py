"""Regenerate the README charts from the checked-in M5 measurements."""
import argparse
import csv
import json
from statistics import mean
from xml.sax.saxutils import escape

from report import HERE, pairs

RELEASE = HERE / "rerun-2026-12-14"
RESULTS = json.loads((RELEASE / "summary.json").read_bytes())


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


def energy():
    title = "Energy per token and per answer on the M5 Air"
    parts = [("GPU", "#3278ed"), ("DRAM", "#17b9ad"), ("CPU", "#f6bc25")]
    chart = [label(632, 21, "Lower is better", "note", "end")]
    for x, (name, color) in zip((8, 82, 168), parts, strict=True):
        chart.append(f'<rect x="{x}" y="10" width="12" height="12" rx="3" fill="{color}"/>')
        chart.append(label(x+19, 21, name, "bold"))
    with (HERE / "energy/text.csv").open() as f:
        text = list(csv.DictReader(f))
    with (HERE / "energy/media.csv").open() as f:
        media = list(csv.DictReader(f))
    groups = [
        ("Text · millijoules per output token", text, 240),
        ("Image · joules per answer", [r for r in media if r["case"] in ("shapes1024", "screen-highlight")], 42),
        ("Spoken question + image · joules per answer", [r for r in media if r["case"] in ("mixed-amount", "spoken-jpeg")], 42),
    ]
    for index, (heading, rows, limit) in enumerate(groups):
        y = 35 + 121*index
        chart.extend([f'<path d="M8 {y}H632" class="rule"/>', label(8, y+23, heading, "bold")])
        for i, (key, name) in enumerate([("M", "MetalEngine"), ("V", "MLX-VLM"), ("O", "Ollama")]):
            samples = [r for r in rows if r["engine"] == key]
            if len(samples) != (24 if index == 0 else 12):
                raise ValueError(f"Missing or extra {name} measurements for {heading}")
            divisor = sum(int(r["output_tokens"]) for r in samples) if index == 0 else 1000*len(samples)
            top = y + 36 + 27*i
            chart.append(label(8, top+13, name))
            total = 0
            for part, color in parts:
                value = sum(float(r[f"{part.lower()}_mJ"]) for r in samples) / divisor
                if not 0 < value <= limit-total:
                    raise ValueError(f"Invalid {part} segment for {name}")
                x = 123 + 436*total/limit
                chart.append(f'<rect x="{x:.2f}" y="{top}" width="{436*value/limit:.2f}" '
                             f'height="16" fill="{color}"><title>{part} · {value:.2f}</title></rect>')
                total += value
            chart.append(label(632, top+13, f"{total:.2f}", "bold", "end"))
    chart.append(label(8, 414, "M5 Air · Device-wide energy estimates for warm requests, including prompt processing.", "note"))
    return svg(title, "Stacked GPU, DRAM and CPU energy. Each total averages repeated requests.", 426, chart)


def batch():
    title = "Four requests · aggregate tokens/s ↑"
    chart = comparison(title)
    for i, (case, name) in enumerate([
        ("burst-nv", "NVFP4 · equal lengths"),
        ("burst-bf", "BF16 · equal lengths"),
        ("mixed-bf", "BF16 · unequal lengths"),
    ]):
        rates = [RESULTS["batch"][case][arm]["tok_s"] for arm in ("joined", "ollama")]
        y = 42 + i*44
        chart.append(label(8, y+19, name))
        chart.extend(bars(190, y, 376, 350, rates, ".1f"))
    chart.append(label(8, 193, "Two bursts per engine per row. Head labels apply to MetalEngine only.", "note"))
    return svg(title, "Higher is better. Each burst serves four independent prompts.", 204, chart)


def media():
    title = "Media by input · lower is better"
    chart = comparison(title)
    chart.extend([label(8, 54, "Input", "note"), label(162, 54, "Full response · ms", "bold"),
                  label(410, 54, "Process peak · MB", "bold")])
    data = [json.loads(line) for line in (RELEASE / "media.jsonl").read_bytes().splitlines()]
    ab = pairs(data, ["name", "block"], "engine", "share", "ollama")
    for i, (key, name) in enumerate([
        ("shapes1024", "Shapes"), ("screen-highlight", "Highlighted field"),
        ("earth-nasa", "Earth"), ("mixed-amount", "Spoken + PNG"),
        ("spoken-jpeg", "Spoken + JPEG"), ("ocr768", "OCR · both wrong"),
    ]):
        group = [(a, b) for a, b in ab if a["name"] == key]
        if len(group) != 2 or any(a["input"] != b["input"] for a, b in group):
            raise ValueError(f"Missing or unmatched media pairs for {key}")
        y = 71 + i*43
        if i in (3, 5):
            chart.append(f'<path d="M8 {y-8}H631" class="rule"/>')
        chart.append(label(8, y+19, name))
        for x, field, limit, reduce in [(162, "externalMS", 4500, mean), (410, "peakMB", 5000, max)]:
            values = [reduce(r[field] for r in arm) for arm in zip(*group)]
            chart.extend(bars(x, y, 162, limit, values, ",.0f"))
    chart.append(label(8, 343, "Two runs per input. Bars show mean response time and the larger memory peak.", "note"))
    return svg(title, "Both engines missed OCR. The two spoken questions use the same invoice.", 354, chart)


def speech():
    title = "First playable audio · milliseconds ↓"
    chart = comparison(title)
    for i, (key, name) in enumerate([("firstMS", "Median"), ("p95MS", "95th percentile")]):
        values = [RESULTS["speech"][arm][key] for arm in ("metal", "ollama")]
        y = 42 + i*44
        chart.append(label(8, y+19, name))
        chart.extend(bars(155, y, 410, 140, values, ".0f"))
    return svg(title, "Time to the first playable audio chunk across 24 matched pairs.", 128, chart)


def sustained():
    title = "Four-row 32K decode · tokens/s"
    chart = [label(8, 20, title, "bold"), label(630, 20, "GPU power averaged over the final 10 minutes", "note", "end")]
    def y(rate):
        return round(235 - (rate-40)*2.6, 2)
    for rate in (40, 60, 80, 100):
        chart.append(label(36, y(rate)+5, rate, "note", "end"))
        chart.append(f'<path d="M46 {y(rate)}H620" class="rule" stroke-dasharray="{5 if rate == 100 else 0}"/>')
    for i in range(15):
        chart.append(label(46+i*41, 255, i+1, "note", "middle"))
    chart.append(label(333, 275, "Minute", "note", "middle"))
    for x, color, source in [
        (8, "teal", None), (224, "violet", "unpack-nominal"), (444, "amber", "unpack"),
    ]:
        data = json.loads((HERE / f"{source}-endurance.json").read_bytes()) if source else RESULTS["endurance"]
        device = data["finalTenMinutes"]["device"] if source else data["lastTenDevice"]
        rates = [m["rate"] for m in data["minutes"]] if source else data["minutes"]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a chart needs regeneration")
    args = parser.parse_args()
    for filename, draw in [("energy.svg", energy), ("batch.svg", batch), ("media.svg", media),
                           ("speech.svg", speech), ("four-row-replays.svg", sustained)]:
        path = HERE / filename
        content = draw().encode()
        if args.check:
            if path.read_bytes() != content:
                raise SystemExit(f"Stale chart: {filename}")
        else:
            path.write_bytes(content)
