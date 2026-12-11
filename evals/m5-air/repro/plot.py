"""Draw the archived minute-by-minute charts from regenerated summaries."""
import json


def draw(base, arm):
    if arm == "four":
        names = ["four", "fused", "ollama"]
        titles = ["Four rows", "Default native", "Ollama · earlier run"]
        label = "Four-row build, default build and historical Ollama."
    else:
        names = ["fused", "prepared", "ollama"]
        titles = ["Fused build", "Previous native", "Ollama · earlier run"]
        rates = [json.loads((base / f"{n}-endurance.json").read_bytes())["rate"] for n in names]
        label = "Fused build %.2f, previous %.2f, historical Ollama %.2f. All under 100." % tuple(rates)
    data = [[m["rate"] for m in json.loads((base / f"{n}-endurance.json").read_bytes())["minutes"]]
            for n in names]
    colors=['#0d9488','#8783ce','#c07b2c']
    def x(i): return 42+i*39
    def y(r):return 208-2.65*(r-40)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 621 254" role="img" aria-label="32K decoding, tokens per second by minute. {label}" font-family="system-ui,sans-serif" font-size="13" fill="#848991">']
    for pos,c,t in zip([42,170,367],colors,titles):
        svg.append(f'<text fill="{c}" x="{pos}" y="15" font-weight="600">{t}</text>')
    for v in [40,60,80,100]:
        svg.append(f'<text x="34" y="{y(v)+4}" text-anchor="end">{v}</text><path d="M42 {y(v)}H588" stroke="#858990" stroke-opacity="{.91 if v==100 else .31}" stroke-dasharray="{5 if v==100 else 0}"/>')
    for i in range(15):
        svg.append(f'<text x="{x(i)}" y="228" text-anchor="middle">{i+1}</text>')
    svg.append('<text x="315" y="248" text-anchor="middle">Minute</text><text x="588" y="42" text-anchor="end">100 tok/s goal</text>')
    for j in [2,1,0]:
        a = data[j]
        c = colors[j]
        pts=' '.join(f'{x(i)},{y(v):.2f}' for i,v in enumerate(a))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{3 if j==0 else 2}" stroke-linejoin="round"/>')
        for i,v in enumerate(a):
            svg.append(f'<circle cx="{x(i)}" cy="{y(v):.2f}" r="2.7" fill="{c}"/>')
    svg.append('</svg>')
    (base/f'{arm}-endurance.svg').write_text('\n'.join(svg)+'\n')
