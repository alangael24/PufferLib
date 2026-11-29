"""Where does the policy put each card? HTML heatmaps from a matchup_sweep.py run.

    python3 deploy/clash26/placement_report.py out/sweeps/<run>.json [-o report.html]

One small arena per card (the checkpoint's action cells: 9x16 up to v3, 18x32 from v4;
our side at the bottom), coloured by the
share of that card's plays in each cell. Filters: matchup, and context — defence (an
enemy troop is on our half when the card is played) or attack (none is). A table
shows, for defence plays, how often the card goes to the same lane as the threat and
how far from it.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Card placement: __TITLE__</title>
<style>
:root{--surface:#fcfcfb;--ink:#1f1f1d;--ink2:#5c5c57;--muted:#8a8a84;--line:#e4e3df;
  --river:#cfe3f3;--tower:#5c5c57;--empty:#f4f3f0}
@media (prefers-color-scheme:dark){:root{--surface:#1a1a19;--ink:#ecebe7;--ink2:#b5b4ae;
  --muted:#85847e;--line:#383835;--river:#1d3347;--tower:#b5b4ae;--empty:#232322}}
body{margin:0;background:var(--surface);color:var(--ink);
  font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:22px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0 0 20px}
.filters{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:0 0 20px}
.filters label{color:var(--ink2);font-size:13px}
select,button{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--line);
  border-radius:6px;padding:5px 10px}
.seg button{border-radius:0;margin-left:-1px}
.seg button:first-child{border-radius:6px 0 0 6px;margin-left:0}
.seg button:last-child{border-radius:0 6px 6px 0}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:18px}
.card h2{font-size:15px;margin:0 0 2px}
.card .n{color:var(--muted);font-size:12px;margin:0 0 6px}
svg{display:block}
.cell{stroke:var(--surface);stroke-width:1}
.legend{display:flex;align-items:center;gap:8px;color:var(--ink2);font-size:12px;margin:4px 0 18px}
.legend .bar{width:160px;height:10px;border-radius:2px}
table{border-collapse:collapse;margin-top:28px;font-size:13px}
th,td{padding:6px 12px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);
  padding:6px 9px;border-radius:6px;font-size:12px;display:none;white-space:nowrap}
.note{color:var(--ink2);font-size:13px;max-width:760px}
</style></head><body><main>
<h1>Where the policy places each card</h1>
<p class="sub">__SUB__</p>
<div class="filters">
  <label>Matchup <select id="mu"></select></label>
  <span class="seg" role="group" aria-label="Context">
    <button data-ctx="all" aria-pressed="true">All plays</button>
    <button data-ctx="def" aria-pressed="false">Defence</button>
    <button data-ctx="att" aria-pressed="false">Attack</button>
  </span>
</div>
<div class="legend"><span>fewer plays</span><span class="bar" id="lbar"></span><span>more plays</span>
  <span style="margin-left:14px">Our side at the bottom. Squares are towers, the band is the river.</span></div>
<div class="grid" id="cards"></div>
<table id="lanes"><thead><tr><th>Card (defence plays)</th><th>plays</th><th>same lane as threat</th>
  <th>median distance to threat (tiles)</th><th>placed behind our princess line</th></tr></thead><tbody></tbody></table>
<p class="note">Defence = at least one enemy troop is on our half when the card is played; the
threat is the one closest to our king. Lanes split at the arena centre (x = 9).</p>
<div id="tip"></div>
</main>
<script>
const DATA = __DATA__;
const LIGHT = ["#cde2fb","#b7d3f6","#9ec5f4","#86b6ef","#6da7ec","#5598e7","#3987e5","#2a78d6","#256abf","#1c5cab","#184f95","#104281","#0d366b"];
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
const RAMP = dark ? LIGHT.slice().reverse() : LIGHT;
document.getElementById("lbar").style.background = `linear-gradient(90deg,${RAMP.join(",")})`;
const GX = DATA.grid[0], GY = DATA.grid[1], CS = Math.round(198 / GX), W = GX * CS, H = GY * CS;
const TW = 18 / GX, TH = 32 / GY;                 // tiles per cell
const cx = c => ((c % GX) + 0.5) * TW, cy = c => (Math.floor(c / GX) + 0.5) * TH;
const TOWERS = [[3.5,6.5,3],[14.5,6.5,3],[9,3,4],[3.5,25.5,3],[14.5,25.5,3],[9,29,4]];
const tx = x => x / 18 * W, ty = y => H - y / 32 * H;
let ctx = "all", mu = "All matchups";
const sel = document.getElementById("mu");
for (const m of DATA.matchups) sel.add(new Option(m, m));
sel.onchange = () => { mu = sel.value; draw(); };
document.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
  ctx = b.dataset.ctx;
  document.querySelectorAll(".seg button").forEach(x => x.setAttribute("aria-pressed", x === b));
  draw();
});
const tip = document.getElementById("tip");
function plays() {
  return DATA.plays.filter(p => (mu === "All matchups" || p.m === mu) &&
    (ctx === "all" || (ctx === "def") === (p.ty >= 0)));
}
function color(f) { return RAMP[Math.min(RAMP.length - 1, Math.floor(Math.sqrt(f) * RAMP.length))]; }
function draw() {
  const ps = plays(), box = document.getElementById("cards");
  box.innerHTML = "";
  for (const card of DATA.cards) {
    const cp = ps.filter(p => p.c === card);
    const cnt = new Array(GX * GY).fill(0);
    cp.forEach(p => cnt[p.cell]++);
    const mx = Math.max(1, ...cnt);
    let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${card} placements">`;
    s += `<rect x="0" y="${ty(17)}" width="${W}" height="${ty(15) - ty(17)}" fill="var(--river)"/>`;
    for (let i = 0; i < GX * GY; i++) {
      const gx = i % GX, gy = Math.floor(i / GX), x = gx * CS, y = H - (gy + 1) * CS;
      if (cnt[i]) s += `<rect class="cell" x="${x}" y="${y}" width="${CS}" height="${CS}" rx="2"
        fill="${color(cnt[i] / mx)}" data-t="${card}: ${cnt[i]} plays (${(100 * cnt[i] / cp.length).toFixed(1)}%) · x ${gx * TW}-${(gx + 1) * TW}, y ${gy * TH}-${(gy + 1) * TH}"/>`;
      else s += `<rect x="${x + 0.5}" y="${y + 0.5}" width="${CS - 1}" height="${CS - 1}" rx="1" fill="var(--empty)"/>`;
    }
    for (const [x, y, r] of TOWERS) s += `<rect x="${tx(x - r / 2)}" y="${ty(y + r / 2)}" width="${tx(r)}" height="${ty(0) - ty(r)}"
      fill="none" stroke="var(--tower)" stroke-width="2" rx="2" pointer-events="none"/>`;
    s += `</svg>`;
    const d = document.createElement("div");
    d.className = "card";
    d.innerHTML = `<h2>${card}</h2><p class="n">${cp.length} plays · ${(cp.length / Math.max(1, DATA.games[mu] || 1)).toFixed(2)} per game</p>` + s;
    box.appendChild(d);
  }
  box.querySelectorAll(".cell").forEach(r => {
    r.onmousemove = e => { tip.textContent = r.dataset.t; tip.style.display = "block";
      tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px"; };
    r.onmouseleave = () => tip.style.display = "none";
  });
  const tb = document.querySelector("#lanes tbody");
  tb.innerHTML = "";
  for (const card of DATA.cards) {
    const dp = ps.filter(p => p.c === card && p.ty >= 0);
    if (!dp.length) continue;
    const same = dp.filter(p => (cx(p.cell) < 9) === (p.tx < 9)).length;
    const dist = dp.map(p => Math.hypot(cx(p.cell) - p.tx, cy(p.cell) - p.ty)).sort((a, b) => a - b);
    const behind = dp.filter(p => cy(p.cell) < 6.5).length;
    tb.insertAdjacentHTML("beforeend", `<tr><td>${card}</td><td>${dp.length}</td>
      <td>${(100 * same / dp.length).toFixed(0)}%</td><td>${dist[dist.length >> 1].toFixed(1)}</td>
      <td>${(100 * behind / dp.length).toFixed(0)}%</td></tr>`);
  }
}
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("-o", "--out", default="")
    args = ap.parse_args()
    d = json.load(open(args.sweep))
    plays, games = [], {"All matchups": 0}
    cards = {}
    for g in d["games"]:
        m = "RANDOM" if g["matchup"].startswith("RANDOM") else g["matchup"]
        games[m] = games.get(m, 0) + 1
        games["All matchups"] += 1
        for t, c, cell, thx, thy, _ in g.get("place", []):
            plays.append({"m": m, "c": c, "cell": cell, "tx": thx, "ty": thy})
            cards[c] = cards.get(c, 0) + 1
    if not plays:
        raise SystemExit("no placements in this sweep (run matchup_sweep.py with the current s2s.py)")
    data = {"cards": sorted(cards, key=lambda c: -cards[c]),
            "matchups": ["All matchups"] + sorted(m for m in games if m != "All matchups"),
            "plays": plays, "games": games, "grid": d.get("grid", [9, 16])}
    name = os.path.basename(d["ckpt"]).replace(".bin", "")
    sub = (f"Checkpoint {name} · {games['All matchups']} sim games vs bot rung {d['bot']} · "
           f"observation: {d['mode']}")
    html = PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))) \
        .replace("__TITLE__", name).replace("__SUB__", sub)
    out = args.out or args.sweep.replace(".json", "_placement.html")
    open(out, "w").write(html)
    print(out)


if __name__ == "__main__":
    main()
