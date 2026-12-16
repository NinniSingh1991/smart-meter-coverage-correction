"""Freeze every number the paper states about the unclipped Laplace defence.

Reads results/defense_noclip/{protection_table.csv, utility.csv, *__noise.csv, *__eps*.csv}
and writes results/defense_noclip/frozen_numbers.md.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEF = ROOT / "results" / "defense_noclip"
EPS = [10.0, 3.0, 1.0, 0.3, 0.1]
NAMES = {"refit-h12": "REFIT h12", "ukdale-h03": "UK-DALE h3", "refit-h08": "REFIT h8",
         "iawe-delhi": "iAWE Delhi", "refit-h03": "REFIT h3", "refit-h10": "REFIT h10",
         "refit-h21": "REFIT h21", "ukdale-h05": "UK-DALE h5"}
# rebuild from raw medians (protection_table.csv is rounded to 4 dp; avoid double rounding)
import defense_analyze as A
_pt = pd.read_csv(DEF / "protection_table.csv")
_rows = []
for _, row in _pt.iterrows():
    b = A.D_of(A.V3 / f"{row.key}__alpha{row.alpha:g}.csv")
    d = A.D_of(DEF / f"{row.key}__alpha{row.alpha:g}__eps{row.epsilon:g}.csv")
    _rows.append({**row.to_dict(), "D_base": b, "D_def": d, "protection": b - d})
t = pd.DataFrame(_rows)
u = pd.read_csv(DEF / "utility.csv")
noise = pd.concat(pd.read_csv(f) for f in DEF.glob("*__noise.csv"))
out = []
P = out.append

def r_of(key, e):
    s = t[(t.key == key) & (t.epsilon == e)]
    return s["protection"].corr(s["coverage"])

P("## Budget-level table (Table 7)")
P("| eps | b W | noise/std min-max | Ddef median | Ddef max | n Ddef<=0 | G native mean | G full mean | mean r | r min-max | billing native | billing full | daily native | daily full | nmae native | nmae full |")
for e in EPS:
    s = t[t.epsilon == e]
    nat, full = s[s.alpha == 1.0], s[s.alpha == 0.0]
    rs = [r_of(k, e) for k in NAMES]
    ns = noise[noise.epsilon == e]["noise_to_signal"]
    un, uf = u[(u.epsilon == e) & (u.alpha == 1.0)], u[(u.epsilon == e) & (u.alpha == 0.0)]
    P(f"| {e:g} | {2000/e:.1f} | {ns.min():.2f}-{ns.max():.2f} | {s.D_def.median():+.3f} | {s.D_def.max():+.3f} | "
      f"{(s.D_def <= 0).sum()}/{len(s)} | {nat.protection.mean():.3f} | {full.protection.mean():.3f} | "
      f"{np.mean(rs):.3f} | {min(rs):.2f}-{max(rs):.2f} | {un.billing_err.median()*100:.1f}% | "
      f"{uf.billing_err.median()*100:.1f}% | {un.daily_err.median()*100:.1f}% | {uf.daily_err.median()*100:.1f}% | "
      f"{un.interval_nmae.median():.2f} | {uf.interval_nmae.median():.2f} |")

P("\n## Per-household at eps=0.1 (Supplementary table)")
P("| Household | f_win | D native | D full | G native | G full | r |")
fr = {k: pd.read_csv(ROOT / "results" / "sweep_v3" / f"{k}__fractions.csv").set_index("alpha")["metered_fraction"][1.0] for k in NAMES}
for k, n in NAMES.items():
    s = t[(t.key == k) & (t.epsilon == 0.1)].set_index("alpha")
    P(f"| {n} | {fr[k]:.3f} | {s.D_base[1.0]:+.3f} | {s.D_base[0.0]:+.3f} | {s.protection[1.0]:+.3f} | {s.protection[0.0]:+.3f} | {r_of(k, 0.1):.2f} |")

P("\n## Pooled statistics")
nat = t[t.alpha == 1.0].set_index(["key", "epsilon"])["protection"]
full = t[t.alpha == 0.0].set_index(["key", "epsilon"])["protection"]
gap = full - nat
P(f"- full > native in {(gap > 0).sum()}/{len(gap)} (household, budget) pairs")
rel = (gap.abs() / nat.abs().replace(0, np.nan)).dropna()
P(f"- median |full-native|/|native| over all pairs = {rel.median()*100:.1f}% (n={len(rel)})")
short = (gap / full).median()
P(f"- median shortfall relative to full = {short*100:.1f}%")
for e in EPS:
    g = gap.xs(e, level="epsilon")
    rr = rel.xs(e, level="epsilon")
    P(f"- eps {e:g}: gap mean {g.mean():.3f} max {g.max():.3f}; median relative {rr.median()*100:.0f}%")
P(f"- pooled gap mean {gap.abs().mean():.3f} max {gap.abs().max():.3f}")
sd_def = t.groupby(["key", "epsilon"])["D_def"].std().median()
sd_base = t.groupby(["key", "epsilon"])["D_base"].std().median()
P(f"- within-household SD of D_def (median over household x eps) {sd_def:.3f}; of D_base {sd_base:.3f}")
for lo in ([1.0, 0.3, 0.1], [10.0, 3.0]):
    s = t[t.epsilon.isin(lo)]
    P(f"- eps {lo}: corr(G, D_base) {s.protection.corr(s.D_base):.2f}; D_def median {s.D_def.median():+.3f} "
      f"max {s.D_def.max():+.3f}; <=0 in {(s.D_def<=0).sum()}/{len(s)}; within-hh SD D_def "
      f"{s.groupby(['key','epsilon']).D_def.std().median():.3f}")
rng = t[t.epsilon.isin([1.0, 0.3, 0.1])].groupby(["key", "alpha"])["protection"].agg(lambda x: x.max() - x.min())
P(f"- eps<=1: max change of G across budgets at one coverage {rng.max():.3f}")
rng = t.groupby(["key", "alpha"])["protection"].agg(lambda x: x.max() - x.min())
P(f"- all eps: max change of G across budgets at one coverage {rng.max():.3f}")
share = (t[t.epsilon == 10].set_index(["key", "alpha"]).protection /
         t[t.epsilon == 0.1].set_index(["key", "alpha"]).protection)
P(f"- G(eps10)/G(eps0.1) at full coverage: median {share.xs(0.0, level='alpha').median():.2f}, "
  f"at native: median {share.xs(1.0, level='alpha').median():.2f}")
P(f"- utility bias |median| max over eps/alpha: {u.groupby(['epsilon','alpha']).bias.median().abs().max()*100:.2f}%")
(DEF / "frozen_numbers.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
