# Hình 2: chênh so với đệm 15%. (a) đến (c) mạng đóng băng, (d) mạng học lại; cùng thang điểm.   python ve_hinh_2.py  ->  fig2_width.png
import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
O = Path(__file__).resolve().parent; J = lambda t: json.loads((O.parent / '3_phan_tich' / t).read_text(encoding='utf-8')); S10, S12 = J('so_lieu_v10.json'), J('so_lieu_v15.json')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444', 'xtick.major.width': .6, 'ytick.major.width': .6})
P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; MANG = {'b': ('ViT-B', '#257de0', 'o', '-'), 's': ('ViT-S', '#f47230', 's', '--'), 'r': ('ResNet-50', '#00b894', '^', '-.'), 'c': ('BioCLIP 2', '#c2368f', 'D', '-')}
f, A = plt.subplots(1, 4, figsize=(6.69, 1.72), sharey=True, layout='constrained')
def ve(a, D, vs, mau, dau, net, dx, ten, ro=0):
    x = [int(v[1:]) / 100 + dx for v in vs]; a.plot(x, [D[v]['tb'] if v in D else 0 for v in vs], color=mau, ls=net, lw=1.4, marker=dau, ms=3.4 if dau == 'D' else 3.8, mec=mau if ro else 'white', mfc='white' if ro else mau, mew=.9 if ro else .4, label=ten, zorder=3); [a.vlines(z, *D[v]['kt95'], color=mau, lw=.9, zorder=2) for z, v in zip(x, vs) if v in D]
for a, t in zip(A, ('(a) Caltech, 9 new sites', '(b) Caltech, 53 further sites', '(c) Serengeti, 44 new sites', '(d) After fine-tuning')):
    a.set_title(t, fontsize=9, loc='left', pad=4); a.axhline(0, color='#666666', lw=.7, zorder=1); a.set_ylim(-13.6, 4.6); a.set_yticks(range(-12, 4, 3)); a.set_yticklabels([str(z).replace('-', '−') for z in range(-12, 4, 3)]); a.set_xlim(-.06, 1.07); a.set_xticks([0, .15, .4, .6, 1]); a.set_xticklabels(['0', '.15', '.40', '.60', '1.00']); a.grid(axis='y', color='#e4e4e4', lw=.5); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False); a.tick_params(labelsize=8.5, length=2.5, pad=2)
for a, t in zip(A, ('c9', 'c53', 'ser')):
    for m, dx in zip(MANG, (-.018, -.006, .006, .018)): ten, mau, dau, net = MANG[m]; ve(a, S10[t][m]['so_p15'], P, mau, dau, net, dx, ten)
for (m, t, n), dx in zip((('S', 'c53', 'ViT-S, Caltech'), ('R', 'c53', 'ResNet-50, Caltech'), ('S', 'ser', 'ViT-S, Serengeti'), ('R', 'ser', 'ResNet-50, Serengeti')), (-.018, -.006, .006, .018)): _, mau, dau, _n = MANG[m.lower()]; ve(A[3], S12['G'][m][t], ['p0', 'p15', 'p40', 'p100'], mau, dau, '-' if t == 'c53' else ':', dx, n, t == 'ser')
A[0].set_ylabel('Change from α = 0.15 (points)', fontsize=9); f.get_layout_engine().set(h_pad=.015); f.supxlabel('Padding on each side, α', fontsize=9); [A[i].legend(fontsize=8 if i == 3 else 8.5, frameon=False, loc='lower left', handlelength=2.4, borderaxespad=.1, labelspacing=.25) for i in (2, 3)]; f.savefig(O / 'fig2_width.png', dpi=600, facecolor='white')
