# Hình 3: ba bước của mức đổi ở đệm 100% với mạng đóng băng.   python ve_hinh_3.py  ->  fig3_steps.png
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path; from PIL import Image
O = Path(__file__).resolve().parent; KQ = O.parent / '3_phan_tich'
def hinh3():
    N = json.loads((KQ / 'so_lieu_v10.json').read_text(encoding='utf-8')); plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': 8.5, 'axes.linewidth': .6, 'axes.edgecolor': '#666666', 'xtick.color': '#222222', 'ytick.color': '#444444', 'ytick.major.width': .6})
    f, A = plt.subplots(1, 2, figsize=(3.25, 1.38), sharey=True, layout='constrained'); B = (('chi_tiet', 'Lost detail', '#9a9a9a'), ('co_nho', 'Smaller animal', '#6a4ce2'), ('nen', 'Real background', '#008a17')); M = (('b', 'ViT-B'), ('s', 'ViT-S'), ('r', 'ResNet\n-50'), ('c', 'Bio-\nCLIP 2'))
    for a, t, ten in zip(A, ('c53', 'ser'), ('(a) Caltech, 53 sites', '(b) Serengeti, 44 sites')):
        a.axhline(0, color='#666666', lw=.7, zorder=1); a.set_title(ten, fontsize=8.5, loc='left', pad=3)
        for i, (m, _) in enumerate(M):
            q = N[t][m]['tach']
            for j, (k, n, mau) in enumerate(B): x = i + (j - 1) * .26 - .08; a.bar(x, q[k]['tb'], .22, color=mau, zorder=2, label=n if i == 0 else None); a.vlines(x, *q[k]['kt95'], color='#222222', lw=.7, zorder=3)
            a.plot(i + .40, q['tong']['tb'], marker='D', ms=3.2, color='black', ls='', zorder=4, label='Sum' if i == 0 else None)
        a.set_xticks(range(4)); a.set_xticklabels([n for _, n in M], fontsize=7.5, linespacing=.85); a.tick_params(axis='x', length=0, pad=2); a.tick_params(axis='y', labelsize=8, length=2.5, pad=2); a.set_ylim(-7, 9.4); a.set_yticks([-6, -3, 0, 3, 6, 9]); a.set_yticklabels(['−6', '−3', '0', '3', '6', '9']); a.set_xlim(-.55, 3.62); a.grid(axis='y', color='#e4e4e4', lw=.5); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False)
    A[0].set_ylabel('Change (points)', fontsize=8.5, labelpad=1); h, l = A[0].get_legend_handles_labels(); o = [l.index(n) for n in ('Lost detail', 'Smaller animal', 'Real background', 'Sum')]; f.legend([h[i] for i in o], [l[i] for i in o], loc='outside lower center', ncol=4, fontsize=8, frameon=False, handlelength=1, handletextpad=.35, columnspacing=.9, borderaxespad=.1); f.get_layout_engine().set(h_pad=.01, w_pad=.01); f.savefig(O / 'fig3_steps.png', dpi=600, facecolor='white'); print('Hình 3', Image.open(O / 'fig3_steps.png').size)
hinh3()
