import json, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18, 'axes.titlesize': 22, 'axes.labelsize': 20,
                     'xtick.labelsize': 17, 'ytick.labelsize': 17, 'legend.fontsize': 17, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})
ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, 'results')
FIGURES = os.path.join(ROOT, 'figures')
os.makedirs(FIGURES, exist_ok=True)
D = json.load(open(os.path.join(RESULTS, 'results.json')))
M = D['methods']
order = ['Raw OpenPhenom', 'Standard ZCA Sphering', 'Recursion PCA-CenterScale (Exp)', 'Recursion TVN (Exp)',
         'Ablation 1: + Spatial Deconfounding', 'Ablation 2: + Plate Median/MAD', 'PS-TVN-ZCA (Ours, Full)']
labels = ['Raw\nOpenPhenom', 'Standard\nZCA', 'Recursion\nPCA-CenterScale', 'Recursion\nTVN', 'Ablation 1\n+ Spatial', 'Ablation 2\n+ Plate Med/MAD', 'PS-TVN-ZCA\n(Ours)']
colors = ['#9e9e9e', '#bdbdbd', '#7fa8d9', '#3b6fb6', '#f2c27b', '#e8a04b', '#c0392b']


def check_box_fit(fig, ax, margin_px=14):
    """Assert every text artist that sits inside a rounded box stays within the box with a margin."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [p.get_window_extent(r) for p in ax.patches if isinstance(p, FancyBboxPatch)]
    problems = []
    margins = []
    for t in ax.texts:
        tb = t.get_window_extent(r)
        cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
        for b in boxes:
            if b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1:
                margins.append((round(min(tb.x0 - b.x0, b.x1 - tb.x1)), round(tb.y0 - b.y0), round(b.y1 - tb.y1), t.get_text().split('\n')[0]))
                if tb.x0 < b.x0 + margin_px or tb.x1 > b.x1 - margin_px or tb.y0 < b.y0 + margin_px or tb.y1 > b.y1 - margin_px:
                    problems.append(t.get_text().replace('\n', ' | '))
                break
    print('horizontal margins px:', margins)
    print('boxes', [(round(b.x0), round(b.x1), round(b.x1-b.x0)) for b in boxes])
    print('texts', [(t.get_text().split('\n')[0], round(t.get_window_extent(r).x0), round(t.get_window_extent(r).x1)) for t in ax.texts])
    if problems:
        raise SystemExit('Text too close to box edge: ' + '; '.join(problems))
    print('fig1 box-fit check passed')

# ---------------- Figure 1: pipeline ----------------
fig, ax = plt.subplots(figsize=(30, 11))
ax.set_xlim(0, 30); ax.set_ylim(0, 11); ax.axis('off')
def box(x, y, w, h, text, fc, ec='#333333', fs=19, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.25', fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight=weight, linespacing=1.4)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=22, lw=2.8, color='#333333', shrinkA=0, shrinkB=0))
ax.text(15.0, 10.5, 'PS-TVN-ZCA: Plate- & Spatially-Deconfounded TVN\nwith Control ZCA Re-Whitening', ha='center', va='center', fontsize=27, fontweight='bold', linespacing=1.3)
ax.text(15.0, 9.25, 'Unsupervised: uses EMPTY_control wells, all-well plate statistics, and technical metadata\n(experiment, plate, well row/column). No biological relationship or target labels are used.', ha='center', va='center', fontsize=18, style='italic', color='#444444', linespacing=1.3)
y0, h, w, gap = 5.5, 3.0, 4.3, 0.7
steps = [
    ('Input\nOpenPhenom-S/16\nRxRx3-core\n222,601 wells\n× 384 dims', '#eeeeee'),
    ('Stage 1\nGlobal control std.\n+ spatial position\nRidge regression\n(fit on controls)', '#dbe8f6'),
    ('Stage 2\nTVN per experiment\ncontrol PCA, per-batch\ncontrol CenterScale\n+ regularized CORAL', '#dbe8f6'),
    ('Stage 3\nRobust plate-level\nmedian / MAD\nnormalization\n(one shift per plate)', '#fbe3c2'),
    ('Stage 4\nPost-plate control\nZCA re-whitening\n(power −0.5,\nregularized)', '#f6d6d2'),
    ('Output\nAligned embeddings\n→ gene / compound\nmean profiles\n→ cosine retrieval', '#eeeeee'),
]
xs = [0.4 + i * (w + gap) for i in range(6)]
for x, (t, fc) in zip(xs, steps):
    box(x, y0, w, h, t, fc, fs=19)
for x in xs[:-1]:
    arrow(x + w + 0.17, y0 + h / 2, x + w + gap - 0.17, y0 + h / 2)
ax.text(15.0, 4.75, 'Evaluation against Recursion EFAAR baselines: Raw OpenPhenom, PCA-CenterScale, TVN', ha='center', fontsize=19, color='#444444')
bw = 9.0
box(0.4, 0.5, bw, 3.3, 'Known-relationship recall\nCORUM · HuMAP · Reactome\nSIGNOR · StringDB\n(two-tailed recall @5% / @10%)', '#eaf5ea', fs=20)
box(10.5, 0.5, bw, 3.3, 'Compound → gene retrieval\n487 compounds with\nknown targets (≤ 1 µM)\nmacro AUROC · AP · Recall@5%', '#eaf5ea', fs=20)
box(20.6, 0.5, bw, 3.3, 'Technical confounding & geometry\nexperiment / plate probes,\nspatial R², hubness skew,\nanisotropy, effective rank', '#eaf5ea', fs=20)
ox = xs[-1] + w / 2
ax.plot([ox, ox], [y0 - 0.08, 4.25], color='#333333', lw=2.8)
ax.plot([0.4 + bw / 2, ox], [4.25, 4.25], color='#333333', lw=2.8, solid_capstyle='butt')
for xc in [0.4 + bw / 2, 10.5 + bw / 2, 20.6 + bw / 2]:
    arrow(xc, 4.25, xc, 3.9)
check_box_fit(fig, ax)
fig.savefig(os.path.join(FIGURES, 'fig1_pipeline.png'), bbox_inches='tight', pad_inches=0.25); fig.savefig(os.path.join(RESULTS, 'fig1_pipeline.pdf'), bbox_inches='tight', pad_inches=0.25); plt.close(fig)

# ---------------- Figure 2: biological recall ----------------
srcs = ['CORUM', 'HuMAP', 'Reactome', 'SIGNOR', 'StringDB']
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
for ax, met, ttl in zip(axes, ['recall_5', 'recall_10'], ['Two-tailed recall @ 5%', 'Two-tailed recall @ 10% (EFAAR default 0.05/0.95)']):
    w = 0.115; xs = np.arange(len(srcs) + 1)
    for i, (nm, lb, c) in enumerate(zip(order, labels, colors)):
        vals = [M[nm]['bio'][s][met] for s in srcs] + [M[nm]['bio']['MEAN_EFAAR_5'][met]]
        ax.bar(xs + (i - 3) * w, vals, w, color=c, label=lb.replace('\n', ' '), edgecolor='black', lw=0.6)
    ax.axhline(0.05 if met == 'recall_5' else 0.10, color='gray', ls='--', lw=1.5)
    ax.set_xlim(-0.55, len(srcs) + 1.25)
    ax.text(len(srcs) + 0.5, (0.05 if met == 'recall_5' else 0.10) + 0.008, 'random\nbaseline', color='#555555', fontsize=16, ha='left', va='bottom', linespacing=1.2)
    ax.set_xticks(xs); ax.set_xticklabels(srcs + ['Mean of 5'], fontsize=18)
    ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.set_ylabel('Recall'); ax.set_title(ttl, fontweight='bold'); ax.set_ylim(0, 0.68)
    ax.grid(axis='y', alpha=0.3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle('Biological relationship recall on RxRx3-core (735 CRISPR genes, Recursion EFAAR benchmarks)', fontsize=24, fontweight='bold')
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(os.path.join(FIGURES, 'fig2_biological_recall.png'), bbox_inches='tight', pad_inches=0.25); fig.savefig(os.path.join(RESULTS, 'fig2_biological_recall.pdf'), bbox_inches='tight', pad_inches=0.25); plt.close(fig)

# ---------------- Figure 3: compound-gene, confounding, geometry ----------------
fig, axes = plt.subplots(1, 3, figsize=(26, 9))
x = np.arange(len(order))
ax = axes[0]
cg = D['compound_gene_same_scoring']['signed_cosine']
mets = [('macro_auroc', 'Macro AUROC', '#3b6fb6'), ('recall_at_5pct', 'Recall@5%', '#c0392b')]
w = 0.38
for j, (m, lb, c) in enumerate(mets):
    vals = [M[nm]['compound_gene_cos'][m] for nm in order]
    bars = ax.bar(x + (j - 0.5) * w, vals, w, color=c, label=lb, edgecolor='black', lw=0.6)
    for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + 0.008, f'{v:.3f}', ha='center', va='bottom', fontsize=14, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=16, rotation=40, ha='right', rotation_mode='anchor')
for _t in ax.get_xticklabels(): _t.set_linespacing(1.25)
ax.set_ylim(0, 0.80); ax.set_title('Compound → gene retrieval\n(signed cosine, same scoring for all)', fontweight='bold'); ax.legend(loc='upper left'); ax.grid(axis='y', alpha=0.3)

ax = axes[1]
mets = [('exp_probe_acc', 'Experiment probe acc.', '#3b6fb6'), ('plate_within_exp_probe_acc', 'Plate-within-experiment probe acc.', '#e8a04b'), ('spatial_r2_col', 'Spatial R² (column)', '#2e8b57')]
w = 0.27
for j, (m, lb, c) in enumerate(mets):
    vals = [M[nm]['batch'][m] for nm in order]
    ax.bar(x + (j - 1) * w, vals, w, color=c, label=lb, edgecolor='black', lw=0.6)
ax.axhline(0, color='black', lw=1)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=16, rotation=40, ha='right', rotation_mode='anchor')
for _t in ax.get_xticklabels(): _t.set_linespacing(1.25)
ax.set_title('Technical confounding (lower = less)\nlinear probes / spatial regression', fontweight='bold'); ax.legend(loc='upper right', fontsize=15); ax.grid(axis='y', alpha=0.3)

gs = axes[2].get_subplotspec().subgridspec(2, 1, hspace=0.18)
axes[2].remove()
axt = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1])
for a_, key, ttl, ylab, better in [(axt, 'hubness_skew_k10', 'Hubness skewness (k=10): lower = better', 'Hubness skewness', 'low'),
                                   (axb, 'effective_rank', 'Effective rank: higher = less collapsed', 'Effective rank', 'high')]:
    vals = [M[nm]['geom'][key] for nm in order]
    bars = a_.bar(x, vals, 0.62, color=colors, edgecolor='black', lw=0.6)
    for b_, v in zip(bars, vals): a_.text(b_.get_x() + b_.get_width() / 2, v + 0.03 * max(vals), f'{v:.2f}' if key == 'hubness_skew_k10' else f'{v:.1f}', ha='center', fontsize=15)
    a_.set_ylim(0, max(vals) * 1.18); a_.set_ylabel(ylab, fontsize=17); a_.grid(axis='y', alpha=0.3)
    a_.set_title(ttl, fontweight='bold', fontsize=19)
axt.set_xticks([]); axt.spines['bottom'].set_visible(False)
axb.set_xticks(x); axb.set_xticklabels(labels, fontsize=16, rotation=40, ha='right', rotation_mode='anchor')
for _t in axb.get_xticklabels(): _t.set_linespacing(1.25)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'fig3_compound_batch_geometry.png'), bbox_inches='tight', pad_inches=0.25); fig.savefig(os.path.join(RESULTS, 'fig3_compound_batch_geometry.pdf'), bbox_inches='tight', pad_inches=0.25); plt.close(fig)

# ---------------- Figure 4: forest plot of paired bootstrap deltas vs TVN ----------------
B = D['paired_gene_bootstrap_ours_vs']['Recursion TVN (Exp)']
rows = [('MEAN_EFAAR_5', 'r5', 'Mean of 5 sources, recall @5%'), ('MEAN_EFAAR_5', 'r10', 'Mean of 5 sources, recall @10%'),
        ('CORUM', 'r5', 'CORUM recall @5%'), ('HuMAP', 'r5', 'HuMAP recall @5%'), ('Reactome', 'r5', 'Reactome recall @5%'),
        ('SIGNOR', 'r5', 'SIGNOR recall @5%'), ('StringDB', 'r5', 'StringDB recall @5%'),
        ('CORUM', 'r10', 'CORUM recall @10%'), ('HuMAP', 'r10', 'HuMAP recall @10%'), ('Reactome', 'r10', 'Reactome recall @10%'),
        ('SIGNOR', 'r10', 'SIGNOR recall @10%'), ('StringDB', 'r10', 'StringDB recall @10%'),
        ('MEAN_ALL_6', 'auroc', 'Mean AUROC (6 sources)'), ('MEAN_ALL_6', 'auprc', 'Mean AUPRC (6 sources)')]
fig, ax = plt.subplots(figsize=(16, 11))
for i, (k, m, lb) in enumerate(rows):
    v = B[k][m]; y = len(rows) - 1 - i
    c = '#c0392b' if v['p_value'] < 0.05 and v['mean_delta'] > 0 else ('#555555' if v['p_value'] >= 0.05 else '#3b6fb6')
    ax.errorbar(v['mean_delta'], y, xerr=[[v['mean_delta'] - v['ci95_low']], [v['ci95_high'] - v['mean_delta']]], fmt='o', color=c, ms=13, lw=3, capsize=7)
    ax.text(0.255, y, f"p = {v['p_value']:.3f}", va='center', fontsize=16, color=c)
ax.axvline(0, color='black', lw=1.5, ls='--')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=17)
ax.set_xlabel('Δ  PS-TVN-ZCA − Recursion TVN   (paired gene bootstrap, 1,000 replicates, 95% CI)')
ax.set_xlim(-0.13, 0.31)
ax.set_title('Paired comparison against Recursion TVN\n(red = significant improvement, gray = not significant)', fontweight='bold')
ax.grid(axis='x', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, 'fig4_bootstrap_forest_vs_tvn.png'), bbox_inches='tight', pad_inches=0.25); fig.savefig(os.path.join(RESULTS, 'fig4_bootstrap_forest_vs_tvn.pdf'), bbox_inches='tight', pad_inches=0.25); plt.close(fig)
print('figures written')
