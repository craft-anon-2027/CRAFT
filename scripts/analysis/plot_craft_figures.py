"""Deterministic Matplotlib statistical figure generator for CRAFT.

Regenerates ONLY the 4 statistical plots from evidence/craft/master_results.json
and evidence/craft/sim2real_results.json:
  - pareto_cost.{pdf,png}
  - label_efficiency.{pdf,png}
  - tolerance_sigma.{pdf,png}
  - stratified_robustness.{pdf,png}

Custom architecture/real-frame composite artwork (framework.{pdf,png},
qualitative.{pdf,png}, teaser.{pdf,png}) is strictly untouched.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pypdf

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 1.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def save_clean(fig: plt.Figure, out_dir: Path, stem: str, formats: tuple[str, ...] = ('png', 'pdf')) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if 'pdf' in formats:
        pdf_path = out_dir / f'{stem}.pdf'
        fig.savefig(
            pdf_path,
            bbox_inches='tight',
            pad_inches=0.06,
            metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'Author': None, 'Title': None},
        )
        reader = pypdf.PdfReader(str(pdf_path))
        writer = pypdf.PdfWriter()
        for page in reader.pages:
            writer.add_page(page)
        writer.add_metadata({
            '/Producer': '',
            '/Creator': '',
            '/Author': '',
            '/Title': '',
            '/Subject': '',
            '/Keywords': '',
        })
        tmp_pdf = out_dir / f'.{stem}.clean.pdf'
        with open(tmp_pdf, 'wb') as f:
            writer.write(f)
        raw = tmp_pdf.read_bytes()
        raw = re.sub(
            rb'/(?:Author|Creator|Producer|Title|Subject|Keywords|CreationDate|ModDate)\s*\([^()]*\)',
            lambda m: b' ' * len(m.group(0)),
            raw,
        )
        tmp_pdf.write_bytes(raw)
        tmp_pdf.replace(pdf_path)

    if 'png' in formats:
        png_path = out_dir / f'{stem}.png'
        fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
        with Image.open(png_path) as im:
            clean_im = Image.fromarray(np.asarray(im))
            clean_im.save(png_path, format='PNG', dpi=(300, 300))

    plt.close(fig)


def plot_pareto_cost(res: dict, s2r: dict, out_dir: Path, formats: tuple[str, ...] = ('png', 'pdf')) -> None:
    acc_m = res['accident']['main']
    cost_m = res['accident']['cost']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.75), gridspec_kw={'width_ratios': [1.08, 1.0]})

    pts = [
        ('Single-Pass (8B)', cost_m['Qwen3-VL-8B Single-Pass']['seconds'], acc_m['Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}']['IID']['ACCS'], 'o', '#78909C', 110, (1.1, 0.008), 'left', False),
        ('Saha Coarse-to-Fine (8B)', cost_m['Saha Coarse-to-Fine (8B)']['seconds'], acc_m['Saha Coarse-to-Fine (8B)~\\cite{saha2026}']['IID']['ACCS'], 'v', '#90A4AE', 120, (1.1, -0.006), 'left', False),
        ('Huang Two-Pass + Crop (8B)', cost_m['Huang Two-Pass + Crop (8B)']['seconds'], acc_m['Huang Two-Pass + Crop (8B)~\\cite{huang2026}']['IID']['ACCS'], 'D', '#EF6C00', 125, (1.1, -0.006), 'left', False),
        ('CRAFT Zero-Shot', cost_m['CRAFT (Zero-Shot, Qwen3-VL-8B)']['seconds'], acc_m['CRAFT (Zero-Shot, Qwen3-VL-8B)']['IID']['ACCS'], 's', '#2E7D32', 125, (0.0, 0.020), 'center', True),
        ('Tatematsu\n(Oracle, 2xGPU)', cost_m['Tatematsu 3-Stage (8B, vLLM TP=2)']['seconds'], acc_m['Tatematsu 3-Stage (8B, +GT layout$^\\dagger$)~\\cite{tatematsu2026}']['IID']['ACCS'], '^', '#1F618D', 145, (0.0, -0.045), 'center', False),
        ('CRAFT + LoRA\n(Merged + Cached ViT)', 12.45, acc_m['CRAFT + LoRA (Trained, 3 seeds)']['IID']['ACCS'], '*', '#C62828', 260, (1.2, -0.012), 'left', True),
    ]

    # Single-GPU Pareto frontier
    pareto_x = [pts[0][1], pts[2][1], pts[5][1]]
    pareto_y = [pts[0][2], pts[2][2], pts[5][2]]
    ax1.plot(pareto_x, pareto_y, linestyle='--', color='#E57373', linewidth=1.9, zorder=2)

    for lbl, xv, yv, mk, col, sz, (dx, dy), ha, bold in pts:
        ax1.scatter([xv], [yv], marker=mk, s=sz, color=col, edgecolors='black', linewidths=0.9, zorder=4)
        ax1.text(
            xv + dx,
            yv + dy,
            lbl,
            fontsize=8.8,
            fontweight=('bold' if bold else 'normal'),
            ha=ha,
            va='center',
            color='#111111',
        )

    ax1.set_xlim(0, 40.5)
    ax1.set_ylim(0.275, 0.600)
    ax1.set_xlabel('Per-Clip Inference Latency on RTX 4090 D (s) $\\downarrow$', fontsize=10.2)
    ax1.set_ylabel('ACCIDENT-IID $\\mathrm{ACC}^S$ $\\uparrow$', fontsize=10.2)
    ax1.set_title('(a) Compute–Accuracy Pareto Frontier', fontsize=11.2, fontweight='bold', pad=8)
    ax1.grid(True, linestyle=':', alpha=0.55)

    # Panel (b): Sim-to-Real drift vs frozen geometric calibration
    drift = s2r['pixel_lora_drift_diagnostic']
    bars_lbl = [
        'CARLA\nPixel-LoRA\n(dev)',
        'CARLA\nState-LoRA\n(dev)',
        'Uncalib.\nBase\n(dev)',
        'CRAFT\nZero-Shot\n(n=2,027)',
        'CRAFT +\nGeom. Cal.\n(n=2,027)',
    ]
    bars_val = [
        float(drift['carla_pixel_lora_sft']['ACCS']),
        float(drift['carla_state_lora']['ACCS']),
        float(drift['unadapted_base']['ACCS']),
        float(s2r['uncalibrated_zs']['ACCS']),
        float(s2r['prior_invariant_geom_calibrated']['ACCS']),
    ]
    bars_col = ['#EF5350', '#FF8A65', '#B0BEC5', '#66BB6A', '#2E7D32']
    xs = np.arange(len(bars_val))
    ax2.bar(xs, bars_val, width=0.56, color=bars_col, edgecolor='black', linewidth=0.85, zorder=3)
    ax2.axvline(2.5, linestyle='--', color='#90A4AE', linewidth=1.0, zorder=2)
    for xi, bv in zip(xs, bars_val):
        ax2.text(xi, bv + 0.010, f'{bv:.4f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold')

    ax2.set_xticks(xs)
    ax2.set_xticklabels(bars_lbl, fontsize=8.4)
    ax2.set_ylim(0.12, 0.56)
    ax2.set_ylabel('Real-CCTV $\\mathrm{ACC}^S$ $\\uparrow$', fontsize=10.2)
    ax2.set_title('(b) Sim-to-Real Drift vs. Frozen Calibration', fontsize=11.2, fontweight='bold', pad=8)
    ax2.grid(True, axis='y', linestyle=':', alpha=0.55)

    fig.tight_layout(w_pad=2.0)
    save_clean(fig, out_dir, 'pareto_cost', formats=formats)


def plot_label_efficiency(res: dict, out_dir: Path, formats: tuple[str, ...] = ('png', 'pdf')) -> None:
    le = res['accident']['label_efficiency']
    acc_m = res['accident']['main']
    fracs = [0, 25, 50, 100]
    keys = ['0.00', '0.25', '0.50', '1.00']
    accs = [float(le[k]['ACCS']) for k in keys]
    med_dt = [float(le[k]['median_abs_err_s']) for k in keys]

    zs_val = float(acc_m['CRAFT (Zero-Shot, Qwen3-VL-8B)']['IID']['ACCS'])
    huang_val = float(acc_m['Huang Two-Pass + Crop (8B)~\\cite{huang2026}']['IID']['ACCS'])
    saha32_val = float(acc_m['Saha Coarse-to-Fine (32B)~\\cite{saha2026}']['IID']['ACCS'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.75))

    ax1.plot(fracs, accs, '-o', color='#C62828', linewidth=2.3, markersize=7.5, label='CRAFT + LoRA', zorder=4)
    ax1.axhline(zs_val, linestyle='--', color='#2E7D32', linewidth=1.6, label=f'CRAFT Zero-Shot ({zs_val:.4f})', zorder=2)
    ax1.axhline(huang_val, linestyle=':', color='#EF6C00', linewidth=1.7, label=f'Huang Two-Pass + Crop (8B) ({huang_val:.4f})', zorder=2)
    ax1.axhline(saha32_val, linestyle='-.', color='#1F618D', linewidth=1.6, label=f'Saha Coarse-to-Fine (32B) ({saha32_val:.4f})', zorder=2)

    offsets_a = [(2.0, 0.0055), (0.0, 0.0065), (0.0, 0.0065), (-2.0, 0.0065)]
    for fx, ay, (ox, oy) in zip(fracs, accs, offsets_a):
        ax1.text(fx + ox, ay + oy, f'{ay:.4f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold')

    ax1.set_xticks(fracs)
    ax1.set_xlim(-6, 107)
    ax1.set_ylim(0.405, 0.582)
    ax1.set_xlabel('Labeled Training Split Fraction (%)', fontsize=10.1)
    ax1.set_ylabel('ACCIDENT-IID $\\mathrm{ACC}^S$ $\\uparrow$', fontsize=10.1)
    ax1.set_title('(a) Grounding Score vs. Supervision Budget', fontsize=11.0, fontweight='bold', pad=8)
    ax1.grid(True, linestyle=':', alpha=0.55)
    ax1.legend(loc='lower right', fontsize=8.1, framealpha=0.94)

    ax2.plot(fracs, med_dt, '-s', color='#6A1B9A', linewidth=2.3, markersize=7.5, label='CRAFT + LoRA Median $|\\Delta t|$', zorder=4)
    ax2.axhline(1.00, linestyle='--', color='#607D8B', linewidth=1.5, label='1.00s Sub-Second Target', zorder=2)
    for fx, my in zip(fracs, med_dt):
        ax2.text(fx, my + 0.045, f'{my:.2f}s', ha='center', va='bottom', fontsize=8.9, fontweight='bold')

    ax2.set_xticks(fracs)
    ax2.set_xlim(-6, 107)
    ax2.set_ylim(0.72, 1.88)
    ax2.set_xlabel('Labeled Training Split Fraction (%)', fontsize=10.1)
    ax2.set_ylabel('Median Onset Error $|\\Delta t|$ (s) $\\downarrow$', fontsize=10.1)
    ax2.set_title('(b) Sub-Second Onset Precision Scaling', fontsize=11.0, fontweight='bold', pad=8)
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.legend(loc='upper right', fontsize=8.5, framealpha=0.94)

    fig.tight_layout(w_pad=2.0)
    save_clean(fig, out_dir, 'label_efficiency', formats=formats)


def plot_tolerance_sigma(res: dict, out_dir: Path, formats: tuple[str, ...] = ('png', 'pdf')) -> None:
    sig = res['accident']['sigma']
    series = [
        ('CRAFT + LoRA', 'CRAFT + LoRA (Trained, 3 seeds)', '-o', '#C62828', 2.3),
        ('CRAFT Zero-Shot', 'CRAFT (Zero-Shot, Qwen3-VL-8B)', '-s', '#2E7D32', 2.1),
        ('Saha Coarse-to-Fine (32B)', 'Saha Coarse-to-Fine (32B)~\\cite{saha2026}', '--^', '#1F618D', 1.9),
        ('Huang Two-Pass + Crop (8B)', 'Huang Two-Pass + Crop (8B)~\\cite{huang2026}', '-.D', '#EF6C00', 1.9),
        ('Single-Pass (8B)', 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}', ':v', '#607D8B', 1.8),
    ]
    xs = [0, 1, 2]
    xlbls = ['0.50s\n(Strict)', '1.00s\n(Official)', '2.00s\n(Coarse)']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))
    for ax, sp, title in (
        (ax1, 'IID', '(a) ACCIDENT-IID ($n = 1{,}520$)'),
        (ax2, 'OOD', '(b) ACCIDENT-OOD ($n = 1{,}573$)'),
    ):
        for disp, key, style, col, lw in series:
            sv = sig[key][sp]
            ys = [sv['ACCS@0.5'], sv['ACCS@1'], sv['ACCS@2']]
            ax.plot(xs, ys, style, color=col, linewidth=lw, markersize=7.0, label=disp)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=9.3)
        ax.set_xlabel('Temporal Kernel Tolerance $\\sigma_t$', fontsize=10.1)
        ax.set_ylabel('$\\mathrm{ACC}^S$ $\\uparrow$', fontsize=10.1)
        ax.set_title(title, fontsize=11.0, fontweight='bold', pad=8)
        ax.grid(True, linestyle=':', alpha=0.55)
    ax1.set_ylim(0.05, 0.63)
    ax1.set_yticks([0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    ax1.yaxis.set_major_formatter('{x:.2f}')
    ax1.legend(
        loc='lower right',
        fontsize=7.3,
        framealpha=0.95,
        labelspacing=0.22,
        borderpad=0.30,
        borderaxespad=0.30,
        handlelength=1.8,
    )

    fig.tight_layout(w_pad=2.0)
    save_clean(fig, out_dir, 'tolerance_sigma', formats=formats)


def plot_stratified_robustness(res: dict, out_dir: Path, formats: tuple[str, ...] = ('png', 'pdf')) -> None:
    st = res['accident']['stratified']
    strata_specs = [
        ('day_time', 'night', 'Night\n(n=486)'),
        ('weather', 'rain', 'Rain\n(n=236)'),
        ('weather', 'snow', 'Snow\n(n=93)'),
        ('scene_layout', 'highway', 'Highway\n(n=698)'),
        ('scene_layout', 'signalized_intersection', 'Signal. Inter.\n(n=539)'),
        ('quality', 'Poor', 'Poor Qual.\n(n=573)'),
        ('quality', 'Very_Poor', 'Very Poor\n(n=235)'),
    ]
    methods = [
        ('Single-Pass (8B)', 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}', '#B0BEC5'),
        ('Huang Two-Pass + Crop (8B)', 'Huang Two-Pass + Crop (8B)~\\cite{huang2026}', '#FFB74D'),
        ('Saha Coarse-to-Fine (32B)', 'Saha Coarse-to-Fine (32B)~\\cite{saha2026}', '#64B5F6'),
        ('CRAFT Zero-Shot', 'CRAFT (Zero-Shot, Qwen3-VL-8B)', '#43A047'),
        ('CRAFT + LoRA', 'CRAFT + LoRA (Trained, 3 seeds)', '#C62828'),
    ]

    fig, ax = plt.subplots(figsize=(10.3, 3.85))
    x = np.arange(len(strata_specs))
    w = 0.155
    for idx, (disp, key, col) in enumerate(methods):
        vals = [float(st[attr][sval][key]) for attr, sval, _ in strata_specs]
        ax.bar(x + (idx - 2) * w, vals, width=w, color=col, edgecolor='black', linewidth=0.65, label=disp, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in strata_specs], fontsize=9.2)
    ax.set_ylim(0.18, 0.75)
    ax.set_ylabel('ACCIDENT-IID $\\mathrm{ACC}^S$ $\\uparrow$', fontsize=10.2)
    ax.set_title('Stratified Surveillance Robustness Across Illumination, Weather, Road Geometry, and Video Compression', fontsize=10.8, fontweight='bold', pad=10)
    ax.grid(True, axis='y', linestyle=':', alpha=0.55)
    ax.legend(ncol=5, loc='upper center', fontsize=8.2, framealpha=0.95, columnspacing=1.0, handletextpad=0.5)

    fig.tight_layout()
    save_clean(fig, out_dir, 'stratified_robustness', formats=formats)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(
        description='Generate deterministic CRAFT statistical plots from evidence/craft/*.json.'
    )
    ap.add_argument(
        '--out_dir',
        default=str(root / 'runs' / 'figures_craft'),
        help='Output directory for generated plots (default: runs/figures_craft).',
    )
    ap.add_argument(
        '--formats',
        default=None,
        help='Comma-separated formats to emit (default: png,pdf; or png only if --out_dir points to assets/).',
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    if args.formats is None:
        formats = ('png',) if out_dir.resolve() == (root / 'assets').resolve() else ('png', 'pdf')
    else:
        formats = tuple(f.strip().lower().lstrip('.') for f in args.formats.split(',') if f.strip())

    res = json.loads((root / 'evidence/craft/master_results.json').read_text(encoding='utf-8'))
    s2r = json.loads((root / 'evidence/craft/sim2real_results.json').read_text(encoding='utf-8'))

    plot_pareto_cost(res, s2r, out_dir, formats=formats)
    plot_label_efficiency(res, out_dir, formats=formats)
    plot_tolerance_sigma(res, out_dir, formats=formats)
    plot_stratified_robustness(res, out_dir, formats=formats)
    print(f'Regenerated 4 statistical figures ({",".join(formats)}) in {out_dir} with stripped metadata.')


if __name__ == '__main__':
    main()
