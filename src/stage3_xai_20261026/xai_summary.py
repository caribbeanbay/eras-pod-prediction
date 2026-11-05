"""XAI 민감도 집계·그림. import 시 파일·모델·환자 자료에 접근하지 않는다."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

MODELS = ('structured_gru', 'nursing_transformer', 'late_logistic')
PANELS = (('DG_PPG', 2), ('TG_PG', 3), ('TG_PG', 4))
COLORS = ('#0072B2', '#B47700', '#7655A5')
MODEL_LABELS = ('Structured GRU', 'Nursing Transformer', 'Late-logistic fusion')


def effect_key(effect):
    return (effect['kind'], effect['feature'], int(effect['source_pod']), int(effect['chunk_index']))


def mean_fold_explanations(folds):
    """반드시 5개 fold의 signed probability delta를 먼저 평균한다."""
    if set(folds) != set(range(5)):
        raise ValueError('FIVE_FOLDS_REQUIRED')
    indexed = []
    for fold in range(5):
        records = {}
        for row in folds[fold]:
            key = (int(row['episode_index']), row['group'], int(row['target_pod']))
            if key in records or (key[1], key[2]) not in PANELS:
                raise ValueError('XAI_CASE_KEY_INVALID')
            effects = {effect_key(e): e for e in row['effects']}
            if len(effects) != len(row['effects']):
                raise ValueError('DUPLICATE_XAI_EFFECT')
            for e in effects.values():
                if len(e['delta']) != 3 or not all(math.isfinite(v) and -1.000001 <= v <= 1.000001 for v in e['delta']):
                    raise ValueError('INVALID_PROBABILITY_DIFFERENCE')
            records[key] = (row, effects)
        indexed.append(records)
    keys = set(indexed[0])
    if not keys or any(set(x) != keys for x in indexed[1:]):
        raise ValueError('FOLD_CASE_ALIGNMENT_MISMATCH')
    result = []
    for key in sorted(keys):
        row0, e0 = indexed[0][key]
        if any(set(x[key][1]) != set(e0) for x in indexed[1:]):
            raise ValueError('FOLD_EFFECT_ALIGNMENT_MISMATCH')
        row = {'episode_index': key[0], 'group': key[1], 'target_pod': key[2], 'effects': []}
        for ek in sorted(e0):
            originals = [x[key][1][ek] for x in indexed]
            if any(x.get('has_input') != originals[0].get('has_input') for x in originals):
                raise ValueError('FOLD_INPUT_PRESENCE_MISMATCH')
            row['effects'].append({
                'kind': ek[0], 'feature': ek[1], 'source_pod': ek[2], 'chunk_index': ek[3],
                'has_input': bool(originals[0].get('has_input', True)),
                'delta': [math.fsum(x['delta'][j] for x in originals) / 5 for j in range(3)],
            })
        result.append(row)
    return result


def summarize(ensemble, patients_by_episode):
    """개별 기여·식별자·원문을 반환하지 않는 집계. 분모는 수술 episode이다.

    chunk 위치 자체는 서로 다른 환자에서 의미가 다르므로 chunk별 중요도를
    환자 간 평균하지 않는다. 텍스트 집계에는 POD 전체 제거 효과를 사용한다.
    """
    grouped = defaultdict(list)
    for row in ensemble:
        grouped[(row['group'], row['target_pod'])].append(row)
    if set(grouped) != set(PANELS):
        raise ValueError('THREE_PANELS_REQUIRED')
    output = []
    for group, pod in PANELS:
        cases = grouped[(group, pod)]
        ids = [r['episode_index'] for r in cases]
        patient_n = len({patients_by_episode[i] for i in ids})
        buckets = defaultdict(list)
        for row in cases:
            for effect in row['effects']:
                if effect['kind'] == 'text_chunk':
                    continue
                buckets[effect_key(effect)].append(effect)
        for key, effects in sorted(buckets.items()):
            # 모든 episode에 있는 intervention만 집계. 누락은 0이라고 가정하지 않는다.
            if len(effects) != len(cases):
                raise ValueError('EFFECT_DENOMINATOR_MISMATCH')
            for j, model in enumerate(MODELS):
                if (key[0] in ('dynamic', 'static', 'structured_all') and model == 'nursing_transformer') or (key[0].startswith('text') and model == 'structured_gru'):
                    continue
                values = [float(e['delta'][j]) for e in effects]
                output.append({
                    'group': group, 'target_pod': pod, 'model': model,
                    'input_type': key[0], 'feature': key[1], 'source_pod': key[2],
                    'episodes': len(cases), 'patients': patient_n,
                    'episodes_with_input_state': sum(bool(e['has_input']) for e in effects),
                    'mean_signed_probability_change': math.fsum(values) / len(values),
                    'mean_absolute_probability_change': math.fsum(abs(x) for x in values) / len(values),
                })
    return output


def write_aggregate_csv(rows, path):
    if not rows:
        raise ValueError('EMPTY_XAI_SUMMARY')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_sensitivity(rows, output_dir, font_family='Arial', synthetic=False):
    """기존 Figure의 글꼴·색상을 사용하는 합성/연구자용 집계 그림."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    out = Path(output_dir)
    settings = {'font.family': font_family, 'font.size': 8.5, 'text.color': '#172B3A',
                'axes.labelcolor': '#172B3A', 'axes.edgecolor': '#93A3AF', 'axes.linewidth': .65,
                'xtick.color': '#576B79', 'ytick.color': '#576B79', 'pdf.fonttype': 42,
                'ps.fonttype': 42, 'svg.fonttype': 'path', 'savefig.facecolor': 'white'}
    files = []
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 3, figsize=(9.2, 7.5))
        try:
            fig.subplots_adjust(left=.15, right=.92, bottom=.11, top=.91, wspace=.32, hspace=.55)
            variables = sorted({r['feature'] for r in rows if r['input_type'] == 'dynamic'})
            # 변수별/POD별 수치 척도를 두 모델·세 패널에 동일 적용한다.
            all_values = [100*r['mean_absolute_probability_change'] for r in rows if r['input_type']=='dynamic']
            vmax = max(all_values, default=0.0) or 1.0
            for rownum, model in enumerate(('structured_gru', 'late_logistic')):
                color = COLORS[0 if rownum == 0 else 2]
                cmap = LinearSegmentedColormap.from_list('xai', ['#FFFFFF', color])
                for col, (group, pod) in enumerate(PANELS):
                    ax = axes[rownum, col]
                    lookup = {(r['feature'],r['source_pod']):100*r['mean_absolute_probability_change'] for r in rows
                              if r['group']==group and r['target_pod']==pod and r['model']==model and r['input_type']=='dynamic'}
                    matrix = np.asarray([[lookup[(name, day)] for day in range(pod+1)] for name in variables])
                    im = ax.imshow(matrix, aspect='auto', cmap=cmap, vmin=0, vmax=vmax)
                    ax.set_xticks(range(pod+1), labels=range(pod+1))
                    ax.set_yticks(range(len(variables)), labels=variables if col==0 else ['']*len(variables))
                    ax.tick_params(axis='y', length=0, labelsize=7.5)
                    ax.set_xlabel('Input postoperative day')
                    name = 'DG/PPG' if group=='DG_PPG' else 'TG/PG'
                    ax.set_title(f'{name} | POD {pod}', fontweight='bold', fontsize=10, pad=9)
                    ax.text(-.12, 1.04, 'ABCDEF'[rownum*3+col], transform=ax.transAxes, fontweight='bold', fontsize=10)
                    if col==0:
                        ax.text(-.62, .5, MODEL_LABELS[0 if rownum==0 else 2], rotation=90,
                                transform=ax.transAxes, va='center', ha='center', color=color, fontweight='bold')
                cb = fig.colorbar(im, ax=list(axes[rownum]), fraction=.025, pad=.035)
                cb.set_label('Mean absolute probability change (pp)', fontsize=7.5)
                cb.ax.tick_params(labelsize=7)
            if synthetic:
                fig.text(.5,.015,'SYNTHETIC DEMO — NOT RESEARCH RESULTS',ha='center',color='#AB3333')
            for ext in ('pdf','svg','png'):
                path=out/f'XAI_structured_POD.{ext}'
                fig.savefig(path,dpi=400)
                files.append(path)
        finally:
            plt.close(fig)
        fig, axes = plt.subplots(1,3,figsize=(7.5,3.25))
        try:
            fig.subplots_adjust(left=.095,right=.98,top=.83,bottom=.28,wspace=.32)
            ymax=max((100*r['mean_absolute_probability_change'] for r in rows if r['input_type']=='text_day'),default=0) or 1
            for col,(group,pod) in enumerate(PANELS):
                ax=axes[col]
                for model, color, marker in zip(MODELS[1:],COLORS[1:],('s','^')):
                    lookup={r['source_pod']:100*r['mean_absolute_probability_change'] for r in rows
                            if r['group']==group and r['target_pod']==pod and r['model']==model and r['input_type']=='text_day'}
                    ax.plot(range(pod+1),[lookup[d] for d in range(pod+1)],color=color,marker=marker,lw=1.2,ms=4)
                ax.set_ylim(0,ymax*1.13)
                ax.set_xticks(range(pod+1))
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.set_xlabel('Removed nursing-note POD')
                if col==0: ax.set_ylabel('Mean absolute probability change (pp)')
                ax.spines[['top','right']].set_visible(False)
                ax.grid(axis='y',color='#E4E9EE',lw=.5)
                ax.set_axisbelow(True)
                name='DG/PPG' if group=='DG_PPG' else 'TG/PG'
                ax.set_title(f'{name} | POD {pod}',fontweight='bold',fontsize=10,pad=12)
                ax.text(-.15,1.08,'ABC'[col],transform=ax.transAxes,fontweight='bold',fontsize=10)
            handles=[Line2D([0],[0],color=c,marker=m,lw=1.2,label=l) for c,m,l in zip(COLORS[1:],('s','^'),MODEL_LABELS[1:])]
            fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.07),ncol=2,frameon=False,fontsize=8)
            if synthetic: fig.text(.5,.015,'SYNTHETIC DEMO — NOT RESEARCH RESULTS',ha='center',color='#AB3333')
            for ext in ('pdf','svg','png'):
                path=out/f'XAI_nursing_POD.{ext}'
                fig.savefig(path,dpi=400)
                files.append(path)
        finally:
            plt.close(fig)
    return files


LEGEND = '''XAI structured-input sensitivity at clinically prioritized postoperative days.
Cells show the mean absolute change in ERAS failure probability, in percentage points, after replacing a dynamic variable's causal carried-forward state at the indicated input POD with its fold-specific Train mean (zero in standardized units). All events within that POD are changed together. Event times, event counts, other variables, padding, and the fixed model are preserved. These are sensitivities of model input states, not importance estimates of newly measured observations. Both observed and carried-forward states may contribute. Signed changes are averaged across the five frozen folds before their absolute values are averaged across episodes. The same color scale is used across panels. No confidence intervals or causal interpretations are implied.

XAI nursing-note sensitivity at clinically prioritized postoperative days.
Points show the mean absolute change in ERAS failure probability after removing all encoded nursing chunks from the indicated input POD. The remaining chunks keep their original within-POD positions; the model's trained empty-text representation is used when a POD has no chunks. Each fold's frozen BERT chunk embeddings are reused, and cached predictions must reproduce the original model predictions before explanations are calculated. Individual chunk deletion is separately calculated for optional local clinical review. Signed changes are averaged across five fold probabilities before aggregation across episodes. These non-additive occlusion effects are not SHAP values, Integrated Gradients, causal effects, or percentage shares of total prediction. Only information available through the target POD is used. Model selection, fitting, threshold selection, and recalibration are not performed.
'''
