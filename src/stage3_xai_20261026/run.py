"""연구자 서버 실행 전용: 고정 Stage3 5-fold 앙상블 입력 가림 XAI.

import 시 실제 자료 접근 없음. 원 모델 재학습/보정/임계값 선택 없음.
기존 Test 입력·전처리·가중치를 재사용하며 .resume에는 개별 XAI 계산이
포함되므로 연구자 서버 내부에만 보관한다. Codex는 이 실행기를 실제
자료에 실행하거나 산출물을 조회하지 않는다.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import gc
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from xai_summary import MODELS, PANELS, LEGEND, mean_fold_explanations, summarize

DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])


class XaiRunError(ValueError):
    pass


def need(condition, code):
    if not condition:
        raise XaiRunError(code)


class DiscardText(io.TextIOBase):
    def write(self, value): return len(value)
    def flush(self): pass


def silent(function, *args, **kwargs):
    with redirect_stdout(DiscardText()), redirect_stderr(DiscardText()):
        return function(*args, **kwargs)


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def project_path(value, root, default):
    path = Path(default if value is None else value)
    return (path if path.is_absolute() else root/path).resolve()


def protect_output(output, root, test_dir, checkpoint_dir, training_report):
    protected = (root/'data', root/'src', root/'configs', test_dir, checkpoint_dir,
                 training_report.parent, root/'outputs/stage3_validation_20261017',
                 root/'outputs/stage3_clinical_metrics_20261022', root/'outputs/jamia_figures')
    for original in protected:
        original = original.resolve()
        need(output != original and original not in output.parents and output not in original.parents,
             'XAI_OUTPUT_OVERLAPS_EXISTING_ARTIFACTS')


@contextmanager
def run_lock(resume_dir):
    # 서버의 기존 checkpoint lock과 분리된 XAI 작업폴더 lock이다.
    need(os.name == 'posix', 'RESEARCH_SERVER_LINUX_REQUIRED')
    import fcntl
    stream = (resume_dir/'run.lock').open('a+b')
    try:
        try: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise XaiRunError('XAI_ALREADY_RUNNING') from None
        yield
    finally:
        stream.close()


def read_journal(path):
    """완료된 한 case씩 복구. 강제종료로 마지막 줄이 잘린 경우만 복원한다."""
    if not path.exists(): return []
    rows = []
    with path.open('r+b') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line: break
            if not line.endswith(b'\n'):
                stream.truncate(start)
                break
            try: row = json.loads(line)
            except (UnicodeError, ValueError): raise XaiRunError('XAI_RESUME_JOURNAL_INVALID') from None
            rows.append(row)
    return rows


def append_journal(path, row):
    encoded = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')+b'\n'
    with path.open('ab') as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def verify_case_base(context, fold, row, atol=2e-5):
    index, pod = row['episode_index'], row['target_pod']
    expected = [float(context.stored_fold_predictions[fold][m][index,pod]) for m in MODELS]
    base = row['base']
    need(len(base)==3 and all(math.isfinite(x) and 0<=x<=1 for x in base+expected), 'XAI_BASE_PROBABILITY_INVALID')
    error = max(abs(a-b) for a,b in zip(base,expected))
    need(error <= atol, 'XAI_SAVED_TEST_PREDICTION_NOT_REPRODUCED')
    return error


def verify_cached_batch(context, fold, bundle, batch, cache, start, tasks):
    """가림 반복 전에 원래 배치의 출력과 저장 Test 확률을 비교한다."""
    import torch
    with torch.no_grad():
        z=bundle.structured.extract_features(batch['static'],batch['dynamic'],batch['lengths'],batch['pods'])['logits']
        base=torch.stack((z.float(),cache.native_logits.float()),dim=-1)
        base=torch.where(torch.isfinite(base),base,torch.zeros_like(base))
        fused=torch.sigmoid(bundle.head(base))
        probabilities=torch.stack((torch.sigmoid(base[...,0]),torch.sigmoid(base[...,1]),fused),dim=-1).cpu()
    maximum=0.0
    for index,group,pod in tasks:
        row={'episode_index':index,'target_pod':pod,'base':probabilities[index-start,pod].tolist()}
        maximum=max(maximum,verify_case_base(context,fold,row))
    return maximum


def task_list(context):
    """기존 Test 평가 마스크 그대로. 빈 텍스트 episode도 제외하지 않는다."""
    tasks=[]
    for index, episode in enumerate(context.episodes):
        for group,pod in PANELS:
            if episode.surgery_group != group: continue
            masks=[math.isfinite(float(context.stored_ensemble_predictions[m][index,pod])) for m in MODELS]
            need(len(set(masks))==1,'XAI_MODEL_POD_MASK_CHANGED')
            if masks[0]: tasks.append((index,group,pod))
    need(set((g,p) for _,g,p in tasks)==set(PANELS),'XAI_THREE_CLINICAL_PANELS_REQUIRED')
    return tasks


def source_fingerprint():
    here=Path(__file__).resolve().parent
    return {name:hashlib.sha256((here/name).read_bytes()).hexdigest()
            for name in ('run.py','xai_source.py','xai_compute.py','xai_summary.py')}


def resolve_font(font_file=None):
    from matplotlib import font_manager
    if font_file:
        font_manager.fontManager.addfont(str(font_file))
        return font_manager.FontProperties(fname=str(font_file)).get_name()
    for family in ('Arial','Liberation Sans','DejaVu Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family),fallback_to_default=False)
            return family
        except ValueError: pass
    raise XaiRunError('XAI_FONT_UNAVAILABLE')


def write_local_review(ensemble, context, path, top_k=3):
    """명시 옵션에서만 원문 유래 token chunk를 서버 HTML로 저장한다.

    환자번호·수술일·개별 정답은 저장하지 않지만 텍스트 자체가 민감할 수
    있으므로 익명/공개자료로 취급하지 않는다. 문장 완전성도 보장하지 않는다.
    """
    parts=['<!doctype html><meta charset="utf-8"><title>서버 내부 XAI 청크 검토</title>',
           '<style>body{font:15px sans-serif;max-width:1000px;margin:30px auto} pre{white-space:pre-wrap} section{border-top:1px solid #ddd;padding:14px} .warning{color:#a22}</style>',
           '<h1>간호 텍스트 청크 가림 분석</h1><p class="warning">연구자 서버 내부 검토 전용. 원문 유래 텍스트를 포함하며 외부 공유용 그림이 아닙니다.</p>',
           '<p>양수: 원래 청크가 예측 실패확률을 높임. 음수: 낮춤. 값은 5개 fold 확률차 평균이며 비가법적입니다. 토큰 청크는 문장과 일치하지 않을 수 있습니다.</p>']
    for ordinal,row in enumerate(ensemble,1):
        selected=sorted((e for e in row['effects'] if e['kind']=='text_chunk'),key=lambda e:abs(e['delta'][2]),reverse=True)[:top_k]
        if not selected: continue
        batch=context.provider([row['episode_index']])
        tokenizer=context.provider.provider.tokenizer
        parts.append(f'<section><h2>분석 사례 {ordinal}: {html.escape(row["group"])} POD{row["target_pod"]}</h2>')
        for effect in selected:
            mask=(batch['pod_index']==effect['source_pod']) & (batch['chunk_index']==effect['chunk_index'])
            indices=mask.nonzero(as_tuple=False).flatten().tolist()
            need(len(indices)==1,'XAI_REVIEW_CHUNK_ALIGNMENT_CHANGED')
            tokens=batch['input_ids'][indices[0]][batch['attention_mask'][indices[0]].bool()].tolist()
            text=tokenizer.decode(tokens,skip_special_tokens=True)
            parts.append(f'<p>입력 POD{effect["source_pod"]} / 청크 {effect["chunk_index"]+1} / 융합 실패확률 변화 {100*effect["delta"][2]:+.3f} percentage points</p><pre>{html.escape(text)}</pre>')
        parts.append('</section>')
    tmp=path.with_suffix('.html.tmp')
    tmp.write_text('\n'.join(parts),encoding='utf-8')
    os.replace(tmp,path)


def run(args, progress):
    import numpy as np
    import torch
    from xai_source import load_context
    from xai_compute import cache_nursing_chunks, explain_episode
    from xai_summary import write_aggregate_csv, plot_sensitivity
    root=Path(args.root).resolve()
    test_dir=project_path(args.test_dir,root,'outputs/stage3_test_20261017')
    checkpoint=project_path(args.checkpoint_dir,root,'outputs/stage3_fusion_resumable_v1/checkpoints')
    training=project_path(args.training_report,root,'outputs/stage3_fusion_resumable_v1/experiments.json')
    output=project_path(args.output_dir,root,'outputs/stage3_xai_20261026')
    protect_output(output,root,test_dir,checkpoint,training)
    # 공개 그림과 서버 내부 복구 자료를 한 작업폴더 안에서 구분한다.
    owner={'schema':'stage3_xai_output_owner_v1'}
    if output.exists() and any(output.iterdir()):
        need(args.resume,'XAI_OUTPUT_EXISTS_USE_RESUME_OR_NEW_DIRECTORY')
        marker=output/'.resume'/'owner.json'
        need(marker.is_file() and json.loads(marker.read_text(encoding='utf-8'))==owner,
             'XAI_OUTPUT_IS_NOT_THIS_ANALYSIS')
    output.mkdir(parents=True,exist_ok=True)
    resume=output/'.resume'
    resume.mkdir(exist_ok=True)
    atomic_json(resume/'owner.json',owner)
    # Linux에서 새 XAI 폴더와 내부 자료에 사용자 전용 권한을 적용한다.
    if os.name=='posix':
        os.chmod(output,0o700)
        os.chmod(resume,0o700)
    with run_lock(resume):
        context=silent(load_context,root,test_dir,checkpoint,training,progress=progress)
        tasks=task_list(context)
        task_keys=set(tasks)
        precision=context.config['runtime']['precision']
        batch_size=int(context.config['text_training']['batch_size'])
        need(batch_size>0,'ORIGINAL_BATCH_SIZE_INVALID')
        binding={'schema':'stage3_grouped_occlusion_v1','test_binding':context.binding,
                 'selected_epochs':context.selected_epochs,'source':source_fingerprint(),
                 'panels':[list(p) for p in PANELS],'precision':precision,
                 'text_batch_size':batch_size,'replay_tolerance':2e-5,
                 'cache_logit_tolerance':1e-5,'chunk_positions':'preserve_original',
                 'mean_rule':'mean_signed_probability_delta_then_absolute_episode_mean'}
        identity=resume/'identity.json'
        if identity.exists():
            need(json.loads(identity.read_text(encoding='utf-8'))==binding,'XAI_RESUME_BINDING_CHANGED')
        else: atomic_json(identity,binding)
        folds={}
        replay_error=0.0
        for fold in range(5):
            path=resume/f'fold_{fold}.jsonl'
            rows=read_journal(path)
            done={}
            for row in rows:
                key=(row['episode_index'],row['group'],row['target_pod'])
                need(key in task_keys and key not in done,'XAI_RESUME_CASE_CHANGED')
                need(row.get('checks')=={'cache_reproduction':True,'structured_future_cutoff':True,'text_future_cutoff':True},
                     'XAI_RESUME_CHECKS_INCOMPLETE')
                replay_error=max(replay_error,verify_case_base(context,fold,row))
                done[key]=row
            progress({'stage':'FOLD_STARTED','fold':fold,'completed':len(done),'total':len(tasks),'resume':bool(done)})
            if len(done)<len(tasks):
                bundle=silent(context.load_fold,fold)
                for start in range(0,len(context.episodes),batch_size):
                    stop=min(start+batch_size,len(context.episodes))
                    remaining=[key for key in tasks if start<=key[0]<stop and key not in done]
                    if not remaining: continue
                    indices=np.arange(start,stop)
                    batch=context.batch(bundle,indices)
                    text=silent(context.provider,indices)
                    common=(batch['static'],batch['dynamic'],batch['lengths'],batch['pods'])
                    progress({'stage':'ENCODE_ORIGINAL_TEXT_BATCH','fold':fold,'batch':start//batch_size+1,
                              'completed':len(done),'total':len(tasks)})
                    cache=silent(cache_nursing_chunks,bundle.text,common,text,precision=precision)
                    replay_error=max(replay_error,silent(verify_cached_batch,context,fold,bundle,batch,cache,start,remaining))
                    progress({'stage':'SAVED_TEST_BATCH_REPLAY_PASS','fold':fold,'batch':start//batch_size+1})
                    for index,group,pod in remaining:
                        result=silent(explain_episode,structured=bundle.structured,nursing=bundle.text,
                            fusion=bundle.head,**batch,text_batch=text,target_pod=pod,
                            static_interventions=bundle.static_interventions,
                            dynamic_interventions=bundle.dynamic_interventions,
                            precision=precision,atol=1e-5,episode_in_batch=index-start,nursing_cache=cache)
                        row={'episode_index':index,'group':group,'target_pod':pod,
                             'base':result['base'],'effects':result['effects'],'checks':result['checks']}
                        replay_error=max(replay_error,verify_case_base(context,fold,row))
                        append_journal(path,row)
                        done[(index,group,pod)]=row
                        progress({'stage':'CASE_SAVED','fold':fold,'group':group,'target_pod':pod,
                                  'completed':len(done),'total':len(tasks)})
                    del cache,text,batch
                del bundle
                gc.collect()
                if context.device.type=='cuda': torch.cuda.empty_cache()
            need(set(done)==task_keys,'XAI_FOLD_INCOMPLETE')
            folds[fold]=list(done.values())
            progress({'stage':'FOLD_COMPLETE','fold':fold,'completed':len(done)})
        ensemble=mean_fold_explanations(folds)
        rows=summarize(ensemble,{i:e.patient for i,e in enumerate(context.episodes)})
        summary={'status':'STAGE3_XAI_COMPLETE','method':'grouped_occlusion_sensitivity',
                 'positive_class':'ERAS_failure','population':'2026_0101_0731_temporal_test',
                 'finalization':'five_fold_equal_probability_mean','fold_weights':[.2]*5,
                 'training':'NOT_RUN','retuning':False,'calibration_refit':False,
                 'replay':{'status':'PASS','maximum_absolute_probability_difference':replay_error,'absolute_tolerance':2e-5},
                 'aggregation':'episode_weighted_mean_of_absolute_five_fold_mean_signed_probability_changes',
                 'not_shap_or_integrated_gradients':True,'nonadditive':True,
                 'references':{'dynamic':'original_fold_train_mean_standardized_zero',
                               'static':'original_fold_train_median_and_mode_surgery_group_preserved',
                               'text':'remove_chunk_vectors_preserve_other_positions_empty_token_when_needed'},
                 'rows':rows}
        write_aggregate_csv(rows,output/'feature_sensitivity.csv')
        progress({'stage':'DRAW_AGGREGATE_FIGURES'})
        plot_sensitivity(rows,output,resolve_font(args.font_file))
        (output/'figure_legends.txt').write_text(LEGEND,encoding='utf-8')
        if args.include_text_review:
            progress({'stage':'WRITE_PRIVATE_LOCAL_TEXT_REVIEW'})
            silent(write_local_review,ensemble,context,output/'PRIVATE_local_text_review.html')
        atomic_json(output/'summary.json',summary)
        progress({'stage':'COMPLETE','status':'STAGE3_XAI_COMPLETE','training':'NOT_RUN'})
        print('[stage3.xai] output='+str(output),flush=True)
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description='고정 Stage3 5-fold 앙상블의 임상 POD XAI — 연구자 실행 전용')
    parser.add_argument('--root',default=DEFAULT_ROOT)
    parser.add_argument('--test-dir')
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--training-report')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume',action='store_true',help='완료된 case부터 이어서 계산')
    parser.add_argument('--include-text-review',action='store_true',help='서버 내부 임상 검토용 텍스트 HTML 생성. 외부 공유 금지')
    parser.add_argument('--font-file',help='기존 Figure와 동일한 글꼴 파일 경로(선택)')
    args=parser.parse_args(argv)
    # 원자료나 예외 메시지를 일반 로그에 출력하지 않는다.
    started=time.monotonic()
    stream=sys.stdout
    def progress(value):
        print('[stage3.xai.progress] '+json.dumps({**value,'elapsed_seconds':round(time.monotonic()-started,1)},ensure_ascii=False),file=stream,flush=True)
    try: return run(args,progress)
    except KeyboardInterrupt:
        print('[stage3.xai] status=INTERRUPTED resume=LAST_COMPLETED_CASE next=RERUN_WITH_RESUME',flush=True)
        return 130
    except Exception as exc:
        known={'XaiRunError','XaiSourceError','XAIComputeError','ClinicalSourceError','ValidationError',
               'TestEnsembleError','ExistingTrainSourceError','RunCheckpointError','CheckpointContractError',
               'TrainingContractError','ValidationSourceError','ValueError'}
        code=str(exc) if type(exc).__name__ in known and re.fullmatch(r'[A-Z][A-Z0-9_]{1,100}',str(exc)) else 'UNEXPECTED_ERROR'
        if type(exc).__name__=='OutOfMemoryError': code='MEMORY_EXHAUSTED'
        trace=exc.__traceback__
        while trace and trace.tb_next: trace=trace.tb_next
        location=(' source='+Path(trace.tb_frame.f_code.co_filename).name+' line='+str(trace.tb_lineno)) if trace else ''
        print('[stage3.xai] status=INCOMPLETE code='+code+' error_type='+type(exc).__name__+location,flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
