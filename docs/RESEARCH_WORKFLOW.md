# 기존 연구 파이프라인 실행 안내

이 문서는 기존 연구 실행 경로를 설명합니다. 공개본의 시작 안내와 현재 검사 상태는 최상위 README를 확인하세요.

이 폴더는 ERAS 예측 연구의 기존 분석 소스 중 Stage3 재개형 학습, 고정 5-fold 앙상블의 시간적 Validation/Test, 임상 지표, Figure 1–5와 XAI 보충그림 생성에 필요한 코드를 별도로 정리한 초안입니다. 원본 실행 코드는 수정·이동·삭제하지 않았습니다. 공개 초안에서는 개인 서버의 절대경로 기본값 7곳만 프로젝트 기준 상대경로로 바꿨으며, 모델·전처리·대상 선정·평가 방법은 바꾸지 않았습니다.

환자 자료, DB, 전처리 입력, cohort/fold/label 파일, 모델 가중치, 환자별 예측, 보고서, 로그, 노트북 및 노트북 출력은 포함하지 않습니다. 이 폴더만으로 논문의 수치를 즉시 재현할 수 있다는 의미가 아닙니다. 실제 자료 실행, 재학습, 추론, 성능 검증과 결과 그림 생성은 연구자가 승인된 서버 환경에서 직접 수행합니다.

## 가장 먼저 확인할 제한

- 기존 체크포인트는 소스·설정·입력·라이브러리 버전에 결속되어 있습니다. 공개 초안에 이미 적용된 경로 변경이나 다른 환경은 결속 검사를 실패시킬 수 있습니다. 이번 문서·예제 정리에서는 src와 configs를 변경하지 않았습니다. **공개 초안을 원래 체크포인트에 바로 적용하거나 기존 실행 폴더에 덮어쓰지 마세요.** 기존 결과 재현에는 원래 실행 소스와 환경을 보존하고, 초안과의 호환성은 연구자가 별도로 확인해야 합니다.
- 무결성 검사와 결속 검사는 그대로 유지했습니다. 오류를 피하려고 해시 검사나 대상 선정 조건을 해제하지 않습니다.
- 정적으로 확인한 import 의존성은 포함했지만, import 실행·실제 자료 검증·GPU 실행은 하지 않았습니다. 동적 경로, 실제 자료 계약, 라이브러리 호환성까지 검증한 배포본은 아닙니다.
- 원자료에서 DB와 최초 Registry/POD 입력을 구축하는 전체 파이프라인은 이 초안의 범위가 아닙니다. 관련 기존 모듈은 Stage3가 재사용하는 함수 의존성으로만 포함했습니다. 해당 모듈의 독립 실행에 필요한 모든 이전 설정·노트북·산출물이 제공되는 것은 아닙니다.
- 소스 코드 공개 범위는 합의했습니다. 저장소 URL·자체 코드 라이선스는 아직 선택하지 않았습니다. 사전학습 모델 관련 조건은 `../THIRD_PARTY_NOTICES.md`를 참고하세요.

## 폴더와 주요 진입점

| 작업 | 진입점 | 역할 |
|---|---|---|
| Stage3 Train | `src/stage3_resumable_20261016/run.py` | 기존 환자 단위 5-fold, 학습·조기 종료·중단 후 재개 |
| Validation | `src/stage3_validation_20261017/run.py` | 저장된 5개 fold 모델의 확률을 동일 가중치로 평균 |
| Test | `src/stage3_test_20261017/run.py` | 같은 고정 5-fold 앙상블을 2026 Test에 적용 |
| 추가 임상 지표 | `src/stage3_clinical_metrics_20261022/run.py` | 기존 Test 예측으로 보정·Brier 등 집계 |
| Figure 1 | `src/p3_jamia_figure1.py` | 연구 구조 모식도 |
| Figure 2 | `src/p3_jamia_figure2.py` | 기존 집계의 POD별 AUROC/AP 변화 |
| Figure 3 | `src/p3_jamia_figure3.py` | 기존 예측의 임상 우선 POD ROC/PR 곡선 |
| Figure 4 | `src/p3_jamia_figure4.py` | Validation Youden 임계값 고정 후 Test 혼동행렬 |
| Figure 5 | `src/p3_jamia_figure5.py` | 기존 임상 집계의 보정곡선 |
| XAI S1·S2 | `src/stage3_xai_20261026/run.py` | 같은 5-fold 앙상블의 예측 재현 확인 및 입력 민감도 분석 |
| 정적 감사 | `tools/audit_source_only.py` | 소스 AST·TOML·import 명칭·민감 경로 패턴 검사 |
| 체크포인트 제한 검사 | `tools/check_checkpoint_compatibility.py` | 환자 입력 없이 출처·환경·설정과 15개 phase 가중치 구조를 구분해 검사 |

소스 전체 목록은 `../SOURCE_MANIFEST.txt`, 변경 범위와 미검증 항목은 `../RELEASE_NOTES.md`를 참고하세요. `src/` 루트의 Stage1/2 및 p0/p1/p2 모듈은 기존 정의·전처리·무결성 검사를 재사용하기 위한 의존성입니다. 이름이 비슷한 예전 runner로 바꾸지 말고 위 진입점을 사용합니다.

## 환경과 설치

소스에서 `tomllib`을 직접 사용하므로 이 초안은 Python 3.11 이상을 전제로 합니다. `requirements.in`은 정적 import에서 확인한 라이브러리 목록이며, 연구 당시 실제 설치 버전을 기록한 lock 파일은 아닙니다. PyTorch/CUDA/드라이버 조합과 정확한 라이브러리 버전은 연구자가 원래 실행 환경에서 확인해 공개 전에 고정해야 합니다. Codex는 환경을 설치하거나 서버 실행 환경을 조회하지 않았습니다.

기존 학습 설정에는 CUDA 사용, GPU 이름 검사, BF16, KLUE/BERT 모델 ID와 revision이 지정되어 있습니다. GPU 관련 설정을 임의로 해제하거나 모델 revision을 교체하지 않습니다. 공개 사전학습 가중치도 이 폴더에 포함하지 않으며, 연구자가 허용된 모델 캐시에 준비해야 합니다.

연구자가 별도 환경을 준비할 때 사용하는 설치 예시입니다. 실제 버전 호환성과 원래 체크포인트 결속을 확인한 후 진행합니다.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.in
```

정적 감사에는 프로젝트 라이브러리를 설치할 필요가 없습니다. 아래 도구는 표준 라이브러리만 사용하며 프로젝트 모듈을 import하거나 실행하지 않습니다.

```bash
python3.11 -B tools/audit_source_only.py
```

## 입력과 경로 계약

학습 설정은 `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml`입니다. 이 설정은 `configs/p3_stage1_logistic_strict_v3_1.toml`과 기존 nested-fold 설정을 참조합니다. Test는 `configs/p2_v3_1_derived_readmission.toml`의 기존 outcome 정의를 사용합니다. 설정에 적힌 경로는 필요한 비공개 입력의 계약이며, 그 파일들이 이 초안에 포함되었다는 뜻은 아닙니다.

연구자가 준비·확인해야 할 비공개 입력은 다음과 같습니다.

- 기존 Registry에 DB 가공 컬럼을 추가한 개발/Validation 입력과 신규 Test 준비 CSV·준비 정보.
- 기존 canonical outcome, 환자 단위 fold 배정, semantic manifest 및 무결성 sidecar.
- 기존 `nursing_note` 테이블이 포함된 승인된 DB. episode는 환자번호와 정규화한 수술일, 해당 입·퇴원 기간으로 연결합니다.
- 학습을 마친 5개 fold 체크포인트, 같은 실행의 학습 보고서, Validation/Test 저장 예측과 결속 정보.

코드는 프로젝트 루트 기준 `data/`와 `outputs/` 경로를 사용합니다. 공개 초안에 입력을 복사하거나 공개하지 마세요. 승인된 별도 작업 환경에서만 필요한 자료를 연결합니다. 아래 실행 예시는 **프로젝트 루트에서 실행**하는 것을 전제로 합니다. Test runner는 `--root`를 생략하면 소스 위치의 절대 프로젝트 경로를 사용합니다. Test에 별도 `--root`를 지정할 때는 절대경로가 필요합니다. 임상 지표·Figure·XAI 명령의 `--root .`는 소스와 설정, 승인된 입력의 기준 루트를 뜻합니다. 원본 체크포인트를 사용하는 경우에는 먼저 위 결속 제한을 해결해야 합니다.

## 연구자 실행 순서

아래 명령은 실행 순서를 문서화한 예시입니다. Codex는 실행하지 않았습니다. 이미 완료한 연구의 재실행을 요구하지 않으며, 기존 결과를 재사용할 때는 해당 단계부터 진행합니다. 기존 파일과 같은 출력 경로가 이미 있으면 덮어쓰지 말고 연구자가 확인한 별도 경로를 지정합니다.

1. 기존 Train 입력과 fold 계약으로 개발합니다. 재개할 때만 같은 설정·출력에 `--resume`을 추가합니다.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/stage3_resumable_20261016/run.py --output outputs/stage3_fusion_resumable_v1/experiments.json --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints
```

2. 학습 완료 후 Validation, 그다음 Test를 평가합니다. 최종 예측은 동일한 5개 fold의 확률 평균이며, 각 단계에서 새로운 모델을 선택하거나 재학습하지 않습니다.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/stage3_validation_20261017/run.py --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_validation_20261017/validation.json
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/stage3_test_20261017/run.py --run-name test294_original_20261013 --data-as-of 2026-09-15 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output outputs/stage3_test_20261017/test.json
```

3. 기존 Test 예측으로 임상 지표를 계산합니다. 임계값을 생략하면 보정 및 임계값 비의존 지표를 산출합니다. Figure 4의 임계값 선택은 다음 단계에서 별도로 수행합니다.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/stage3_clinical_metrics_20261022/run.py --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/stage3_clinical_metrics_20261022
```

4. 기존 결과로 Figure를 만듭니다. Figure 4는 Validation에서 모델별·수술군/POD별 Youden 임계값을 정한 뒤 저장하고, 그 값을 바꾸지 않고 Test에 적용합니다. Test에서 최적 임계값을 탐색하지 않습니다.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure1.py --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure2.py --report outputs/stage3_test_20261017/test.json --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure3.py --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure4.py --root . --validation-dir outputs/stage3_validation_20261017 --output-dir outputs/jamia_figures --select-validation-thresholds
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure4.py --root . --test-dir outputs/stage3_test_20261017 --output-dir outputs/jamia_figures --apply-validation-thresholds
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/p3_jamia_figure5.py --root . --report outputs/stage3_clinical_metrics_20261022/clinical_metrics.json --output-dir outputs/jamia_figures
```

Figure 2–5는 필요한 경우 같은 글꼴 파일을 `--font-file`로 지정할 수 있습니다. Figure 1은 해당 옵션이 없으므로 기존 소스 스타일을 유지합니다. 최종 그림의 글꼴·잘림·분모·범례는 연구자가 실제 생성물을 확인합니다.

5. 같은 고정 앙상블로 XAI를 실행합니다. 이 단계는 저장 예측을 읽는 작업뿐 아니라 원래 입력·체크포인트를 다시 읽고 모델 추론을 수행하므로 연구자만 실행합니다.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/stage3_xai_20261026/run.py --root . --test-dir outputs/stage3_test_20261017 --checkpoint-dir outputs/stage3_fusion_resumable_v1/checkpoints --training-report outputs/stage3_fusion_resumable_v1/experiments.json --output-dir outputs/stage3_xai_20261026
```

XAI의 `--include-text-review`는 환자 간호일지 검토용 HTML을 만드는 선택 옵션입니다. 위 공개용 실행 예시에서는 사용하지 않습니다. 연구 서버에서 생성되는 체크포인트, 재개 상태, 내부 설명 자료와 예측은 공개 파일로 취급하지 않습니다. 공개 가능한 집계와 그림도 연구자가 별도로 검토한 파일만 원고에 사용합니다.

## 기존 체크포인트를 재학습 없이 제한 검사하기

이 도구는 공개 초안을 **기존 연구 폴더와 별도 폴더**에 둔 상태로 사용합니다. 기존 `src/`, `outputs/` 또는 체크포인트를 덮어쓰지 않습니다. 연구자는 원래 학습 때 사용한 Python 환경을 활성화하고, 공개 초안 폴더에서 다음 명령을 실행할 수 있습니다. 체크포인트 경로는 연구자가 직접 지정하며, 공개 폴더에 체크포인트를 복사하지 않습니다.

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/check_checkpoint_compatibility.py --checkpoint-dir "/absolute/path/to/existing/checkpoints"
```

기본 비교 설정은 공개 초안의 재개형 Stage3 TOML입니다. 다른 소스 TOML과 비교해야 할 때만 `--config`를 지정합니다. 현재 모든 TrainingSettings/FusionSettings 필드가 명시된 동결 설정 형식을 대상으로 합니다. 일부 필드를 생략하고 dataclass 기본값에 의존하는 다른 형식은 내부 메타데이터 검사에서 불일치가 보고될 수 있습니다.

연구 산출물에서는 `run.json`과 `fold_0`–`fold_4` 아래 `structured_gru.pt`, `nursing_transformer.pt`, `late_logistic.pt`만 읽습니다. 추가로 공개 초안의 소스·TOML, 설치된 라이브러리 버전, 고정 revision의 로컬 공개 BERT config를 읽습니다. `complete.pt`, 학습 보고서, 환자별 예측, DB, CSV와 실제 fold 입력은 열지 않습니다. 디렉터리 전체를 순회하지 않으며 학습·forward·GPU 실행·모델 다운로드·결과 파일 저장을 하지 않습니다.

체크포인트는 연구자가 생성한 신뢰된 파일만 지정하세요. 로드는 `torch.load(weights_only=True, map_location="cpu")`로 제한합니다. 안전 로드가 거부되면 고정 오류만 출력하고, `weights_only=False`로 재시도하거나 pickle allowlist를 확장하지 않습니다. BERT는 로컬 공개 config로 현재 모델 구조만 생성하며, 공개 사전학습 가중치를 다시 읽거나 다운로드하지 않습니다.

출력의 의미는 다음과 같습니다.

| 출력 | 해석 |
|---|---|
| `source_exact` / `environment_exact` | 기존 서명 함수·버전 필드 기준 `MATCH` 또는 `DIFFERENT`; 전체 입력 재현 확인은 아님 |
| `config_exact` / `config_difference_kind` | 현재 TOML과 저장 설정의 일치, 경로 필드만 다른지, 그 외 차이가 있는지 구분. 과거 CLI override도 차이의 원인일 수 있음 |
| `phase_metadata` | 저장된 각 phase의 완료 상태·fold·engine·settings·runtime·manifest 연결의 내부 정합성 |
| `strict_model_load` | 현재 공개본 모델에 선택된 `best_state` 또는 융합 `model`의 key·shape·dtype가 일치하고, NaN/Inf가 없으며, `strict=True`로 CPU 로드됨 |
| `encoder_config=NOT_CHECKED` | 고정 revision의 로컬 BERT config를 사용할 수 없어 텍스트 모델 구조 검사 미수행; 자동 다운로드 없음 |
| `patient_input_binding` / `full_phase_binding` | 항상 `NOT_CHECKED`. 실제 입력과 인덱스 digest를 재계산하지 않음 |
| `training_report_selection` / `fold_prediction_completion` | 항상 `NOT_CHECKED`. 최종 모델 선택 보고서와 OOF 완료 예측을 읽지 않음 |
| `preprocessing_reproduction` / `prediction_reproduction` / `gpu_runtime` | 항상 `NOT_CHECKED` |
| `LIMITED_CHECK_COMPLETE` | 계획된 제한 검사만 종료. 전체 호환성 또는 원래 성능의 재현 PASS를 뜻하지 않음 |
| `INCOMPLETE` | 안전 로드·구조 검사 실패 또는 필수 제한 검사 미수행. 임의 예외 원문 대신 고정 code만 표시 |

`source_exact`, `environment_exact`, `config_exact`가 `DIFFERENT`여도 구조 검사는 별도로 진행하여 차이를 구분합니다. 이때 종료 코드 0과 `LIMITED_CHECK_COMPLETE`는 제한 검사의 완료만 뜻합니다. 기존 Validation/Test runner의 엄격한 결속 조건을 통과했다는 뜻이 아니며, 검사 도구는 기존 guard를 해제하거나 체크포인트를 수정하지 않습니다. 원래 입력·전처리·예측의 재현 가능성은 연구자가 별도로 검증해야 합니다.

Codex가 수행한 것은 아래 **합성 도구 테스트 21개**와 소스 정적 검사입니다. 합성 테스트는 표준 라이브러리·가짜 모델 객체와 테스트가 만든 임시 JSON/TOML만 사용했습니다. 실제 PyTorch 모델 또는 실제 체크포인트의 strict 로딩은 연구자가 위 명령을 실행할 때 수행됩니다.

```bash
python -B tools/test_checkpoint_compatibility_synthetic.py
```

## 공개 전에 남은 작업

- 연구자가 원래 실행 환경의 정확한 패키지 버전·GPU/CUDA 조건을 확인하고, 이 초안의 실행 호환성과 체크포인트 결속을 검증합니다.
- 논문에서 사용한 최종 runner·설정·CLI override와 공개본의 대응을 확정합니다. 이 초안은 설정 기본값을 보존했으며 실제 모든 실행 인수를 재확인하지 않았습니다.
- 초기 DB 구축 및 최초 전처리 재현 범위를 별도로 결정합니다. 현재 초안의 보조 모듈을 전체 원자료 구축 파이프라인으로 설명하지 않습니다.
- 제3자 이용 조건을 확인하고 자체 코드의 공개 라이선스와 저장소를 확정합니다. 필요할 때 DOI를 부여합니다.
- 공개 파일은 `../SOURCE_MANIFEST.txt`의 허용 목록을 기준으로 선정합니다. `.gitignore`는 보조 장치이며 자료 비공개를 보장하는 도구가 아닙니다. 연구 프로젝트 전체 폴더를 일괄 압축·업로드하지 않습니다.

현재 상태는 **코드 정리 완료 / AST·TOML 정적 검사 완료 / 실제 자료 실행 미수행 / 공개 미수행**입니다.
