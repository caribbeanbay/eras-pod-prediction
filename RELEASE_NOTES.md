# 공개 전 정리 범위와 정적 검사

## 2026-11-04 공개용 구성 보완

- 기존 `src/` 55개 Python 파일과 TOML 4개는 변경하지 않았다. 원본 모델·예측·환자자료도 접근하거나 수정하지 않았다.
- README를 빠른 합성 실행, 공개 범위, 환경, Git 등록 안내로 정리하고 기존 상세 실행 설명을 `docs/RESEARCH_WORKFLOW.md`로 옮겼다.
- 합성 episode/POD 연결·5-fold 평균·혼동행렬 예제와 합성 테스트, 현재 패키지 버전만 출력하는 도구를 추가했다.
- 소스 허용 목록만 검사·묶는 `tools/prepare_public_release.py`를 추가했다. 결과·모델 디렉터리 탐색이나 Git 이력 복사를 하지 않는다.
- 제3자 모델의 라이선스 출처와 가중치 요청 대응을 별도 문서로 정리했다. 확인되지 않은 기관 승인 규정을 새로운 AQ로 요구하지 않는다.
- 실제 실행환경 lock, 원격 저장소 URL 및 자체 코드 공개 라이선스는 미확정으로 표시한다. 모든 연구 분석의 end-to-end 재현을 검증한 배포본으로 설명하지 않는다.
- 최종 정적 검사: 기존 Python 소스 55개·TOML 4개 구문 통과, 정적 로컬 import 누락 0개. 공개 허용 목록 81개 파일의 구문·형식·알려진 민감 패턴 검사 통과.
- 합성 검사: 기존 함수 재사용 9개, 공개 파일/경로 경계 11개, 환경 메타데이터 출력 3개로 총 23개 통과. 연구 성능·환자자료·기존 가중치의 재현 검증 결과는 아니다.

이하 내용은 2026-10-30에 정리한 코드 초안의 기존 기록이다. 그때 적용한 7곳의 경로 변경은 유지했으며 이번 작업에서 추가하지 않았다.

이 문서는 코드 정리 작업의 기록이며 연구 결과 보고서가 아닙니다. 자료·모델·실행 로그는 읽지 않았고 프로젝트 모듈도 import하지 않았습니다.

## 포함 범위

- 기존 Stage3 최종 재개형 학습, 고정 5-fold Validation/Test, 임상 지표 및 XAI runner와 정적으로 확인한 소스 의존성.
- Figure 1–5 생성 코드. 실제 성능 수치를 수동으로 코드에 복사하여 새로운 그림을 만들지 않았습니다.
- Stage3가 참조하는 기존 Stage1 strict, nested-fold, Test outcome 및 Stage3 학습 TOML.
- 별도 README, 정적 의존성 목록, 소스 허용 목록, AST 감사 도구.

## 공개 초안에만 적용한 경로 변경

| 상대 파일 | 변경 |
|---|---|
| `src/p3_jamia_figure3.py` | 개인 절대경로인 기본 root를 파일 기준 프로젝트 root로 변경 |
| `src/p3_jamia_figure4.py` | 같은 변경 |
| `src/p3_jamia_figure5.py` | 같은 변경 |
| `src/stage3_clinical_metrics_20261022/run.py` | 같은 변경 |
| `src/stage3_test_20261017/p3_stage3_test_ensemble.py` | 같은 변경 |
| `src/stage3_xai_20261026/run.py` | 같은 변경 |
| `src/stage3_resumable_20261016/p3_stage3_fusion_resumable_v1.toml` | DB 경로를 `data/raw/registry_2607_original.db`로 변경; 기존 로더가 프로젝트 root에 연결 |

위 7곳 외 모델·평가·전처리·선정 로직은 이 정리 작업에서 변경하지 않았습니다. 원본 소스는 그대로 보존했습니다. 코드·설정의 결속 검사를 변경하거나 무력화하지 않았으므로, 원래 체크포인트와의 호환성을 별도로 확인해야 합니다.

## 검사 범위와 한계

`tools/audit_source_only.py`는 `src/**/*.py`, `src/**/*.toml`, `configs/*.toml`만 대상으로 Python 3.11 구문 기준 AST 파싱·메모리 내 컴파일, TOML 파싱, 직접 import와 문자열 리터럴 `import_module()` 참조를 검사합니다. 개인 절대경로·이메일·알려진 자격증명 토큰 패턴도 검사합니다. 프로젝트 코드를 실행하거나 바이트코드·검사 로그 파일을 생성하지 않습니다. 구문 검사는 실제 Python 3.11 실행이나 라이브러리 호환성 검증을 뜻하지 않습니다.

검사는 파일명이 같은 모듈의 존재를 확인하는 정적 확인입니다. 실제 `sys.path` 해석, 런타임에 조합하는 모듈명, 패키지 API 호환성, 저장된 모델과 데이터 계약의 유효성, 전체 실행 성공을 보증하지 않습니다. 원래 코드의 경로 삽입 순서는 보존했습니다.

자료·모델·결과·노트북은 허용 목록에 없습니다. TOML에 남은 예상 분모, 데이터 계약 경로와 고정된 무결성 상수는 원래 소스 설정의 일부이며, 이 정리에서 실제 자료를 열거나 계산해 얻은 값이 아닙니다. 실제 자료를 요구하는 초기 전처리와 보조 모듈의 모든 독립 실행 설정은 제공하지 않습니다.

현재 범위 밖인 초기 Stage1/2 재추출을 독립 실행하려면 다음 추가 소스·설정이 필요합니다. 이 파일들은 본 초안에 포함하지 않았으며, 초기 전처리를 수행하는 README 명령도 제공하지 않습니다.

- `src/p3_extract_new_test_2026.py`: 준비 모듈의 검사 항목 별칭을 읽는 동적 소스 의존성.
- `configs/p3_stage2_structured_dynamic_development_v3_1.toml`
- `configs/p3_stage1_temporal_validation_v3_1_v2.toml`
- `configs/p3_stage2_structured_dynamic_temporal_validation_v3_1.toml`
- 기존 producer의 출력이 제거된 소스 전용 표현. 실제 노트북과 코드 스냅샷은 복사하지 않았습니다.

위 temporal 설정은 기존 Stage1/2 evaluator의 독립 실행 경로에서 사용합니다. 포함된 Stage3 Test 입력 로더는 그 evaluator의 `check_required_inputs()`를 호출하지 않고, 별도의 `_load_test_artifacts()`에서 제공된 outcome TOML과 연구자가 준비한 Test CSV·준비 정보를 사용합니다. 따라서 정적 import 누락 0개와 전체 전처리 파이프라인 제공 여부를 구분해야 합니다.

확인한 의존성 이름은 `requirements.in`에 기재했습니다. 실제 설치 버전·CUDA 환경은 확인하지 않았습니다. 정확한 버전 고정, 체크포인트 호환성, 전체 실행 검증과 저장소 등록은 남아 있습니다.

## 체크포인트 제한 검사 도구 추가

`tools/check_checkpoint_compatibility.py`와 표준 라이브러리 기반 합성 테스트를 추가했습니다. 연구자가 실행할 때만 5-fold의 15개 phase를 안전 로드하고, 현재 공개본 모델 구조에 선택 가중치를 strict 로드합니다. 기존 원본 loader의 unsafe pickle 로딩과 쓰기·lock을 수행하는 저장소 객체는 호출하지 않습니다. 원래 소스 서명 함수와 순수 모델 클래스를 재사용하며, 출처·환경·현재 TOML 차이는 구조 호환성과 분리합니다.

환자 입력/전체 binding/전처리/예측 재현은 `NOT_CHECKED`로 남습니다. 기존 동결 모델 코드와 설정은 이 도구 추가로 변경하지 않았습니다. 도구의 합성 테스트 21개는 통과했으며 실제 자료·체크포인트 실행은 미수행입니다.
