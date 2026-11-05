# ERAS 수술 후 POD별 예측 — 분석 소스 코드

위절제술 후 ERAS 실패 예측을 위한 정형정보 GRU, 간호기록 KLUE-BERT Transformer, late-logistic fusion과 5-fold 확률 평균 앙상블의 분석 코드입니다. 기존에 정리한 소스를 유지하면서 실행 설명·환경 확인·합성 예제·공개 파일 구성을 보완했습니다.

**상태: 코드 구성·정적·합성 검사 완료 / Private 저장소 등록 완료 (2026-11-05) / Public 공개 미수행 / 실제 자료 실행 미수행.**

저장소: [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction) — 접근 권한이 있는 사용자만 열람할 수 있습니다. 자체 코드의 라이선스는 Public 전환 전에 결정하기로 했으며, 현재는 라이선스를 부여하지 않았습니다 (2026-11-05 사용자 결정).

이번 정리에서 `src/`의 모델·전처리·평가 소스와 기존 `configs/`를 변경하지 않았습니다. 기존 모델·예측·원고도 변경하지 않았습니다. `.gitattributes`로 기존 소스·설정의 개행 변환을 막아 Git 등록 시 파일 내용을 유지합니다.

## 빠르게 실행하기 — 완전 합성 예제

Python 3.11 이상에서 실행합니다. 실제 데이터, 모델 가중치, GPU, BERT 다운로드는 필요 없습니다.

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

Windows 설치법은 [실행환경 안내](docs/ENVIRONMENT.md)를 참고하세요. 예제는 기존 함수를 직접 재사용하여 다음을 확인합니다.

- 같은 사람의 다른 날짜 수술을 별도 episode로 연결.
- 입원기간·수술일·수술군의 POD 범위에 따라 이벤트 연결.
- 같은 5개 fold의 예측 확률을 동일 가중치로 평균.
- 합성 확률에 대한 혼동행렬 계산. 예제 임계값 0.5는 연구의 Validation Youden 임계값이 아닙니다.

`SYNTHETIC_EXAMPLE_COMPLETE`는 예제 함수 검사가 끝났다는 뜻입니다. 논문 성능 재현이나 실제 모델 검증을 뜻하지 않습니다. 입력은 실제 환자자료에서 유래하지 않으며 결과 파일을 생성하지 않습니다. [예제 상세](examples/README.md)

## 공개 범위

| 포함 | 포함하지 않음 |
|---|---|
| Stage3 학습·재개·Validation/Test 및 공통 전처리 코드 | 환자 DB, 간호일지, Registry/전처리 CSV |
| 기존 모델 구조·POD/episode 계약·설정 | 실제 cohort/fold/label 배정과 환자별 예측 |
| 임상 지표, Figure 1–5, XAI 코드 | 모델 가중치·재개 상태·실제 실행 로그 |
| 문서, 합성 예제·테스트, 공개용 도구 | 실제 결과표·그림·노트북 출력·서버 접속정보 |

초기 CDW 수집부터 DB 구축까지의 전체 독립 실행 패키지는 아닙니다. Stage1/2 파일 일부는 Stage3가 기존 정의·전처리를 재사용하기 위한 의존성입니다. 최초 추출의 누락된 독립 실행 의존성은 [정리 기록](RELEASE_NOTES.md)에 명시했습니다. 후속 제출 전 보강 분석 스크립트는 이 Stage3 공개 묶음에 포함되지 않습니다.

고정 설정에는 원래 자료 계약의 예상 분모와 무결성 검사가 남아 있습니다. 합성 예제를 통과시키려고 이를 해제하지 않았습니다. 논문 수치 재현에는 비공개 입력과 원래 환경·체크포인트가 필요합니다. 다른 기관의 자료에 즉시 적용 가능한 임상 배포 모델로 설명하지 않습니다.

## 실제 연구의 실행 경로

실제 자료 실행은 연구자가 허용된 환경에서 직접 수행합니다. [기존 연구 실행 안내](docs/RESEARCH_WORKFLOW.md)에 입력 계약·전체 명령·체크포인트 제한 검사를 정리했습니다. 이미 완료한 학습을 다시 실행하라는 지시가 아닙니다.

| 작업 | 진입점 |
|---|---|
| Stage3 학습·재개 | `src/stage3_resumable_20261016/run.py` |
| 고정 5-fold Validation | `src/stage3_validation_20261017/run.py` |
| 같은 앙상블 Test | `src/stage3_test_20261017/run.py` |
| 임상 지표 | `src/stage3_clinical_metrics_20261022/run.py` |
| Figure 1–5 | `src/p3_jamia_figure1.py`부터 `p3_jamia_figure5.py` |
| XAI | `src/stage3_xai_20261026/run.py` |

모델 선택·전처리 적합·임계값 선택·재보정에 Test를 사용하지 않습니다. Figure 4는 Validation의 모델별·수술군/POD별 Youden 임계값을 고정해 Test에 적용합니다. 기존 모델과 다른 조건으로 재학습하면 새 버전으로 구분합니다.

## 실행환경

- `requirements-synthetic.txt`: 합성 예제의 NumPy·pandas.
- `requirements.in`: 전체 코드의 직접 의존성·확인된 API 하한. 실제 연구 버전을 고정한 lock 파일은 아닙니다.
- `tools/print_environment.py`: 연구자가 지정 패키지의 현재 버전만 출력. 자료·모델·로그를 읽지 않습니다.

```bash
python -B tools/print_environment.py
```

실제 연구의 패키지 버전·CUDA 조합·CLI override는 추정하지 않았습니다. [환경 확인 절차](docs/ENVIRONMENT.md)와 [제3자 모델 안내](THIRD_PARTY_NOTICES.md)를 참고하세요.

## Git 공개 전 소스 검사와 묶기

```bash
python -B tools/audit_source_only.py
python -B tools/prepare_public_release.py
python -B -m unittest discover -s tests -p 'test_release_manifest.py' -v
python -B -m unittest discover -s tools -p 'test_print_environment.py' -v
python -B tools/prepare_public_release.py --archive ../ERAS_public_code.zip
```

허용 목록 [SOURCE_MANIFEST.txt](SOURCE_MANIFEST.txt)의 코드·문서만 읽습니다. 자료·모델·결과 폴더와 Git 이력을 검색하지 않으며 기존 ZIP을 덮어쓰지 않습니다. 이 검사는 개인정보 안전성 인증이 아닙니다. 현재 저장소는 허용 목록의 파일만 별도 폴더로 옮겨 새 Git 이력으로 등록했습니다. [Git 등록 상태와 절차](docs/GIT_RELEASE.md)

## 자료·모델 요청과 인용

환자자료는 공개하지 않습니다. 가중치는 이 패키지에 포함하지 않으며 제공을 약속하지 않습니다. 비식별 자료로 재학습하는 경우도 기존 논문 모델과 분리하여 검증해야 합니다. [모델 요청 대응·남은 결정](docs/RELEASE_AND_MODEL_POLICY.md)

최종 논문 서지정보·공개 여부·release tag·DOI가 확정되면 실제 정보만 원고와 README에 반영합니다. Private 등록을 공개 완료로 설명하지 않으며 가상의 인용 정보는 넣지 않았습니다.

## 문제 제보와 변경

재현 가능한 합성 입력과 환자정보 없는 오류 코드만 제보하세요. 실제 환자자료·체크포인트·예측·로그를 공개 issue에 첨부하지 않습니다. 분석 로직 변경은 별도 버전에서 기록하고 기존 논문 결과와 구분합니다.
