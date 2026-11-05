# 실행환경과 확인 범위

이 문서는 소스에서 확인한 의존성과 연구자가 실행할 설치·기록 절차를 설명한다. 실제 학습 서버의 패키지, CUDA, 드라이버 및 CLI override는 이번 정리에서 조회하지 않았다. 최신 버전을 설치하면 논문의 예측이 재현된다는 의미가 아니다.

## 합성 예제 환경

Python 3.11 이상과 NumPy·pandas만 있으면 완전 합성 예제를 실행할 수 있다. DB, 사전학습 모델, GPU, 학습된 체크포인트는 필요 없다. 기존 연구 환경을 수정하지 말고 별도 가상환경을 사용한다.

Linux/macOS:

```bash
python3.11 -m venv .venv-synthetic
.venv-synthetic/bin/python -m pip install -r requirements-synthetic.txt
.venv-synthetic/bin/python -B examples/synthetic_walkthrough.py
.venv-synthetic/bin/python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py'
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv-synthetic
.\.venv-synthetic\Scripts\python.exe -m pip install -r requirements-synthetic.txt
.\.venv-synthetic\Scripts\python.exe -B examples/synthetic_walkthrough.py
.\.venv-synthetic\Scripts\python.exe -B -m unittest discover -s tests -p 'test_synthetic_public_api.py'
```

예제의 실제 파일명과 기능 범위는 README의 합성 예제 절을 따른다. 합성 검사는 환자 자료의 품질, 논문 성능, 학습된 가중치의 호환성을 확인하지 않는다.

## 연구 파이프라인 의존성

| 항목 | 소스에서 확인된 용도 | 버전 해석 |
|---|---|---|
| Python | `tomllib`, dataclass, 타입 표기 | Python 3.11 이상을 사용한다. |
| NumPy·pandas | 배열, episode 연결, 전처리 | 실제 연구 버전 미확인. |
| scikit-learn | 분류기, 전처리, 성능지표 | `OneHotEncoder(sparse_output=False)` 때문에 최소 1.2가 필요하다. 이 하한은 전체 실행 호환성 보장이 아니다. |
| PyTorch | GRU·Transformer, 학습·추론, 체크포인트 | 실제 연구 버전/CUDA 빌드 미확인. CUDA BF16, activation checkpointing, `weights_only` API를 사용한다. |
| Transformers | KLUE-BERT tokenizer/encoder | 실제 연구 버전 미확인. 모델 ID와 revision은 별도 고정된다. |
| Matplotlib·seaborn | Figure·XAI 시각화 | 실제 연구 버전과 설치 글꼴 미확인. |
| LightGBM | 포함된 Stage1 비교 모듈의 선택 실행 경로 | 합성 예제에는 필요 없다. |
| tzdata | Windows의 `Asia/Seoul` 시간대 | 연구 로더에서 필요할 수 있다. 합성 예제에는 필요 없다. |

`requirements.in`은 직접 의존성과 확인된 API 하한을 기록한 파일이다. 버전과 모든 전이 의존성을 고정한 lock 파일은 아니다. `requirements-synthetic.txt`는 합성 예제의 최소 의존성만 포함한다.

`sparse_output` 명칭의 도입 버전은 [scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)에 따른다. GPU 환경의 PyTorch 설치 명령은 OS·GPU 지원 조합에 맞춰 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 선택한다. 원 연구의 가중치를 재사용하려면 최신 패키지로 교체하지 말고 실제 실행 당시의 조합을 먼저 확인한다.

## 연구자가 현재 환경 버전만 출력하는 명령

원 연구에 사용한 가상환경에서 실행한다. 패키지의 설치 메타데이터만 읽으며, 프로젝트 모듈·DB·환자 입력·체크포인트·학습 보고서를 읽지 않는다. 패키지 출처 URL, 사용자명, 설치 경로, 토큰, 환경변수, 서버 이름은 출력하지 않는다.

```bash
python -B tools/print_environment.py
python -B tools/print_environment.py --format requirements
```

출력은 현재 환경의 지정 패키지 버전이며, 과거 학습 환경과 같다는 증거는 아니다. 환경이 변경되었다면 당시 환경 정보와 연구자가 대조해야 한다. `--format requirements`도 stdout만 사용하며 자동으로 파일을 저장하지 않는다. 확인된 출력만 별도 버전 제약 파일에 반영한다. 이 스냅샷에는 모든 전이 의존성과 CUDA 드라이버가 포함되지 않는다.

메타데이터 도구의 합성 검사:

```bash
python -B -m unittest discover -s tools -p 'test_print_environment.py'
```

## 설정과 라이브러리 버전의 구분

기존 Stage3 TOML에는 `klue/bert-base`와 revision `77c8b3d707df785034b4e50f2da5d37be5f0f546`, 청크 길이 512, BF16 및 RTX 5090 장치 검사가 적혀 있다. 이 값은 공개 소스의 설정이며 실제 실행의 CLI override를 확인한 결과는 아니다. 캐시의 존재나 내용은 이번 작업에서 확인하지 않았다. 모델 파일은 공개 코드에 포함하지 않으며 학습·평가 코드는 해당 revision을 로컬 캐시에서 읽도록 구성되어 있다.

패키지 버전 변경, GPU 종류·정밀도 변경, CLI override 변경은 결과와 체크포인트 결속에 영향을 줄 수 있다. 공개용 정리를 이유로 기존 모델·전처리·무결성 검사를 수정하거나, 결과가 달라졌는데 같은 재현 실행으로 표시하지 않는다. 기존 원본 실행 폴더와 체크포인트는 보존한다.

## 남은 환경 확인

- 연구자가 원 연구에 사용한 Python/패키지 버전 및 CUDA·드라이버 조합을 확인한다.
- 과거 CLI override 여부는 원 실행 기록을 보유한 연구자가 확인한다.
- 확인된 환경 스냅샷과 재현 검증 범위를 기록한 뒤 버전 제약 파일을 확정한다.
- 이 공개 코드의 합성 예제 통과와 실제 연구 파이프라인의 재현 여부는 각각 보고한다.

현재 상태: **환경 문서·기록 도구 작성 완료 / 실제 서버 환경 조회 미수행 / 연구 환경 lock 미확정**.
