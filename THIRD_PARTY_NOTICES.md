# 제3자 소프트웨어와 사전학습 모델

이 저장소는 제3자 라이브러리 소스나 사전학습 가중치를 묶어 배포하지 않는다. 필요한 패키지는 연구자가 별도로 설치한다. 자체 코드와 문서·합성 예제에는 [PolyForm Noncommercial License 1.0.0](LICENSE)을 적용한다 (2026-11-06). 이 라이선스는 제3자 소프트웨어·모델·토크나이저의 기존 이용 조건을 대체하지 않는다. 환자자료와 학습된 모델 가중치는 이 패키지의 제공 범위에서 제외한다.

## KLUE-BERT

- 모델 ID: `klue/bert-base`.
- 모델 카드: https://huggingface.co/klue/bert-base
- 2026-11-04 확인한 모델 카드의 라이선스 표기: **CC BY-SA 4.0**.
- 연구 설정에 고정된 revision은 기존 TOML을 그대로 따른다. 가중치·토크나이저 파일은 이 패키지에 포함하지 않는다.
- 파인튜닝 가중치를 별도로 배포하기로 결정하면 원 모델의 출처·라이선스 및 변경 표시 의무를 그 배포본에 맞게 확인한다. 자체 Python 코드에 적용할 라이선스와 모델의 라이선스를 동일하다고 가정하지 않는다.

## 주요 실행 의존성

NumPy, pandas, scikit-learn, PyTorch, Transformers, Matplotlib, seaborn, LightGBM 등이 사용된다. 정확한 의존성 목록은 `requirements.in`, 환경 확인 범위는 `docs/ENVIRONMENT.md`를 따른다. 패키지의 라이선스 전문은 각 설치 배포본 또는 공식 저장소에서 확인한다.

별도 폰트 파일은 포함하지 않는다. Figure 코드에 폰트를 지정할 때는 사용자가 사용할 수 있는 폰트를 준비한다.
