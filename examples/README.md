# 완전 합성 예제

이 폴더는 실제 환자자료, 연구 결과 또는 저장 모델을 사용하지 않습니다.
사람 표식, 2050년 날짜, 레이블, 확률은 예제 코드에서 직접 만들었습니다.
실제 환자자료를 가명화하거나 일부 변형한 예제가 아닙니다.

공개본 루트에서 실행합니다.

```bash
python -B examples/synthetic_walkthrough.py
python -B -m unittest discover -s tests -p 'test_synthetic_public_api.py' -v
```

Python 3.11 이상과 NumPy/Pandas가 필요합니다. GPU, PyTorch, Transformers,
DB 또는 외부 모델 다운로드는 필요하지 않습니다.

예제는 기존 소스 함수를 그대로 호출하여 다음을 확인합니다.

- `p0_episode.add_episode_identity`: 사람 표식＋정규화한 수술일로 episode를 구성합니다.
- `p0_episode.link_events_to_episodes`: 합성 입·퇴원 기간과 POD 창으로 해당 수술에 연결합니다.
- `p3_stage3_validate_ensemble.equal_probability_mean`: 정확히 5개 fold의 확률을 동일 가중치로 평균하고 공통 POD mask를 유지합니다.
- `clinical_metrics.operating_metrics`: 합성 확률에서 고정 임계값의 혼동행렬을 계산합니다.
- 테스트에서는 기존 `cluster_draws`가 동일한 사람의 여러 episode를 함께 추출하는지도 확인합니다.

출력은 `[synthetic]` 상태와 합성 집계입니다. 결과 파일을 저장하지 않습니다.
예제의 0.5 임계값과 확률은 기능 확인용이며, 논문의 임계값·성능·분모가 아닙니다.
이 검사는 실제 자료 실행, 전체 학습 파이프라인 검사 또는 기존 체크포인트 호환성 확인을 대신하지 않습니다.
