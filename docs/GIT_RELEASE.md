# 소스 코드만 Git에 등록하기

2026-11-05에 [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction)의 `main` 브랜치에 코드·문서 81개를 최초 등록했다. 최초 코드 커밋은 `0707e59`이다. 2026-11-06 사용자 결정에 따라 [PolyForm Noncommercial License 1.0.0](../LICENSE)을 추가했다. 저장소는 **Private**으로 유지하며 Public 전환은 수행하지 않는다.

기존 연구 폴더 또는 `.git` 이력은 복사하지 않았다. 기존 소스·설정 59개의 커밋 내용과 정리 전 코드 내용을 바이트 단위로 대조했다. 이 확인은 코드에 한하며 실제 자료나 체크포인트를 읽은 검사가 아니다.

등록된 저장소를 받으려면 접근 권한이 있는 GitHub 계정으로 인증한 후 실행한다. 원본 연구 폴더 안에 덮어쓰지 않는다.

```bash
git clone https://github.com/caribbeanbay/eras-pod-prediction.git
cd eras-pod-prediction
```

아래 1절은 등록된 저장소에서도 사용할 수 있다. 2절은 **별도의 새 빈 저장소를 만들 때만** 참고하는 절차이며, 이미 등록된 저장소에서 다시 초기화할 필요는 없다.

## 1. 허용 목록 검사

코드 전용 저장소 또는 허용 목록으로 만든 ZIP을 새로 푼 폴더에서:

```bash
python -B tools/prepare_public_release.py
python -B tools/audit_source_only.py
```

두 검사는 프로젝트 함수를 실행하지 않는다. 소스 검사 성공은 논문 성능 재현이 아니다. 합성 검사는 README의 별도 명령을 따른다.

## 2. 새 빈 저장소를 만드는 경우의 Git 구성

```bash
git init -b main
git add -- .gitignore .gitattributes LICENSE README.md RELEASE_NOTES.md SOURCE_MANIFEST.txt THIRD_PARTY_NOTICES.md requirements.in requirements-synthetic.txt src configs tools examples tests docs
git diff --cached --stat
git -c core.whitespace=cr-at-eol diff --cached --check
git status --short
```

위 명령은 **허용 목록으로 만든 새 ZIP을 푼 폴더에서만** 사용한다. staged 파일과 diff를 확인한 후 커밋한다. 자료가 있는 원본 연구 폴더에서 `git add .` 또는 `git add -A`를 실행하지 않는다.

```bash
git commit -m "Prepare ERAS analysis source release"
```

아래는 현재 사용한 원격 주소다. 이미 설정된 저장소에서 `remote add`를 반복하지 않는다. 변경된 코드를 올리기 전 staged 파일을 다시 확인하고 기존 브랜치의 이력을 강제로 덮어쓰지 않는다.

```bash
git remote add origin "https://github.com/caribbeanbay/eras-pod-prediction.git"
git push -u origin main
```

## 3. 공개 메타데이터

- 자체 코드·문서·합성 예제에는 **PolyForm Noncommercial License 1.0.0**을 적용한다 (2026-11-06 사용자 결정). `LICENSE`는 허용 목록과 배포 ZIP에 포함한다. 라이선스 적용과 Private→Public 전환은 별개이며, 비상업적 조건의 소스 코드를 OSI 승인 오픈소스로 설명하지 않는다.
- 실제 URL·공개 tag를 README·원고에 기록한다. 코드 버전과 원고 ver1.1 등의 문서 버전을 구분한다.
- DOI가 필요하면 실제로 발급받은 후 기재한다.
- 연구 당시 환경과 현재 환경을 구분한다. 비밀정보 없는 패키지 버전만 공개 문서에 반영한다.

환자자료·가중치 제한과 현재 소스 범위를 명시한다. 원고의 모든 결과를 이 묶음만으로 즉시 재현할 수 있다고 주장하지 않는다.
