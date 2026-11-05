# 소스 코드만 Git에 등록하기

현재 원격 저장소는 생성하거나 push하지 않았다. 공개용 ZIP을 별도 빈 폴더에 푼 뒤 다음을 실행한다. 기존 연구 폴더 또는 `.git` 이력을 복사하지 않는다.

## 1. 허용 목록 검사

새로 푼 `eras-public-code` 폴더에서:

```bash
python -B tools/prepare_public_release.py
python -B tools/audit_source_only.py
```

두 검사는 프로젝트 함수를 실행하지 않는다. 소스 검사 성공은 논문 성능 재현이 아니다. 합성 검사는 README의 별도 명령을 따른다.

## 2. Git 구성

```bash
git init -b main
git add -- .gitignore .gitattributes README.md RELEASE_NOTES.md SOURCE_MANIFEST.txt THIRD_PARTY_NOTICES.md requirements.in requirements-synthetic.txt src configs tools examples tests docs
git diff --cached --stat
git diff --cached --check
git status --short
```

위 명령은 **허용 목록으로 만든 새 ZIP을 푼 폴더에서만** 사용한다. staged 파일과 diff를 확인한 후 커밋한다. 자료가 있는 원본 연구 폴더에서 `git add .` 또는 `git add -A`를 실행하지 않는다.

```bash
git commit -m "Prepare ERAS analysis source release"
```

아래 URL은 자리표시자다. 실제 저장소 주소로 바꾼 후 실행한다.

```bash
git remote add origin "YOUR_REPOSITORY_URL"
git push -u origin main
```

## 3. 공개 메타데이터

- 자체 코드 라이선스를 선택하면 `LICENSE`와 허용 목록에 추가한다. 라이선스 미선택을 open-source 라이선스 부여 완료라고 설명하지 않는다.
- 실제 URL·공개 tag를 README·원고에 기록한다. 코드 버전과 원고 ver1.1 등의 문서 버전을 구분한다.
- DOI가 필요하면 실제로 발급받은 후 기재한다.
- 연구 당시 환경과 현재 환경을 구분한다. 비밀정보 없는 패키지 버전만 공개 문서에 반영한다.

환자자료·가중치 제한과 현재 소스 범위를 명시한다. 원고의 모든 결과를 이 묶음만으로 즉시 재현할 수 있다고 주장하지 않는다.
