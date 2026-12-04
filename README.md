# pdfrag

PDF를 GPT로 청킹하고, 임베딩 검색 결과를 근거로 GPT가 답하는 단일 파일 도구.

## 설치

Python 3.10 이상.

```
pip install -r requirements.txt
cp env.example .env
```

`.env`에 `OPENAI_API_KEY`를 넣는다.

## 사용

```
python pdfrag.py build pdfs/          # 인덱스 생성 (한 번)
python pdfrag.py ask "질문"           # 질문 1건
python pdfrag.py chat                 # 터미널 대화
python pdfrag.py search "질문"        # 검색 결과만 확인
```

처음에는 PDF 하나(또는 수십 쪽짜리 파일)로 build를 돌려 청크 품질과 토큰 사용량을 확인한 뒤 전체를 돌린다.

### 웹 화면

```
streamlit run app.py
```

다른 인덱스 폴더를 쓰려면 환경 변수 `PDFRAG_INDEX`로 지정한다. 로그인 기능이 없으므로 사내망에서만 쓴다.

### GitHub Issue 로 질문

Issue 제목을 `[ask] 질문`으로 쓰거나, 댓글을 `/ask 질문`으로 쓰면 GitHub Actions가 답변을 댓글로 단다 (`.github/workflows/ask.yml`, `ask_issue.py`). 저장소 소유자, 조직 구성원, 콜래보레이터의 글에만 반응하고, 질문마다 따로 처리한다 (이전 대화 맥락 없음). Pages 사이트가 배포되어 있으면 조항 원문 이미지와 그림도 댓글에 표시된다.

준비 (한 번):

1. `bash pack_index.sh` 로 `index.tar.gz`를 만들어 원문 PDF와 함께 Release `index-data`에 올린다 (gh CLI가 있으면 자동 업로드).
2. Settings > Secrets and variables > Actions 에 `OPENAI_API_KEY`를 등록한다.
3. 워크플로 파일이 기본 브랜치(main)에 있어야 동작한다.

인덱스를 다시 build하면 1번을 다시 한다. 실패하면 Actions 탭의 실행 기록을 본다.

### GitHub Pages 웹 화면

`site/`의 화면(웹 화면 app.py와 같은 기능)을 GitHub Pages로 배포한다 (`.github/workflows/pages.yml`, `build_site.py`). 서버가 없으므로 OpenAI API 키는 사용자가 화면에서 직접 입력하고, 키는 그 브라우저에서 OpenAI로만 보내진다. 사이트는 인터넷에 공개된다.

- 근거마다 PDF에서 잘라 낸 조항 원문 이미지와 원문 PDF 링크를 보여 준다. Issue 답변 댓글도 같은 이미지를 쓴다.
- 준비: Release `index-data`에 `index.tar.gz`와 원문 PDF를 올리고 (`bash pack_index.sh`), Settings > Pages > Source를 GitHub Actions로 둔다.
- 인덱스나 PDF를 다시 올린 뒤에는 Actions > pages > Run workflow로 사이트를 다시 만든다 (약 10분).
- 로컬 확인: `python build_site.py --out _site` 후 `python -m http.server -d _site 8000`.

### 보조 스크립트

```
python make_sample.py pdfs/원본.pdf test/sample.pdf 18 37   # 일부 쪽만 잘라 테스트용 PDF 생성
python debug_table.py test/sample.pdf 14                    # 한 쪽의 표 인식 결과 확인 (GPT 호출 없음)
```

## 생성되는 파일

```
index/
  vectors.npy    임베딩 벡터
  chunks.json    청크 원문, 조항 번호, 쪽 번호
  meta.json      임베딩 모델, 빌드 날짜, 파일 목록
  equations/     수식 영역 이미지
  figures/       그림 이미지
  cache/         PDF별 청킹 진행 상황 (중단 후 이어서 실행)
```

`index/` 폴더와 `pdfrag.py`를 받은 사람은 build 없이 ask, chat을 쓸 수 있다. `cache/`는 공유하지 않아도 된다.

## 동작

- 청킹: 쪽을 3개씩 묶어 줄 번호를 붙여 GPT에 보내고, 청크 시작 줄 번호와 조항 번호만 JSON으로 받는다. 본문은 코드가 줄 번호로 잘라낸다.
- 쪽 넘김: 각 묶음의 마지막 청크는 다음 묶음 앞에 붙여 다시 보낸다.
- 긴 청크: 1,000 토큰을 넘으면 같은 조항 번호로 나눠 저장한다.
- 검색: 질문 임베딩과 저장된 벡터의 코사인 유사도 상위 8개.
- 답변: 근거 번호를 [1] 형식으로 인용하도록 지시한다.

## 주의

- PDF를 바꾸거나 청킹 모델, 묶음 쪽 수를 바꾸면 해당 PDF는 처음부터 다시 청킹된다.
- 임베딩 모델을 바꾸면 다시 build해야 한다. 불일치 시 실행 단계에서 오류로 알린다.
- 스캔 PDF(텍스트 없음)는 건너뛴다.
- 수식이 글자 외곽선으로 그려진 PDF에서는 수식이 추출되지 않는다.
- `.env`, `index/`, PDF는 저장소에 올리지 않는다.
