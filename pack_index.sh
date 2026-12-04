#!/usr/bin/env bash
# index/ 를 index.tar.gz 로 압축하고, gh CLI 로 로그인되어 있으면 Release "index-data" 에
# 압축 파일과 원문 PDF(pdfs/*.pdf)를 올린다. PDF 는 Pages 사이트의 조항 원문 이미지에 쓰인다.
#   bash pack_index.sh            index/ 사용
#   bash pack_index.sh 다른폴더   다른 인덱스 폴더 사용 (압축 파일 안에서는 index/ 로 들어감)
# 태그 이름과 파일 이름은 .github/workflows/ask.yml, pages.yml 과 맞춰져 있다.
set -euo pipefail
cd "$(dirname "$0")"

INDEX_DIR="${1:-index}"
PDF_DIR="pdfs"
TAG="index-data"
ASSET="index.tar.gz"

for name in vectors.npy chunks.json meta.json; do
  if [ ! -f "$INDEX_DIR/$name" ]; then
    echo "인덱스 파일이 없습니다: $INDEX_DIR/$name" >&2
    exit 1
  fi
done

# cache/ 는 build 를 이어서 할 때만 쓰이므로 뺀다.
tar -czf "$ASSET" --exclude='./cache' -C "$INDEX_DIR" --transform 's,^\.,index,' .
echo "압축 완료: $ASSET ($(du -h "$ASSET" | cut -f1))"
ls "$PDF_DIR"/*.pdf >/dev/null 2>&1 || { echo "원문 PDF 가 없습니다: $PDF_DIR/*.pdf" >&2; exit 1; }

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  if gh release view "$TAG" >/dev/null 2>&1; then
    gh release upload "$TAG" "$ASSET" "$PDF_DIR"/*.pdf --clobber
  else
    gh release create "$TAG" "$ASSET" "$PDF_DIR"/*.pdf --title "Index data" \
      --notes "ask, pages 워크플로가 내려받는 인덱스와 원문 PDF (pack_index.sh 로 생성)"
  fi
  echo "업로드 완료: Release $TAG"
  echo "Pages 사이트를 새 인덱스로 바꾸려면 Actions > pages > Run workflow 를 실행하세요."
else
  cat <<EOF

gh CLI 가 없거나 로그인되어 있지 않아 업로드는 하지 않았습니다. 직접 올리세요.
  1) $ASSET 를 내 PC 로 복사
  2) GitHub 저장소 > Releases > Draft a new release
  3) Choose a tag 에 $TAG 입력 후 Create new tag
  4) $ASSET 와 $PDF_DIR/ 의 PDF 파일들을 첨부 후 Publish release
  (이미 Release 가 있으면 Edit 에서 기존 파일을 지우고 새 파일을 첨부)
  그 뒤 Actions > pages > Run workflow 로 Pages 사이트를 다시 만듭니다.
EOF
fi
