"""PDF에서 일부 쪽만 잘라 테스트용 PDF를 만든다.

사용법
    python make_sample.py pdfs/원본.pdf test/sample.pdf 18 37
    (18쪽부터 37쪽까지, 쪽 번호는 1부터 셈)
"""
import sys
from pathlib import Path

import fitz


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit("사용법: python make_sample.py <원본 PDF> <저장할 PDF> <시작 쪽> <끝 쪽>")

    src_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    try:
        first = int(sys.argv[3])
        last = int(sys.argv[4])
    except ValueError:
        sys.exit("시작 쪽과 끝 쪽은 숫자로 입력하세요.")

    if not src_path.is_file():
        sys.exit(f"원본 PDF가 없습니다: {src_path}")

    with fitz.open(src_path) as src:
        n = src.page_count
        if first < 1 or last < first or first > n:
            sys.exit(f"쪽 범위가 잘못되었습니다. 이 PDF는 1~{n}쪽입니다.")
        last = min(last, n)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with fitz.open() as out:
            out.insert_pdf(src, from_page=first - 1, to_page=last - 1)
            out.save(out_path)

    print(f"저장: {out_path} ({first}~{last}쪽, {last - first + 1}쪽)")


if __name__ == "__main__":
    main()