"""표 인식 결과 점검. GPT 호출 없이 한 쪽의 표 구조를 출력한다 (비용 없음).

사용법
    python debug_table.py test/pt2_sample.pdf 14
    (쪽 번호는 1부터 셈)

출력: 표마다 위치, 행·열 수, 행 위쪽 y 좌표, 찾은 가로선 y 좌표, 행별 첫 열 글자,
      가로선으로 행을 다시 묶은 뒤의 행 수
"""
import sys
from pathlib import Path

import pdfrag


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("사용법: python debug_table.py <PDF> <쪽 번호>")
    pdf = Path(sys.argv[1])
    if not pdf.is_file():
        sys.exit(f"PDF가 없습니다: {pdf}")
    try:
        pno = int(sys.argv[2]) - 1
    except ValueError:
        sys.exit("쪽 번호는 숫자로 입력하세요.")

    with pdfrag.pymupdf.open(pdf) as doc:
        if not 0 <= pno < doc.page_count:
            sys.exit(f"쪽 범위를 벗어났습니다. 이 PDF는 1~{doc.page_count}쪽입니다.")
        page = doc[pno]
        width = float(page.rect.width)
        height = float(page.rect.height)
        cands = pdfrag.find_table_candidates(page)
        rects = pdfrag.drawing_rects(page, [tb for tb, _ in cands], width, height)
        print(f"쪽 크기 {width:.0f} x {height:.0f}, 표 후보 {len(cands)}개, 도형 {len(rects)}개")

        for i, (tb, tab) in enumerate(cands):
            print(f"\n[표 {i}] 위치 x {tb[0]:.1f}~{tb[2]:.1f}, y {tb[1]:.1f}~{tb[3]:.1f}")
            try:
                result = pdfrag.table_grid(page, tab, tb, [])
            except Exception as e:
                print(f"  격자 변환 오류: {e}")
                continue
            if result is None:
                print("  격자로 변환하지 못함")
                continue
            grid, col_edges, row_tops = result
            rules = pdfrag.horizontal_rules(rects, tb)
            print(f"  {len(grid)}행 x {len(grid[0])}열")
            print("  열 경계 x: " + ", ".join(f"{x:.1f}" for x in col_edges))
            print("  행 위쪽 y: " + ", ".join(f"{y:.1f}" for y in row_tops))
            print("  가로선 y:  " + (", ".join(f"{y:.1f}" for y in rules) or "없음"))
            for r, row in enumerate(grid):
                first = row[0]["t"] if row[0] else "(병합)"
                filled = sum(1 for c in row if c and c["t"])
                print(f"  행 {r:2d} y={row_tops[r]:.1f} 글자 있는 칸 {filled}: {first[:50]}")
            merged = pdfrag.merge_split_rows(grid, row_tops, float(tb[3]), rules)
            print(f"  가로선 기준으로 다시 묶은 뒤: {len(merged)}행")
            for r, row in enumerate(merged):
                first = row[0]["t"] if row[0] else "(병합)"
                print(f"    행 {r:2d}: {first[:70]}")


if __name__ == "__main__":
    main()