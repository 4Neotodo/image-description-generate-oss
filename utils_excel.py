from typing import List
import pandas as pd
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

# 1) 栏位顺序（按你给的顺序）
COLUMNS_ORDER: List[str] = [
    "original_filename", "title", "ok?", "status", "caption",
    "landmark", "labels", "place_full", "error_msg", "new_filename", "caption_en",
]

# 2) 对应列宽（字符数）
COLUMN_WIDTHS = {
    "original_filename": 20,
    "new_filename": 20,
    "title": 20,
    "caption": 50,
    "caption_en": 40,
    "landmark": 20,
    "labels": 20,
    "place_full": 20,
    "ok?": 11,
    "status": 8,
    "error_msg": 12,
}

def save_excel_with_layout(
    df: pd.DataFrame,
    path: str,
    sheet_name: str = "Sheet1",
    header_row_height: float = 14,
    content_row_height: float = 180,
):
    """将 DF 写入 Excel 并按指定格式美化。"""
    # 补齐缺失列 & 按顺序重排
    for col in COLUMNS_ORDER:
        if col not in df.columns:
            df[col] = ""
    df = df[COLUMNS_ORDER]

    # 写入 Excel
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        ws = writer.sheets[sheet_name]

        # 3) 设置列宽
        for idx, col_name in enumerate(COLUMNS_ORDER, start=1):
            if col_name in COLUMN_WIDTHS:
                letter = get_column_letter(idx)
                ws.column_dimensions[letter].width = COLUMN_WIDTHS[col_name]

        # 4) 行高：首行 14，其他行 180
        ws.row_dimensions[1].height = header_row_height
        for r in range(2, ws.max_row + 1):
            ws.row_dimensions[r].height = content_row_height

        # 5) 单元格格式：左对齐、顶端对齐、自动换行（含表头）
        align = Alignment(horizontal="left", vertical="top", wrap_text=True)
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row,
                                min_col=1, max_col=ws.max_column):
            for cell in row:
                cell.alignment = align

    return path