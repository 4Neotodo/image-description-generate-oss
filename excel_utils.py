# excel_utils.py
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import PatternFill

OK_VALUES = ["TRUE", "FALSE", "INCOMPLETE"]

def add_ok_dropdown(xlsx_path: str, sheet_name: str | None = None):
    wb = load_workbook(xlsx_path)
    ws = wb[sheet_name] if sheet_name else wb.active

    # 找到表头并定位 "ok?" 列
    header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    try:
        col_idx = header.index("ok?") + 1  # 1-based
    except ValueError:
        wb.close()
        raise RuntimeError('未找到列 "ok?"')

    col_letter = get_column_letter(col_idx)

    # 创建下拉（整列，从第2行到 Excel 最大行）
    dv = DataValidation(
        type="list",
        formula1='"' + ",".join(OK_VALUES) + '"',
        allow_blank=True,
        showErrorMessage=True
    )
    dv.promptTitle = "OK?"
    dv.prompt = f"请选择 {', '.join(OK_VALUES)}"
    dv.errorTitle = "无效值"
    dv.error = f"只能选择 {', '.join(OK_VALUES)}"

    ws.add_data_validation(dv)
    dv.add(f"{col_letter}2:{col_letter}1048576")

    # 体验优化
    ws.freeze_panes = "A2"
    ws.column_dimensions[col_letter].width = 18

    wb.save(xlsx_path)
    wb.close()


def add_retry_highlight(xlsx_path: str, sheet_name: str | None = None):
    """
    高亮补救行：满足 status == 'SUCCESS_RETRY' 的整行淡黄色。
    """
    wb = load_workbook(xlsx_path)
    ws = wb[sheet_name] if sheet_name else wb.active

    # 头部定位
    header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    try:
        status_idx = header.index("status") + 1  # 1-based
    except ValueError:
        wb.close()
        raise RuntimeError('未找到列 "status"')

    status_col = get_column_letter(status_idx)
    last_col   = get_column_letter(ws.max_column)

    # 条件格式：把公式写成"锁列不锁行"的形式（行号相对变化）
    # 这样 A2:Z1048576 区域内每一行会用各自的行号来判断
    formula = f'${status_col}2="SUCCESS_RETRY"'

    fill = PatternFill(fill_type="solid", start_color="FFFFF2CC", end_color="FFFFF2CC")  # 淡黄
    rule = FormulaRule(formula=[formula], stopIfTrue=False, fill=fill)

    ws.conditional_formatting.add(f"A2:{last_col}1048576", rule)

    wb.save(xlsx_path)
    wb.close()


def add_review_needed_highlight(xlsx_path: str, sheet_name: str | None = None):
    """
    备选：高亮"status=SUCCESS 且 ok?!=TRUE"的行（如果你选择不改 status 的话用这个）。
    """
    wb = load_workbook(xlsx_path)
    ws = wb[sheet_name] if sheet_name else wb.active

    header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    try:
        status_idx = header.index("status") + 1
        ok_idx     = header.index("ok?") + 1
    except ValueError:
        wb.close()
        raise RuntimeError('需要列 "status" 和 "ok?"')

    status_col = get_column_letter(status_idx)
    ok_col     = get_column_letter(ok_idx)
    last_col   = get_column_letter(ws.max_column)

    formula = f'AND(${status_col}2="SUCCESS", ${ok_col}2<>"TRUE")'
    fill = PatternFill(fill_type="solid", start_color="FFFFF2CC", end_color="FFFFF2CC")

    rule = FormulaRule(formula=[formula], stopIfTrue=False, fill=fill)

    ws.conditional_formatting.add(f"A2:{last_col}1048576", rule)

    wb.save(xlsx_path)
    wb.close()
