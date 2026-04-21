# -*- coding: UTF-8 -*-
# file_name     : compare_p_item_with_ddl.py
# create_date   : 2026/3/30
# author        : Codex

"""Compare p_item config with real DDL and export one Excel report."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import pymysql


DEFAULT_HOST = "mysql-fat.internal.insgeek"
DEFAULT_PORT = 3306
DEFAULT_USER = "ig_fat_root"
DEFAULT_PASSWORD = "CzUJZ28PkOv9kNVA"
DEFAULT_DATABASE = "shoebill"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "对比结果"
DEFAULT_OUTPUT_FILE = "对比结果汇总.xlsx"
INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
INVALID_SHEET_CHARS_RE = re.compile(r"[\[\]:*?/\\]")

ENTITY_SQL = """
SELECT
    id,
    name,
    api_key,
    table_name
FROM p_entity
WHERE table_name != ''
  AND table_name != 'p_data'
  AND delete_flg = 0
  AND table_name NOT LIKE %s
"""

ITEM_SQL = """
SELECT *
FROM p_item
WHERE entity_id = %s
  AND enable_flg = 1
  AND (must_flg = 1 OR default_value IS NOT NULL)
  AND db_column != ''
  AND delete_flg = 0
ORDER BY id
"""

COLUMN_SQL = """
SELECT
    column_name,
    data_type,
    column_type,
    is_nullable,
    column_default,
    character_maximum_length,
    numeric_precision,
    numeric_scale,
    extra,
    ordinal_position
FROM information_schema.columns
WHERE table_schema = %s
  AND table_name = %s
ORDER BY ordinal_position
"""

INTEGER_RANGES: dict[str, tuple[int, int]] = {
    "tinyint": (-128, 127),
    "smallint": (-32768, 32767),
    "mediumint": (-8388608, 8388607),
    "int": (-2147483648, 2147483647),
    "integer": (-2147483648, 2147483647),
    "bigint": (-9223372036854775808, 9223372036854775807),
}

UNSIGNED_INTEGER_MAX: dict[str, int] = {
    "tinyint": 255,
    "smallint": 65535,
    "mediumint": 16777215,
    "int": 4294967295,
    "integer": 4294967295,
    "bigint": 18446744073709551615,
}

TEXT_MAX_LENGTH: dict[str, int] = {
    "tinytext": 255,
    "text": 65535,
    "mediumtext": 16777215,
    "longtext": 4294967295,
    "tinyblob": 255,
    "blob": 65535,
    "mediumblob": 16777215,
    "longblob": 4294967295,
}

STRING_TYPES = {
    "char",
    "varchar",
    "tinytext",
    "text",
    "mediumtext",
    "longtext",
    "binary",
    "varbinary",
    "tinyblob",
    "blob",
    "mediumblob",
    "longblob",
}

FIXED_LENGTH_TYPES = {"char", "binary"}

REPORT_HEADERS = [
    "琛ㄥ悕",
    "entity_id",
    "entity鍚嶇О",
    "entity_api_key",
    "p_item.id",
    "p_item.api_key",
    "p_item.db_column",
    "DDL鍒楀悕",
    "DDL绫诲瀷",
    "p_item.default_value",
    "DDL.default_value",
    "p_item.min_length",
    "DDL.min_length",
    "p_item.max_length",
    "DDL.max_length",
    "p_item.must_flg",
    "DDL.must_flg",
    "p_item.min_value",
    "DDL.min_value",
    "p_item.max_value",
    "DDL.max_value",
    "宸紓淇℃伅",
]


@dataclass(frozen=True)
class ColumnMeta:
    name: str
    data_type: str
    column_type: str
    nullable: bool
    default_value: Any
    min_length: int | None
    max_length: int | None
    must_flg: int
    min_value: str | None
    max_value: str | None
    extra: str


@dataclass(frozen=True)
class WorkbookSheet:
    name: str
    rows: list[list[Any]]
    merge_ranges: list[str] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare p_item config with table DDL and export Excel report."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="MySQL host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="MySQL port")
    parser.add_argument("--user", default=DEFAULT_USER, help="MySQL user")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="MySQL password")
    parser.add_argument(
        "--database", default=DEFAULT_DATABASE, help="MySQL database name"
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Excel output directory",
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_OUTPUT_FILE,
        help="Excel output file name, default: compare_result.xlsx",
    )
    parser.add_argument(
        "--entity-id",
        action="append",
        type=int,
        dest="entity_ids",
        help="Only process specified entity_id (repeatable)",
    )
    parser.add_argument(
        "--table-name",
        action="append",
        dest="table_names",
        help="Only process specified table_name (repeatable)",
    )
    return parser.parse_args()


def quote_identifier(name: str) -> str:
    return f"`{name.replace('`', '``')}`"


def display_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, Decimal):
        return decimal_to_text(value)
    text = str(value)
    return text if text != "" else "''"


def decimal_to_text(value: Decimal) -> str:
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def normalize_default_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.upper() == "NULL":
        return None
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        text = text[1:-1].replace("\\'", "'").replace("''", "'")
    return text


def normalize_numeric_value(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return decimal_to_text(Decimal(text))
    except (InvalidOperation, ValueError):
        return text


def sanitize_excel_text(value: Any) -> str:
    return INVALID_XML_CHARS_RE.sub("", display_value(value))


def infer_length(
    data_type: str,
    character_maximum_length: int | None,
) -> tuple[int | None, int | None]:
    if data_type in FIXED_LENGTH_TYPES and character_maximum_length is not None:
        return character_maximum_length, character_maximum_length
    if data_type in STRING_TYPES:
        max_length = character_maximum_length or TEXT_MAX_LENGTH.get(data_type)
        return 0, max_length
    return None, None


def build_decimal_limit(precision: int, scale: int) -> str:
    integer_digits = max(precision - scale, 1)
    integer_part = "9" * integer_digits
    if scale <= 0:
        return integer_part
    return f"{integer_part}.{'9' * scale}"


def infer_numeric_range(
    data_type: str,
    column_type: str,
    numeric_precision: int | None,
    numeric_scale: int | None,
) -> tuple[str | None, str | None]:
    lower_column_type = column_type.lower()
    unsigned = "unsigned" in lower_column_type

    if data_type in INTEGER_RANGES:
        if unsigned:
            return "0", str(UNSIGNED_INTEGER_MAX[data_type])
        lower, upper = INTEGER_RANGES[data_type]
        return str(lower), str(upper)

    if data_type in {"decimal", "numeric"} and numeric_precision is not None:
        scale = numeric_scale or 0
        upper = build_decimal_limit(numeric_precision, scale)
        lower = "0" if unsigned else f"-{upper}"
        return lower, upper

    if data_type == "bit" and numeric_precision is not None:
        upper = str((1 << numeric_precision) - 1)
        return "0", upper

    return None, None


def build_column_meta(row: dict[str, Any]) -> ColumnMeta:
    data_type = str(row["data_type"]).lower()
    min_length, max_length = infer_length(
        data_type=data_type,
        character_maximum_length=row["character_maximum_length"],
    )
    min_value, max_value = infer_numeric_range(
        data_type=data_type,
        column_type=str(row["column_type"]),
        numeric_precision=row["numeric_precision"],
        numeric_scale=row["numeric_scale"],
    )
    extra = str(row.get("extra") or "")
    nullable = str(row["is_nullable"]).upper() == "YES"
    has_default = row["column_default"] is not None
    must_flg = 0 if nullable or has_default or "auto_increment" in extra.lower() else 1
    return ColumnMeta(
        name=str(row["column_name"]),
        data_type=data_type,
        column_type=str(row["column_type"]),
        nullable=nullable,
        default_value=row["column_default"],
        min_length=min_length,
        max_length=max_length,
        must_flg=must_flg,
        min_value=min_value,
        max_value=max_value,
        extra=extra,
    )


def fetch_entities(
    connection: pymysql.connections.Connection,
    entity_ids: list[int] | None,
    table_names: list[str] | None,
) -> list[dict[str, Any]]:
    sql_parts = [ENTITY_SQL]
    params: list[Any] = ["%auto_test%"]

    if entity_ids:
        placeholders = ", ".join(["%s"] * len(entity_ids))
        sql_parts.append(f"AND id IN ({placeholders})")
        params.extend(entity_ids)

    if table_names:
        placeholders = ", ".join(["%s"] * len(table_names))
        sql_parts.append(f"AND table_name IN ({placeholders})")
        params.extend(table_names)

    sql_parts.append("ORDER BY table_name, id")
    sql = "\n".join(sql_parts)

    with connection.cursor() as cursor:
        cursor.execute(sql, params)
        return list(cursor.fetchall())


def fetch_items(
    connection: pymysql.connections.Connection, entity_id: int
) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(ITEM_SQL, (entity_id,))
        return list(cursor.fetchall())


def fetch_columns(
    connection: pymysql.connections.Connection, database: str, table_name: str
) -> dict[str, ColumnMeta]:
    with connection.cursor() as cursor:
        cursor.execute(COLUMN_SQL, (database, table_name))
        rows = cursor.fetchall()
    return {str(row["column_name"]): build_column_meta(row) for row in rows}


def compare_item_and_column(
    item: dict[str, Any],
    column: ColumnMeta | None,
) -> dict[str, Any]:
    differences: list[str] = []

    if column is None:
        differences.append("db_column not found in DDL")
        return {"item": item, "column": None, "differences": differences}

    if normalize_default_value(item.get("api_key")) != normalize_default_value(column.name):
        differences.append(
            f"api_key/column_name mismatch: p_item={display_value(item.get('api_key'))}, DDL={column.name}"
        )

    item_default = normalize_default_value(item.get("default_value"))
    ddl_default = normalize_default_value(column.default_value)
    if item_default != ddl_default:
        differences.append(
            f"default_value mismatch: p_item={display_value(item.get('default_value'))}, "
            f"DDL={display_value(column.default_value)}"
        )

    # Do not compare min_* fields per requirement; only compare max_* fields.
    if column.max_length is not None and item.get("max_length") != column.max_length:
        differences.append(
            f"max_length mismatch: p_item={display_value(item.get('max_length'))}, "
            f"DDL={display_value(column.max_length)}"
        )

    if int(item.get("must_flg") or 0) != column.must_flg:
        differences.append(
            f"must_flg mismatch: p_item={display_value(item.get('must_flg'))}, "
            f"DDL={display_value(column.must_flg)}"
        )

    if column.max_value is not None:
        item_max_value = normalize_numeric_value(item.get("max_value"))
        ddl_max_value = normalize_numeric_value(column.max_value)
        if item_max_value != ddl_max_value:
            differences.append(
                f"max_value mismatch: p_item={display_value(item.get('max_value'))}, "
                f"DDL={display_value(column.max_value)}"
            )

    return {"item": item, "column": column, "differences": differences}

def build_report_row(
    entity: dict[str, Any],
    comparison: dict[str, Any],
) -> list[Any]:
    item = comparison["item"]
    column = comparison["column"]
    return [
        entity["table_name"],
        entity["id"],
        entity.get("name") or "",
        entity.get("api_key") or "",
        item.get("id"),
        item.get("api_key"),
        item.get("db_column"),
        column.name if column else None,
        column.column_type if column else None,
        item.get("default_value"),
        column.default_value if column else None,
        item.get("min_length"),
        column.min_length if column else None,
        item.get("max_length"),
        column.max_length if column else None,
        item.get("must_flg"),
        column.must_flg if column else None,
        item.get("min_value"),
        column.min_value if column else None,
        item.get("max_value"),
        column.max_value if column else None,
        " | ".join(comparison["differences"]) if comparison["differences"] else "OK",
    ]


def collect_rows_for_entity(
    connection: pymysql.connections.Connection,
    database: str,
    entity: dict[str, Any],
) -> tuple[list[list[Any]], list[list[Any]]]:
    items = fetch_items(connection, int(entity["id"]))
    columns = fetch_columns(connection, database, str(entity["table_name"]))

    all_rows: list[list[Any]] = []
    diff_rows: list[list[Any]] = []
    for item in items:
        column = columns.get(str(item["db_column"]))
        # Requirement: filter out rows whose db_column does not exist in DDL.
        if column is None:
            continue

        comparison = compare_item_and_column(item, column)
        row = build_report_row(entity, comparison)
        all_rows.append(row)
        if comparison["differences"]:
            diff_rows.append(row)
    return all_rows, diff_rows

def column_index_to_name(index: int) -> str:
    letters: list[str] = []
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        letters.append(chr(65 + remainder))
    return "".join(reversed(letters))


def make_sheet_name(name: str, existing_names: set[str]) -> str:
    base_name = INVALID_SHEET_CHARS_RE.sub("_", name).strip() or "Sheet"
    base_name = base_name[:31] or "Sheet"
    candidate = base_name
    index = 1
    while candidate in existing_names:
        suffix = f"_{index}"
        candidate = f"{base_name[: 31 - len(suffix)]}{suffix}"
        index += 1
    existing_names.add(candidate)
    return candidate


def build_styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font>
      <sz val="11"/>
      <name val="Calibri"/>
      <family val="2"/>
    </font>
    <font>
      <b/>
      <sz val="11"/>
      <name val="Calibri"/>
      <family val="2"/>
    </font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill>
      <patternFill patternType="solid">
        <fgColor rgb="FFD9E2F3"/>
        <bgColor indexed="64"/>
      </patternFill>
    </fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">
      <alignment vertical="top" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">
      <alignment vertical="top" wrapText="1"/>
    </xf>
  </cellXfs>
  <cellStyles count="1">
    <cellStyle name="Normal" xfId="0" builtinId="0"/>
  </cellStyles>
</styleSheet>
"""


def build_workbook_xml(sheet_names: list[str]) -> str:
    sheet_lines = []
    for index, sheet_name in enumerate(sheet_names, start=1):
        sheet_lines.append(
            f'    <sheet name="{escape(sheet_name)}" sheetId="{index}" r:id="rId{index}"/>'
        )
    sheets_xml = "\n".join(sheet_lines)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
{sheets_xml}
  </sheets>
</workbook>
"""


def build_workbook_rels_xml(sheet_count: int) -> str:
    lines = []
    for index in range(1, sheet_count + 1):
        lines.append(
            '  <Relationship '
            f'Id="rId{index}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{index}.xml"/>'
        )
    lines.append(
        '  <Relationship '
        f'Id="rId{sheet_count + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )
    rels_xml = "\n".join(lines)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{rels_xml}
</Relationships>
"""


def build_root_rels_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
                Target="xl/workbook.xml"/>
</Relationships>
"""


def build_content_types_xml(sheet_count: int) -> str:
    overrides = [
        '  <Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '  <Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    for index in range(1, sheet_count + 1):
        overrides.append(
            '  <Override '
            f'PartName="/xl/worksheets/sheet{index}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    overrides_xml = "\n".join(overrides)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
{overrides_xml}
</Types>
"""


def build_cols_xml(rows: list[list[Any]]) -> str:
    max_columns = max((len(row) for row in rows), default=0)
    if max_columns == 0:
        return ""

    widths: list[int] = []
    for column_index in range(max_columns):
        max_width = 10
        for row in rows:
            if column_index >= len(row):
                continue
            cell_length = len(sanitize_excel_text(row[column_index]))
            max_width = max(max_width, min(cell_length + 2, 120))
        widths.append(max_width)

    col_lines = [
        f'    <col min="{index}" max="{index}" width="{width}" customWidth="1"/>'
        for index, width in enumerate(widths, start=1)
    ]
    return "<cols>\n" + "\n".join(col_lines) + "\n  </cols>"


def build_sheet_xml(
    rows: list[list[Any]],
    merge_ranges: list[str] | None = None,
    enable_auto_filter: bool = True,
) -> str:
    merge_ranges = merge_ranges or []
    max_columns = max((len(row) for row in rows), default=1)
    last_cell = f"{column_index_to_name(max_columns)}{max(len(rows), 1)}"

    row_lines = []
    for row_index, row in enumerate(rows, start=1):
        cell_lines = []
        style_id = 1 if row_index == 1 else 0
        for column_index, value in enumerate(row, start=1):
            cell_ref = f"{column_index_to_name(column_index)}{row_index}"
            text = escape(sanitize_excel_text(value))
            cell_lines.append(
                f'      <c r="{cell_ref}" s="{style_id}" t="inlineStr">'
                f'<is><t xml:space="preserve">{text}</t></is></c>'
            )
        row_lines.append(f'    <row r="{row_index}">\n' + "\n".join(cell_lines) + "\n    </row>")

    sheet_data_xml = "\n".join(row_lines)
    cols_xml = build_cols_xml(rows)
    auto_filter_xml = ""
    if enable_auto_filter and rows and len(rows) > 1:
        auto_filter_xml = f'\n  <autoFilter ref="A1:{column_index_to_name(max_columns)}1"/>'

    merge_xml = ""
    if merge_ranges:
        merge_lines = [f'    <mergeCell ref="{merge_ref}"/>' for merge_ref in merge_ranges]
        merge_xml = (
            f'\n  <mergeCells count="{len(merge_ranges)}">\n'
            + "\n".join(merge_lines)
            + "\n  </mergeCells>"
        )

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:{last_cell}"/>
  <sheetViews>
    <sheetView workbookViewId="0"/>
  </sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  {cols_xml if cols_xml else ""}
  <sheetData>
{sheet_data_xml}
  </sheetData>{auto_filter_xml}{merge_xml}
</worksheet>
"""


def write_excel_workbook(file_path: Path, sheets: list[WorkbookSheet]) -> None:
    used_names: set[str] = set()
    normalized_sheets = [
        WorkbookSheet(
            name=make_sheet_name(sheet.name, used_names),
            rows=sheet.rows,
            merge_ranges=sheet.merge_ranges,
        )
        for sheet in sheets
    ]

    with ZipFile(file_path, "w", compression=ZIP_DEFLATED) as workbook:
        workbook.writestr("[Content_Types].xml", build_content_types_xml(len(normalized_sheets)))
        workbook.writestr("_rels/.rels", build_root_rels_xml())
        workbook.writestr(
            "xl/workbook.xml",
            build_workbook_xml([sheet.name for sheet in normalized_sheets]),
        )
        workbook.writestr(
            "xl/_rels/workbook.xml.rels",
            build_workbook_rels_xml(len(normalized_sheets)),
        )
        workbook.writestr("xl/styles.xml", build_styles_xml())
        for index, sheet in enumerate(normalized_sheets, start=1):
            workbook.writestr(
                f"xl/worksheets/sheet{index}.xml",
                build_sheet_xml(sheet.rows, sheet.merge_ranges),
            )


def build_merge_ranges(rows: list[list[Any]], column_index: int) -> list[str]:
    if len(rows) <= 2:
        return []

    ranges: list[str] = []
    start_row = 2
    current_value = rows[1][column_index - 1]
    column_name = column_index_to_name(column_index)

    for row_number in range(3, len(rows) + 2):
        next_value = None
        if row_number <= len(rows):
            next_value = rows[row_number - 1][column_index - 1]

        if next_value == current_value:
            continue

        if current_value not in (None, "") and row_number - start_row > 1:
            ranges.append(f"{column_name}{start_row}:{column_name}{row_number - 1}")

        start_row = row_number
        current_value = next_value

    return ranges


def blank_merged_column_values(rows: list[list[Any]], column_index: int) -> list[list[Any]]:
    if len(rows) <= 2:
        return rows

    copied_rows = [list(row) for row in rows]
    previous_value: Any = None
    for row_index in range(1, len(copied_rows)):
        current_value = copied_rows[row_index][column_index - 1]
        if current_value == previous_value:
            copied_rows[row_index][column_index - 1] = ""
        else:
            previous_value = current_value
    return copied_rows


def build_sheet_rows(data_rows: list[list[Any]]) -> tuple[list[list[Any]], list[str]]:
    sorted_rows = sorted(data_rows, key=lambda row: (str(row[0]), str(row[1]), str(row[4])))
    rows = [list(REPORT_HEADERS), *[list(row) for row in sorted_rows]]
    merge_ranges = build_merge_ranges(rows, 1)
    visible_rows = blank_merged_column_values(rows, 1)
    return visible_rows, merge_ranges


def resolve_output_path(output_dir: Path, output_file: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    file_name = output_file if output_file.lower().endswith(".xlsx") else f"{output_file}.xlsx"
    return output_dir / file_name


def build_connection(args: argparse.Namespace) -> pymysql.connections.Connection:
    return pymysql.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        database=args.database,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


def main() -> int:
    args = parse_args()
    output_path = resolve_output_path(Path(args.output_dir).expanduser(), args.output_file)

    connection = build_connection(args)
    all_rows: list[list[Any]] = []
    diff_rows: list[list[Any]] = []

    try:
        entities = fetch_entities(connection, args.entity_ids, args.table_names)
        if not entities:
            print("No matched entity records found in p_entity.")
            return 0

        print(f"Matched {len(entities)} entities, generating Excel...")
        for index, entity in enumerate(entities, start=1):
            print(
                f"[{index}/{len(entities)}] Processing entity_id={entity['id']} table={entity['table_name']}"
            )
            try:
                entity_all_rows, entity_diff_rows = collect_rows_for_entity(
                    connection, args.database, entity
                )
            except Exception as exc:
                print(f"  -> Failed: {exc}")
                continue

            all_rows.extend(entity_all_rows)
            diff_rows.extend(entity_diff_rows)
            print(
                f"  -> Done, total {len(entity_all_rows)} rows, differences {len(entity_diff_rows)} rows"
            )

        full_sheet_rows, full_merge_ranges = build_sheet_rows(all_rows)
        diff_sheet_rows, diff_merge_ranges = build_sheet_rows(diff_rows)
        sheets = [
            WorkbookSheet("All_Comparison", full_sheet_rows, full_merge_ranges),
            WorkbookSheet("Diff_Only", diff_sheet_rows, diff_merge_ranges),
        ]
        write_excel_workbook(output_path, sheets)
        print(f"Excel generated: {output_path}")
        return 0
    finally:
        connection.close()



if __name__ == "__main__":
    sys.exit(main())

