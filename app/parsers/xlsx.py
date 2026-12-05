import io

from openpyxl import load_workbook

from app.parsers.pdf import Block


def parse_xlsx(data: bytes, sheet: str | None = None) -> list[Block]:
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    worksheet = workbook[sheet] if sheet else workbook.active
    rows = [
        [("" if cell is None else str(cell)).strip() for cell in row]
        for row in worksheet.iter_rows(values_only=True)
    ]
    workbook.close()

    header_index = next((index for index, row in enumerate(rows) if any(row)), None)
    if header_index is None:
        return []
    header = rows[header_index]

    blocks: list[Block] = []
    for row in rows[header_index + 1 :]:
        if not any(row):
            continue
        pairs = {key: value for key, value in zip(header, row) if key and value}
        article = pairs.get("Артикул", "")
        body = "; ".join(f"{key}: {value}" for key, value in pairs.items())
        blocks.append(
            Block(
                kind="table",
                content=f"{article}: {body}" if article else body,
                page=1,
                section="Спецификация",
                rows=[list(pairs.values())],
            )
        )
    return blocks
