import csv
from pathlib import Path

from docx import Document


CSV_PATH = Path("plots/sh_plots_switching_demo/scenario_steps.csv")
DOCX_PATH = Path("plots/sh_plots_switching_demo/scenario_steps.docx")
DELIMITER = ","
ENCODING = "utf-8-sig"


def csv_to_docx(
    csv_path: str | Path,
    docx_path: str | Path,
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
) -> Path:
    csv_path = Path(csv_path)
    docx_path = Path(docx_path)

    with csv_path.open("r", encoding=encoding, newline="") as f:
        rows = list(csv.reader(f, delimiter=delimiter))

    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    column_count = max(len(row) for row in rows)
    normalized_rows = [
        row + [""] * (column_count - len(row))
        for row in rows
    ]

    document = Document()
    table = document.add_table(rows=1, cols=column_count)
    table.style = "Table Grid"

    header_cells = table.rows[0].cells
    for col, value in enumerate(normalized_rows[0]):
        header_cells[col].text = value

    for row in normalized_rows[1:]:
        cells = table.add_row().cells
        for col, value in enumerate(row):
            cells[col].text = value

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(docx_path)

    return docx_path


def main() -> None:
    csv_to_docx(
        csv_path=CSV_PATH,
        docx_path=DOCX_PATH,
        delimiter=DELIMITER,
        encoding=ENCODING,
    )


if __name__ == "__main__":
    main()
