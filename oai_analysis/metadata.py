"""
The OAI's non-imaging data (clinical, questionnaires, X-ray and MRI readings, image metadata) as CSV files in a
project: `oai-analysis metadata PROJECT`.

The NIMH Data Archive (NDA) distributes them as tab-separated tables, e.g. OAINonImaging/enrollee01.txt, whose first
row names the columns and second row describes them. Each table is written to PROJECT/metadata/TABLE.csv with the
rows of the project's patients (src_subject_id), and the descriptions to PROJECT/metadata/columns.csv (left empty
for a table whose description row does not have one per column).
"""
import csv
from pathlib import Path

PATIENT_COLUMN = "src_subject_id"


def write(project, source=None, echo=print) -> list[Path]:
    """
    Write the NDA tables in source (default: DATA_ROOT/OAINonImaging) with the rows of the project's patients.
    Returns the files written.
    """
    if source is None:
        if not project.settings.get("data_root"):
            raise ValueError("The project has no data_root; give the folder of the NDA tables")
        source = Path(project.settings["data_root"]) / "OAINonImaging"
    tables = sorted(path for path in Path(source).glob("*.txt") if path.name != "package_info.txt")
    if not tables:
        raise FileNotFoundError(f"No NDA tables (*.txt) in {source}")
    patients = {case["patient_id"] for case in project.cases.values()}
    folder = project.path / "metadata"
    folder.mkdir(exist_ok=True)
    written, descriptions = [], []
    for table in tables:
        with open(table, newline="", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            columns, described = next(reader), next(reader)
            if PATIENT_COLUMN not in columns:
                echo(f"Skipped {table.name}: no {PATIENT_COLUMN} column")
                continue
            patient = columns.index(PATIENT_COLUMN)
            out = folder / f"{table.stem}.csv"
            with open(out, "w", newline="", encoding="utf-8") as o:
                writer = csv.writer(o)
                writer.writerow(columns)
                rows = 0
                for row in reader:
                    if len(row) > patient and row[patient] in patients:
                        writer.writerow(row)
                        rows += 1
        if len(described) != len(columns):  # e.g. image03 leaves some out, so they cannot be matched
            described = [""] * len(columns)
        descriptions += [(table.stem, column, text) for column, text in zip(columns, described)]
        written.append(out)
        echo(f"{out.name}: {rows} rows")
    out = folder / "columns.csv"
    with open(out, "w", newline="", encoding="utf-8") as o:
        csv.writer(o).writerows([("table", "column", "description"), *descriptions])
    return [*written, out]
