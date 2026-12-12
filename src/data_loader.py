from pathlib import Path
from typing import Any
import pandas as pd


def load_and_prepare_records(file_path: str | Path) -> list[dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError("Unsupported dataset format. Use .csv or .json.")
    if df.empty:
        raise ValueError("The dataset is empty.")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        parts = [f"{col}: {val}" for col, val in row.items() if val != ""]
        if not parts:
            continue
        title = row.get("question") or row.get("Question") or row.get("title") or f"Record #{idx + 1}"
        records.append({"row_id": int(idx + 1), "title": str(title), "text": "\n".join(parts), "raw": row.to_dict()})
    if not records:
        raise ValueError("No valid records remained after cleaning.")
    return records
