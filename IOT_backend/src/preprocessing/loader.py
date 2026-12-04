from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd


def read_csv_file( # now pandas reads 100,000 rows at a time
    file_path: str | Path,
    *,
    chunksize: int | None = None,
    nrows: int | None = None,
    **kwargs: object,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file was not found: {path}")
    options: dict[str, object] = {
        "encoding": "utf-8-sig",  # accepts CSVs with or without a UTF-8 BOM
        "low_memory": False,
        "chunksize": chunksize,
        "nrows": nrows,
    }
    options.update(kwargs)
    return pd.read_csv(path, **options)


def load_csv_files(
    directory: str | Path,
    *,
    pattern: str = "*.csv",
    chunksize: int | None = None,
    nrows: int | None = None,
) -> Iterator[tuple[Path, pd.DataFrame | Iterator[pd.DataFrame]]]:
    data_dir = Path(directory)
    if not data_dir.is_dir():
        raise NotADirectoryError(f"CSV directory was not found: {data_dir}")
    for csv_path in sorted(data_dir.glob(pattern)):
        yield csv_path, read_csv_file(csv_path, chunksize=chunksize, nrows=nrows)
