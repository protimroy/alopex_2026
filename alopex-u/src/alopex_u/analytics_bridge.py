"""Package-local bridge to keep CLI result export installable."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd


def save_results(frame: pd.DataFrame, output_dir: Path, stem: str, metadata: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"{stem}.parquet"
    metadata_path = output_dir / f"{stem}.json"
    frame.to_parquet(parquet_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    query = """
        WITH final AS (
          SELECT *, row_number() OVER (
            PARTITION BY method, seed ORDER BY step DESC
          ) AS rn
          FROM runs
        )
        SELECT method, avg(complete_loss) AS complete_loss,
               avg(gap_cosine) AS gap_cosine,
               avg(acceptance_rate) AS acceptance_rate,
               avg(algorithm_forward_equiv) AS forward_equiv
        FROM final WHERE rn = 1 GROUP BY method ORDER BY complete_loss
    """
    connection = duckdb.connect()
    connection.register("runs", frame)
    summary = connection.execute(query).df()
    connection.close()
    return (parquet_path, metadata_path), summary

