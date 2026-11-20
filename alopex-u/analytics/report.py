"""Parquet export and DuckDB summaries."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd


def final_summary(frame: pd.DataFrame) -> pd.DataFrame:
    relation = duckdb.from_df(frame)
    return relation.query(
        "runs",
        """
        WITH final_step AS (
          SELECT *, row_number() OVER (
            PARTITION BY regime, optimizer, method, seed ORDER BY step DESC
          ) AS row_number
          FROM runs
        )
        SELECT regime, optimizer, method,
               count(*) AS seeds,
               avg(complete_loss) AS complete_loss_mean,
               stddev_samp(complete_loss) AS complete_loss_sd,
               avg(known_loss) AS known_loss_mean,
               avg(hidden_loss) AS hidden_loss_mean,
               avg(accuracy) AS accuracy_mean,
               avg(gap_cosine) AS gap_cosine_mean,
               avg(acceptance_rate) AS acceptance_rate_mean,
               avg(algorithm_forward_equiv) AS forward_equiv_mean,
               avg(wall_seconds) AS wall_seconds_mean
        FROM final_step WHERE row_number = 1
        GROUP BY regime, optimizer, method
        ORDER BY complete_loss_mean
        """,
    ).df()


def save_results(
    frame: pd.DataFrame,
    output_dir: str | Path,
    stem: str,
    metadata: dict,
) -> tuple[Path, Path, pd.DataFrame]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    parquet_path = destination / f"{stem}.parquet"
    metadata_path = destination / f"{stem}.json"
    frame.to_parquet(parquet_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return parquet_path, metadata_path, final_summary(frame)

