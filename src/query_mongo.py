"""Query AMPEL MongoDB T2 fit results and export a flat CSV."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
from pymongo import MongoClient

try:
    from ampel.ztf.t0.ZTFIdMapper import ZTFIdMapper
except ImportError:  # Allows importing/linting outside an AMPEL environment
    ZTFIdMapper = None


DEFAULT_PROJECTION: dict[str, int] = { 
        "_id": 0,
        "stock": 1,
        "body.sncosmo_result.paramdict": 1,
        "body.sncosmo_result.errors": 1,
        "body.sncosmo_result.chisq": 1,
        "body.sncosmo_result.ndof": 1,
    }



OUTPUT_COLUMNS: list[str] = [
    "ztf_id",
    "stock_id",
    "ra",
    "dec",
    "z_best_fit",
    "t0",
    "x0",
    "x1",
    "c",
    "chisq",
    "ndof",
    "err_t0",
    "err_x0",
    "err_x1",
    "err_c",
    "restpeak_absmag",
    "obspeak_model_B",
]


def load_radec_lookup(name_file_path: Path) -> dict[str, tuple[float, float]]:
    """Load ZTF ID -> (ra, dec) coordinates once for O(1) lookups."""
    df = pd.read_csv(name_file_path)
    return {
        str(row["ztf_id"]): (float(row["ra"]), float(row["dec"]))
        for _, row in df.iterrows()
    }


def _extract_sncosmo_result(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first successful sncosmo_result dict from an AMPEL T2 doc."""
    for entry in doc.get("body") or []:
        result = entry.get("sncosmo_result") if isinstance(entry, dict) else None
        if isinstance(result, dict) and result.get("success") is True:
            return result
    return None


def strip_to_df(
    t2_docs: Any,
    radec_lookup: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Flatten MongoDB T2 documents into a tabular DataFrame."""
    rows: list[dict[str, Any]] = []

    for doc in t2_docs:
        stock_id = doc.get("stock")
        if stock_id is None:
            continue
        # Fix ZTF_Id mapper 
        if ZTFIdMapper is not None:
            ztf_id = ZTFIdMapper.to_ext_id(stock_id)
        else:
            ztf_id = str(stock_id)

        ra, dec = radec_lookup.get(str(ztf_id), (float("nan"), float("nan")))

        # not needed 
        result = _extract_sncosmo_result(doc)
        if result is None:
            continue
        #need to rework as structure changed 
        params = list((result.get("paramdict") or {}).values())
        errors = list((result.get("errors") or {}).values())
        metrics = result.get("fit_metrics") or {}

        # Pad/slice defensively so mismatched dicts don't misalign columns
        params = (params + [None] * 5)[:5]
        errors = (errors + [None] * 4)[:4]

        rows.append(
            {
                "ztf_id": ztf_id,
                "stock_id": stock_id,
                "ra": ra,
                "dec": dec,
                "z_best_fit": params[0],
                "t0": params[1],
                "x0": params[2],
                "x1": params[3],
                "c": params[4],
                "chisq": result.get("chisq"),
                "ndof": result.get("ndof"),
                "err_t0": errors[0],
                "err_x0": errors[1],
                "err_x1": errors[2],
                "err_c": errors[3],
                "restpeak_absmag": metrics.get("restpeak_model_absmag_B"),
                "obspeak_model_B": metrics.get("obspeak_model_B"),
            }
        )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def export_t2_fits_to_csv(
    mongo_uri: str,
    db_name: str,
    name_file_path: Path,
    output_csv: Path,
    collection_name: str = "t2",
    batch_size: int = 1000,
) -> pd.DataFrame:
    """Query successful SNCosmo fits from MongoDB and write them to CSV."""
    radec_lookup = load_radec_lookup(name_file_path)
    query = {"body.sncosmo_result.success": True}

    with MongoClient(mongo_uri) as client:
        collection = client[db_name][collection_name]
        cursor = collection.find(query, DEFAULT_PROJECTION).batch_size(batch_size)
        print(list(cursor))
        df = strip_to_df(cursor, radec_lookup)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    # Only save if not empty 
    df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AMPEL T2 fits to CSV.")
    parser.add_argument("--db-name", default="0bin_baseline", help="MongoDB database name")
    parser.add_argument("--collection", default="t2", help="MongoDB collection name")
    parser.add_argument("--name-file", type=Path, required=True, help="Path to name_file.csv")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    parser.add_argument(
        "--uri-env",
        default="AMPEL_MONGO_URI",
        help="Environment variable holding the MongoDB URI",
    )
    args = parser.parse_args()

    mongo_uri = os.environ.get(args.uri_env)
    if not mongo_uri:
        raise RuntimeError(f"Missing required environment variable: {args.uri_env}")

    df = export_t2_fits_to_csv(
        mongo_uri=mongo_uri,
        db_name=args.db_name,
        name_file_path=args.name_file,
        output_csv=args.output,
        collection_name=args.collection,
    )
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()