from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent


def prepare_data(
    raw_path: Path | str = REPO_ROOT / "data" / "Malawi_rbm_data.csv",
    out_path: Path | str = REPO_ROOT / "data" / "cleaned_inflation_prepped.csv",
    rebase_threshold: float = 0.15,
) -> pd.DataFrame:
    raw_path = Path(raw_path)
    out_path = Path(out_path)

    # Load raw data
    raw_df = pd.read_csv(raw_path)
    required_columns = {"date", "indicator", "value"}
    missing_columns = required_columns.difference(raw_df.columns)
    if missing_columns:
        raise ValueError(f"Raw data is missing required columns: {sorted(missing_columns)}")

    # Parse dates
    raw_df["date"] = pd.to_datetime(raw_df["date"], format="%Y-%m-%d", errors="raise")
    raw_df = raw_df.sort_values("date")

    # Pivot to wide format
    wide_df = raw_df.pivot_table(index="date", columns="indicator", values="value")

    # Detect duplicate rows (date, indicator)
    dup_count = raw_df.duplicated(subset=["date", "indicator"]).sum()
    print(f"Duplicate date-indicator rows: {dup_count}")

    # Ensure complete monthly index
    full_index = pd.date_range(start=wide_df.index.min(), end=wide_df.index.max(), freq="MS")
    wide_df = wide_df.reindex(full_index)
    wide_df.index.name = "date"
    print("Shape after reindexing (including NaNs for missing months):", wide_df.shape)

    # Report missing values per indicator
    missing_counts = wide_df.isna().sum()
    print("Missing observations per indicator:")
    print(missing_counts)

    # CPI rebasing flag - mark large month-to-month CPI changes.
    if "consumer_price_index" not in wide_df.columns:
        raise ValueError("Raw data is missing the consumer_price_index indicator")
    cpi = wide_df["consumer_price_index"]
    cpi_change = cpi.pct_change().abs()
    cpi_rebase_flag = (cpi_change > rebase_threshold).astype(int)
    wide_df["cpi_rebase_flag"] = cpi_rebase_flag
    rebase_years = wide_df.loc[wide_df["cpi_rebase_flag"] == 1].index.year.unique()
    print("CPI rebasing flagged in years:", list(rebase_years))

    # Save cleaned dataset
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(out_path, float_format="%.4f")
    print("Saved cleaned dataset to", out_path)
    return wide_df


def main() -> None:
    prepare_data()


if __name__ == "__main__":
    main()
