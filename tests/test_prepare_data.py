import pandas as pd

from prepare_data import prepare_data


def test_prepare_data_creates_monthly_index_and_rebase_flag(tmp_path, capsys):
    raw_path = tmp_path / "raw.csv"
    out_path = tmp_path / "cleaned.csv"
    pd.DataFrame(
        {
            "date": [
                "2023-01-01",
                "2023-01-01",
                "2023-02-01",
                "2023-03-01",
                "2023-03-01",
            ],
            "indicator": [
                "consumer_price_index",
                "inflation_rate",
                "consumer_price_index",
                "inflation_rate",
                "consumer_price_index",
            ],
            "value": [100.0, 10.0, 110.0, 12.0, 131.0],
        }
    ).to_csv(raw_path, index=False)

    prepared = prepare_data(raw_path, out_path, rebase_threshold=0.15)

    assert prepared.index.freqstr == "MS"
    assert len(prepared) == 3
    assert prepared["cpi_rebase_flag"].loc["2023-03-01"] == 1
    assert pd.isna(prepared["inflation_rate"].loc["2023-02-01"])
    assert out_path.exists()
    assert "Duplicate date-indicator rows: 0" in capsys.readouterr().out
