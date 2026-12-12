
"""
CSE 163 - Final Project
Author: Arnav Shah

Test NYC crash analysis functions using small DataFrames
and known statistical results.
"""

import pandas as pd

from data_processing import (
    INJURY_COLUMN,
    FACTOR_COLUMN,
    get_hour,
    clean_data,
    get_factor_data,
    get_top_factors,
    calculate_rates
)

from eda import check_chi_square


def test_get_hour():
    """Test valid, missing, and out-of-range hours."""
    assert get_hour("00:00") == 0
    assert get_hour("7:05") == 7
    assert get_hour("12:30") == 12
    assert get_hour("23:59") == 23
    assert get_hour(None) is None
    assert get_hour(float("nan")) is None
    assert get_hour("24:00") is None
    assert get_hour("-1:00") is None


def test_clean_data():
    """Test data cleaning and injury classification."""
    data = pd.DataFrame({
        "CRASH TIME": [
            "08:00", "12:30", "21:00", "15:00", "10:00"
        ],
        INJURY_COLUMN: [0, 2, 1, None, -1]
    })

    valid = clean_data(data)

    assert len(valid) == 3
    assert valid["hour"].tolist() == [8, 12, 21]
    assert valid["injury_crash"].tolist() == [False, True, True]
    assert valid[INJURY_COLUMN].tolist() == [0, 2, 1]
    assert len(data) == 5


def test_get_factor_data():
    """Test removal of missing and unspecified factors."""
    data = pd.DataFrame({
        FACTOR_COLUMN: [
            "Unspecified",
            None,
            "",
            "Following Too Closely",
            "Backing Unsafely",
            "Does Not Apply"
        ]
    })

    factors = get_factor_data(data)

    assert len(factors) == 3
    assert factors[FACTOR_COLUMN].tolist() == [
        "Following Too Closely",
        "Backing Unsafely",
        "Does Not Apply"
    ]


def test_get_top_factors():
    """Check that the ten most frequent factors are selected."""
    factors = []

    for i in range(12):
        for j in range(i + 1):
            factors.append("Factor " + str(i))

    data = pd.DataFrame({FACTOR_COLUMN: factors})

    top_factors = get_top_factors(data)

    assert len(top_factors) == 10
    assert top_factors[0] == "Factor 11"
    assert top_factors[9] == "Factor 2"
    assert "Factor 0" not in top_factors
    assert "Factor 1" not in top_factors


def test_calculate_rates():
    """Test crash counts, injury rates, and category order."""
    data = pd.DataFrame({
        "BOROUGH": [
            "BRONX", "BRONX", "BRONX",
            "QUEENS", "QUEENS", "BROOKLYN"
        ],
        INJURY_COLUMN: [0, 2, 1, 0, 0, 3],
        "injury_crash": [False, True, True, False, False, True]
    })

    categories = ["QUEENS", "BRONX", "BROOKLYN", "STATEN ISLAND"]

    rates, table = calculate_rates(data, "BOROUGH", categories)

    assert rates["BOROUGH"].tolist() == ["QUEENS", "BRONX", "BROOKLYN"]
    assert rates["crashes"].tolist() == [2, 3, 1]
    assert rates["injury_crashes"].tolist() == [0, 2, 1]

    assert rates.loc[0, "injury_percent"] == 0
    assert abs(rates.loc[1, "injury_percent"] - 200 / 3) < 0.000001
    assert rates.loc[2, "injury_percent"] == 100

    assert table == [[2, 0], [1, 2], [0, 1]]


def test_calculate_rates_empty():
    """Test empty data and categories without crashes."""
    empty_data = pd.DataFrame({"BOROUGH": [], "injury_crash": []})

    rates, table = calculate_rates(empty_data, "BOROUGH", ["BRONX"])

    assert rates.empty
    assert table == []

    data = pd.DataFrame({
        "BOROUGH": ["BRONX"],
        "injury_crash": [True]
    })

    rates, table = calculate_rates(data, "BOROUGH", ["QUEENS"])

    assert rates.empty
    assert table == []


def test_check_chi_square():
    """Check statistics against known results."""
    table = [[10, 20], [10, 20], [20, 20]]

    chi2, p_value, cramers_v, minimum, below_five = check_chi_square(
        table, "Known example"
    )

    assert abs(chi2 - 25 / 9) < 0.000001
    assert abs(p_value - 0.2493522088) < 0.000001
    assert abs(cramers_v - 1 / 6) < 0.000001
    assert abs(minimum - 12) < 0.000001
    assert below_five == 0

    table = [[1, 1], [1, 1], [1, 1]]

    chi2, p_value, cramers_v, minimum, below_five = check_chi_square(
        table, "Small expected counts"
    )

    assert abs(chi2) < 0.000001
    assert abs(p_value - 1) < 0.000001
    assert abs(cramers_v) < 0.000001
    assert abs(minimum - 1) < 0.000001
    assert below_five == 6


def test_check_chi_square_guards():
    """Test cases where statistical testing is not possible."""
    assert check_chi_square([], "Empty table") is None
    assert check_chi_square([[5, 5]], "One group") is None
    assert check_chi_square([[5, 0], [10, 0]], "No injury crashes") is None
    assert check_chi_square([[0, 5], [0, 10]], "All injury crashes") is None


def main():
    """Run all final project tests."""
    test_get_hour()
    test_clean_data()
    test_get_factor_data()
    test_get_top_factors()
    test_calculate_rates()
    test_calculate_rates_empty()
    test_check_chi_square()
    test_check_chi_square_guards()

    print("All tests passed!")


if __name__ == "__main__":
    main()
