
"""
CSE 163 - Final Project
Author: Arnav Shah

Analyze injury patterns in reported New York City
motor vehicle crashes.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

from data_processing import (
    INJURY_COLUMN,
    FACTOR_COLUMN,
    BOROUGHS,
    load_data,
    clean_data,
    get_factor_data,
    get_top_factors,
    calculate_rates
)


def check_chi_square(table, name):
    """Test injury status against a crash category."""
    if len(table) < 2:
        print(name, "- Not enough groups for testing")
        return

    injured = 0
    not_injured = 0

    for row in table:
        not_injured += row[0]
        injured += row[1]

    if injured == 0 or not_injured == 0:
        print(name, "- Not enough injury variation")
        return

    chi2, p_value, degrees, expected = chi2_contingency(table)

    below_five = 0
    minimum_expected = injured + not_injured

    for row in expected:
        for count in row:
            if count < 5:
                below_five += 1

            if count < minimum_expected:
                minimum_expected = count

    total = injured + not_injured
    cramers_v = (chi2 / total) ** 0.5

    print("\nChi-square test:", name)
    print("Chi-square:", chi2)
    print("P-value:", p_value)
    print("Degrees of freedom:", degrees)
    print("Cramer's V:", cramers_v)
    print("Minimum expected count:", minimum_expected)
    print("Expected counts below 5:", below_five)

    return chi2, p_value, cramers_v, minimum_expected, below_five


def make_graphs(hour_rates, borough_rates, factor_rates):
    """Create and save the three crash injury visualizations."""
    sns.set_theme()

    sns.relplot(
        data=hour_rates,
        x="hour",
        y="injury_percent",
        kind="line"
    )

    plt.title("NYC Crash Injury Percentage by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Crashes With Injuries (%)")
    plt.savefig("injuries_by_hour.png", bbox_inches="tight")
    plt.close()

    sns.catplot(
        data=borough_rates,
        x="BOROUGH",
        y="injury_percent",
        kind="bar"
    )

    plt.title("NYC Crash Injury Percentage by Borough")
    plt.xlabel("Borough")
    plt.ylabel("Crashes With Injuries (%)")
    plt.xticks(rotation=20)
    plt.savefig("injuries_by_borough.png", bbox_inches="tight")
    plt.close()

    sns.catplot(
        data=factor_rates,
        y=FACTOR_COLUMN,
        x="injury_percent",
        kind="bar"
    )

    plt.title("Injury Percentage by Contributing Factor")
    plt.xlabel("Crashes With Injuries (%)")
    plt.ylabel("Contributing Factor")
    plt.savefig("injuries_by_factor.png", bbox_inches="tight")
    plt.close()


def summarize_data(data):
    """Display dataset information and missing values."""
    print("DATASET INFORMATION")
    print("Rows:", len(data))
    print("Columns:", len(data.columns))

    print("\nMISSING VALUES")
    print(data.isnull().sum())

    print("\nINJURIES SUMMARY")
    print(data[INJURY_COLUMN].describe())

    print("\nBOROUGH COUNTS")
    print(data["BOROUGH"].value_counts())

    print("\nCONTRIBUTING FACTOR COUNTS")
    print(data[FACTOR_COLUMN].value_counts(dropna=False).to_string())

    print("\nCOLLISION ID CHECK")
    print("Missing IDs:", data["COLLISION_ID"].isnull().sum())
    print("Unique IDs:", data["COLLISION_ID"].nunique())


def analyze_hours(data):
    """Analyze injury percentages by hour of day."""
    hour_data = data.dropna(subset=["hour"])

    hour_rates, hour_table = calculate_rates(
        hour_data, "hour", range(24)
    )

    print("\nINJURY PERCENTAGE BY HOUR")
    print(hour_rates.to_string(index=False))
    check_chi_square(hour_table, "Hour of Day")

    return hour_rates


def analyze_boroughs(data):
    """Analyze injury percentages across the five boroughs."""
    borough_data = data.dropna(subset=["BOROUGH"])

    borough_rates, borough_table = calculate_rates(
        borough_data, "BOROUGH", BOROUGHS
    )

    print("\nINJURY PERCENTAGE BY BOROUGH")
    print(borough_rates.to_string(index=False))

    print("Crashes excluded from borough comparison:",
          len(data) - sum(borough_rates["crashes"]))

    check_chi_square(borough_table, "Borough")

    return borough_rates


def analyze_factors(data):
    """Analyze injury percentages for ten common recorded factors."""
    factor_data = get_factor_data(data)
    top_factors = get_top_factors(factor_data)

    factor_rates, factor_table = calculate_rates(
        factor_data, FACTOR_COLUMN, top_factors
    )

    print("\nINJURY PERCENTAGE BY FACTOR")
    print(factor_rates.to_string(index=False))

    print("Crashes included in factor comparison:",
          sum(factor_rates["crashes"]))

    check_chi_square(factor_table, "Contributing Factor")

    return factor_rates


def main():
    """Load the dataset and perform the final project analysis."""
    data = load_data()
    summarize_data(data)

    valid = clean_data(data)

    print("\nRows with valid injury counts:", len(valid))

    print("\nINJURY STATUS COUNTS")
    print(valid["injury_crash"].value_counts().to_string())

    print("\nHOUR SUMMARY")
    print(valid["hour"].describe())

    print("\nCRASH COUNTS BY HOUR")
    print(valid["hour"].value_counts().sort_index().to_string())

    hour_rates = analyze_hours(valid)
    borough_rates = analyze_boroughs(valid)
    factor_rates = analyze_factors(valid)

    make_graphs(hour_rates, borough_rates, factor_rates)

    print("\nFinal analysis completed successfully.")


if __name__ == "__main__":
    main()
