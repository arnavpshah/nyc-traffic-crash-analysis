
"""
CSE 163 - Final Project
Author: Arnav Shah

Load, clean, and process NYC motor vehicle crash data.
"""

import pandas as pd


DATA_FILE = "Motor_Vehicle_Collisions_-_Crashes_20261118.csv"
INJURY_COLUMN = "NUMBER OF PERSONS INJURED"
FACTOR_COLUMN = "CONTRIBUTING FACTOR VEHICLE 1"

BOROUGHS = [
    "BRONX",
    "BROOKLYN",
    "MANHATTAN",
    "QUEENS",
    "STATEN ISLAND"
]


def load_data():
    """Load the NYC motor vehicle crash dataset."""
    return pd.read_csv(DATA_FILE)


def get_hour(time):
    """Return the hour from a crash time."""
    if pd.isnull(time):
        return None

    hour = int(time.split(":")[0])

    if 0 <= hour < 24:
        return hour

    return None


def clean_data(data):
    """Remove invalid injury counts and prepare analysis columns."""
    valid = data.dropna(subset=[INJURY_COLUMN])
    valid = valid[valid[INJURY_COLUMN] >= 0].copy()

    valid["hour"] = valid["CRASH TIME"].apply(get_hour)
    valid["injury_crash"] = valid[INJURY_COLUMN] > 0

    return valid


def get_factor_data(data):
    """Remove missing and unspecified contributing factors."""
    factors = data.dropna(subset=[FACTOR_COLUMN])
    factors = factors[factors[FACTOR_COLUMN] != "Unspecified"]
    factors = factors[factors[FACTOR_COLUMN] != ""]

    return factors


def get_top_factors(data):
    """Return the ten most common recorded contributing factors."""
    return data[FACTOR_COLUMN].value_counts().head(10).index


def calculate_rates(data, column, categories):
    """Calculate crash counts, injury percentages, and test counts."""
    crash_counts = data.groupby(column).size()
    injury_counts = data.groupby(column)["injury_crash"].sum()

    results = []
    table = []

    for category in categories:
        if category in crash_counts.index:
            crashes = crash_counts[category]
            injuries = injury_counts[category]
            percentage = injuries / crashes * 100

            results.append({
                column: category,
                "crashes": crashes,
                "injury_crashes": injuries,
                "injury_percent": percentage
            })

            table.append([crashes - injuries, injuries])

    return pd.DataFrame(results), table
