# nyc-traffic-crash-analysis

Analyzing NYC motor vehicle collision data using Python, Pandas, Matplotlib, Seaborn, and SciPy to explore injury patterns across time, location, and contributing factors.

## Files

- data_processing.py: Loads the dataset, removes invalid injury counts, finds the hour of each crash, filters contributing factors, and calculates injury percentages.
- eda.py: Runs the full analysis. It prints summaries and chi-square results and saves the three graphs below.
- test_eda.py: Tests the functions in data_processing.py and eda.py using small DataFrames and known statistical results.
- Motor_Vehicle_Collisions_-_Crashes_20261118.csv: The dataset (about 600 MB, stored with Git LFS).
- injuries_by_hour.png, injuries_by_borough.png, injuries_by_factor.png: Graphs created by eda.py.
- eda.pdf: My Part 2 EDA report.

## Setup

1. Install Python 3.12 and Git LFS.
2. Clone the repository and download the dataset:

       git lfs install
       git clone https://github.com/arnavpshah/nyc-traffic-crash-analysis.git
       cd nyc-traffic-crash-analysis
       git lfs pull

3. Install the libraries:

       python -m pip install pandas matplotlib seaborn scipy

If `git lfs pull` fails, or the CSV in the folder is only a few lines long, download the data from NYC Open Data instead:
https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95

Choose Export, then CSV. Rename the file to `Motor_Vehicle_Collisions_-_Crashes_20261118.csv` and place it in the project folder. Note: NYC Open Data updates this dataset often, so a new download will have more rows than my November 18, 2026 version. The numbers will differ a little from my report.

## Run

Run all commands from the project folder. The dataset is large, so the analysis needs a few GB of free memory.

Run the analysis and create the three graphs:

    python eda.py

Run the tests:

    python test_eda.py