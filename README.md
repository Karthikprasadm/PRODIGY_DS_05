# US Accidents Data Analysis

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Data Dictionary](#data-dictionary)
- [Analysis Performed](#analysis-performed)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Output](#output)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Project Overview
This project provides an exploratory data analysis (EDA) of US traffic accidents using a real-world dataset. The goal is to uncover patterns and insights related to accident timing, road and weather conditions, collision types, and junction types. The analysis is performed using Python, leveraging pandas for data manipulation and seaborn/matplotlib for visualization.

## Features
- Loads and inspects a comprehensive US accidents dataset
- Handles missing values and data type conversions
- Extracts and analyzes accident hour from timestamps
- Visualizes accident distributions by:
  - Hour of the day
  - Road surface conditions
  - Weather conditions
  - Type of collision
  - Types of junction
- Provides summary statistics and dataset info

## Dataset
- **File:** `US_Accidents_Dec21_updated.csv`
- **Rows:** 12,316
- **Columns:** 32
- **Description:** Contains detailed records of US traffic accidents, including time, location, driver and vehicle information, road and weather conditions, and accident outcomes.

## Data Dictionary (Selected Columns)
| Column                        | Description                                 |
|-------------------------------|---------------------------------------------|
| Time                          | Time of accident (string)                   |
| Day_of_week                   | Day of the week                             |
| Age_band_of_driver            | Age group of the driver                     |
| Sex_of_driver                 | Gender of the driver                        |
| Educational_level             | Education level of the driver               |
| Type_of_vehicle               | Type of vehicle involved                    |
| Road_surface_conditions       | Road surface condition at accident time     |
| Weather_conditions            | Weather at accident time                    |
| Type_of_collision             | Type of collision                           |
| Types_of_Junction             | Type of junction where accident occurred    |
| Number_of_vehicles_involved   | Number of vehicles involved                 |
| Number_of_casualties          | Number of casualties                        |
| Cause_of_accident             | Main cause of the accident                  |
| Accident_severity             | Severity of the accident                    |

*For a full list, see the CSV file header.*

## Analysis Performed
The script (`US_Accidents_Analysis.py`) performs the following steps:
1. **Data Loading & Inspection**
   - Reads the CSV file into a pandas DataFrame
   - Displays the first 10 rows and column names
   - Prints the number of rows and columns
   - Shows data types and missing value counts
   - Provides summary statistics for numerical columns
2. **Feature Engineering**
   - Extracts the hour from the `Time` column
3. **Visualization**
   - Distribution of accidents by hour (two color palettes)
   - Distribution by road surface conditions
   - Distribution by weather conditions
   - Distribution by type of collision
   - Distribution by types of junction

## Requirements
- Python 3.7+
- pandas
- seaborn
- matplotlib

## Installation
Install the required packages using pip:
```bash
pip install pandas seaborn matplotlib
```

## Usage
1. Place `US_Accidents_Dec21_updated.csv` and `US_Accidents_Analysis.py` in the same directory.
2. Run the analysis script:
   ```bash
   python US_Accidents_Analysis.py
   ```
3. The script will print dataset information and display several plots (ensure you have a GUI environment to view the plots).

## Output
- **Console Output:**
  - Dataset info (number of rows/columns, data types)
  - Summary statistics
  - Missing value analysis
- **Visualizations:**
  - Pop-up windows with various accident distribution plots

## Troubleshooting
- **Plots not displaying:**
  - Ensure you are running the script in a GUI-enabled environment.
  - To save plots as images, replace `plt.show()` with `plt.savefig('plot_name.png')` in the script.
- **Warnings from seaborn:**
  - The script may show warnings about future changes in seaborn; these do not affect current results.
- **File not found error:**
  - Make sure the CSV file is in the same directory as the script.

## Contributing
Contributions are welcome! To contribute:
1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

## License
This project is for educational and analytical purposes only.

## Contact
For questions or suggestions, please contact the project maintainer. 