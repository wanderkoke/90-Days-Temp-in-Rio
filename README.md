# 90-Days-Temp-in-Rio
# Rio de Janeiro 90-Day Weather Exporter ☀️🌧️

A simple, fast Python script that automatically retrieves historical weather data for Rio de Janeiro, Brazil, over the past 90 days. 

Utilizing the free and open-source [Open-Meteo API](https://open-meteo.com/), this tool extracts daily minimum temperatures, maximum temperatures, and total precipitation, structuring the results and exporting them directly into a clean `.csv` file for data analysis, plotting, or spreadsheet management.

## 🚀 Features
* **Automated Timeframe:** Dynamically calculates the date range to always fetch exactly the last 90 days of data from the day the script is run.
* **No API Key Required:** Works out-of-the-box using Open-Meteo's public archive endpoint.
* **Data Ready for Analysis:** Outputs a formatted CSV (`temperatura_rio_90dias_oficial.csv`) powered by `pandas`.

## 🛠️ Built With
* [Python](https://www.python.org/)
* [Requests](https://pypi.org/project/requests/) - For handling API calls.
* [Pandas](https://pandas.pydata.org/) - For data manipulation and CSV export.
