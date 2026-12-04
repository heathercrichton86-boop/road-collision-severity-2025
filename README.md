# CarApp – Road Collision Analysis 2025

CarApp is a Streamlit application I developed for my Advanced Data Science project at UWS. It uses the Department for Transport's 2025 road collision data to look at the conditions surrounding road accidents and how serious they were.

The application also includes a Decision Tree model to classify collisions as either Slight or Serious/Fatal.

## What the app does

- **Overview:** Shows the total number of collisions and the breakdown of slight, serious and fatal accidents.
- **Collision Analysis:** Charts showing road conditions, weather, lighting, speed limits and other factors.
- **Data Preprocessing:** Checks the dataset for missing values and duplicate records.
- **Decision Tree:** Shows the model's results, accuracy and confusion matrix.

The app also changes the numerical codes in the original dataset into descriptions that are easier to understand.

## Dataset

The data comes from the [Department for Transport Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).

The 2025 dataset contains 101,525 collision records and 44 columns.

The CSV file is not included in the GitHub repository, so it needs to be downloaded separately or taken from the coursework submission folder.

## How to run CarApp

Python 3.10 or newer is required.

1. Download the application files and keep them in the same folder.
2. Open a terminal in that folder.
3. Install the required libraries:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   python -m streamlit run CarApp.py
   ```

5. Open the local address shown in the terminal, normally `http://localhost:8501`.
6. Upload the 2025 collision CSV using the sidebar.

## Running in Google Colab

I also used Google Colab to run the application during development.

First, upload `CarApp.py` and the CSV file to Colab, then install the libraries:

```python
!pip install streamlit pandas numpy matplotlib plotly scikit-learn
```

Start Streamlit:

```python
import subprocess
import sys

process = subprocess.Popen([
    sys.executable, "-m", "streamlit", "run",
    "/content/CarApp.py",
    "--server.address=127.0.0.1",
    "--server.port=8501",
    "--server.headless=true"
])
```

A temporary Cloudflare link can be created to open the app in a browser:

```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
!chmod +x /content/cloudflared
!/content/cloudflared tunnel --url http://127.0.0.1:8501
```

The link only works while the Colab session and tunnel are running.

## Machine Learning

I used a Decision Tree to see whether road and environmental conditions could help classify collision severity.

The model uses six variables: speed limit, road type, lighting, weather, road surface and urban or rural location.

The dataset was split into 80% for training and 20% for testing. One-Hot Encoding was used to convert categorical information into a format the model could process.

The Decision Tree achieved **58.12% accuracy**, but only correctly identified around half of the serious or fatal collisions.

I also tested a Random Forest in the Google Colab notebook. This achieved **58.79% accuracy**, which was only a small improvement.

These models are intended to explore patterns in recorded collisions rather than make reliable predictions about individual accidents.

## Project Files

The full coursework submission includes:

- Word report
- Google Colab notebook
- 2025 collision dataset
- Streamlit application files

The application folder contains the files needed to run CarApp separately from the notebook.
