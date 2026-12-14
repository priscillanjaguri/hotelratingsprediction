# Dilli ka Zaika

Predict restaurant ratings in Delhi NCR with Streamlit. The web image includes
two fitted scikit-learn pipelines and checks both predictions during the build.

## Public demo

[Deploy on Render](https://render.com/deploy?repo=https://github.com/priscillanjaguri/hotelratingsprediction)
using the included free web service Blueprint. Connect GitHub and approve the
service. Open the assigned URL when the build completes. Render checks
`/_stcore/health`. The first visit after 15 idle minutes can take about a minute.

## Run locally with Docker Compose

Run `docker compose up --build web` and open http://localhost:8501.
Stop with Ctrl+C and run `docker compose down`.

## Optional local tools

These commands mount the project folder. The original CSV and notebooks stay
local. Supply your own zomato.csv before training. Back up the three joblib
files first because training replaces them.

- `docker compose run --rm train` retrains both pipelines. Rebuild web afterwards.
- `docker compose up mlflow` serves http://localhost:5000.
- `docker compose up notebook` starts JupyterLab on localhost port 8888.
  Use the token printed in the terminal.

The tools share mlflow.db in the project folder. Existing Windows runs may
reference Windows-only artifact paths. The public app does not need MLflow.
