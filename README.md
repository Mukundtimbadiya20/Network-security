# Network Security Project

This project provides a FastAPI service for phishing-data predictions and a
MongoDB-backed model-training pipeline.

## Set up on Windows

From the project directory, create an isolated environment and install the
dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The scikit-learn version is pinned to match the bundled `final_model/model.pkl`.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Use the
`/predict` endpoint to upload a CSV file with the same feature columns as
`prediction/test.csv`; the bundled model returns predictions without requiring
MongoDB.

## Deploy with Docker Compose on EC2

Install Docker Engine and the Docker Compose plugin on the EC2 instance, then
copy or clone the project there. In the project directory, create a `.env` file
if you need training or DagsHub model tracking:

```dotenv
DATABASE_URI=<your MongoDB connection URI>
DAGSHUB_USER_TOKEN=<your DagsHub user token>
# APP_PORT=8000
```

Keep `.env` private; it is excluded from the Docker build context. Build and
start the API:

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f app
```

Open `http://<EC2-public-IP>:8000`. Allow inbound TCP port 8000 in the EC2
security group only from trusted client IPs. The app uses plain HTTP and has
no built-in authentication; use a secured reverse proxy/HTTPS setup before
exposing it publicly. Stop it with `docker compose down`.

## Run model training

Training requires a reachable MongoDB instance and its connection URI in a
root `.env` file:

```dotenv
DATABASE_URI=<your MongoDB connection URI>
```

Upload the bundled dataset to the configured MongoDB collection once by
running:

```powershell
.\.venv\Scripts\python.exe push_data.py
```

Then start the API and call `/train` in the docs. Model tracking also requires
the configured DagsHub authentication. The training pipeline reads from the
`NetworkSecurityDB.PhishingDataCollection` collection.