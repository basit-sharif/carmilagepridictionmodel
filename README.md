# Car MPG Predictor

A linear regression model (scikit-learn) trained on the **Auto MPG** dataset (398 rows).
It predicts a car's fuel efficiency (mpg).

| File | Purpose |
|---|---|
| `linear_regression_mpg.ipynb` | EDA, preprocessing, training, evaluation; saves the model |
| `data/auto_mpg.csv` | Dataset (398 rows) |
| `model/model.joblib` | Trained pipeline (preprocessing + LinearRegression) |
| `model/metadata.json` | Feature list, metrics, sklearn version |
| `app.py` | FastAPI app that loads the model and serves predictions |
| `requirements.txt` | Runtime dependencies (installed by Render) |

**Preprocessing:** drop the `name` identifier, impute missing `horsepower` with the median,
standardize numeric features, one-hot encode `origin`. Everything runs inside a scikit-learn
`Pipeline`, so the API applies the same steps automatically.

**Results (test set):** R² 0.845, MAE 2.29 mpg, RMSE 2.89 mpg. 5-fold CV R²: 0.814.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-notebook.txt

jupyter notebook linear_regression_mpg.ipynb   # (optional) retrain; rewrites model/
uvicorn app:app --reload                       # http://localhost:8000/docs
```

## Deploy on Render (free plan)

1. Push this folder to GitHub.
2. On [render.com](https://render.com): **New → Web Service**, then pick the repo. Use these settings:
   - Language: **Python 3**, Branch: `main`, Root Directory: *(empty)*
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Instance type: **Free**
   - Environment variables: `PYTHON_VERSION` = `3.12.8`, `ALLOWED_ORIGINS` = `https://your-app.vercel.app` (or `*`)
   - Advanced → Health Check Path: `/health`
3. Render may ask for a card to verify your account. It places a temporary $1 hold and doesn't charge you.
4. Your API URL is `https://<your-service>.onrender.com`. Interactive docs are at `/docs`.

> The free plan sleeps after inactivity, so the first request may take about 30–60 s.
> Show a loading state in the frontend.

## API

`POST /predict`

```json
{"cylinders": 4, "displacement": 120, "horsepower": 95, "weight": 2400,
 "acceleration": 15.5, "model_year": 80, "origin": "japan"}
```
→ `{"predicted_mpg": 31.36}`

`origin` must be one of `usa`, `europe` or `japan`. Invalid input returns HTTP 422 with details.
`GET /health` → `{"status":"ok"}`. `GET /` → model info and metrics.

### Calling it from the Vercel frontend

```js
const res = await fetch(`${process.env.NEXT_PUBLIC_MODEL_API_URL}/predict`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    cylinders: 4, displacement: 120, horsepower: 95, weight: 2400,
    acceleration: 15.5, model_year: 80, origin: "japan",
  }),
});
const { predicted_mpg } = await res.json();
```

Set `NEXT_PUBLIC_MODEL_API_URL=https://<your-service>.onrender.com` in Vercel's environment variables,
and set `ALLOWED_ORIGINS` on Render to your Vercel domain.

## Important

If you retrain the model with a different scikit-learn version, update the `scikit-learn==`
pin in `requirements.txt` to match. Otherwise the model file may not load on Render.
