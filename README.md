# ML Model Inference with FastAPI — Iris Classification

This is a complete, working solution for the class assignment. It trains a Logistic Regression model
on the classic Iris dataset, saves the model, and exposes inference endpoints using FastAPI.

## Project Structure
```
ml_fastapi_iris/
├── main.py
├── model.pkl
├── model_meta.json
├── requirements.txt
└── README.md
```

## How to Run (Local)
1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the API**
   ```bash
   uvicorn main:app --reload
   ```

4. **Open docs and test**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

## Endpoints
- `GET /` — Health check
- `POST /predict` — Single prediction
- `POST /batch-predict` — Batch prediction (bonus)
- `GET /model-info` — Model metadata

## Request/Response Examples

### Single Prediction
**Request (POST /predict)**
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```
**Response**
```json
{
  "prediction": "setosa",
  "confidence": 0.98,
  "raw_probabilities": [0.98, 0.01, 0.01]
}
```

### Batch Prediction
**Request (POST /batch-predict)**
```json
{
  "items": [
    {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    },
    {
      "sepal_length": 6.7,
      "sepal_width": 3.1,
      "petal_length": 4.7,
      "petal_width": 1.5
    }
  ]
}
```

## Notes
- Model: LogisticRegression with StandardScaler (multinomial), test accuracy is around 0.933.
- Features: sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)
- Labels: setosa, versicolor, virginica

## Troubleshooting
- If `uvicorn` fails to start, ensure the virtual environment is activated and all packages are installed.
- If you edit feature names/fields, keep `main.py` and the request body in sync.