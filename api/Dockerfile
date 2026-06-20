FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "\
import re, shap.explainers._tree as t; p = t.__file__; \
content = open(p).read(); \
content = content.replace(\
    'float(learner_model_param[\"base_score\"])', \
    'float(str(learner_model_param[\"base_score\"]).strip(\"[]\"))'\
); \
open(p, 'w').write(content); \
print('SHAP patch applied')"

COPY main.py schemas.py model_utils.py ./
COPY xgb_model.pkl scaler.pkl kmeans_model.pkl cluster_risk_map.pkl ./

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
