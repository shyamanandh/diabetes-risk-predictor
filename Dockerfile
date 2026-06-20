FROM python:3.10-slim

WORKDIR /app

COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "\
import shap.explainers._tree as t; p = t.__file__; \
content = open(p).read(); \
content = content.replace(\
    'float(learner_model_param[\"base_score\"])', \
    'float(str(learner_model_param[\"base_score\"]).strip(\"[]\"))'\
); \
open(p, 'w').write(content); \
print('SHAP patch applied')"

COPY api/ ./api/
COPY models/ ./models/
COPY frontend/ ./frontend/

ENV PYTHONPATH=/app/api

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
