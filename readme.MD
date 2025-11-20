Create a virtualenv and install:

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt


Set environment variables:

export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"   # or another model you have access to
# optionally:
export OPENAI_BASE_URL="https://api.openai.com/v1"


Run locally:

uvicorn app:app --reload --port 8000


Example request:

curl -X POST "http://localhost:8000/run-tests" -H "Content-Type: application/json" -d '{
  "swagger_url":"https://petstore3.swagger.io/api/v3/openapi.json",
  "api_base_url":"https://petstore3.swagger.io/api/v3",
  "run_negative_cases": true,
  "concurrency": 5
}'


Results will be returned as JSON and saved to ./results/results_<ts>.json.