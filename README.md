# gis-kmutnb-backend

FastAPI REST API Service for Satellite Palm Detection and Cloud-MAE.
Compatible with Local Docker, Hugging Face Spaces (Port 7860), and Cloudflare Tunnel.

## Local Run
`ash
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8080 --reload
`

## Docker / Hugging Face Spaces Run
`ash
docker build -t gis-backend .
docker run -p 7860:7860 gis-backend
`
