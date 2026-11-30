"""
app.py
======
Hugging Face Spaces Entry Point.
Integrates PalmDSS Bento Grid UI, FastAPI REST backend, and Gradio SDK.
"""

import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Optional ZeroGPU compatibility import
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from fastapi.staticfiles import StaticFiles
from backend.app.main import app as fastapi_app

FRONTEND_DIR = ROOT_DIR / "frontend"

custom_css = """
footer {visibility: hidden !important;}
.gradio-container {max-width: 100% !important; padding: 0 !important;}
#webapp-frame {width: 100%; height: 92vh; border: none; border-radius: 8px;}
"""

with gr.Blocks(title="PalmDSS - KMUTNB", css=custom_css, theme=gr.themes.Base()) as demo:
    with gr.Row():
        gr.Markdown(
            """
            ### 🌴 PalmDSS: Multi-Modal Satellite Oil Palm Plantation Detection & Cloud-MAE
            **KMUTNB Computer Science & GeoAI Research** | Sentinel-1 SAR + Sentinel-2 Optical Fusion
            """
        )
    with gr.Row():
        gr.HTML('<iframe id="webapp-frame" src="/index.html"></iframe>')

# Mount static frontend for direct access
if FRONTEND_DIR.exists():
    fastapi_app.mount("/static_ui", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static_ui")

# Mount Gradio onto the existing FastAPI application
app = gr.mount_gradio_app(fastapi_app, demo, path="/demo")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
