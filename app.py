"""
app.py
======
Hugging Face Spaces Entry Point (Gradio SDK).
Integrates the PalmDSS Bento Grid UI and FastAPI REST backend
seamlessly into a 100% Free Hugging Face Space.
"""

import sys
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gradio as gr
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse

# Import existing FastAPI application
from backend.app.main import app as fastapi_app

FRONTEND_DIR = ROOT_DIR / "frontend"

custom_css = """
footer {visibility: hidden !important;}
.gradio-container {max-width: 100% !important; padding: 0 !important;}
#webapp-frame {width: 100%; height: 92vh; border: none; border-radius: 8px;}
"""

with gr.Blocks(title="PalmDSS - KMUTNB", css=custom_css, theme=gr.themes.Default()) as demo:
    with gr.Row():
        gr.Markdown(
            """
            ### 🌴 PalmDSS: Multi-Modal Satellite Oil Palm Plantation Detection & Cloud-MAE
            **KMUTNB Computer Science & GeoAI Research** | Sentinel-1 SAR + Sentinel-2 Optical Fusion
            """
        )
    with gr.Row():
        gr.HTML(
            f'<iframe id="webapp-frame" src="/webapp/index.html"></iframe>'
        )

# Mount our custom frontend directory onto the Gradio underlying FastAPI app
if FRONTEND_DIR.exists():
    demo.app.mount("/webapp", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="webapp")

# Mount static folders for relative links inside frontend
if (FRONTEND_DIR / "css").exists():
    demo.app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    demo.app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")

# Mount backend API routers into demo.app
for router in [
    fastapi_app.router
]:
    demo.app.include_router(router)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
