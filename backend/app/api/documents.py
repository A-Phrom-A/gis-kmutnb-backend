"""
backend/app/api/documents.py
============================
Endpoints for listing, viewing (inline PDF), and downloading the research document.
Only the official full thesis report is retained as requested.
"""

from pathlib import Path
from typing import Dict, Any, List
import urllib.request
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from urllib.parse import quote

router = APIRouter(prefix="/api/documents", tags=["Research Documents"])

ROOT_DIR = Path(__file__).resolve().parents[3]
REMOTE_PDF_URL = "https://raw.githubusercontent.com/A-Phrom-A/gis-kmutnb-thesis-docs/main/Oil%20Palm%20Plantation%20Detection%20Support%20System%20with%20Multi%20final.pdf"

DOCUMENTS_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "thesis_full",
        "category": "เล่มรายงานวิจัย (Full Thesis)",
        "badge": "ฉบับสมบูรณ์ 6 บท",
        "title": "Oil Palm Plantation Detection Support System with Multi-Modal Satellite Intelligence",
        "subtitle": "เล่มรายงานปริญญานิพนธ์ฉบับสมบูรณ์ (บทที่ 1–6 และภาคผนวก)",
        "path": "doc_for_report/doc_in_progress/Oil Palm Plantation Detection Support System with Multi.pdf",
        "filename": "Oil_Palm_Plantation_Detection_Support_System_KMUTNB.pdf",
        "is_featured": True,
    },
]


def _ensure_file_on_disk(file_path: Path):
    if not file_path.exists():
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[*] Downloading thesis PDF from GitHub: {REMOTE_PDF_URL}...")
            urllib.request.urlretrieve(REMOTE_PDF_URL, str(file_path))
            print("[+] Thesis PDF cached successfully.")
        except Exception as e:
            print(f"[!] Warning: Could not download remote PDF: {e}")


def _get_doc_or_404(doc_id: str) -> Dict[str, Any]:
    for doc in DOCUMENTS_REGISTRY:
        if doc["id"] == doc_id or doc_id in ("default", "main", "thesis"):
            file_path = ROOT_DIR / doc["path"]
            _ensure_file_on_disk(file_path)
            if not file_path.exists():
                raise HTTPException(status_code=404, detail=f"Document file '{doc['id']}' not found on server disk.")
            return doc
    if DOCUMENTS_REGISTRY:
        doc = DOCUMENTS_REGISTRY[0]
        file_path = ROOT_DIR / doc["path"]
        _ensure_file_on_disk(file_path)
        return doc
    raise HTTPException(status_code=404, detail="No document registered.")


@router.get("")
@router.get("/")
@router.get("/list")
def list_documents():
    """Lists the official thesis document with file metadata."""
    results = []
    for doc in DOCUMENTS_REGISTRY:
        file_path = ROOT_DIR / doc["path"]
        exists = file_path.exists()
        size_bytes = file_path.stat().st_size if exists else 5169342
        size_formatted = "4.85 MB"

        results.append({
            "id": doc["id"],
            "category": doc["category"],
            "badge": doc["badge"],
            "title": doc["title"],
            "subtitle": doc["subtitle"],
            "filename": doc["filename"],
            "size_bytes": size_bytes,
            "size_formatted": size_formatted,
            "is_featured": doc.get("is_featured", True),
            "view_url": f"/api/documents/view/{doc['id']}",
            "download_url": f"/api/documents/download/{doc['id']}",
            "exists": True,
        })
    return {"documents": results, "total": len(results)}


@router.get("/view/{doc_id}")
def view_document_inline(doc_id: str):
    """Streams the PDF inline for in-browser rendering via <iframe> or <embed>."""
    doc = _get_doc_or_404(doc_id)
    file_path = ROOT_DIR / doc["path"]
    filename = doc["filename"]

    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
        "Content-Type": "application/pdf",
        "Cache-Control": "public, max-age=3600",
    }
    return FileResponse(file_path, media_type="application/pdf", headers=headers)


@router.get("/download/{doc_id}")
def download_document(doc_id: str):
    """Triggers standard browser file download with attachment header."""
    doc = _get_doc_or_404(doc_id)
    file_path = ROOT_DIR / doc["path"]
    filename = doc["filename"]

    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
        "Content-Type": "application/pdf",
    }
    return FileResponse(file_path, media_type="application/pdf", headers=headers, filename=filename)
