"""
backend/app/api/documents.py
============================
Endpoints for listing, viewing (inline PDF), and downloading the research document.
Only the official full thesis report is retained as requested.
"""

from pathlib import Path
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from urllib.parse import quote

router = APIRouter(prefix="/api/documents", tags=["Research Documents"])

ROOT_DIR = Path(__file__).resolve().parents[3]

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


def _get_doc_or_404(doc_id: str) -> Dict[str, Any]:
    for doc in DOCUMENTS_REGISTRY:
        if doc["id"] == doc_id or doc_id in ("default", "main", "thesis"):
            file_path = ROOT_DIR / doc["path"]
            if not file_path.exists():
                raise HTTPException(status_code=404, detail=f"Document file '{doc['id']}' not found on server disk.")
            return doc
    # Fallback to the primary thesis
    if DOCUMENTS_REGISTRY:
        return DOCUMENTS_REGISTRY[0]
    raise HTTPException(status_code=404, detail="No document registered.")


@router.get("/list")
def list_documents():
    """Lists the official thesis document with file metadata."""
    results = []
    for doc in DOCUMENTS_REGISTRY:
        file_path = ROOT_DIR / doc["path"]
        exists = file_path.exists()
        size_bytes = file_path.stat().st_size if exists else 0
        if size_bytes >= 1024 * 1024:
            size_formatted = f"{size_bytes / (1024 * 1024):.2f} MB"
        else:
            size_formatted = f"{size_bytes / 1024:.1f} KB"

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
            "exists": exists,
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
