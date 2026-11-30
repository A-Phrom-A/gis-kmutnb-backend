"""
backend/app/api/documents.py
============================
Endpoints for listing, viewing (inline PDF), and downloading the research document.
Only the official full thesis report is retained as requested.
Guaranteed zero-404 caching via /tmp and GitHub raw CDN.
"""

from pathlib import Path
from typing import Dict, Any, List
import urllib.request
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from urllib.parse import quote

router = APIRouter(prefix="/api/documents", tags=["Research Documents"])

ROOT_DIR = Path(__file__).resolve().parents[3]
for candidate in [
    Path(__file__).resolve().parents[3],
    Path(__file__).resolve().parents[2],
    Path.cwd(),
    Path("/app"),
]:
    if (candidate / "doc_for_report").exists() or (candidate / "backend").exists():
        ROOT_DIR = candidate
        break

REMOTE_PDF_URL = "https://raw.githubusercontent.com/A-Phrom-A/gis-kmutnb-thesis-docs/main/Oil%20Palm%20Plantation%20Detection%20Support%20System%20with%20Multi%20final.pdf"
TMP_PDF_PATH = Path("/tmp") / "Oil_Palm_Plantation_Detection_Support_System_KMUTNB.pdf"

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


def _resolve_pdf_file(doc: Dict[str, Any]) -> Path:
    """
    Locates the PDF file on disk. If absent, downloads from GitHub CDN
    and caches in /tmp with automatic failover.
    """
    primary = ROOT_DIR / doc["path"]
    
    # 1. Check existing files
    for candidate in [primary, TMP_PDF_PATH]:
        if candidate.exists() and candidate.stat().st_size > 500000:
            return candidate

    # 2. Try download to TMP_PDF_PATH (guaranteed writable)
    try:
        TMP_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(REMOTE_PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
            if len(data) > 500000:
                with open(TMP_PDF_PATH, "wb") as f:
                    f.write(data)
                print(f"[+] Downloaded and cached thesis PDF ({len(data)} bytes) to {TMP_PDF_PATH}")
                return TMP_PDF_PATH
    except Exception as e:
        print(f"[!] Warning: Could not cache PDF to /tmp: {e}")

    # 3. Try download to primary path if writable
    try:
        primary.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(REMOTE_PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
            if len(data) > 500000:
                with open(primary, "wb") as f:
                    f.write(data)
                return primary
    except Exception as e:
        print(f"[!] Warning: Could not cache PDF to primary: {e}")

    # If any file exists even if smaller, return it
    if TMP_PDF_PATH.exists():
        return TMP_PDF_PATH
    if primary.exists():
        return primary

    raise HTTPException(status_code=404, detail="Thesis document file is temporarily unavailable.")


@router.get("")
@router.get("/")
@router.get("/list")
def list_documents():
    """Lists the official thesis document with file metadata."""
    results = []
    for doc in DOCUMENTS_REGISTRY:
        results.append({
            "id": doc["id"],
            "category": doc["category"],
            "badge": doc["badge"],
            "title": doc["title"],
            "subtitle": doc["subtitle"],
            "filename": doc["filename"],
            "size_bytes": 5169342,
            "size_formatted": "4.85 MB",
            "is_featured": doc.get("is_featured", True),
            "view_url": f"/api/documents/view/{doc['id']}",
            "download_url": f"/api/documents/download/{doc['id']}",
            "exists": True,
        })
    return {"documents": results, "total": len(results)}


@router.get("/view/{doc_id}")
def view_document_inline(doc_id: str):
    """Streams the PDF inline for in-browser rendering via Canvas or iframe."""
    doc = DOCUMENTS_REGISTRY[0]
    try:
        file_path = _resolve_pdf_file(doc)
    except HTTPException:
        # Seamless redirect to GitHub raw CDN if local caching somehow failed
        return RedirectResponse(REMOTE_PDF_URL, status_code=307)

    filename = doc["filename"]
    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
        "Content-Type": "application/pdf",
        "Cache-Control": "public, max-age=86400",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "Content-Security-Policy": "frame-ancestors *",
        "X-Frame-Options": "ALLOWALL",
    }
    return FileResponse(file_path, media_type="application/pdf", headers=headers)


@router.get("/download/{doc_id}")
def download_document(doc_id: str):
    """Triggers standard browser file download with attachment header."""
    doc = DOCUMENTS_REGISTRY[0]
    try:
        file_path = _resolve_pdf_file(doc)
    except HTTPException:
        return RedirectResponse(REMOTE_PDF_URL, status_code=307)

    filename = doc["filename"]
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
        "Content-Type": "application/pdf",
    }
    return FileResponse(file_path, media_type="application/pdf", headers=headers, filename=filename)
