---
title: PalmDSS - Multi-Modal Satellite Palm Detection & Cloud-MAE
emoji: 🌴
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# PalmDSS: Multi-Modal Satellite Oil Palm Plantation Detection & Cloud-MAE

An interactive Web GIS Decision Support System combining Sentinel-1 SAR and Sentinel-2 Multi-Spectral satellite imagery with Vision Transformers (CrossBandViT) and Radar-Guided Cloud Masked Autoencoders (Cloud-MAE).

## Features
- **Bento Grid Dashboard**: Real-time geospatial telemetry and multi-layer satellite visualization.
- **Deck.GL & MapLibre GL**: GPU-accelerated raster processing and interactive plantation canopy mapping.
- **Cloud-MAE Interactive Split**: Before & after cloud removal and spectral band reconstruction.
- **REST APIs**: Full suite of endpoints for inference, zone analytics, and health indices.

## System Architecture
- **AI Core**: `gis-kmutnb-core` (Vision Transformer & Cloud-MAE)
- **Backend**: FastAPI + Uvicorn + Gradio 5
- **Frontend**: MapLibre GL + Deck.GL + Bento Grid UI
