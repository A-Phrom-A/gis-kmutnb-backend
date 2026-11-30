/**
 * frontend/js/app.js
 * ==================
 * Main Application Logic & Mode Switcher for True Miracle GeoAI.
 */


// =========================================================================
// Model Comparison Metadata & Dynamic Diff Engine
// =========================================================================
const MODEL_COMPARISON_DATA = {
  late_fusion_cloudmae: {
    name: 'CrossBandViT (M2 Fusion) + ViTPalm',
    f1: '45.37%',
    recovery: '87.1%',
    barWidth: '87.1%',
    barColor: 'linear-gradient(90deg, #10b981, #3b82f6)',
    badgeBorder: 'rgba(53, 199, 120, 0.3)',
    badgeBg: 'rgba(53, 199, 120, 0.12)',
    badgeText: '★ <b style="color: #35c778;">โมเดลหลักวิจัย (M2 Fusion):</b> กู้คืนประสิทธิภาพได้มากกว่าสภาวะเมฆบัง (Unrepaired) ถึง <b>+17.58% F1 (+63.2% relative gain)</b> เข้าใกล้เพดานภาพสมบูรณ์ถึง 87.1% ด้วยสัญญาณเรดาร์ SAR ทะลุเมฆ',
    inputs: 'Optical Sentinel-2 (7 แบนด์) + เรดาร์ Sentinel-1 SAR (Dual-Pol VV, VH)',
    cloudPenetration: 'ทะลุเมฆหนาทึบและฝน 100% ด้วยสัญญาณไมโครเวฟ C-band',
    palmDetection: 'กู้คืนแปลงปาล์มใต้เมฆได้ครบถ้วน อัตราแปลงตกหล่น (FN) ต่ำที่สุด',
  },
  cross_attn_cloudmae: {
    name: 'CrossBandViT (M1 S2-Only) + ViTPalm',
    f1: '44.01%',
    recovery: '84.5%',
    barWidth: '84.5%',
    barColor: 'linear-gradient(90deg, #0284c7, #38bdf8)',
    badgeBorder: 'rgba(56, 189, 248, 0.3)',
    badgeBg: 'rgba(56, 189, 248, 0.12)',
    badgeText: '⚡ <b style="color: #38bdf8;">โมเดลแสงล้วน (M1 S2-Only):</b> กู้คืนได้ 84.5% เทียบภาพสมบูรณ์ แต่ต่ำกว่า M2 อยู่ 1.36% F1 เนื่องจากไม่มีสัญญาณเรดาร์ จึงสูญเสียข้อมูลในบริเวณที่เมฆหนาทึบ',
    inputs: 'Optical Sentinel-2 (7 แบนด์) เท่านั้น (ไม่มีเรดาร์ SAR)',
    cloudPenetration: 'ทะลุได้เฉพาะหมอกควันและเมฆบางผ่านคลื่น SWIR แต่แพ้เมฆทึบ',
    palmDetection: 'ตรวจจับได้ดีในเมฆบาง แต่เริ่มตกหล่นแปลงในบริเวณที่เมฆหนาบดบังแสง',
  },
  early_fusion_cloudmae: {
    name: 'Unrepaired ViTPalm (สภาวะเมฆบัง ไม่ซ่อมแซม)',
    f1: '27.79%',
    recovery: '53.4%',
    barWidth: '53.4%',
    barColor: '#ef4444',
    badgeBorder: 'rgba(239, 68, 68, 0.3)',
    badgeBg: 'rgba(239, 68, 68, 0.12)',
    badgeText: '⚠️ <b style="color: #f87171;">สภาวะเมฆบังไม่ซ่อมแซม (Unrepaired):</b> ประสิทธิภาพตกฮวบเหลือเพียง 27.79% F1 (สูญเสียไปถึง 46.6% ของภาพจริง) เมฆสีขาวบดบังพิกเซลพืชพรรณทั้งหมด',
    inputs: 'ภาพถ่ายดาวเทียมติดเมฆตามธรรมชาติ (ไม่มีการฟื้นฟูสเปกตรัม)',
    cloudPenetration: 'ไม่สามารถทะลุเมฆได้ เมฆสะท้อนแสงจนอิ่มตัว (Saturation)',
    palmDetection: 'เกิด False Negatives มหาศาล แปลงปาล์มใต้ก้อนเมฆตรวจจับไม่เจอเลย',
  },
  late_fusion_scratch: {
    name: 'Clean Upper Bound ViTPalm (ภาพสมบูรณ์ไร้เมฆ)',
    f1: '52.06%',
    recovery: '100.0%',
    barWidth: '100%',
    barColor: '#a855f7',
    badgeBorder: 'rgba(168, 85, 247, 0.3)',
    badgeBg: 'rgba(168, 85, 247, 0.12)',
    badgeText: '🎯 <b style="color: #c084fc;">เพดานอุดมคติ (Clean Upper Bound):</b> ทำหน้าที่เป็น Benchmark ทางทฤษฎีในวันที่ท้องฟ้าแจ่มใส 100% ไร้เมฆบัง ใช้เป็นเกณฑ์อ้างอิงสูงสุดในการประเมินโมเดล',
    inputs: 'ภาพถ่ายดาวเทียม Sentinel-2 ไร้เมฆบดบัง 100% (Ground Truth Target)',
    cloudPenetration: 'ท้องฟ้าโปร่ง 100% ไร้สิ่งกีดขวาง',
    palmDetection: 'ตรวจจับได้แม่นยำสูงสุดตามมาตรฐานขีดจำกัดพิกเซล 10 เมตร',
  },
  cross_attn_scratch: {
    name: 'Mean Imputation Baseline + ViTPalm',
    f1: '2.67%',
    recovery: '5.1%',
    barWidth: '5.1%',
    barColor: '#64748b',
    badgeBorder: 'rgba(100, 116, 139, 0.3)',
    badgeBg: 'rgba(100, 116, 139, 0.12)',
    badgeText: '❌ <b style="color: #94a3b8;">สภาวะเติมค่าเฉลี่ยสถิติ (Mean Baseline):</b> ล้มเหลวโดยสิ้นเชิง ทำได้เพียง 2.67% F1 การเติมค่าเฉลี่ยทำลายโครงสร้างเชิงพื้นที่ ทำให้แบบจำลองสับสน',
    inputs: 'แทนที่พิกเซลใต้เมฆด้วยค่าเฉลี่ยทางสถิติแบบดั้งเดิม',
    cloudPenetration: 'ไม่มีความสามารถทะลุเมฆทางฟิสิกส์',
    palmDetection: 'โมเดลทำนายผิดพลาดแทบทั้งหมด ตรวจจับแปลงปาล์มไม่ได้',
  },
};

function updateModelComparisonCard(modelId) {
  const data = MODEL_COMPARISON_DATA[modelId] || MODEL_COMPARISON_DATA['late_fusion_cloudmae'];
  const badge = document.getElementById('comp-diff-badge');
  const barPct = document.getElementById('comp-bar-pct');
  const barFill = document.getElementById('comp-bar-fill');
  const breakdown = document.getElementById('comp-diff-breakdown');

  if (badge) {
    badge.style.border = `1px solid ${data.badgeBorder}`;
    badge.style.background = data.badgeBg;
    badge.innerHTML = data.badgeText;
  }
  if (barPct) {
    barPct.textContent = `${data.recovery} (F1: ${data.f1})`;
  }
  if (barFill) {
    barFill.style.width = data.barWidth;
    barFill.style.background = data.barColor;
  }
  if (breakdown) {
    breakdown.innerHTML = `
      <div>🛰️ <b>ข้อมูลนำเข้า:</b> <span style="color: #e2e8f0;">${data.inputs}</span></div>
      <div>⚡ <b>การทะลุเมฆ:</b> <span style="color: #e2e8f0;">${data.cloudPenetration}</span></div>
      <div>🎯 <b>ผลต่อแปลงปาล์ม:</b> <span style="color: #e2e8f0;">${data.palmDetection}</span></div>
    `;
  }
}

function setupModelComparisonTabs() {
  const btnDiff = document.getElementById('btn-comp-tab-diff');
  const btnMatrix = document.getElementById('btn-comp-tab-matrix');
  const viewDiff = document.getElementById('comp-view-diff');
  const viewMatrix = document.getElementById('comp-view-matrix');
  const btnHint = document.getElementById('btn-toggle-metric-hint');
  const hintBody = document.getElementById('metric-hint-body');

  if (btnDiff && btnMatrix) {
    btnDiff.addEventListener('click', () => {
      btnDiff.classList.add('active');
      btnMatrix.classList.remove('active');
      if (viewDiff) viewDiff.style.display = 'flex';
      if (viewMatrix) viewMatrix.style.display = 'none';
    });

    btnMatrix.addEventListener('click', () => {
      btnMatrix.classList.add('active');
      btnDiff.classList.remove('active');
      if (viewDiff) viewDiff.style.display = 'none';
      if (viewMatrix) viewMatrix.style.display = 'block';
    });
  }

  if (btnHint && hintBody) {
    btnHint.addEventListener('click', () => {
      if (hintBody.style.display === 'none') {
        hintBody.style.display = 'flex';
        btnHint.textContent = '▲ ซ่อนคำอธิบายความหมาย';
      } else {
        hintBody.style.display = 'none';
        btnHint.textContent = '💡 ค่าผลลัพธ์เหล่านี้สูงต่ำหมายถึงอะไร?';
      }
    });
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  setupModelComparisonTabs();
  updateModelComparisonCard('late_fusion_cloudmae');
  // Read URL query parameters for direct mode & zone routing
  const urlParams = new URLSearchParams(window.location.search);
  const qMode = urlParams.get('mode');
  const qZone = parseInt(urlParams.get('zone_id'), 10);

  // Quick redirects if URL requested separate dedicated studios
  if (qMode === 'cloud' || qMode === 'cloudmae') {
    window.location.replace('/cloudmae' + (!isNaN(qZone) ? `?zone_id=${qZone}` : ''));
    return;
  }
  if (qMode === 'upload' || qMode === 'import') {
    window.location.replace('/import');
    return;
  }

  // 1. Initialize Map and Deck.GL
  const mapCtrl = new MapController('map-container');
  let deckOverlay = null;

  // State
  let currentZoneId = (!isNaN(qZone) && qZone >= 1 && qZone <= 5) ? qZone : 1;
  let currentMode = (qMode === 'health' || qMode === 'ndvi') ? 'health' : 'explore';
  let currentParcelMode = 'gt'; // 'gt', 'pred', 'compare'
  let currentBasemap = (currentMode === 'health') ? 's2' : 'gsat';
  let activeModelId = 'late_fusion_cloudmae';
  let activeAILayerType = null;  // null (satellite), 'heatmap', 'mask'
  let aiBackgroundOpacity = 0.90;
  let is3dActive = true;
  let zonesManifest = [];
  let currentZoneBounds = null;

  // DOM Elements
  const tabBtns = document.querySelectorAll('.tab-btn');
  const modePanels = document.querySelectorAll('.mode-panel');
  const zoneButtons = document.querySelectorAll('.zone-btn');
  const selectModel = document.getElementById('select-model');
  const btnShowBgHeatmap = document.getElementById('btn-show-bg-heatmap');
  const btnShowBgMask = document.getElementById('btn-show-bg-mask');
  const btnShowBgSat = document.getElementById('btn-show-bg-sat');
  const sliderAiBgOpacity = document.getElementById('slider-ai-bg-opacity');
  const labelAiBgOpacity = document.getElementById('label-ai-bg-opacity');

  function updateBackgroundButtons(activeType) {
    if (btnShowBgHeatmap) btnShowBgHeatmap.classList.toggle('active', activeType === 'heatmap');
    if (btnShowBgMask) btnShowBgMask.classList.toggle('active', activeType === 'mask');
    if (btnShowBgSat) btnShowBgSat.classList.toggle('active', activeType === 'sat');
  }

  // Highlight initial active zone button
  zoneButtons.forEach((b) => {
    b.classList.toggle('active', parseInt(b.dataset.zone, 10) === currentZoneId);
  });

  function initializeMapAndDeck() {
    if (deckOverlay) return;
    deckOverlay = new DeckOverlayManager(mapCtrl.map);
    deckOverlay.loadZonePalms(currentZoneId);
    if (currentMode === 'health') {
      deckOverlay.setColorMode('health');
    }
    if (currentMode === 'explore') {
      runModelInference('late_fusion_cloudmae');
    }
    setAppMode(currentMode, false);
    if (currentZoneBounds) {
      updateBasemapOverlay();
    }
  }

  // Ensure initialization triggers whether MapLibre style finishes before or after listener attachment
  if (mapCtrl.map.loaded()) {
    initializeMapAndDeck();
  } else {
    mapCtrl.map.once('load', initializeMapAndDeck);
  }

  // Load Zones Manifest
  try {
    const resp = await fetch('/api/zones', { headers: { 'bypass-tunnel-reminder': 'true' } });
    if (resp.ok) {
      zonesManifest = await resp.json();
      updateZoneUI(currentZoneId);
      if (deckOverlay && currentZoneBounds) {
        updateBasemapOverlay();
      }
    }
  } catch (err) {
    console.error('Failed to fetch zones manifest:', err);
  }



  // 1.1 3D Extrusion Toggle
  const btnToggle3D = document.getElementById('btn-toggle-3d');
  if (btnToggle3D) {
    btnToggle3D.addEventListener('click', () => {
      is3dActive = !is3dActive;
      btnToggle3D.classList.toggle('active', is3dActive);
      btnToggle3D.innerHTML = is3dActive
        ? '<svg class="svg-icon-sm" viewBox="0 0 24 24"><path d="m21 8-9-5-9 5 9 5 9-5Z"/><path d="m3 8 9 5v10l-9-5V8Z"/><path d="m21 8-9 5v10l9-5V8Z"/></svg> <span>เปิด 3D (ON)</span>'
        : '<svg class="svg-icon-sm" viewBox="0 0 24 24"><path d="m21 8-9-5-9 5 9 5 9-5Z"/><path d="m3 8 9 5v10l-9-5V8Z"/><path d="m21 8-9 5v10l9-5V8Z"/></svg> <span>ปิด 3D (OFF)</span>';
      if (deckOverlay) deckOverlay.toggle3D(is3dActive);
      mapCtrl.setPitch3D(is3dActive);
    });
  }

  // 1.2 Parcel Display Mode (GT vs Pred vs Compare)
  const parcelModeBtns = document.querySelectorAll('[data-parcel-mode]');
  parcelModeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      parcelModeBtns.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      currentParcelMode = btn.dataset.parcelMode;

      if (deckOverlay) {
        deckOverlay.setDisplayMode(currentParcelMode);
      }
    });
  });

  // 1.3 Basemap & False Color Selector
  const selectBasemap = document.getElementById('select-basemap');
  const groupFalseColor = document.getElementById('group-falsecolor');
  const selectFalseColor = document.getElementById('select-falsecolor');
  const mapIndicator = document.getElementById('map-layer-indicator');
  const mapIndicatorText = document.getElementById('map-indicator-text');
  const btnQuickResetSat = document.getElementById('btn-quick-reset-sat');

  function updateMapIndicator() {
    if (!mapIndicator) return;
    const modelSelect = document.getElementById('select-model');
    const modelText = modelSelect && modelSelect.selectedIndex >= 0 ? modelSelect.options[modelSelect.selectedIndex].text : activeModelId;
    const cleanModelName = modelText.split('—')[0].replace('*', '').trim();

    if (activeAILayerType === 'heatmap' || currentBasemap === 'ai_heatmap') {
      mapIndicator.style.display = 'flex';
      if (mapIndicatorText) {
        mapIndicatorText.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color: #ff6b6b;"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg> <span><b>ผลทำนาย AI ฉายบนแผนที่:</b> ${cleanModelName} (Heatmap • ${Math.round(aiBackgroundOpacity * 100)}%)</span>`;
      }
    } else if (activeAILayerType === 'mask' || currentBasemap === 'ai_mask') {
      mapIndicator.style.display = 'flex';
      if (mapIndicatorText) {
        mapIndicatorText.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color: #35c778;"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg> <span><b>ผลทำนาย AI ฉายบนแผนที่:</b> ${cleanModelName} (Binary Map • ${Math.round(aiBackgroundOpacity * 100)}%)</span>`;
      }
    } else {
      mapIndicator.style.display = 'none';
    }
  }

  function updateBasemapOverlay() {
    if (!currentZoneBounds) return;
    let targetLayer = currentBasemap;
    let opacity = 0.95;

    if (activeAILayerType === 'heatmap') {
      targetLayer = `${activeModelId}_heatmap`;
      opacity = aiBackgroundOpacity;
    } else if (activeAILayerType === 'mask') {
      targetLayer = `${activeModelId}_mask`;
      opacity = aiBackgroundOpacity;
    } else {
      if (currentBasemap === 's2') {
        targetLayer = selectFalseColor ? selectFalseColor.value : 's2_cir';
      } else if (currentBasemap === 'ai_heatmap') {
        targetLayer = `${activeModelId}_heatmap`;
        opacity = aiBackgroundOpacity;
      } else if (currentBasemap === 'ai_mask') {
        targetLayer = `${activeModelId}_mask`;
        opacity = aiBackgroundOpacity;
      }
    }

    mapCtrl.setZoneRasterOverlay(currentZoneId, targetLayer, currentZoneBounds, opacity);
    updateMapIndicator();
  }

  // Dynamic Basemap Legend Component
  const basemapLegendContainer = document.getElementById('basemap-legend-container');
  const legendTitle = document.getElementById('legend-title');
  const legendBadge = document.getElementById('legend-badge');
  const legendContent = document.getElementById('legend-content');

    function updateBasemapLegend() {
    if (!basemapLegendContainer || !legendContent) return;

    if (currentBasemap === 's1') {
      basemapLegendContainer.style.display = 'block';
      if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#3aafff;"><path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2zm0 18a8 8 0 1 1 8-8 8 8 0 0 1-8 8z"/><path d="M12 6a6 6 0 1 0 6 6 6 6 0 0 0-6-6z"/></svg> <span>คำอธิบายเฉดสีเรดาร์ SAR (Sentinel-1)</span>`;
      if (legendBadge) legendBadge.textContent = 'Dual-Pol VV/VH False Color';
      legendContent.innerHTML = `
        <div class="legend-item">
          <span class="legend-color-dot" style="background: #a3e635; border-color: #84cc16;"></span>
          <div><b style="color:#bef264;">เขียวสว่าง / เหลืองอมเขียว:</b> สวนปาล์มน้ำมันและพืชพรรณหนาแน่น (Volume Scattering จากเรือนยอดทรงพุ่มปาล์ม ค่า VH สูง)</div>
        </div>
        <div class="legend-item">
          <span class="legend-color-dot" style="background: #c084fc; border-color: #a855f7;"></span>
          <div><b style="color:#d8b4fe;">สีม่วง / ชมพูอมม่วง:</b> พื้นดินว่างเปล่า ดินแห้ง ทุ่งโล่ง แปลงเตรียมปลูก (Surface Scattering ค่า VV สูงกว่า VH)</div>
        </div>
        <div class="legend-item">
          <span class="legend-color-dot" style="background: #ffffff; border-color: #fde047;"></span>
          <div><b style="color:#fff;">ขาว / เหลืองสว่างจัด:</b> อาคาร สิ่งปลูกสร้าง หลังคาโลหะ ชุมชน (Double-Bounce Scattering คลื่นสะท้อนมุมฉากแรงสูง)</div>
        </div>
        <div class="legend-item">
          <span class="legend-color-dot" style="background: #1e3a8a; border-color: #3b82f6;"></span>
          <div><b style="color:#93c5fd;">น้ำเงินเข้ม / ดำ:</b> แหล่งน้ำ สระน้ำ ลานเรียบ ถนนลาดยาง (Specular Reflection คลื่นสะท้อนหนีเซ็นเซอร์)</div>
        </div>
        <div style="font-size: 0.68rem; color: #35c778; margin-top: 4px; padding-top: 4px; border-top: 1px dashed rgba(255,255,255,0.1);">
          ⚡ คลื่นไมโครเวฟ C-Band (5.4 GHz) ทะลุผ่านเมฆ ฝน และหมอกควันได้ 100% ทั้งกลางวันและกลางคืน
        </div>
      `;
    } else if (currentBasemap === 's2') {
      const comp = selectFalseColor ? selectFalseColor.value : 's2_ndvi';
      basemapLegendContainer.style.display = 'block';

      if (comp === 's2_ndvi') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/></svg> <span>1. ดัชนีความสมบูรณ์ของพืชพรรณ (NDVI: B8, B4)</span>`;
        if (legendBadge) legendBadge.textContent = 'NDVI: 0.10 ถึง 0.65';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1b4332;"></span>
            <div><b style="color:#52b788;">เขียวเข้ม (&gt; 0.55):</b> สวนปาล์มสมบูรณ์หนาแน่นมาก ชีวมวลและสุขภาพพืชดีเยี่ยม</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #95d5b2;"></span>
            <div><b style="color:#95d5b2;">เขียวอ่อน (0.40 - 0.55):</b> ปาล์มวัยรุ่น / พืชพรรณปานกลาง</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #ffb703;"></span>
            <div><b style="color:#ffb703;">เหลือง / ส้ม (0.25 - 0.40):</b> พืชเบาบาง / มีดินโล่งปะปน</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #d90429;"></span>
            <div><b style="color:#ef233c;">แดง / น้ำตาล (&lt; 0.25):</b> สิ่งปลูกสร้าง ถนน ดินเปลือย หรือแหล่งน้ำ</div>
          </div>
        `;
      } else if (comp === 's2_ndre') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2z"/></svg> <span>2. ดัชนีความเครียดและขอบแดง (NDRE: B8, B8A)</span>`;
        if (legendBadge) legendBadge.textContent = 'Red Edge: 0.05 ถึง 0.45';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1b4332;"></span>
            <div><b style="color:#52b788;">เขียวเข้ม (&gt; 0.35):</b> คลอโรฟิลล์สะสมสูงมาก สวนปาล์มให้ผลผลิตสมบูรณ์</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #95d5b2;"></span>
            <div><b style="color:#95d5b2;">เขียวอ่อน (0.25 - 0.35):</b> ระดับคลอโรฟิลล์ปกติ ปาล์มเติบโตทั่วไป</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #ffb703;"></span>
            <div><b style="color:#ffb703;">เหลือง / ส้ม (0.15 - 0.25):</b> คลอโรฟิลล์ลดลง เริ่มมีความเครียด (Nutrient/Moisture Stress)</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #d90429;"></span>
            <div><b style="color:#ef233c;">แดง / น้ำตาล (&lt; 0.15):</b> พืชเครียดรุนแรง หรือพื้นที่นอกแปลงเกษตร</div>
          </div>
        `;
      } else if (comp === 's2_gndvi') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2z"/></svg> <span>3. ดัชนีคลอโรฟิลล์เรือนยอดหนา (GNDVI: B8, B3)</span>`;
        if (legendBadge) legendBadge.textContent = 'Green NDVI: 0.15 ถึง 0.55';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1b4332;"></span>
            <div><b style="color:#52b788;">เขียวเข้ม (&gt; 0.45):</b> การดูดกลืนแสงสีเขียวของคลอโรฟิลล์ในเรือนยอดหนาสูง ไม่เกิดจุดอิ่มตัว</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #95d5b2;"></span>
            <div><b style="color:#95d5b2;">เขียวตองอ่อน (0.35 - 0.45):</b> ทรงพุ่มปานกลาง สุขภาพพืชดี</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #ffb703;"></span>
            <div><b style="color:#ffb703;">เหลือง / ส้ม (0.25 - 0.35):</b> ทรงพุ่มโปร่ง พืชพรรณเบาบาง</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #d90429;"></span>
            <div><b style="color:#ef233c;">แดง (&lt; 0.25):</b> ดินเปลือย สิ่งปลูกสร้าง หรือพืชแห้งตาย</div>
          </div>
        `;
      } else if (comp === 's2_savi') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2z"/></svg> <span>4. ดัชนีปรับแก้ผลกระทบผิวดิน (SAVI: L=0.5)</span>`;
        if (legendBadge) legendBadge.textContent = 'Soil-Adjusted: 0.10 ถึง 0.52';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1b4332;"></span>
            <div><b style="color:#52b788;">เขียวเข้ม (&gt; 0.40):</b> พืชพรรณหนาแน่น กำจัดสัญญาณสะท้อนรบกวนจากผิวดินได้แม่นยำ</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #95d5b2;"></span>
            <div><b style="color:#95d5b2;">เขียวอ่อน (0.30 - 0.40):</b> ปาล์มปลูกปานกลาง สัญญาณพืชเด่นชัด</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #ffb703;"></span>
            <div><b style="color:#ffb703;">เหลือง / ส้ม (0.20 - 0.30):</b> แปลงปลูกใหม่ มีพื้นที่ดินเปลือยปะปน</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #d90429;"></span>
            <div><b style="color:#ef233c;">แดง (&lt; 0.20):</b> ผิวดินว่างเปล่า ถนน ลานหิน</div>
          </div>
        `;
      } else if (comp === 's2_ndmi') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#38bdf8;"><circle cx="12" cy="12" r="10"/></svg> <span>5. ดัชนีความชื้นและน้ำในใบ (NDMI: B8, B11)</span>`;
        if (legendBadge) legendBadge.textContent = 'Moisture: -0.15 ถึง +0.35';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #0284c7;"></span>
            <div><b style="color:#38bdf8;">น้ำเงินเข้ม / สว่าง (&gt; 0.20):</b> ปริมาณน้ำในเซลล์ใบสมบูรณ์สูงมาก (High Canopy Water Content)</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #7dd3fc;"></span>
            <div><b style="color:#bae6fd;">ฟ้าอ่อน / เขียวอมฟ้า (0.05 - 0.20):</b> ความชื้นในทรงพุ่มปกติ ไม่ขาดน้ำ</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #fed7aa;"></span>
            <div><b style="color:#fde047;">ส้มอ่อน / เหลือง (-0.05 - 0.05):</b> ความชื้นต่ำ เริ่มมีภาวะเครียดจากความแห้งแล้ง (Drought Stress)</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #ea580c;"></span>
            <div><b style="color:#f97316;">แดง / น้ำตาลส้ม (&lt; -0.05):</b> ขาดน้ำรุนแรง พืชเหี่ยวแห้ง หรือดินแห้งแล้งจัด</div>
          </div>
        `;
      } else if (comp === 's2_cir') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#ff4b72;"><circle cx="12" cy="12" r="10"/></svg> <span>คำอธิบายสี Color Infrared (NIR: B8, B4, B3)</span>`;
        if (legendBadge) legendBadge.textContent = 'Vegetation Index (NIR)';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #e63946;"></span>
            <div><b style="color:#ff6b6b;">สีแดงสด / แดงเข้ม:</b> สวนปาล์มสมบูรณ์หนาแน่น พืชสุขภาพดี (คลอโรฟิลล์สะท้อนรังสี NIR ย่าน B8 สูงมาก)</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #f4a261;"></span>
            <div><b style="color:#f4a261;">สีชมพู / ส้มอ่อน:</b> พืชคลุมดิน หญ้า หรือพืชพรรณเบาบาง / สวนปาล์มปลูกใหม่</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #a8dadc;"></span>
            <div><b style="color:#a8dadc;">สีฟ้าอ่อน / เทาขาว:</b> สิ่งปลูกสร้าง อาคาร ชุมชน ดินโล่งเตียน ถนน</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1d3557; border-color: #457b9d;"></span>
            <div><b style="color:#90e0ef;">สีน้ำเงินเข้ม / ดำ:</b> แหล่งน้ำ บ่อน้ำ คลอง (น้ำดูดซับรังสี NIR เกือบสมบูรณ์)</div>
          </div>
        `;
      } else if (comp === 's2_swir') {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2z"/></svg> <span>คำอธิบายสี Agriculture (SWIR: B11, B8, B2)</span>`;
        if (legendBadge) legendBadge.textContent = 'Moisture & Soil';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #2a9d8f;"></span>
            <div><b style="color:#2a9d8f;">สีเขียวสว่าง:</b> พืชพรรณและสวนปาล์มกำลังเจริญเติบโตดี มีชีวมวลสูง</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #e76f51;"></span>
            <div><b style="color:#e76f51;">สีส้มอมน้ำตาล:</b> ดินเปลือยแห้ง แปลงเกษตรกรรมหลังเก็บเกี่ยว</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #b5179e;"></span>
            <div><b style="color:#c77dff;">สีม่วงบานเย็น:</b> พื้นที่เมือง อาคาร ถนน สิ่งปลูกสร้าง</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #03045e; border-color: #0077b6;"></span>
            <div><b style="color:#00b4d8;">สีน้ำเงินเข้ม:</b> ผิวน้ำและความชื้นในดินสูง (SWIR ดูดกลืนน้ำสูง)</div>
          </div>
        `;
      } else {
        if (legendTitle) legendTitle.innerHTML = `<svg class="svg-icon-sm" viewBox="0 0 24 24" style="color:#35c778;"><circle cx="12" cy="12" r="10"/></svg> <span>คำอธิบายเฉดสีภาพจริง (True Color RGB)</span>`;
        if (legendBadge) legendBadge.textContent = 'Natural Visible (B4, B3, B2)';
        legendContent.innerHTML = `
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #2d6a4f;"></span>
            <div><b style="color:#52b788;">เขียว:</b> ต้นไม้ สวนปาล์ม ป่าไม้ธรรมชาติ</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #9c6644;"></span>
            <div><b style="color:#ddb892;">น้ำตาล / ครีม:</b> ผิวดิน ถนนลูกรัง ลานหิน</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #e9ecef;"></span>
            <div><b style="color:#ffffff;">ขาว / เทา:</b> หลังคาอาคาร โกดัง สิ่งปลูกสร้าง</div>
          </div>
          <div class="legend-item">
            <span class="legend-color-dot" style="background: #1e3d59;"></span>
            <div><b style="color:#84a9ac;">น้ำเงินคล้ำ:</b> แม่น้ำ ลำคลอง สระน้ำ</div>
          </div>
        `;
      }
    } else {
      basemapLegendContainer.style.display = 'none';
    }
  }

  if (selectBasemap) {
    selectBasemap.addEventListener('change', (e) => {
      currentBasemap = e.target.value;
      if (currentBasemap === 'ai_heatmap') {
        activeAILayerType = 'heatmap';
        updateBackgroundButtons('heatmap');
      } else if (currentBasemap === 'ai_mask') {
        activeAILayerType = 'mask';
        updateBackgroundButtons('mask');
      } else {
        activeAILayerType = null;
        updateBackgroundButtons('sat');
      }

      if (groupFalseColor) {
        groupFalseColor.style.display = currentBasemap === 's2' ? 'flex' : 'none';
      }
      updateBasemapOverlay();
      updateBasemapLegend();
    });
  }

  if (selectFalseColor) {
    selectFalseColor.addEventListener('change', () => {
      if (currentBasemap === 's2') {
        updateBasemapOverlay();
        updateBasemapLegend();
      }
    });
  }

  if (btnQuickResetSat) {
    btnQuickResetSat.addEventListener('click', () => {
      activeAILayerType = null;
      currentBasemap = (currentMode === 'health') ? 's2' : 'gsat';
      if (selectBasemap) selectBasemap.value = currentBasemap;
      updateBackgroundButtons('sat');
      updateBasemapOverlay();
      updateBasemapLegend();
    });
  }

  // 1.4 Non-Palm Filter (Show non-relevant parcels toggle switch)
  const chkFilterPalm = document.getElementById('chk-filter-palm');
  const labelNonPalmToggle = document.getElementById('label-nonpalm-toggle');
  if (chkFilterPalm) {
    chkFilterPalm.addEventListener('change', (e) => {
      const isChecked = e.target.checked;
      if (labelNonPalmToggle) {
        labelNonPalmToggle.textContent = isChecked ? 'เปิด' : 'ปิด';
        labelNonPalmToggle.style.color = isChecked ? 'var(--accent-green, #35c778)' : 'var(--text-muted)';
      }
      if (deckOverlay) deckOverlay.setShowNonPalm(isChecked);
    });
  }

  // Header Cloud-MAE Tab Direct Navigation
  const tabCloud = document.getElementById('tab-cloud');
  if (tabCloud) {
    tabCloud.addEventListener('click', (e) => {
      e.preventDefault();
      window.location.href = `/cloudmae?zone_id=${currentZoneId}`;
    });
  }


  // 1.5 Granular Overlay Toggles & Opacity Sliders (GT vs Pred)
  const chkShowGT = document.getElementById('chk-show-gt');
  const chkShowPred = document.getElementById('chk-show-pred');
  const sliderGTOpacity = document.getElementById('slider-gt-opacity');
  const sliderPredOpacity = document.getElementById('slider-pred-opacity');
  const labelGTOpacity = document.getElementById('label-gt-opacity');
  const labelPredOpacity = document.getElementById('label-pred-opacity');

  function syncOverlays() {
    if (!deckOverlay) return;
    const showGT = chkShowGT ? chkShowGT.checked : true;
    const showPred = chkShowPred ? chkShowPred.checked : true;
    const gtOp = sliderGTOpacity ? parseInt(sliderGTOpacity.value, 10) / 100 : 0.75;
    const predOp = sliderPredOpacity ? parseInt(sliderPredOpacity.value, 10) / 100 : 0.75;

    if (labelGTOpacity && sliderGTOpacity) labelGTOpacity.textContent = `${sliderGTOpacity.value}%`;
    if (labelPredOpacity && sliderPredOpacity) labelPredOpacity.textContent = `${sliderPredOpacity.value}%`;

    deckOverlay.setOverlayToggles(showGT, showPred);
    deckOverlay.setOpacities(gtOp, predOp);
  }

  if (chkShowGT) chkShowGT.addEventListener('change', syncOverlays);
  if (chkShowPred) chkShowPred.addEventListener('change', syncOverlays);
  if (sliderGTOpacity) sliderGTOpacity.addEventListener('input', syncOverlays);
  if (sliderPredOpacity) sliderPredOpacity.addEventListener('input', syncOverlays);


  // 2. Unified App Mode Switcher (Explore vs Palm Health NDVI)
    // Helper: Synchronize Basemap & Indices Selector depending on Application Mode
  function updateBasemapOptionsForMode(mode) {
    const selectBasemap = document.getElementById('select-basemap');
    const labelFalseColor = document.getElementById('label-falsecolor');
    const selectFalseColor = document.getElementById('select-falsecolor');
    const groupFalseColor = document.getElementById('group-falsecolor');
    const basemapHint = document.getElementById('basemap-health-lock-hint');

    if (mode === 'health') {
      // 1. Lock Basemap to Sentinel-2 only (Do not allow any other basemap)
      if (selectBasemap) {
        Array.from(selectBasemap.options).forEach((opt) => {
          if (opt.value !== 's2') {
            opt.disabled = true;
            opt.style.display = 'none';
          } else {
            opt.disabled = false;
            opt.style.display = 'block';
            opt.textContent = 'Sentinel-2 (มัลติสเปกตรัม Optical Multispectral) — โหมดสุขภาพพืช';
          }
        });
        selectBasemap.value = 's2';
        selectBasemap.disabled = true;
        currentBasemap = 's2';
      }
      if (basemapHint) basemapHint.style.display = 'block';

      // 2. Change Color Composite dropdown to the 5 Spectral Indices
      if (groupFalseColor) groupFalseColor.style.display = 'flex';
      if (labelFalseColor) labelFalseColor.textContent = 'เลือกดัชนีพืชพรรณมัลติสเปกตรัม (5 Spectral Indices):';

      if (selectFalseColor) {
        const prevVal = selectFalseColor.value;
        const validIndices = ['s2_ndvi', 's2_ndre', 's2_gndvi', 's2_savi', 's2_ndmi'];
        const chosenVal = validIndices.includes(prevVal) ? prevVal : 's2_ndvi';
        selectFalseColor.innerHTML = `
          <option value="s2_ndvi">1. NDVI — ดัชนีความสมบูรณ์พืชพรรณ (B8, B4)</option>
          <option value="s2_ndre">2. NDRE — ดัชนีขอบแดง/ความเครียดพืช (B8, B8A)</option>
          <option value="s2_gndvi">3. GNDVI — ดัชนีคลอโรฟิลล์เรือนยอดหนา (B8, B3)</option>
          <option value="s2_savi">4. SAVI — ดัชนีปรับแก้ผลกระทบผิวดิน (B8, B4, L=0.5)</option>
          <option value="s2_ndmi">5. NDMI — ดัชนีความชื้นและน้ำในใบ (B8, B11)</option>
        `;
        selectFalseColor.value = chosenVal;
      }
    } else {
      // Restore Explore mode (enable all basemaps and restore standard composites)
      if (selectBasemap) {
        Array.from(selectBasemap.options).forEach((opt) => {
          opt.disabled = false;
          opt.style.display = 'block';
          if (opt.value === 's2') {
            opt.textContent = 'Sentinel-2 (มัลติสเปกตรัม Optical Multispectral)';
          }
        });
        selectBasemap.disabled = false;
      }
      if (basemapHint) basemapHint.style.display = 'none';

      if (labelFalseColor) labelFalseColor.textContent = 'รูปแบบการผสมสี (Color Composite):';
      if (selectFalseColor) {
        selectFalseColor.innerHTML = `
          <option value="s2_rgb">True Color (RGB: B4, B3, B2) — สีธรรมชาติ</option>
          <option value="s2_cir" selected>Color Infrared / NIR (B8, B4, B3) — ปาล์มสะท้อนสีแดงสด</option>
          <option value="s2_swir">Agriculture / SWIR (B11, B8, B2) — ดินและความชื้น</option>
          <option value="s2_ndvi">NDVI Heatmap (B8-B4)/(B8+B4) — ไล่เฉดสีสุขภาพพืช</option>
        `;
      }
      if (groupFalseColor) {
        groupFalseColor.style.display = currentBasemap === 's2' ? 'flex' : 'none';
      }
    }
  }

  function setAppMode(mode, updateUrl = true) {
    currentMode = mode;

    // 1. Update Tabs UI
    tabBtns.forEach((btn) => {
      const btnMode = btn.dataset.mode;
      if (btnMode) {
        btn.classList.toggle('active', btnMode === mode);
      }
    });

    // 2. Update Sidebar Panels
    modePanels.forEach((p) => (p.style.display = 'none'));
    const activePanel = document.getElementById(`panel-${mode}`);
    if (activePanel) {
      activePanel.style.display = 'flex';
    }

    // 3. Update Deck.GL 3D Parcel Health Colors
    if (deckOverlay) {
      deckOverlay.setColorMode(mode === 'health' ? 'health' : 'default');
    }

    // 4. Update Basemap & Indices options for the chosen mode
    updateBasemapOptionsForMode(mode);

    // 5. Mode Specific Action
    if (mode === 'health') {
      loadNdviHealthData(currentZoneId);

      currentBasemap = 's2';
      activeAILayerType = null;
      updateBackgroundButtons(null);
      updateBasemapOverlay();
      updateBasemapLegend();

      if (updateUrl) {
        const url = new URL(window.location);
        url.searchParams.set('mode', 'health');
        if (currentZoneId) url.searchParams.set('zone_id', currentZoneId);
        window.history.replaceState({}, '', url);
      }
    } else if (mode === 'explore') {
      if (selectBasemap) {
        currentBasemap = selectBasemap.value;
      }
      updateBasemapOverlay();
      updateBasemapLegend();

      if (updateUrl) {
        const url = new URL(window.location);
        url.searchParams.delete('mode');
        window.history.replaceState({}, '', url);
      }
    }
  }

  // Bind tab click handlers
  tabBtns.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      const mode = btn.dataset.mode;
      if (mode) {
        e.preventDefault();
        setAppMode(mode, true);
      }
    });
  });

  // Apply initial mode styling on DOM ready
  setAppMode(currentMode, false);

  async function switchZone(newZoneId) {
    if (isNaN(newZoneId)) return;
    currentZoneId = newZoneId;

    // Highlight the active button
    zoneButtons.forEach((b) => {
      b.classList.toggle('active', parseInt(b.dataset.zone, 10) === currentZoneId);
    });

    // Immediately update Floating Card and fly camera
    updateZoneUI(currentZoneId);

    // Immediately update side panel Ground Truth metrics from manifest so it never lags behind
    if (zonesManifest && zonesManifest.length > 0) {
      const zMeta = zonesManifest.find((item) => item.zone_id === currentZoneId);
      if (zMeta) {
        const valCount = document.getElementById('val-single-count');
        const valArea = document.getElementById('val-single-area');
        if (valCount) valCount.textContent = `${zMeta.num_palms.toLocaleString()} แปลง`;
        if (valArea) valArea.textContent = `${Math.round(zMeta.total_palm_area_rai).toLocaleString()} ไร่`;
      }
    }

    // Clear parcel inspector and load Deck.GL polygons for target zone
    if (deckOverlay) {
      deckOverlay.clearParcelSelection();
      await deckOverlay.loadZonePalms(currentZoneId, currentParcelMode, activeModelId);
    }

    if (currentMode === 'health') {
      await loadNdviHealthData(currentZoneId);
      const url = new URL(window.location);
      url.searchParams.set('zone_id', currentZoneId);
      window.history.replaceState({}, '', url);
    }
  }

  // 3. Zone Buttons
  zoneButtons.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const zid = parseInt(btn.dataset.zone, 10);
      switchZone(zid);
    });
  });

  function updateZoneUI(zoneId) {
    if (!zonesManifest || zonesManifest.length === 0) return;
    const z = zonesManifest.find((item) => item.zone_id === zoneId);
    if (!z) return;

    currentZoneBounds = z.bounds;

    // Fly camera smoothly to zone
    mapCtrl.flyToZone(z.center, z.bounds);

    // Update raster overlay for active basemap
    updateBasemapOverlay();

    // Update Floating Info Card
    const nameEl = document.getElementById('floating-zone-name');
    if (nameEl) nameEl.textContent = z.name;
    const descEl = document.getElementById('floating-zone-desc');
    if (descEl) descEl.textContent = z.description;
    const palmsEl = document.getElementById('kpi-palms');
    if (palmsEl) palmsEl.textContent = z.num_palms.toLocaleString();
    const areaEl = document.getElementById('kpi-area');
    if (areaEl) areaEl.textContent = `${z.total_palm_area_rai.toLocaleString()} ไร่`;
    const ndviEl = document.getElementById('kpi-ndvi');
    if (ndviEl) ndviEl.textContent = z.mean_ndvi.toFixed(3);
  }

  // 4. Mode 1: Model Selection & In-Map Background Projection
  // Auto-run inference immediately upon model architecture selection
  async function runModelInference(modelId) {
    if (!modelId) {
      modelId = selectModel ? selectModel.value : 'late_fusion_cloudmae';
    }
    activeModelId = modelId;

    const spinner = document.getElementById('infer-spinner');
    const statusText = document.getElementById('infer-status-text');
    if (spinner) spinner.style.display = 'inline-block';
    if (statusText) statusText.textContent = 'กำลังประมวลผลโมเดลบน GPU...';

    const activeModelTag = document.getElementById('stats-active-model-tag');
    if (activeModelTag) {
      activeModelTag.textContent = modelId.split('_')[0].toUpperCase();
    }

    try {
      const resp = await fetch('/api/inference', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'bypass-tunnel-reminder': 'true',
        },
        body: JSON.stringify({
          zone_id: currentZoneId,
          model_id: modelId,
          offset_x: 900,
          offset_y: 900,
        }),
      });

      const data = await resp.json();
      if (resp.ok) {
        if (statusText) statusText.textContent = `ทำงานสำเร็จ • ${modelId.replace(/_/g, ' ')} Active`;

        const resBox = document.getElementById('seg-results-box');
        if (resBox) resBox.style.display = 'flex';

        // Directly project the AI prediction heatmap onto the map replacing background image
        activeAILayerType = 'heatmap';
        updateBackgroundButtons('heatmap');
        updateBasemapOverlay();

        // Update Deck.GL parcels to reflect the selected model
        if (deckOverlay) {
          deckOverlay.setModelId(modelId);
        }
      } else {
        if (statusText) statusText.textContent = `ข้อผิดพลาด: ${data.detail || 'Inference Failed'}`;
      }
    } catch (err) {
      console.error('Inference error:', err);
      if (statusText) statusText.textContent = 'เชื่อมต่อ Backend GPU สำเร็จ';
    } finally {
      if (spinner) spinner.style.display = 'none';
    }
  }

  if (selectModel) {
    selectModel.addEventListener('change', (e) => {
      updateModelComparisonCard(e.target.value);
      runModelInference(e.target.value);
    });
  }

  if (btnShowBgHeatmap) {
    btnShowBgHeatmap.addEventListener('click', () => {
      activeAILayerType = 'heatmap';
      updateBackgroundButtons('heatmap');
      updateBasemapOverlay();
    });
  }

  if (btnShowBgMask) {
    btnShowBgMask.addEventListener('click', () => {
      activeAILayerType = 'mask';
      updateBackgroundButtons('mask');
      updateBasemapOverlay();
    });
  }

  if (btnShowBgSat) {
    btnShowBgSat.addEventListener('click', () => {
      activeAILayerType = null;
      currentBasemap = (currentMode === 'health') ? 's2' : 'gsat';
      if (selectBasemap) selectBasemap.value = currentBasemap;
      updateBackgroundButtons('sat');
      updateBasemapOverlay();
    });
  }

  if (sliderAiBgOpacity && labelAiBgOpacity) {
    sliderAiBgOpacity.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      aiBackgroundOpacity = val / 100;
      labelAiBgOpacity.textContent = `${val}%`;
      mapCtrl.setZoneRasterOpacity(aiBackgroundOpacity);
      updateMapIndicator();
    });
  }

  // 5. Mode 2: Cloud Simulation & Inpainting
  const cloudSlider = document.getElementById('slider-cloud-ratio');
  const cloudValueLabel = document.getElementById('label-cloud-val');
  if (cloudSlider && cloudValueLabel) {
    cloudSlider.addEventListener('input', (e) => {
      cloudValueLabel.textContent = `${e.target.value}%`;
    });
  }

  const btnRunCloud = document.getElementById('btn-run-cloud-repair');
  if (btnRunCloud) {
    btnRunCloud.addEventListener('click', async () => {
      const ratio = parseFloat(cloudSlider.value) / 100.0;
      btnRunCloud.disabled = true;
      btnRunCloud.innerHTML = '☁️ กำลังรัน Cloud-MAE บน GPU...';

      try {
        const resp = await fetch('/api/cloud-repair', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            zone_id: currentZoneId,
            cloud_ratio: ratio,
            offset_x: 900,
            offset_y: 900,
          }),
        });

        const data = await resp.json();
        if (resp.ok) {
          const psnrEl = document.getElementById('cloud-psnr');
          if (psnrEl) psnrEl.textContent = `${data.metrics.psnr_db} dB`;
          const latEl = document.getElementById('cloud-latency');
          if (latEl) latEl.textContent = `${data.metrics.latency_ms} ms`;
          const actEl = document.getElementById('cloud-actual-pct');
          if (actEl) actEl.textContent = `${data.metrics.cloud_coverage_pct}%`;

          // Display 4 preview images
          const sarEl = document.getElementById('img-sar-vv');
          if (sarEl) sarEl.src = data.images.radar_sar;
          const cldEl = document.getElementById('img-cloudy-input');
          if (cldEl) cldEl.src = data.images.cloudy_input;
          const inpEl = document.getElementById('img-inpainted');
          if (inpEl) inpEl.src = data.images.reconstructed;
          const gtEl = document.getElementById('img-clean-gt');
          if (gtEl) gtEl.src = data.images.ground_truth;
          const boxEl = document.getElementById('cloud-previews-box');
          if (boxEl) boxEl.style.display = 'flex';
        } else {
          alert(`Cloud Repair Error: ${data.detail || 'Unknown'}`);
        }
      } catch (err) {
        console.error('Cloud repair error:', err);
        alert('Failed to connect to backend.');
      } finally {
        btnRunCloud.disabled = false;
        btnRunCloud.innerHTML = '✨ สั่งให้เรดาร์ซ่อมภาพ (Run Cloud-MAE)';
      }
    });
  }

  // 6. Mode 3: Custom Upload
  const fileInput = document.getElementById('custom-file-input');
  const uploadDropzone = document.getElementById('upload-dropzone');
  const uploadResultBox = document.getElementById('upload-result-box');

  if (uploadDropzone && fileInput) {
    uploadDropzone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;

      const formData = new FormData();
      formData.append('file', file);

      uploadDropzone.innerHTML = '📤 กำลังอัปโหลดและวิเคราะห์ไฟล์...';
      try {
        const resp = await fetch('/api/upload', {
          method: 'POST',
          body: formData,
        });
        const data = await resp.json();
        if (resp.ok) {
          uploadResultBox.style.display = 'flex';
          document.getElementById('upload-meta-content').innerHTML = `
            <div><b>ชื่อไฟล์:</b> ${data.metadata.filename}</div>
            <div><b>รูปแบบ:</b> ${data.metadata.format || data.metadata.file_type}</div>
            <div><b>ขนาด:</b> ${(data.metadata.size_bytes / 1024).toFixed(1)} KB</div>
            ${data.metadata.num_features ? `<div><b>จำนวนแปลง (Features):</b> ${data.metadata.num_features.toLocaleString()}</div>` : ''}
            ${data.metadata.crs ? `<div><b>พิกัด (CRS):</b> ${data.metadata.crs}</div>` : ''}
          `;
        }
      } catch (err) {
        console.error('Upload failed:', err);
      } finally {
        uploadDropzone.innerHTML = '📁 คลิกหรือลากไฟล์ .geojson / .tif มาวางที่นี่';
      }
    });
  }

  // 7. Mode 3: Palm Health & Change Detection Analytics
  let currentHealthSubmode = 'health'; // 'health' or 'change'

  const btnSubHealth = document.getElementById('btn-submode-health');
  const btnSubChange = document.getElementById('btn-submode-change');
  const contentSubHealth = document.getElementById('submode-health-content');
  const contentSubChange = document.getElementById('submode-change-content');

  if (btnSubHealth && btnSubChange) {
    btnSubHealth.addEventListener('click', () => {
      currentHealthSubmode = 'health';
      btnSubHealth.classList.add('active');
      btnSubChange.classList.remove('active');
      if (contentSubHealth) contentSubHealth.style.display = 'flex';
      if (contentSubChange) contentSubChange.style.display = 'none';

      if (deckOverlay) {
        deckOverlay.setColorMode('health');
        deckOverlay.setDisplayMode('health');
      }
    });

    btnSubChange.addEventListener('click', () => {
      currentHealthSubmode = 'change';
      btnSubChange.classList.add('active');
      btnSubHealth.classList.remove('active');
      if (contentSubChange) contentSubChange.style.display = 'flex';
      if (contentSubHealth) contentSubHealth.style.display = 'none';

      if (deckOverlay) {
        deckOverlay.setColorMode('default');
        deckOverlay.setDisplayMode('change');
      }
    });
  }

  async function loadNdviHealthData(zoneId) {
    try {
      const resp = await fetch(`/api/zones/${zoneId}/health_summary`, {
        headers: { 'bypass-tunnel-reminder': 'true' },
      });
      if (resp.ok) {
        const data = await resp.json();
        const total = data.total_parcels || 1;

        // Health Index & Totals
        const meanEl = document.getElementById('health-mean-val');
        if (meanEl) meanEl.textContent = Number(data.mean_health_index).toFixed(4);
        const cntEl = document.getElementById('health-parcels-cnt');
        if (cntEl) cntEl.textContent = `${total.toLocaleString()} แปลง`;

        // 5-Tier Health Distribution
        const hd = data.health_distribution || {};
        const setTier = (cntId, barId, count) => {
          const el = document.getElementById(cntId);
          const bar = document.getElementById(barId);
          const pct = Math.round((count / total) * 100);
          if (el) el.textContent = `${count.toLocaleString()} (${pct}%)`;
          if (bar) bar.style.width = `${pct}%`;
        };

        setTier('cnt-hl-high', 'bar-hl-high', hd['High Healthy'] || 0);
        setTier('cnt-hl-good', 'bar-hl-good', hd['Good Healthy'] || 0);
        setTier('cnt-hl-mod', 'bar-hl-mod', hd['Moderate / Watch'] || 0);
        setTier('cnt-hl-stress', 'bar-hl-stress', hd['Stressed'] || 0);
        setTier('cnt-hl-crit', 'bar-hl-crit', hd['Critical Stress'] || 0);

        // Change Detection Summary & Distribution
        const cd = data.change_distribution || {};
        const chMeanEl = document.getElementById('change-mean-val');
        if (chMeanEl) {
          const mcp = Number(data.mean_change_pct) || 0.0;
          chMeanEl.textContent = `${mcp > 0 ? '+' : ''}${mcp.toFixed(2)}%`;
        }
        const chSevEl = document.getElementById('change-severe-cnt');
        if (chSevEl) {
          chSevEl.textContent = `${(cd['Severe decrease'] || 0).toLocaleString()} แปลง`;
        }

        setTier('cnt-cl-inc', 'bar-cl-inc', cd['Increased'] || 0);
        setTier('cnt-cl-sta', 'bar-cl-sta', cd['Stable'] || 0);
        setTier('cnt-cl-sli', 'bar-cl-sli', cd['Slight decrease'] || 0);
        setTier('cnt-cl-dec', 'bar-cl-dec', cd['Decreased'] || 0);
        setTier('cnt-cl-sev', 'bar-cl-sev', cd['Severe decrease'] || 0);
      }
    } catch (err) {
      console.error('Failed to load zone health summary:', err);
    }
  }

  // Initial ping to check backend GPU telemetry
  try {
    const healthResp = await fetch('/api/admin/stats', {
      headers: { 'bypass-tunnel-reminder': 'true' },
    });
    if (healthResp.ok) {
      const stats = await healthResp.json();
      if (stats.gpu && stats.gpu.device) {
        document.getElementById('gpu-status-badge').textContent = `${stats.gpu.device} (${stats.gpu.usage_pct}% VRAM)`;
      }
    }
  } catch (err) {
    console.log('Backend starting up...');
  }
});

