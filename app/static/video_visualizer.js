/**
 * Interactive 60fps Canvas Video Visualization Engine
 * Explains: (1) Brain Tumor Biology & Growth, (2) MRI Sequences,
 * (3) CLAHE + Backbone/PAN-FPN, (4) Anchor-Free CIoU & DFL, (5) NMS & XAI Saliency.
 */
(function () {
  const TOTAL_DURATION = 50.0; // 5 chapters x 10s
  const CHAPTERS = [
    {
      id: 0,
      start: 0,
      end: 10,
      title: "1. Tumor Biology & Growth",
      subtitle: "How abnormal cell proliferation forms a mass, creates peritumoral edema, and shifts brain structures.",
      narration: "Chapter 1: Brain tumors arise from uncontrolled cell growth. A Glioma infiltrates brain tissue with surrounding swelling, a Meningioma grows from the outer dura pushing inward, and a Pituitary adenoma grows at the central skull base."
    },
    {
      id: 1,
      start: 10,
      end: 20,
      title: "2. How MRI Sequences See It",
      subtitle: "Comparing T1, T1-Contrast (Gadolinium), T2, and FLAIR pulse sequences on the same lesion.",
      narration: "Chapter 2: MRI scanners use magnetic pulse sequences. T1 with Gadolinium contrast lights up the active tumor blood supply, while T2 and FLAIR highlight fluid-rich swelling around the lesion."
    },
    {
      id: 2,
      start: 20,
      end: 30,
      title: "3. CLAHE & YOLO Feature Pyramid",
      subtitle: "Contrast enhancement sharpens tissue boundaries before P3 (small), P4 (medium), and P5 (large) scales extract features.",
      narration: "Chapter 3: Before detection, CLAHE enhances soft-tissue contrast. YOLO then runs a single forward pass through its Backbone and PAN-FPN Neck, routing small lesions to P3 and large masses to P5."
    },
    {
      id: 3,
      start: 30,
      end: 40,
      title: "4. Anchor-Free Box, CIoU & DFL",
      subtitle: "Grid cells regress (l, t, r, b) distances using Complete-IoU geometry and Distribution Focal Loss for blurry edges.",
      narration: "Chapter 4: Modern anchor-free YOLO predicts four wall distances directly. Complete-IoU aligns box centers and aspect ratios, while Distribution Focal Loss models blurry tumor edges as a probability curve."
    },
    {
      id: 4,
      start: 40,
      end: 50,
      title: "5. NMS Filtering & XAI Saliency",
      subtitle: "Non-Maximum Suppression removes duplicate boxes (IoU > 0.45) and overlays an Inferno saliency heatmap for radiologists.",
      narration: "Chapter 5: Non-Maximum Suppression suppresses overlapping duplicate boxes, keeping the highest-confidence prediction, while the XAI saliency heatmap highlights exactly which pixels drove the AI decision."
    }
  ];

  const TUMORS = {
    glioma: {
      label: "Glioma (Intra-Axial)",
      color: "#38bdf8",
      edemaColor: "rgba(129, 140, 248, 0.35)",
      cx: 0.36,
      cy: 0.46,
      rx: 0.14,
      ry: 0.12,
      scaleTag: "P5 (20×20) + P4 (40×40)",
      conf: 0.96,
      bioNote: "Infiltrative glial mass inside white matter; causes midline ventricle shift & edema.",
      irregular: true
    },
    meningioma: {
      label: "Meningioma (Dural)",
      color: "#34d399",
      edemaColor: "rgba(52, 211, 153, 0.22)",
      cx: 0.68,
      cy: 0.38,
      rx: 0.105,
      ry: 0.10,
      scaleTag: "P4 (40×40) Mid-Scale",
      conf: 0.94,
      bioNote: "Well-circumscribed extra-axial mass attached to the dura/skull wall, compressing cortex.",
      irregular: false
    },
    pituitary: {
      label: "Pituitary (Skull Base)",
      color: "#fbbf24",
      edemaColor: "rgba(251, 191, 36, 0.24)",
      cx: 0.50,
      cy: 0.56,
      rx: 0.065,
      ry: 0.060,
      scaleTag: "P3 (80×80) High-Res Grid",
      conf: 0.95,
      bioNote: "Small sellar adenoma in the central pituitary gland near the optic chiasm.",
      irregular: false
    }
  };

  let canvas, ctx;
  let playing = true;
  let currentTime = 0;
  let speed = 1.0;
  let tumorKey = "glioma";
  let lastFrameTs = null;
  let lastSpokenChapter = -1;
  let narrationEnabled = false;
  let recorder = null;
  let recordedChunks = [];

  function clamp(v, min, max) { return Math.max(min, Math.min(max, v)); }
  function lerp(a, b, t) { return a + (b - a) * clamp(t, 0, 1); }
  function easeOutCubic(t) { t = clamp(t, 0, 1); return 1 - Math.pow(1 - t, 3); }

  function drawRoundedRect(x, y, w, h, r, fill, stroke, lw = 1.5) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }

  function drawBrainBase(bx, by, radius, shift = 0, bright = 1.0, showEdema = true, growth = 1.0) {
    const t = TUMORS[tumorKey];
    ctx.save();
    // Outer skull
    ctx.beginPath();
    ctx.ellipse(bx, by, radius * 0.92, radius * 1.06, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#0b1220";
    ctx.fill();
    ctx.lineWidth = 7;
    ctx.strokeStyle = `rgba(203, 213, 225, ${0.75 * bright})`;
    ctx.stroke();

    // Inner parenchyma
    ctx.beginPath();
    ctx.ellipse(bx, by, radius * 0.84, radius * 0.98, 0, 0, Math.PI * 2);
    const grad = ctx.createRadialGradient(bx, by, radius * 0.1, bx, by, radius * 0.98);
    grad.addColorStop(0, `rgba(100, 116, 139, ${0.55 * bright})`);
    grad.addColorStop(0.7, `rgba(71, 85, 105, ${0.48 * bright})`);
    grad.addColorStop(1, `rgba(51, 65, 85, ${0.65 * bright})`);
    ctx.fillStyle = grad;
    ctx.fill();

    // Subtle sulci lines
    ctx.strokeStyle = `rgba(15, 23, 42, 0.55)`;
    ctx.lineWidth = 2;
    for (let a = 0; a < 10; a++) {
      const ang = (a / 10) * Math.PI * 2;
      const sx = bx + Math.cos(ang) * radius * 0.80;
      const sy = by + Math.sin(ang) * radius * 0.92;
      const ex = bx + Math.cos(ang + 0.08) * radius * 0.58;
      const ey = by + Math.sin(ang + 0.08) * radius * 0.68;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
    }

    // Midline falx & lateral ventricles (compressed/shifted by tumor growth!)
    const midX = bx + shift * growth * 14;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(bx, by - radius * 0.92);
    ctx.quadraticCurveTo(midX, by, bx, by + radius * 0.92);
    ctx.stroke();

    // Ventricles (butterfly shape)
    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    ctx.beginPath();
    ctx.ellipse(midX - 15, by - 14, 9, 26, -0.25, 0, Math.PI * 2);
    ctx.ellipse(midX + 15, by - 14, 9, 26, 0.25, 0, Math.PI * 2);
    ctx.fill();

    // Tumor coordinates relative to brain box
    const tx = bx + (t.cx - 0.5) * radius * 1.65;
    const ty = by + (t.cy - 0.5) * radius * 1.90;
    const trx = t.rx * radius * 1.65 * Math.max(0.12, growth);
    const try_ = t.ry * radius * 1.90 * Math.max(0.12, growth);

    // Edema halo
    if (showEdema && growth > 0.2) {
      const edGrad = ctx.createRadialGradient(tx, ty, trx * 0.4, tx, ty, trx * 1.85);
      edGrad.addColorStop(0, t.edemaColor);
      edGrad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = edGrad;
      ctx.beginPath();
      ctx.ellipse(tx, ty, trx * 1.85, try_ * 1.85, 0.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Tumor core
    ctx.save();
    ctx.translate(tx, ty);
    ctx.beginPath();
    if (t.irregular) {
      for (let i = 0; i <= 32; i++) {
        const ang = (i / 32) * Math.PI * 2;
        const wob = 1 + 0.18 * Math.sin(ang * 3 + 0.7) + 0.1 * Math.cos(ang * 5);
        const px = Math.cos(ang) * trx * wob;
        const py = Math.sin(ang) * try_ * wob;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else {
      ctx.ellipse(0, 0, trx, try_, 0, 0, Math.PI * 2);
    }
    const coreGrad = ctx.createRadialGradient(-trx * 0.2, -try_ * 0.2, 2, 0, 0, Math.max(trx, try_));
    coreGrad.addColorStop(0, "#f8fafc");
    coreGrad.addColorStop(0.55, "#cbd5e1");
    coreGrad.addColorStop(1, "#64748b");
    ctx.fillStyle = coreGrad;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = t.color;
    ctx.stroke();
    ctx.restore();
    ctx.restore();

    return {
      tx, ty,
      x1: tx - trx * 1.25,
      y1: ty - try_ * 1.25,
      x2: tx + trx * 1.25,
      y2: ty + try_ * 1.25
    };
  }

  function renderChapter1(p, W, H) {
    const t = TUMORS[tumorKey];
    const growth = easeOutCubic(clamp(p * 1.35, 0.1, 1.0));
    const shift = tumorKey === "glioma" ? 0.9 : tumorKey === "meningioma" ? -0.55 : 0.0;
    const geom = drawBrainBase(W * 0.34, H * 0.52, 185, shift, 1.0, true, growth);

    // Animated proliferating cell ring
    const pulse = 0.5 + 0.5 * Math.sin(p * Math.PI * 6);
    ctx.strokeStyle = `rgba(251, 113, 133, ${0.35 + 0.45 * pulse})`;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.ellipse(geom.tx, geom.ty, (geom.x2 - geom.x1) * 0.58, (geom.y2 - geom.y1) * 0.58, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Right-side educational breakdown card
    drawRoundedRect(W * 0.58, 86, W * 0.38, 410, 14, "rgba(15, 23, 42, 0.88)", "#334155");
    ctx.fillStyle = t.color;
    ctx.font = "bold 20px Inter, Segoe UI, sans-serif";
    ctx.fillText(t.label, W * 0.605, 126);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px Inter, Segoe UI, sans-serif";
    wrapText(t.bioNote, W * 0.605, 160, W * 0.33, 22);

    const stages = [
      { label: "Stage A: Cellular Mutation", desc: "Uncontrolled mitosis forms a localized neoplastic nodule.", active: p >= 0.0 },
      { label: "Stage B: Angiogenesis & Core", desc: "Tumor recruits fragile blood vessels (leaky blood-brain barrier).", active: p >= 0.30 },
      { label: "Stage C: Edema & Mass Effect", desc: "Fluid leaks into parenchyma, shifting midline ventricles.", active: p >= 0.60 }
    ];
    stages.forEach((st, idx) => {
      const sy = 235 + idx * 80;
      drawRoundedRect(
        W * 0.605, sy, W * 0.33, 66, 10,
        st.active ? "rgba(30, 41, 59, 0.95)" : "rgba(15, 23, 42, 0.45)",
        st.active ? t.color : "#334155"
      );
      ctx.fillStyle = st.active ? "#f8fafc" : "#64748b";
      ctx.font = "bold 13.5px Inter, Segoe UI, sans-serif";
      ctx.fillText(st.label, W * 0.62, sy + 24);
      ctx.fillStyle = st.active ? "#cbd5e1" : "#475569";
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      ctx.fillText(st.desc, W * 0.62, sy + 46);
    });

    // Leader line to tumor
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(geom.x2, geom.ty);
    ctx.lineTo(W * 0.58, 126);
    ctx.stroke();
  }

  function renderChapter2(p, W, H) {
    const t = TUMORS[tumorKey];
    const seqs = [
      { name: "T1-Weighted", tag: "Anatomy Baseline", bright: 0.78, edema: false, coreTint: "#64748b", note: "Dark fluid, clear gray/white matter" },
      { name: "T1ce (+Gadolinium)", tag: "Active Tumor Core", bright: 0.95, edema: false, coreTint: "#f8fafc", note: "Bright enhancing core where BBB leaks" },
      { name: "T2-Weighted", tag: "Water & Edema", bright: 0.85, edema: true, coreTint: "#cbd5e1", note: "Bright CSF ventricles & swelling" },
      { name: "FLAIR", tag: "Clinical Triage", bright: 0.90, edema: true, coreTint: "#e2e8f0", note: "CSF suppressed; edema stands out" }
    ];

    const cols = 4;
    const cardW = (W - 90) / cols;
    seqs.forEach((sq, i) => {
      const cx = 36 + i * (cardW + 10) + cardW / 2;
      const cy = H * 0.48;
      const active = p >= i * 0.2;
      drawRoundedRect(cx - cardW / 2, 92, cardW, 390, 12, "rgba(15, 23, 42, 0.88)", active ? t.color : "#334155", active ? 2 : 1);
      ctx.fillStyle = active ? "#f8fafc" : "#64748b";
      ctx.font = "bold 15px Inter, Segoe UI, sans-serif";
      ctx.fillText(sq.name, cx - cardW / 2 + 16, 122);
      ctx.fillStyle = t.color;
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      ctx.fillText(sq.tag, cx - cardW / 2 + 16, 142);

      if (active) {
        drawBrainBase(cx, cy + 12, 92, 0.25, sq.bright, sq.edema, 1.0);
        // Animated RF sweep bar
        const sweepY = cy - 85 + ((p * 2.5 + i * 0.25) % 1) * 190;
        ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
        ctx.fillRect(cx - 88, sweepY, 176, 6);
      }

      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      wrapText(sq.note, cx - cardW / 2 + 16, 430, cardW - 32, 17);
    });
  }

  function renderChapter3(p, W, H) {
    const t = TUMORS[tumorKey];
    // Left: Raw -> CLAHE sweep
    drawRoundedRect(36, 95, 285, 385, 14, "rgba(15, 23, 42, 0.88)", "#38bdf8");
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 15px Inter, Segoe UI, sans-serif";
    ctx.fillText("1. CLAHE MRI Enhancement", 54, 124);
    drawBrainBase(178, 280, 108, 0.35, lerp(0.55, 1.15, clamp(p * 2, 0, 1)), true, 1.0);
    const barX = 68 + ((p * 1.4) % 1) * 220;
    ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
    ctx.fillRect(barX, 162, 3, 235);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "12px Inter, Segoe UI, sans-serif";
    ctx.fillText("Percentile Clip + CLAHE -> 640×640×3", 54, 456);

    // Middle: Backbone P3, P4, P5
    drawRoundedRect(350, 95, 350, 385, 14, "rgba(15, 23, 42, 0.88)", "#818cf8");
    ctx.fillStyle = "#818cf8";
    ctx.font = "bold 15px Inter, Segoe UI, sans-serif";
    ctx.fillText("2. Backbone (C2f / C3k2 + SPPF)", 368, 124);

    const levels = [
      { name: "P3: 80×80 (Stride 8)", role: "Small Pituitary / Fine Edges", y: 155, match: tumorKey === "pituitary" },
      { name: "P4: 40×40 (Stride 16)", role: "Medium Meningioma Shapes", y: 255, match: tumorKey === "meningioma" },
      { name: "P5: 20×20 (Stride 32)", role: "Large Glioma Context", y: 355, match: tumorKey === "glioma" }
    ];
    levels.forEach((lv, idx) => {
      const pulse = 0.5 + 0.5 * Math.sin(p * Math.PI * 6 - idx);
      drawRoundedRect(
        372, lv.y, 306, 76, 10,
        lv.match ? "rgba(56, 189, 248, 0.16)" : "rgba(30, 41, 59, 0.8)",
        lv.match ? t.color : "#334155",
        lv.match ? 2.2 : 1.2
      );
      ctx.fillStyle = lv.match ? t.color : "#f8fafc";
      ctx.font = "bold 13.5px Inter, Segoe UI, sans-serif";
      ctx.fillText(lv.name, 388, lv.y + 28);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      ctx.fillText(lv.role, 388, lv.y + 52);

      // Animated data packet
      const dotX = 321 + ((p * 2.2 + idx * 0.25) % 1) * 50;
      ctx.beginPath();
      ctx.arc(dotX, lv.y + 38, 4 + pulse * 2, 0, Math.PI * 2);
      ctx.fillStyle = "#38bdf8";
      ctx.fill();
    });

    // Right: PAN-FPN Neck Fusion
    drawRoundedRect(730, 95, 354, 385, 14, "rgba(15, 23, 42, 0.88)", "#c084fc");
    ctx.fillStyle = "#c084fc";
    ctx.font = "bold 15px Inter, Segoe UI, sans-serif";
    ctx.fillText("3. Bidirectional PAN-FPN Neck", 748, 124);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "12.5px Inter, Segoe UI, sans-serif";
    wrapText("Top-down FPN carries tumor semantics to P3; Bottom-up PAN carries sharp pixel coordinates back to P5.", 748, 152, 318, 18);

    // Animated bidirectional arrows
    const arrowProgress = (p * 1.8) % 1;
    drawRoundedRect(765, 215, 120, 195, 10, "rgba(30,41,59,0.8)", "#c084fc");
    ctx.fillStyle = "#f8fafc"; ctx.font = "bold 13px Inter, sans-serif";
    ctx.fillText("FPN Top-Down", 780, 244);
    ctx.fillStyle = "#94a3b8"; ctx.font = "12px Inter, sans-serif";
    ctx.fillText("Semantics ↓", 792, 268);
    ctx.beginPath();
    ctx.arc(825, 285 + arrowProgress * 105, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#c084fc"; ctx.fill();

    drawRoundedRect(925, 215, 120, 195, 10, "rgba(30,41,59,0.8)", "#34d399");
    ctx.fillStyle = "#f8fafc"; ctx.font = "bold 13px Inter, sans-serif";
    ctx.fillText("PAN Bottom-Up", 936, 244);
    ctx.fillStyle = "#94a3b8"; ctx.font = "12px Inter, sans-serif";
    ctx.fillText("Localization ↑", 942, 268);
    ctx.beginPath();
    ctx.arc(985, 390 - arrowProgress * 105, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#34d399"; ctx.fill();

    ctx.fillStyle = t.color;
    ctx.font = "bold 13px Inter, sans-serif";
    ctx.fillText("Active Scale: " + t.scaleTag, 748, 456);
  }

  function renderChapter4(p, W, H) {
    const t = TUMORS[tumorKey];
    const conv = easeOutCubic(clamp(p * 1.15, 0, 1));
    const geom = drawBrainBase(W * 0.31, H * 0.52, 175, 0.35, 1.0, true, 1.0);

    // Ground truth box (emerald dashed)
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(geom.x1, geom.y1, geom.x2 - geom.x1, geom.y2 - geom.y1);
    ctx.setLineDash([]);

    // Predicted box converging from offset initial guess
    const px1 = lerp(geom.x1 - 55, geom.x1, conv);
    const py1 = lerp(geom.y1 + 48, geom.y1, conv);
    const px2 = lerp(geom.x2 + 35, geom.x2, conv);
    const py2 = lerp(geom.y2 + 60, geom.y2, conv);
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 3;
    ctx.strokeRect(px1, py1, px2 - px1, py2 - py1);

    // Anchor-free (l, t, r, b) arrows from center
    const pcx = (px1 + px2) / 2, pcy = (py1 + py2) / 2;
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath(); ctx.arc(pcx, pcy, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(pcx, pcy); ctx.lineTo(px1, pcy);
    ctx.moveTo(pcx, pcy); ctx.lineTo(px2, pcy);
    ctx.moveTo(pcx, pcy); ctx.lineTo(pcx, py1);
    ctx.moveTo(pcx, pcy); ctx.lineTo(pcx, py2);
    ctx.stroke();

    // Right panel: CIoU meter + DFL distribution bars
    drawRoundedRect(W * 0.56, 90, W * 0.40, 395, 14, "rgba(15, 23, 42, 0.88)", "#334155");
    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 17px Inter, Segoe UI, sans-serif";
    ctx.fillText("Anchor-Free (l, t, r, b) + Loss Convergence", W * 0.585, 124);

    const iouVal = lerp(0.24, 0.93, conv);
    const ciouLoss = lerp(0.84, 0.08, conv);
    ctx.fillStyle = "#34d399";
    ctx.font = "bold 15px monospace";
    ctx.fillText(`IoU Overlap: ${iouVal.toFixed(2)}   |   CIoU Loss: ${ciouLoss.toFixed(2)}`, W * 0.585, 158);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "12.5px Inter, sans-serif";
    ctx.fillText("Distribution Focal Loss (DFL) — Edge Uncertainty Bins:", W * 0.585, 198);

    const bins = [0.02, 0.04, 0.08, 0.14, 0.34, 0.25, 0.08, 0.03, 0.02];
    const barW = 30;
    const baseChartY = 365;
    bins.forEach((b, i) => {
      const targetH = b * 290 * (0.4 + 0.6 * conv);
      const bx = W * 0.59 + i * 38;
      const highlight = i === 4 || i === 5;
      ctx.fillStyle = highlight ? "#34d399" : "#818cf8";
      ctx.fillRect(bx, baseChartY - targetH, barW, targetH);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px monospace";
      ctx.fillText(String(i), bx + 11, baseChartY + 18);
    });

    ctx.fillStyle = "#fbbf24";
    ctx.font = "12.5px Inter, sans-serif";
    ctx.fillText(`Blurry ${tumorKey} margins modeled softly across bins 4 & 5`, W * 0.585, 422);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("L_total = 7.5·L_CIoU + 1.5·L_DFL + 0.5·L_BCE", W * 0.585, 452);
  }

  function renderChapter5(p, W, H) {
    const t = TUMORS[tumorKey];
    const nmsPhase = clamp(p * 1.8, 0, 1);
    const xaiAlpha = clamp((p - 0.35) * 1.8, 0, 0.72);
    const geom = drawBrainBase(W * 0.34, H * 0.52, 185, 0.35, 1.0, true, 1.0);

    // XAI Heatmap glow over tumor
    if (xaiAlpha > 0) {
      const heat = ctx.createRadialGradient(geom.tx, geom.ty, 4, geom.tx, geom.ty, (geom.x2 - geom.x1) * 0.85);
      heat.addColorStop(0, `rgba(254, 240, 138, ${xaiAlpha})`);
      heat.addColorStop(0.35, `rgba(249, 115, 22, ${xaiAlpha * 0.85})`);
      heat.addColorStop(0.7, `rgba(192, 38, 211, ${xaiAlpha * 0.45})`);
      heat.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = heat;
      ctx.beginPath();
      ctx.arc(geom.tx, geom.ty, (geom.x2 - geom.x1) * 0.9, 0, Math.PI * 2);
      ctx.fill();
    }

    // Duplicate candidate boxes that fade out via NMS
    const dupAlpha = Math.max(0, 1 - nmsPhase * 1.4);
    if (dupAlpha > 0.02) {
      const offsets = [[-14, -10, 10, 12], [12, -16, 18, 6], [-8, 14, 15, 18]];
      offsets.forEach(([ox1, oy1, ox2, oy2]) => {
        ctx.strokeStyle = `rgba(251, 113, 133, ${dupAlpha})`;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(geom.x1 + ox1, geom.y1 + oy1, (geom.x2 - geom.x1) + ox2 - ox1, (geom.y2 - geom.y1) + oy2 - oy1);
      });
      ctx.setLineDash([]);
    }

    // Winning final bounding box
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 3;
    ctx.strokeRect(geom.x1, geom.y1, geom.x2 - geom.x1, geom.y2 - geom.y1);
    drawRoundedRect(geom.x1, geom.y1 - 24, 136, 22, 5, t.color, null);
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12.5px Inter, Segoe UI, sans-serif";
    ctx.fillText(`${tumorKey.toUpperCase()} ${t.conf.toFixed(2)}`, geom.x1 + 8, geom.y1 - 8);

    // Right clinical summary card
    drawRoundedRect(W * 0.58, 90, W * 0.38, 395, 14, "rgba(15, 23, 42, 0.88)", "#34d399");
    ctx.fillStyle = "#34d399";
    ctx.font = "bold 18px Inter, Segoe UI, sans-serif";
    ctx.fillText("Final Clinical Output & XAI Verification", W * 0.605, 126);

    const rows = [
      ["1. Candidate Boxes", nmsPhase < 0.8 ? "4 overlapping boxes" : "3 suppressed (IoU > 0.45)"],
      ["2. Winning Detection", `${t.label} (${(t.conf * 100).toFixed(0)}%)`],
      ["3. Active Feature Scale", t.scaleTag],
      ["4. XAI Saliency Focus", "Aligned on tumor core & margin"],
      ["5. Clinical Guardrail", "Decision support -> Radiologist review"]
    ];
    rows.forEach(([k, v], idx) => {
      const ry = 165 + idx * 58;
      drawRoundedRect(W * 0.605, ry, W * 0.33, 46, 8, "rgba(30, 41, 59, 0.85)", "#334155");
      ctx.fillStyle = "#94a3b8"; ctx.font = "11.5px Inter, sans-serif";
      ctx.fillText(k, W * 0.62, ry + 18);
      ctx.fillStyle = "#f8fafc"; ctx.font = "bold 13px Inter, sans-serif";
      ctx.fillText(v, W * 0.62, ry + 36);
    });
  }

  function wrapText(text, x, y, maxWidth, lineHeight) {
    const words = text.split(" ");
    let line = "";
    let cy = y;
    for (let n = 0; n < words.length; n++) {
      const testLine = line + words[n] + " ";
      if (ctx.measureText(testLine).width > maxWidth && n > 0) {
        ctx.fillText(line.trim(), x, cy);
        line = words[n] + " ";
        cy += lineHeight;
      } else {
        line = testLine;
      }
    }
    if (line) ctx.fillText(line.trim(), x, cy);
  }

  function getChapter(tSec) {
    return CHAPTERS.find(c => tSec >= c.start && tSec < c.end) || CHAPTERS[CHAPTERS.length - 1];
  }

  function speakChapter(ch) {
    if (!narrationEnabled || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(ch.narration);
    utter.rate = Math.min(1.4, Math.max(0.8, speed));
    window.speechSynthesis.speak(utter);
  }

  function drawFrame() {
    if (!canvas || !ctx) return;
    const W = 1120, H = 560;
    ctx.clearRect(0, 0, W, H);

    // Background gradient
    const bg = ctx.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, "#070c18");
    bg.addColorStop(1, "#0f172a");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    const ch = getChapter(currentTime);
    const localProgress = (currentTime - ch.start) / (ch.end - ch.start);

    // Top banner inside canvas
    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 20px Inter, Segoe UI, sans-serif";
    ctx.fillText(ch.title, 36, 42);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13.5px Inter, Segoe UI, sans-serif";
    ctx.fillText(ch.subtitle, 36, 66);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 13px monospace";
    ctx.fillText(`00:${String(Math.floor(currentTime)).padStart(2, "0")} / 00:${TOTAL_DURATION}`, W - 150, 42);

    if (ch.id === 0) renderChapter1(localProgress, W, H);
    else if (ch.id === 1) renderChapter2(localProgress, W, H);
    else if (ch.id === 2) renderChapter3(localProgress, W, H);
    else if (ch.id === 3) renderChapter4(localProgress, W, H);
    else renderChapter5(localProgress, W, H);

    // Bottom subtitle bar inside video frame
    drawRoundedRect(36, H - 52, W - 72, 36, 8, "rgba(15, 23, 42, 0.9)", "#334155");
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "12.5px Inter, Segoe UI, sans-serif";
    ctx.fillText(ch.narration, 52, H - 30);

    // Sync external UI controls
    const scrub = document.getElementById("vid-scrubber");
    const timeLbl = document.getElementById("vid-time");
    if (scrub) scrub.value = currentTime.toFixed(2);
    if (timeLbl) timeLbl.textContent = `0:${String(Math.floor(currentTime)).padStart(2, "0")} / 0:${TOTAL_DURATION}`;

    document.querySelectorAll(".vid-chapter-btn").forEach((b, idx) => {
      b.classList.toggle("active", idx === ch.id);
    });

    if (ch.id !== lastSpokenChapter) {
      lastSpokenChapter = ch.id;
      if (playing) speakChapter(ch);
    }
  }

  function tick(ts) {
    if (lastFrameTs !== null && playing) {
      const dt = (ts - lastFrameTs) / 1000.0;
      currentTime += dt * speed;
      if (currentTime >= TOTAL_DURATION) currentTime = 0;
    }
    lastFrameTs = ts;
    drawFrame();
    requestAnimationFrame(tick);
  }

  window.initTumorVideoVisualizer = function () {
    canvas = document.getElementById("tumor-video-canvas");
    if (!canvas) return;
    ctx = canvas.getContext("2d");

    const playBtn = document.getElementById("vid-play-btn");
    const scrub = document.getElementById("vid-scrubber");
    const speedSel = document.getElementById("vid-speed");
    const narrBtn = document.getElementById("vid-narr-btn");
    const exportBtn = document.getElementById("vid-export-btn");

    playBtn.onclick = () => {
      playing = !playing;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
      if (!playing && "speechSynthesis" in window) window.speechSynthesis.cancel();
      if (playing) speakChapter(getChapter(currentTime));
    };

    scrub.oninput = (e) => {
      currentTime = parseFloat(e.target.value);
      lastSpokenChapter = -1;
      drawFrame();
    };

    speedSel.onchange = (e) => { speed = parseFloat(e.target.value); };

    narrBtn.onclick = () => {
      narrationEnabled = !narrationEnabled;
      narrBtn.textContent = narrationEnabled ? "🔊 Voice On" : "🔇 Voice Off";
      if (!narrationEnabled && "speechSynthesis" in window) window.speechSynthesis.cancel();
      else speakChapter(getChapter(currentTime));
    };

    document.querySelectorAll(".vid-tumor-btn").forEach(btn => {
      btn.onclick = () => {
        tumorKey = btn.dataset.tumor;
        document.querySelectorAll(".vid-tumor-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        drawFrame();
      };
    });

    document.querySelectorAll(".vid-chapter-btn").forEach((btn, idx) => {
      btn.onclick = () => {
        currentTime = CHAPTERS[idx].start + 0.05;
        lastSpokenChapter = -1;
        drawFrame();
      };
    });

    exportBtn.onclick = () => {
      if (!("MediaRecorder" in window) || !canvas.captureStream) {
        alert("Video export is not supported in this browser.");
        return;
      }
      if (recorder && recorder.state === "recording") {
        recorder.stop();
        return;
      }
      recordedChunks = [];
      const stream = canvas.captureStream(30);
      recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
      recorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
      recorder.onstop = () => {
        const blob = new Blob(recordedChunks, { type: "video/webm" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `brain_tumor_${tumorKey}_yolo_explainer.webm`;
        a.click();
        exportBtn.textContent = "⬇ Record & Save (.webm)";
      };
      currentTime = 0;
      playing = true;
      playBtn.textContent = "⏸ Pause";
      recorder.start();
      exportBtn.textContent = "⏹ Stop & Save Video";
    };

    requestAnimationFrame(tick);
  };
})();
