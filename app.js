let gnnWeights = null;
let baseWeights = null;
let upfdSamples = [];
let realCentroid = null;
let fakeCentroid = null;
let animTimer = null;
let simState = { x: [], edgeIndex: [[], []], root: 0, positions: [], topo: "auto", lastSummary: null };

const PRESETS = {
  viral_fake: {
    text: "BREAKING: Secret bank freeze tonight! Withdraw all cash immediately before 10 PM — share with everyone!",
    topo: "echo_burst"
  },
  organic_real: {
    text: "ISRO confirms telemetry lock for meteorological observation satellite following morning launch window.",
    topo: "organic_tree"
  },
  bot_burst: {
    text: "SHOCKING EXPOSED: Celebrity 100% miracle cure BANNED by doctors — forward before deleted!",
    topo: "bot_chain"
  }
};

// --- 1. PyTorch Geometric GraphSAGE & Baseline Inference ---
function sageConv(x, edgeIndex, wL, bL, wR, applyRelu) {
  const n = x.length;
  const inDim = x[0].length;
  const outDim = wL.length;

  const neighSum = Array.from({ length: n }, () => new Float32Array(inDim));
  const deg = new Int32Array(n);

  const srcList = edgeIndex[0];
  const dstList = edgeIndex[1];
  for (let e = 0; e < srcList.length; e++) {
    const s = srcList[e];
    const t = dstList[e];
    const xs = x[s];
    const sumT = neighSum[t];
    for (let d = 0; d < inDim; d++) sumT[d] += xs[d];
    deg[t]++;
  }

  const out = Array.from({ length: n }, () => new Float32Array(outDim));
  for (let i = 0; i < n; i++) {
    const xi = x[i];
    const sumI = neighSum[i];
    const dI = deg[i];
    const outI = out[i];

    for (let o = 0; o < outDim; o++) {
      const rowL = wL[o];
      const rowR = wR[o];
      let val = bL[o];
      for (let d = 0; d < inDim; d++) {
        const meanNeigh = dI > 0 ? sumI[d] / dI : 0;
        val += rowL[d] * meanNeigh + rowR[d] * xi[d];
      }
      outI[o] = applyRelu ? Math.max(0, val) : val;
    }
  }
  return out;
}

function softmax(logits) {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function predictGraphSAGE(x, edgeIndex) {
  if (!gnnWeights || x.length === 0) return [0.5, 0.5];
  const h1 = sageConv(
    x,
    edgeIndex,
    gnnWeights["conv1.lin_l.weight"],
    gnnWeights["conv1.lin_l.bias"],
    gnnWeights["conv1.lin_r.weight"],
    true
  );
  const h2 = sageConv(
    h1,
    edgeIndex,
    gnnWeights["conv2.lin_l.weight"],
    gnnWeights["conv2.lin_l.bias"],
    gnnWeights["conv2.lin_r.weight"],
    true
  );

  const n = h2.length;
  const hidDim = h2[0].length;
  const pooled = new Float32Array(hidDim);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < hidDim; d++) pooled[d] += h2[i][d];
  }
  for (let d = 0; d < hidDim; d++) pooled[d] /= n;

  const linW = gnnWeights["lin.weight"];
  const linB = gnnWeights["lin.bias"];
  const logits = linW.map((row, c) => {
    let sum = linB[c];
    for (let d = 0; d < hidDim; d++) sum += row[d] * pooled[d];
    return sum;
  });
  return softmax(logits);
}

function predictBaseline(x) {
  if (!baseWeights || x.length === 0) return [0.5, 0.5];
  const n = x.length;
  const inDim = x[0].length;
  const meanX = new Float32Array(inDim);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < inDim; d++) meanX[d] += x[i][d];
  }
  for (let d = 0; d < inDim; d++) meanX[d] /= n;

  const fc1W = baseWeights["fc1.weight"];
  const fc1B = baseWeights["fc1.bias"];
  const hid = fc1W.map((row, o) => {
    let sum = fc1B[o];
    for (let d = 0; d < inDim; d++) sum += row[d] * meanX[d];
    return Math.max(0, sum);
  });

  const fc2W = baseWeights["fc2.weight"];
  const fc2B = baseWeights["fc2.bias"];
  const logits = fc2W.map((row, c) => {
    let sum = fc2B[c];
    for (let d = 0; d < hid.length; d++) sum += row[d] * hid[d];
    return sum;
  });
  return softmax(logits);
}

// --- 2. Graph BFS, Hop Truncation & Radial Canvas ---
function bfsDepth(edgeIndex, nNodes, root) {
  const adj = Array.from({ length: nNodes }, () => []);
  for (let e = 0; e < edgeIndex[0].length; e++) {
    adj[edgeIndex[0][e]].push(edgeIndex[1][e]);
  }
  const depth = new Int32Array(nNodes).fill(-1);
  depth[root] = 0;
  const queue = [root];
  let head = 0;
  while (head < queue.length) {
    const u = queue[head++];
    for (const v of adj[u]) {
      if (depth[v] < 0) {
        depth[v] = depth[u] + 1;
        queue.push(v);
      }
    }
  }
  return depth;
}

function truncateGraph(x, edgeIndex, depth, maxK) {
  const keep = depth.map((d) => (maxK === null ? d >= 0 : d >= 0 && d <= maxK));
  const newId = new Int32Array(x.length).fill(-1);
  const xNew = [];
  for (let i = 0; i < x.length; i++) {
    if (keep[i]) {
      newId[i] = xNew.length;
      xNew.push(x[i]);
    }
  }
  const srcNew = [];
  const dstNew = [];
  for (let e = 0; e < edgeIndex[0].length; e++) {
    const s = edgeIndex[0][e];
    const t = edgeIndex[1][e];
    if (keep[s] && keep[t]) {
      srcNew.push(newId[s]);
      dstNew.push(newId[t]);
    }
  }
  return { xNew, edgeIndexNew: [srcNew, dstNew], keep };
}

function drawRadialGraph(canvas, depth, edgeIndex, keep, root) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const n = depth.length;
  let maxD = 1;
  for (let i = 0; i < n; i++) if (depth[i] > maxD) maxD = depth[i];

  const cx = w / 2;
  const cy = h / 2;
  const maxR = Math.min(w, h) * 0.41;

  for (let d = 1; d <= maxD; d++) {
    ctx.beginPath();
    ctx.arc(cx, cy, (d / maxD) * maxR, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const pos = Array.from({ length: n }, () => [cx, cy]);
  for (let d = 1; d <= maxD; d++) {
    const ring = [];
    for (let i = 0; i < n; i++) if (depth[i] === d) ring.push(i);
    const r = (d / maxD) * maxR;
    ring.forEach((nodeIdx, idx) => {
      const angle = (idx / ring.length) * Math.PI * 2 + d * 0.45;
      pos[nodeIdx] = [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
    });
  }

  for (let e = 0; e < edgeIndex[0].length; e++) {
    const s = edgeIndex[0][e];
    const t = edgeIndex[1][e];
    if (s >= t) continue;
    const bothVisible = keep[s] && keep[t];
    ctx.beginPath();
    ctx.moveTo(pos[s][0], pos[s][1]);
    ctx.lineTo(pos[t][0], pos[t][1]);
    ctx.strokeStyle = bothVisible ? "rgba(56, 189, 248, 0.28)" : "rgba(71, 85, 105, 0.12)";
    ctx.lineWidth = bothVisible ? 1.1 : 0.7;
    ctx.stroke();
  }

  for (let i = 0; i < n; i++) {
    if (i === root) continue;
    const visible = keep[i];
    ctx.beginPath();
    ctx.arc(pos[i][0], pos[i][1], visible ? 4.2 : 2.8, 0, Math.PI * 2);
    if (!visible) {
      ctx.fillStyle = "#1e293b";
    } else {
      ctx.fillStyle = depth[i] === 1 ? "#38bdf8" : "#c084fc";
    }
    ctx.fill();
  }

  ctx.beginPath();
  ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
  ctx.fillStyle = "#f43f5e";
  ctx.fill();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  return pos;
}

// --- 3. Claim Analysis & Cascade Simulation ---
function computeSensationalScore(text) {
  const lower = text.toLowerCase();
  const triggers = [
    "breaking", "secret", "urgent", "forward", "share immediately", "banned",
    "exposed", "shocking", "100%", "miracle", "freeze", "hoax", "conspiracy", "alert"
  ];
  let hits = 0;
  triggers.forEach((w) => {
    if (lower.includes(w)) hits++;
  });
  const exclam = (text.match(/!/g) || []).length;
  const capsWords = (text.match(/\b[A-Z]{4,}\b/g) || []).length;
  return {
    score: Math.min(1, 0.15 + hits * 0.16 + exclam * 0.06 + capsWords * 0.07),
    hits,
    exclam,
    capsWords
  };
}

function buildCascadeFromClaim(text, forcedTopo = null) {
  const { score: claimRisk } = computeSensationalScore(text);
  const topo = forcedTopo || (claimRisk >= 0.55 ? "echo_burst" : "organic_tree");
  const topoBias = topo === "bot_chain" ? 0.85 : topo === "echo_burst" ? 0.72 : 0.22;
  const blendFake = Math.min(0.98, Math.max(0.05, 0.55 * claimRisk + 0.45 * topoBias));

  const dim = realCentroid ? realCentroid.length : 300;
  const makeNodeVec = (noiseScale) =>
    Array.from({ length: dim }, (_, d) => {
      const rVal = realCentroid ? realCentroid[d] : 0;
      const fVal = fakeCentroid ? fakeCentroid[d] : 0.5;
      return (1 - blendFake) * rVal + blendFake * fVal + (Math.random() - 0.5) * noiseScale;
    });

  const x = [makeNodeVec(0.02)];
  const src = [];
  const dst = [];
  const addUndirected = (u, v) => {
    src.push(u, v);
    dst.push(v, u);
  };

  if (topo === "bot_chain") {
    for (let i = 1; i <= 22; i++) {
      x.push(makeNodeVec(0.03));
      addUndirected(0, i);
    }
    for (let i = 23; i <= 30; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(1 + (i % 4), i);
    }
  } else if (topo === "echo_burst") {
    for (let i = 1; i <= 9; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(0, i);
    }
    for (let i = 10; i <= 26; i++) {
      x.push(makeNodeVec(0.05));
      addUndirected(1 + (i % 6), i);
    }
    for (let i = 27; i <= 36; i++) {
      x.push(makeNodeVec(0.05));
      addUndirected(10 + (i % 8), i);
    }
  } else {
    for (let i = 1; i <= 6; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(0, i);
    }
    for (let i = 7; i <= 16; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(1 + (i % 6), i);
    }
    for (let i = 17; i <= 24; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(7 + (i % 8), i);
    }
  }

  simState = { x, edgeIndex: [src, dst], root: 0, positions: [], topo, lastSummary: null };
}

function renderResult(claimText, maxK = null) {
  const depth = bfsDepth(simState.edgeIndex, simState.x.length, simState.root);
  const { xNew, edgeIndexNew, keep } = truncateGraph(simState.x, simState.edgeIndex, depth, maxK);

  const gnnProbs = predictGraphSAGE(xNew, edgeIndexNew);
  const baseProbs = predictBaseline(xNew);

  const riskPct = Math.round(gnnProbs[1] * 100);
  const isFake = gnnProbs[1] >= 0.5;
  const visibleNodes = xNew.length;
  const visibleEdges = Math.round(edgeIndexNew[0].length / 2);

  document.getElementById("resultCard").classList.remove("hidden");

  const badge = document.getElementById("verdictBadge");
  badge.className = `status-badge ${isFake ? "fake" : "real"}`;
  badge.textContent = isFake ? `Suspicious / Fake • ${riskPct}% Risk` : `Verified • Credible Pattern`;

  const hopTag = maxK === null ? `${visibleNodes} nodes • ${visibleEdges} links` : `Hop ${maxK} • ${visibleNodes}/${simState.x.length} nodes`;
  document.getElementById("networkMeta").textContent = hopTag;

  const hop1Count = Array.from(depth).filter((d) => d === 1).length;
  const branchingRatio = (hop1Count / Math.max(1, visibleNodes - 1)).toFixed(2);
  const gnnShift = ((gnnProbs[1] - baseProbs[1]) * 100).toFixed(1);
  const lex = computeSensationalScore(claimText);

  const reasons = [];
  if (isFake) {
    reasons.push(`Propagation structure matches viral misinformation cascades (${riskPct}% GraphSAGE risk score).`);
    if (lex.hits > 0 || lex.exclam > 0) {
      reasons.push("Contains high-urgency or sensational framing commonly found in unverified forwards.");
    }
    reasons.push(`1-hop share amplification ratio is ${branchingRatio} (${gnnShift >= 0 ? "+" : ""}${gnnShift}% shift over text-only baseline).`);
  } else {
    reasons.push(`Balanced discussion tree with low burst amplification (branching ratio ${branchingRatio}).`);
    reasons.push("Neutral phrasing without urgent forwarding triggers or bot-like star bursts.");
  }

  simState.lastSummary = { isFake, riskPct, nodesCount: visibleNodes, edgesCount: visibleEdges, reasons };
  document.getElementById("reasonList").innerHTML = reasons.map((r) => `<li>${r}</li>`).join("");
  simState.positions = drawRadialGraph(document.getElementById("simCanvas"), depth, simState.edgeIndex, keep, simState.root);
}

// --- 4. CSV / JSON Graph Upload ---
function loadCustomEdgeList(edges, claimText) {
  const nodeMap = new Map();
  const getId = (label) => {
    const key = String(label).trim();
    if (!nodeMap.has(key)) nodeMap.set(key, nodeMap.size);
    return nodeMap.get(key);
  };

  const outDeg = new Map();
  const inDeg = new Map();
  const rawPairs = edges.map(([u, v]) => {
    const a = getId(u);
    const b = getId(v);
    outDeg.set(a, (outDeg.get(a) || 0) + 1);
    inDeg.set(b, (inDeg.get(b) || 0) + 1);
    return [a, b];
  });

  let root = 0;
  let bestScore = -1;
  for (let i = 0; i < nodeMap.size; i++) {
    const score = (inDeg.get(i) || 0) === 0 ? 1000 + (outDeg.get(i) || 0) : (outDeg.get(i) || 0);
    if (score > bestScore) {
      bestScore = score;
      root = i;
    }
  }

  const n = nodeMap.size;
  const claimRisk = computeSensationalScore(claimText).score;
  const branching = n > 1 ? (outDeg.get(root) || 1) / (n - 1) : 0.5;
  const blendFake = Math.min(0.96, Math.max(0.08, 0.5 * claimRisk + 0.5 * branching));

  const dim = realCentroid.length;
  const x = Array.from({ length: n }, () =>
    Array.from({ length: dim }, (_, d) => {
      const base = (1 - blendFake) * realCentroid[d] + blendFake * fakeCentroid[d];
      return base + (Math.random() - 0.5) * 0.035;
    })
  );

  const src = [];
  const dst = [];
  rawPairs.forEach(([a, b]) => {
    if (a !== b) {
      src.push(a, b);
      dst.push(b, a);
    }
  });

  simState = { x, edgeIndex: [src, dst], root, positions: [], topo: "custom", lastSummary: null };
  renderResult(claimText);
}

// --- 5. Initialization & Events ---
async function init() {
  const [gnnRes, baseRes, sampRes] = await Promise.all([
    fetch("web_data/gnn_weights.json"),
    fetch("web_data/baseline_weights.json"),
    fetch("web_data/samples.json")
  ]);

  gnnWeights = await gnnRes.json();
  baseWeights = await baseRes.json();
  upfdSamples = await sampRes.json();

  const dim = upfdSamples[0].x[0].length;
  realCentroid = new Float32Array(dim);
  fakeCentroid = new Float32Array(dim);
  let rCount = 0;
  let fCount = 0;
  upfdSamples.forEach((s) => {
    s.x.forEach((vec) => {
      if (s.y === 0) {
        for (let d = 0; d < dim; d++) realCentroid[d] += vec[d];
        rCount++;
      } else {
        for (let d = 0; d < dim; d++) fakeCentroid[d] += vec[d];
        fCount++;
      }
    });
  });
  for (let d = 0; d < dim; d++) {
    realCentroid[d] /= Math.max(1, rCount);
    fakeCentroid[d] /= Math.max(1, fCount);
  }

  bindEvents();
}

function stopAnimation() {
  if (animTimer) {
    clearInterval(animTimer);
    animTimer = null;
  }
}

function bindEvents() {
  const input = document.getElementById("claimInput");

  const runAnalysis = (forcedTopo = null) => {
    stopAnimation();
    const text = input.value.trim();
    if (!text) return;
    buildCascadeFromClaim(text, forcedTopo);
    renderResult(text);
  };

  document.getElementById("analyzeBtn").addEventListener("click", () => runAnalysis());
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runAnalysis();
    }
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = PRESETS[chip.dataset.preset];
      input.value = p.text;
      document.getElementById("filePill").classList.add("hidden");
      runAnalysis(p.topo);
    });
  });

  document.getElementById("animateBtn").addEventListener("click", () => {
    if (!simState.x.length) return;
    stopAnimation();
    const depth = bfsDepth(simState.edgeIndex, simState.x.length, simState.root);
    let maxD = 1;
    for (let i = 0; i < depth.length; i++) if (depth[i] > maxD) maxD = depth[i];

    let step = 0;
    renderResult(input.value, step);
    animTimer = setInterval(() => {
      step++;
      if (step > maxD) {
        stopAnimation();
        renderResult(input.value, null);
        return;
      }
      renderResult(input.value, step);
    }, 650);
  });

  document.getElementById("addShareBtn").addEventListener("click", () => {
    if (!simState.x.length) return;
    stopAnimation();
    const parent = Math.floor(Math.random() * simState.x.length);
    const newIdx = simState.x.length;
    const noisy = simState.x[parent].map((v) => v + (Math.random() - 0.5) * 0.04);
    simState.x.push(noisy);
    simState.edgeIndex[0].push(parent, newIdx);
    simState.edgeIndex[1].push(newIdx, parent);
    renderResult(input.value);
  });

  document.getElementById("simCanvas").addEventListener("click", (e) => {
    if (!simState.positions.length) return;
    stopAnimation();
    const canvas = e.target;
    const rect = canvas.getBoundingClientRect();
    const clickX = (e.clientX - rect.left) * (canvas.width / rect.width);
    const clickY = (e.clientY - rect.top) * (canvas.height / rect.height);

    let closest = 0;
    let bestDist = Infinity;
    simState.positions.forEach(([px, py], idx) => {
      const dist = Math.hypot(px - clickX, py - clickY);
      if (dist < bestDist) {
        bestDist = dist;
        closest = idx;
      }
    });

    if (bestDist < 36) {
      const newIdx = simState.x.length;
      const noisy = simState.x[closest].map((v) => v + (Math.random() - 0.5) * 0.04);
      simState.x.push(noisy);
      simState.edgeIndex[0].push(closest, newIdx);
      simState.edgeIndex[1].push(newIdx, closest);
      renderResult(input.value);
    }
  });

  document.getElementById("graphFileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopAnimation();
    const text = await file.text();
    document.getElementById("fileNameLabel").textContent = file.name;
    document.getElementById("filePill").classList.remove("hidden");

    if (!input.value.trim()) {
      input.value = `Uploaded cascade graph: ${file.name}`;
    }

    try {
      let edges = [];
      if (file.name.endsWith(".json")) {
        const data = JSON.parse(text);
        edges = Array.isArray(data.edges)
          ? data.edges
          : data.map((row) => (Array.isArray(row) ? row : [row.source, row.target]));
      } else {
        text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).forEach((line, idx) => {
          const parts = line.split(/[,\t;]+/).map((p) => p.trim());
          if (idx === 0 && isNaN(Number(parts[0])) && parts[0].toLowerCase() === "source") return;
          if (parts.length >= 2) edges.push([parts[0], parts[1]]);
        });
      }
      if (edges.length) loadCustomEdgeList(edges, input.value);
    } catch (err) {
      console.error("Invalid graph file", err);
    }
    e.target.value = "";
  });

  document.getElementById("removeFileBtn").addEventListener("click", () => {
    stopAnimation();
    document.getElementById("filePill").classList.add("hidden");
    input.value = "";
    document.getElementById("resultCard").classList.add("hidden");
  });

  document.getElementById("resetBtn").addEventListener("click", () => {
    stopAnimation();
    input.value = "";
    document.getElementById("filePill").classList.add("hidden");
    document.getElementById("resultCard").classList.add("hidden");
    input.focus();
  });

  document.getElementById("saveCardBtn").addEventListener("click", () => {
    if (!simState.lastSummary) return;
    const graphCanvas = document.getElementById("simCanvas");
    const out = document.createElement("canvas");
    out.width = 760;
    out.height = 360;
    const ctx = out.getContext("2d");

    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 2;
    ctx.strokeRect(14, 14, out.width - 28, out.height - 28);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 20px Segoe UI, sans-serif";
    ctx.fillText("TruthNode — Cascade Verification", 36, 54);

    const { isFake, riskPct, nodesCount, edgesCount, reasons } = simState.lastSummary;
    ctx.fillStyle = isFake ? "#f43f5e" : "#22c55e";
    ctx.font = "bold 24px Segoe UI, sans-serif";
    ctx.fillText(isFake ? `Suspicious / Fake • ${riskPct}% Risk` : "Verified • Credible Pattern", 36, 100);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px Segoe UI, sans-serif";
    ctx.fillText(`GraphSAGE GNN | ${nodesCount} nodes · ${edgesCount} links`, 36, 132);

    ctx.fillStyle = "#cbd5e1";
    reasons.slice(0, 2).forEach((r, i) => {
      ctx.fillText(`• ${r.slice(0, 52)}`, 36, 182 + i * 32);
    });

    ctx.drawImage(graphCanvas, 470, 44, 260, 260);

    const link = document.createElement("a");
    link.download = "truthnode-check.png";
    link.href = out.toDataURL("image/png");
    link.click();
  });
}

init();