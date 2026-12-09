let gnnWeights = null;
let baseWeights = null;
let upfdSamples = [];
let upfdMetrics = null;
let realCentroid = null;
let fakeCentroid = null;

// --- 1. Exact PyTorch Geometric GraphSAGE & Baseline Inference ---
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
    for (let d = 0; d < inDim; d++) {
      sumT[d] += xs[d];
    }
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

// --- 2. Graph BFS, Truncation & Radial Layout ---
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
  const maxR = Math.min(w, h) * 0.42;

  // Draw concentric hop guide rings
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

  // Draw edges
  for (let e = 0; e < edgeIndex[0].length; e++) {
    const s = edgeIndex[0][e];
    const t = edgeIndex[1][e];
    if (s >= t) continue;
    const bothVisible = keep[s] && keep[t];
    ctx.beginPath();
    ctx.moveTo(pos[s][0], pos[s][1]);
    ctx.lineTo(pos[t][0], pos[t][1]);
    ctx.strokeStyle = bothVisible ? "rgba(56, 189, 248, 0.28)" : "rgba(71, 85, 105, 0.15)";
    ctx.lineWidth = bothVisible ? 1.2 : 0.7;
    ctx.stroke();
  }

  // Draw nodes
  for (let i = 0; i < n; i++) {
    if (i === root) continue;
    const visible = keep[i];
    ctx.beginPath();
    ctx.arc(pos[i][0], pos[i][1], visible ? 4.5 : 3.2, 0, Math.PI * 2);
    if (!visible) {
      ctx.fillStyle = "#334155";
    } else if (depth[i] === 1) {
      ctx.fillStyle = "#38bdf8";
    } else {
      ctx.fillStyle = "#c084fc";
    }
    ctx.fill();
  }

  // Draw root star
  ctx.beginPath();
  ctx.arc(cx, cy, 8, 0, Math.PI * 2);
  ctx.fillStyle = "#f43f5e";
  ctx.fill();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  return pos;
}

// --- 3. Live Claim & Custom Propagation Studio ---
let simState = { x: [], edgeIndex: [[], []], root: 0, positions: [] };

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
  return Math.min(1, 0.15 + hits * 0.16 + exclam * 0.06 + capsWords * 0.07);
}

function buildSimulatedCascade(text, topology) {
  const claimRisk = computeSensationalScore(text);
  const topoBias = topology === "bot_chain" ? 0.85 : topology === "echo_burst" ? 0.72 : 0.22;
  const blendFake = Math.min(0.98, Math.max(0.05, 0.55 * claimRisk + 0.45 * topoBias));

  const dim = realCentroid.length;
  const makeNodeVec = (noiseScale) =>
    Array.from({ length: dim }, (_, d) => {
      const base = (1 - blendFake) * realCentroid[d] + blendFake * fakeCentroid[d];
      return base + (Math.random() - 0.5) * noiseScale;
    });

  const x = [makeNodeVec(0.02)];
  const src = [];
  const dst = [];
  const addUndirected = (u, v) => {
    src.push(u, v);
    dst.push(v, u);
  };

  if (topology === "bot_chain") {
    // High 1-hop burst (24 direct bot retweets) + few 2-hop relays
    for (let i = 1; i <= 24; i++) {
      x.push(makeNodeVec(0.03));
      addUndirected(0, i);
    }
    for (let i = 25; i <= 32; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(1 + (i % 4), i);
    }
  } else if (topology === "echo_burst") {
    // Multi-level echo-chamber cascade
    for (let i = 1; i <= 10; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(0, i);
    }
    for (let i = 11; i <= 30; i++) {
      x.push(makeNodeVec(0.05));
      addUndirected(1 + (i % 6), i);
    }
    for (let i = 31; i <= 42; i++) {
      x.push(makeNodeVec(0.05));
      addUndirected(11 + (i % 8), i);
    }
  } else {
    // Organic balanced tree
    for (let i = 1; i <= 6; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(0, i);
    }
    for (let i = 7; i <= 18; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(1 + (i % 6), i);
    }
    for (let i = 19; i <= 26; i++) {
      x.push(makeNodeVec(0.04));
      addUndirected(7 + (i % 10), i);
    }
  }

  simState = { x, edgeIndex: [src, dst], root: 0, positions: [] };
}

function updateStudioUI() {
  const sliderVal = Number(document.getElementById("simHopSlider").value);
  const maxK = sliderVal === 4 ? null : sliderVal;
  document.getElementById("simHopLabel").textContent = maxK === null ? "Full Cascade" : `Hop K = ${maxK}`;

  const depth = bfsDepth(simState.edgeIndex, simState.x.length, 0);
  const { xNew, edgeIndexNew, keep } = truncateGraph(simState.x, simState.edgeIndex, depth, maxK);

  const gnnProbs = predictGraphSAGE(xNew, edgeIndexNew);
  const baseProbs = predictBaseline(xNew);

  const fakePct = (gnnProbs[1] * 100).toFixed(1);
  const realPct = (gnnProbs[0] * 100).toFixed(1);
  const baseFakePct = (baseProbs[1] * 100).toFixed(1);
  const isFake = gnnProbs[1] >= 0.5;

  const verdictEl = document.getElementById("simVerdict");
  verdictEl.textContent = isFake ? "SUSPICIOUS / FAKE PATTERN" : "ORGANIC / REAL PATTERN";
  verdictEl.className = `verdict ${isFake ? "fake" : "real"}`;

  const riskNum = document.getElementById("simRiskScore");
  riskNum.textContent = `${Math.round(gnnProbs[1] * 100)}%`;
  riskNum.style.color = isFake ? "#f43f5e" : "#22c55e";

  document.getElementById("simRealPct").textContent = `${realPct}%`;
  document.getElementById("simRealBar").style.width = `${realPct}%`;
  document.getElementById("simFakePct").textContent = `${fakePct}%`;
  document.getElementById("simFakeBar").style.width = `${fakePct}%`;
  document.getElementById("simBasePct").textContent = `${baseFakePct}%`;
  document.getElementById("simBaseBar").style.width = `${baseFakePct}%`;

  const visibleNodes = keep.filter(Boolean).length;
  const visibleEdges = edgeIndexNew[0].length / 2;
  document.getElementById("simNodeBadge").textContent = `${visibleNodes} / ${simState.x.length} Nodes · ${visibleEdges} Links`;

  const hop1Count = Array.from(depth).filter((d) => d === 1).length;
  const branchingRatio = (hop1Count / Math.max(1, visibleNodes - 1)).toFixed(2);
  document.getElementById("simExplainBox").innerHTML = `
    <strong>Structural Explainability:</strong> Viewing <b>${visibleNodes}</b> nodes (${Math.round((visibleNodes / simState.x.length) * 100)}% of cascade). 
    Direct 1-hop amplification ratio is <b>${branchingRatio}</b>; GraphSAGE shifts risk by <b>${(gnnProbs[1] * 100 - baseProbs[1] * 100 >= 0 ? "+" : "")}${(gnnProbs[1] * 100 - baseProbs[1] * 100).toFixed(1)}%</b> compared to the edge-blind baseline.
  `;

  simState.positions = drawRadialGraph(document.getElementById("simCanvas"), depth, simState.edgeIndex, keep, 0);
}

// --- 4. UPFD Held-Out Benchmark Lab ---
function updateUpfdUI() {
  if (!upfdSamples.length) return;
  const idx = Number(document.getElementById("sampleSelect").value);
  const sample = upfdSamples[idx];
  const sliderVal = Number(document.getElementById("upfdHopSlider").value);
  const maxK = sliderVal === 5 ? null : sliderVal;
  document.getElementById("upfdHopLabel").textContent = maxK === null ? "Full Graph" : `K = ${maxK} Hops`;

  const depth = bfsDepth(sample.edge_index, sample.x.length, sample.root);
  const { xNew, edgeIndexNew, keep } = truncateGraph(sample.x, sample.edge_index, depth, maxK);

  const gnnProbs = predictGraphSAGE(xNew, edgeIndexNew);
  const baseProbs = predictBaseline(xNew);
  const predClass = gnnProbs[1] >= 0.5 ? 1 : 0;

  const verdictEl = document.getElementById("upfdVerdict");
  verdictEl.textContent = predClass === 1 ? "Fake (Class 1)" : "Real (Class 0)";
  verdictEl.className = `verdict ${predClass === 1 ? "fake" : "real"}`;

  const truthEl = document.getElementById("upfdTruth");
  truthEl.textContent = sample.y === 1 ? "Fake (PolitiFact)" : "Real (PolitiFact)";
  truthEl.style.color = sample.y === 1 ? "#fda4af" : "#86efac";

  const gnnFakePct = (gnnProbs[1] * 100).toFixed(1);
  const baseFakePct = (baseProbs[1] * 100).toFixed(1);
  document.getElementById("upfdGnnPct").textContent = `Fake Risk: ${gnnFakePct}% (Real: ${(gnnProbs[0] * 100).toFixed(1)}%)`;
  document.getElementById("upfdGnnBar").style.width = `${gnnFakePct}%`;
  document.getElementById("upfdBasePct").textContent = `Fake Risk: ${baseFakePct}%`;
  document.getElementById("upfdBaseBar").style.width = `${baseFakePct}%`;

  const visCount = keep.filter(Boolean).length;
  document.getElementById("upfdNodeBadge").textContent = `${visCount} / ${sample.x.length} Users Visible`;
  document.getElementById("upfdStatsNote").textContent =
    `Observed ${visCount} of ${sample.x.length} retweet nodes (${((visCount / sample.x.length) * 100).toFixed(1)}%).`;

  drawRadialGraph(document.getElementById("upfdCanvas"), depth, sample.edge_index, keep, sample.root);
}

// --- 5. Initialization & Event Listeners ---
async function init() {
  const [gnnRes, baseRes, sampRes, metRes] = await Promise.all([
    fetch("web_data/gnn_weights.json"),
    fetch("web_data/baseline_weights.json"),
    fetch("web_data/samples.json"),
    fetch("web_data/metrics.json"),
  ]);

  gnnWeights = await gnnRes.json();
  baseWeights = await baseRes.json();
  upfdSamples = await sampRes.json();
  upfdMetrics = await metRes.json();

  // Compute real vs fake prototype centroids from held-out UPFD graphs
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

  // Populate UPFD sample dropdown
  const sampleSelect = document.getElementById("sampleSelect");
  upfdSamples.forEach((s, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `Test Graph #${i + 1} (${s.x.length} nodes · ${s.y === 1 ? "Fake" : "Real"})`;
    sampleSelect.appendChild(opt);
  });

  // Populate Early Detection evaluation table
  const tbody = document.getElementById("earlyTableBody");
  Object.entries(upfdMetrics.early_detection).forEach(([k, r]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${k}</strong></td>
      <td>${r.nodes_kept_percent.toFixed(1)}%</td>
      <td>${(r["Baseline (mean features, no graph)"].accuracy * 100).toFixed(1)}%</td>
      <td class="accent"><strong>${(r["GraphSAGE GNN (uses graph)"].accuracy * 100).toFixed(1)}%</strong></td>
      <td>${r["GraphSAGE GNN (uses graph)"].f1_macro.toFixed(3)}</td>
    `;
    tbody.appendChild(tr);
  });

  // Initialize Studio & Benchmark views
  buildSimulatedCascade(document.getElementById("claimInput").value, "echo_burst");
  updateStudioUI();
  updateUpfdUI();
}

// Tab switching
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Preset claims
const PRESETS = {
  viral_fake: {
    text: "BREAKING: Secret bank freeze tonight! Withdraw all cash immediately before 10 PM — share with everyone!",
    topo: "echo_burst",
  },
  organic_real: {
    text: "ISRO confirms telemetry lock for meteorological observation satellite following morning launch window.",
    topo: "organic_tree",
  },
  bot_burst: {
    text: "SHOCKING EXPOSED: Celebrity 100% miracle cure BANNED by doctors — forward before deleted!",
    topo: "bot_chain",
  },
};

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const p = PRESETS[chip.dataset.preset];
    document.getElementById("claimInput").value = p.text;
    document.getElementById("topologySelect").value = p.topo;
    document.getElementById("simHopSlider").value = 4;
    buildSimulatedCascade(p.text, p.topo);
    updateStudioUI();
  });
});

document.getElementById("analyzeSimBtn").addEventListener("click", () => {
  buildSimulatedCascade(
    document.getElementById("claimInput").value,
    document.getElementById("topologySelect").value
  );
  updateStudioUI();
});

document.getElementById("topologySelect").addEventListener("change", () => {
  buildSimulatedCascade(
    document.getElementById("claimInput").value,
    document.getElementById("topologySelect").value
  );
  updateStudioUI();
});

document.getElementById("simHopSlider").addEventListener("input", updateStudioUI);

document.getElementById("addRetweetBtn").addEventListener("click", () => {
  const parent = Math.floor(Math.random() * simState.x.length);
  const newIdx = simState.x.length;
  const noisy = simState.x[parent].map((v) => v + (Math.random() - 0.5) * 0.04);
  simState.x.push(noisy);
  simState.edgeIndex[0].push(parent, newIdx);
  simState.edgeIndex[1].push(newIdx, parent);
  updateStudioUI();
});

// Interactive click on simulated canvas nodes to attach a new sharer
document.getElementById("simCanvas").addEventListener("click", (e) => {
  const canvas = e.target;
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const clickX = (e.clientX - rect.left) * scaleX;
  const clickY = (e.clientY - rect.top) * scaleY;

  let closest = 0;
  let bestDist = Infinity;
  simState.positions.forEach(([px, py], idx) => {
    const dist = Math.hypot(px - clickX, py - clickY);
    if (dist < bestDist) {
      bestDist = dist;
      closest = idx;
    }
  });

  if (bestDist < 40) {
    const newIdx = simState.x.length;
    const noisy = simState.x[closest].map((v) => v + (Math.random() - 0.5) * 0.04);
    simState.x.push(noisy);
    simState.edgeIndex[0].push(closest, newIdx);
    simState.edgeIndex[1].push(newIdx, closest);
    updateStudioUI();
  }
});

document.getElementById("playSimBtn").addEventListener("click", () => {
  const slider = document.getElementById("simHopSlider");
  let step = 1;
  slider.value = step;
  updateStudioUI();
  const timer = setInterval(() => {
    step++;
    if (step > 4) {
      clearInterval(timer);
      return;
    }
    slider.value = step;
    updateStudioUI();
  }, 650);
});

document.getElementById("sampleSelect").addEventListener("change", updateUpfdUI);
document.getElementById("upfdHopSlider").addEventListener("input", updateUpfdUI);

document.getElementById("playUpfdBtn").addEventListener("click", () => {
  const slider = document.getElementById("upfdHopSlider");
  let step = 1;
  slider.value = step;
  updateUpfdUI();
  const timer = setInterval(() => {
    step++;
    if (step > 5) {
      clearInterval(timer);
      return;
    }
    slider.value = step;
    updateUpfdUI();
  }, 650);
});

document.getElementById("runAuditBtn").addEventListener("click", () => {
  const wrap = document.getElementById("auditTableWrap");
  wrap.classList.remove("hidden");
  let correct = 0;
  const rows = upfdSamples.map((s, i) => {
    const probs = predictGraphSAGE(s.x, s.edge_index);
    const pred = probs[1] >= 0.5 ? 1 : 0;
    if (pred === s.y) correct++;
    return `
      <tr>
        <td>#${i + 1}</td>
        <td>${s.x.length}</td>
        <td>${s.y === 1 ? "Fake" : "Real"}</td>
        <td>${pred === 1 ? "Fake" : "Real"}</td>
        <td>${(probs[pred] * 100).toFixed(1)}%</td>
        <td>${pred === s.y ? "✅" : "❌"}</td>
      </tr>
    `;
  });

  wrap.innerHTML = `
    <p class="accent" style="font-size:13px;font-weight:700;margin:8px 0;">
      Self-Test Result: ${correct} / ${upfdSamples.length} held-out graphs matched Ground Truth
    </p>
    <table>
      <thead>
        <tr><th>Sample</th><th>Nodes</th><th>Actual</th><th>GNN Pred</th><th>Confidence</th><th>Match</th></tr>
      </thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  `;
});

init();
// --- 6. Real-World CSV / JSON Network Upload & Audit Report Export ---
function loadCustomEdgeList(edges, claimText) {
  if (!edges.length) return;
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

  // Identify root node (node with 0 incoming edges or highest outgoing degree)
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
  const claimRisk = computeSensationalScore(claimText);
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

  simState = { x, edgeIndex: [src, dst], root, positions: [] };
  const topoSelect = document.getElementById("topologySelect");
  topoSelect.querySelector('option[value="custom_upload"]').disabled = false;
  topoSelect.value = "custom_upload";
  document.getElementById("simHopSlider").value = 4;
  updateStudioUI();
}

document.getElementById("graphFileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const text = await file.text();
  const claimText = document.getElementById("claimInput").value;

  try {
    let edges = [];
    if (file.name.endsWith(".json")) {
      const data = JSON.parse(text);
      if (Array.isArray(data.edges)) {
        edges = data.edges;
      } else if (Array.isArray(data)) {
        edges = data.map((row) => (Array.isArray(row) ? row : [row.source, row.target]));
      }
    } else {
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      lines.forEach((line, idx) => {
        const parts = line.split(/[,\t;]+/).map((p) => p.trim());
        if (idx === 0 && isNaN(Number(parts[0])) && parts[0].toLowerCase() === "source") return;
        if (parts.length >= 2) edges.push([parts[0], parts[1]]);
      });
    }
    if (!edges.length) throw new Error("No valid source,target pairs found.");
    loadCustomEdgeList(edges, claimText);
  } catch (err) {
    alert("Could not parse graph file. Provide CSV lines like 'source,target' or JSON { \"edges\": [[0,1],[0,2]] }.");
  }
  e.target.value = "";
});

document.getElementById("downloadSampleCsvBtn").addEventListener("click", () => {
  const sampleCsv = [
    "source,target",
    "news_root,user_01", "news_root,user_02", "news_root,user_03", "news_root,user_04",
    "news_root,user_05", "news_root,user_06", "news_root,user_07", "news_root,user_08",
    "user_01,user_09", "user_01,user_10", "user_02,user_11", "user_02,user_12",
    "user_03,user_13", "user_04,user_14", "user_09,user_15", "user_11,user_16"
  ].join("\n");
  const blob = new Blob([sampleCsv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "truthnode_sample_cascade.csv";
  a.click();
});

document.getElementById("exportJsonBtn").addEventListener("click", () => {
  const claim = document.getElementById("claimInput").value.trim();
  const verdict = document.getElementById("simVerdict").textContent;
  const risk = document.getElementById("simRiskScore").textContent;
  const report = {
    tool: "TruthNode GraphSAGE Misinformation Detector",
    timestamp: new Date().toISOString(),
    claim,
    prediction: verdict,
    fake_risk_score: risk,
    gnn_fake_probability: document.getElementById("simFakePct").textContent,
    baseline_fake_probability: document.getElementById("simBasePct").textContent,
    network_summary: document.getElementById("simNodeBadge").textContent,
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "truthnode_verification_report.json";
  a.click();
});

document.getElementById("exportPngBtn").addEventListener("click", () => {
  const graphCanvas = document.getElementById("simCanvas");
  const out = document.createElement("canvas");
  out.width = 960;
  out.height = 560;
  const ctx = out.getContext("2d");

  ctx.fillStyle = "#090d16";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.strokeRect(12, 12, out.width - 24, out.height - 24);

  ctx.fillStyle = "#38bdf8";
  ctx.font = "bold 22px Segoe UI, sans-serif";
  ctx.fillText("TruthNode — GNN Propagation Risk Audit", 32, 52);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "13px Segoe UI, sans-serif";
  ctx.fillText(`Generated: ${new Date().toLocaleString()} | Model: 2-Layer GraphSAGE (UPFD PolitiFact)`, 32, 76);

  const verdict = document.getElementById("simVerdict").textContent;
  const risk = document.getElementById("simRiskScore").textContent;
  ctx.fillStyle = verdict.includes("FAKE") ? "#f43f5e" : "#22c55e";
  ctx.font = "bold 24px Segoe UI, sans-serif";
  ctx.fillText(`${verdict} (${risk} Risk)`, 32, 122);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "14px Segoe UI, sans-serif";
  ctx.fillText(`GraphSAGE Fake Prob: ${document.getElementById("simFakePct").textContent}`, 32, 156);
  ctx.fillText(`Baseline MLP Prob: ${document.getElementById("simBasePct").textContent}`, 32, 180);
  ctx.fillText(`Cascade Size: ${document.getElementById("simNodeBadge").textContent}`, 32, 204);

  const claim = document.getElementById("claimInput").value.trim().slice(0, 160);
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Analyzed Claim:", 32, 246);
  ctx.fillStyle = "#f8fafc";
  const words = claim.split(" ");
  let line = "";
  let y = 270;
  words.forEach((w) => {
    if ((line + w).length > 44) {
      ctx.fillText(line, 32, y);
      line = w + " ";
      y += 22;
    } else {
      line += w + " ";
    }
  });
  ctx.fillText(line, 32, y);

  ctx.drawImage(graphCanvas, 450, 36, 480, 480);

  const link = document.createElement("a");
  link.download = "truthnode_audit_card.png";
  link.href = out.toDataURL("image/png");
  link.click();
});