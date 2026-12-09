# 🕸️ TruthNode — Misinformation Detection Model (GNN)

**TruthNode** is an interactive graph machine learning web application that detects deceptive news cascades early by analyzing social retweet propagation graphs with a **2-layer GraphSAGE Graph Neural Network** trained on the **UPFD (PolitiFact)** dataset.

🔗 **Live Demo:** [truthnode-gnn.vercel.app](https://truthnode-gnn.vercel.app)

---

## ✨ Key Features

- **🧪 Live Claim & Network Analyzer:** Test custom headlines or forwarded claims across configurable spread topologies (*Bot-Amplified Chain*, *Viral Echo-Chamber*, *Organic Discussion Tree*), upload real `source,target` retweet `.csv`/`.json` edge lists, interactively add retweet nodes on a radial canvas, and inspect hop-by-hop early detection ($K=1 \to \text{Full Cascade}$).
- **📸 Exportable Verification Audits:** Download a visual PNG audit card or structured JSON risk report comparing GraphSAGE structural risk against an edge-blind baseline.
- **📊 In-Browser PyTorch GraphSAGE Inference:** Executes the trained 2-layer `SAGEConv (300 → 64 → 64)` + Global Mean Pooling model and Baseline MLP directly client-side using exported weights (`gnn_weights.json`).
- **🔬 UPFD Held-Out Benchmark Lab & 221-Graph Evaluation:** Evaluates 10 unseen PolitiFact propagation cascades (`12` to `315` nodes) with animated spread playback (`9/10` match) alongside 5-seed test metrics (`80.0% ± 1.5%` GraphSAGE vs. `77.0% ± 0.4%` Baseline; `79.2%` accuracy at $K=1$ hop).

---

## 🛠️ Tech Stack

- **Model & Training:** Python, PyTorch, PyTorch Geometric (`SAGEConv`, `global_mean_pool`), scikit-learn, UPFD PolitiFact Dataset
- **Interactive Web App:** HTML5 Canvas, CSS3 (Responsive Dark UI), Vanilla JavaScript (Client-side GraphSAGE forward pass)
- **Deployment:** Vercel

---

## 👤 Author

**Sowndarya Sree T**  
- GitHub: [@sowndaryasree](https://github.com/sowndaryasree)  
- Portfolio: [sowndaryasree.vercel.app](https://sowndaryasree.vercel.app)
