# 🕸️ GraphGuard — Early Detection of Fake News Propagation Using GNNs

**GraphGuard** is an interactive graph machine learning web application and research prototype that detects deceptive news cascades early by analyzing social retweet propagation graphs with a **2-layer GraphSAGE Graph Neural Network** trained on the **UPFD (PolitiFact)** dataset.

🔗 **Live Demo:** [gnn-misinformation-detector.vercel.app](https://gnn-misinformation-detector.vercel.app)

---

## ✨ Key Features

- **🧪 Live Claim & Propagation Simulator:** Test custom headlines or forwarded claims across configurable spread topologies (*Bot-Amplified Chain*, *Viral Echo-Chamber*, *Organic Discussion Tree*), interactively add retweet nodes on a radial canvas, and inspect hop-by-hop early detection ($K=1 \to \text{Full Cascade}$).
- **📊 In-Browser PyTorch GraphSAGE Inference:** Executes the trained 2-layer `SAGEConv (300 → 64 → 64)` + Global Mean Pooling model and Baseline MLP directly client-side using exported weights (`gnn_weights.json`), comparing structural graph learning against an edge-blind baseline.
- **🔬 UPFD Held-Out Benchmark Lab:** Evaluates 10 unseen PolitiFact propagation cascades (`12` to `315` nodes) with animated ring-by-ring spread playback and a full 10-graph self-test audit (`9/10` accuracy).
- **📈 221-Graph Evaluation Dashboard:** Displays 5-seed test metrics (`80.0% ± 1.5%` GraphSAGE vs. `77.0% ± 0.4%` Baseline), early-detection accuracy across hop depths (`79.2%` at $K=1$, `81.0%` at $K=2$), and confusion matrix analysis.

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
