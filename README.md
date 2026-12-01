# VisionCLR

**Self-Supervised Visual Representation Learning & Unsupervised Asset Organization Engine**

VisionCLR is an end-to-end **Self-Supervised Learning (SSL)** and **unsupervised computer vision application** that transforms unannotated image collections into semantically coherent visual albums. Built around custom-trained **SimCLR** and **Decoupled Contrastive Learning (DCL)** backbones, the system projects raw images onto an L2-normalized hyperspherical embedding space and partitions them via cosine-metric hierarchical clustering—eliminating the need for predefined class taxonomies or manual tagging.

---

## Key Capabilities & Creative Workflow Relevance

Manual organization of large, unstructured visual libraries does not scale. VisionCLR provides zero-label visual intelligence tailored for high-volume creative and data workflows:

- **Zero-Label Semantic Grouping:** Organizes photos, design assets, and reference boards by learned visual similarity rather than rigid supervised class labels.
- **Near-Duplicate & Variant Discovery:** Clusters repeated assets, minor crops, lighting/exposure variations, and iterative design drafts into unified groups.
- **Hot-Swappable Contrastive Backbones:** Switch seamlessly at inference time between custom-trained **SimCLR** (512-D) and **DCL** (128-D) encoders, with an automated **ResNet-50** (2048-D) fallback for high availability.
- **Dataset Auditing & Exploration:** Enables rapid visual sanity checks and structure discovery across unlabeled image corpora.

---

## System Architecture

```text
┌──────────────────────────────┐        multipart/form-data        ┌──────────────────────────────────────┐
│      React 18 Frontend       │ ────────────────────────────────▶ │          Flask Inference API         │
│  • Multi-file Dropzone UI    │          POST /api/upload         │  • File sanitization & validation    │
│  • Dynamic Model Selector    │                                   │  • Deterministic 224×224 RGB pipeline│
│  • Responsive Album Gallery  │ ◀──────────────────────────────── │  • CPU / CUDA auto-routed PyTorch    │
└──────────────────────────────┘   JSON Albums + Base64 Previews   └──────────────────┬───────────────────┘
                                                                                      │
                                                                                      ▼
                                                                   ┌──────────────────────────────────────┐
                                                                   │   Contrastive Embedding & Clustering │
                                                                   │  • SimCLR (512-D) / DCL (128-D)      │
                                                                   │  • L2 Hyperspherical Normalization   │
                                                                   │  • Cosine Agglomerative Clustering   │
                                                                   └──────────────────────────────────────┘
```

### Inference Pipeline
1. **Batch Ingestion:** Users upload multi-file image collections (`PNG`, `JPG`, `JPEG`, `GIF`, `BMP`) via the React drag-and-drop interface and select an active encoder checkpoint.
2. **Deterministic Preprocessing:** Images are decoded via Pillow into RGB tensors, resized to `224 × 224`, and standardized using ImageNet channel statistics (`μ = [0.485, 0.456, 0.406]`, `σ = [0.229, 0.224, 0.225]`).
3. **Dense Representation Extraction:** The selected PyTorch encoder executes a `torch.no_grad()` forward pass on CUDA (if available) or CPU, projecting each image into a dense latent vector.
4. **Hyperspherical Normalization & Clustering:** Embeddings are L2-normalized onto the unit hypersphere and grouped using cosine-distance Agglomerative Clustering.
5. **Stateless Album Synthesis:** The API returns structured album JSON payloads with browser-ready Base64 data URIs and cleans up ephemeral upload artifacts.

---

## Representation Learning & Model Architecture

### Contrastive Encoder (`ResNetSimCLR`)
Both custom models share a modular contrastive architecture built on a **ResNet-18** feature extractor with its classification head replaced by `nn.Identity()`, coupled with a 2-layer non-linear MLP projection head:

```text
Input Image (3 × 224 × 224)
   │
   ▼
ResNet-18 Backbone (Global Average Pooled → 512-D)
   │
   ▼
Projection Head: Linear(512, 512) → ReLU → Linear(512, out_dim)
   │
   ▼
Latent Embedding Vector (512-D for SimCLR | 128-D for DCL)
```

### Available Checkpoints

| Model Key | Architecture | Embedding Dim | Contrastive Objective & Pretraining Context |
| :--- | :--- | :---: | :--- |
| **`simclr`** | ResNet-18 + MLP Head | `512` | **SimCLR (NT-Xent Loss):** Learns view-invariant visual representations by maximizing agreement between stochastic multi-view augmentations in latent space. |
| **`dcl`** | ResNet-18 + MLP Head | `128` | **Decoupled Contrastive Learning (DCL):** Removes the positive pair from the NT-Xent denominator to eliminate negative-positive coupling (NPC), yielding faster convergence and sharper representation geometry across **CIFAR-10**, **CIFAR-100**, and **ImageNet subset** pretraining benchmarks. |
| **`resnet50`** | ResNet-50 (Fallback) | `2048` | **ImageNet-1K Feature Extractor:** Automatically activated via `torchvision` if custom `.pth` weights are unavailable, ensuring zero-downtime inference. |

> **Checkpoint Portability:** The `ModelLoader` automatically normalizes `DataParallel` prefixes (`module.`) and supports both raw `state_dict` binaries and wrapped checkpoint dictionaries.

---

## Unsupervised Manifold Clustering

Raw embeddings are projected onto the unit hypersphere via L2 normalization:

```text
x̂ = x / ‖x‖₂
```

On the unit hypersphere, pairwise cosine similarity reduces to the inner product **`sim(x, y) = x̂ · ŷ`**, with cosine distance **`d(x, y) = 1 − (x̂ · ŷ)`**.

- **Primary Algorithm — Agglomerative Hierarchical Clustering:** Uses cosine distance with **average linkage** to form balanced visual clusters without assuming spherical Euclidean variance. When a target cluster count is not explicitly provided, an adaptive heuristic estimates the album count for a batch of `n` images:

```text
k = min( ⌊n / 2⌋, max(2, ⌊√n⌋) )
```

- **Modular Extensions (`clustering.py`):** Also implements **DBSCAN** (cosine metric, `ε = 0.5`, `min_samples = 2` with noise-cluster isolation) and a full pairwise cosine similarity matrix utility (`compute_similarity_matrix`) for downstream retrieval or threshold-based deduplication.

---

## Technology Stack

| Layer | Technologies | Responsibilities |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch 2.0, torchvision 0.15 | Model definitions, CUDA/CPU execution, checkpoint loading, tensor preprocessing |
| **ML & Vision** | scikit-learn 1.3, NumPy 1.24, Pillow 10 | L2 normalization, Agglomerative/DBSCAN clustering, image decoding |
| **Backend API** | Python 3, Flask 2.3, Flask-CORS 4, Werkzeug | REST endpoints, multipart upload validation, stateless inference orchestration |
| **Frontend UI** | React 18, Axios 1.5, React Dropzone 14, CSS3 | Drag-and-drop ingestion, dynamic model selection, responsive album grid |

---

## API Reference

### `GET /api/health`
Verifies backend service availability.
```json
{ "status": "healthy" }
```

### `GET /api/models`
Dynamically reports all loaded model checkpoints available for inference.
```json
{ "models": ["simclr", "dcl"] }
```

### `POST /api/upload`
Embeds and clusters an uploaded batch of images.

| Form Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `images` | `File[]` | Yes | Repeated multipart image fields (`png`, `jpg`, `jpeg`, `gif`, `bmp`) |
| `model` | `string` | No | Active encoder key (`simclr`, `dcl`, or `resnet50`). Defaults to `simclr`. |

**Response (`200 OK`):**
```json
{
  "success": true,
  "total_images": 12,
  "num_albums": 3,
  "albums": [
    {
      "id": 0,
      "images": [
        {
          "name": "sample_asset.jpg",
          "data": "data:image/jpg;base64,..."
        }
      ]
    }
  ]
}
```
*Returns `400 Bad Request` on missing/invalid files and `500 Internal Server Error` with a structured `{"error": "..."}` payload on runtime failures.*

---

## Repository Structure

```text
VisionCLR/
├── backend/
│   ├── app.py                   # Flask REST API, upload handling, and album assembly
│   ├── requirements.txt         # Pinned Python dependencies
│   ├── models/
│   │   ├── simclr_model.py      # ResNet-18 encoder + 2-layer MLP projection head
│   │   ├── model_loader.py      # Device routing, checkpoint loader, and inference pipeline
│   │   └── clustering.py        # L2 normalization, Agglomerative, DBSCAN, & similarity matrix
│   └── saved_models/
│       ├── simclr_model.pth     # Pretrained SimCLR checkpoint (512-D)
│       └── dcl_model.pth        # Pretrained DCL checkpoint (128-D)
└── frontend/
    ├── package.json             # React 18 dependencies and scripts
    ├── .env                     # API base URL configuration (REACT_APP_API_URL)
    └── src/
        ├── App.js               # State orchestration and Axios API workflow
        └── components/
            ├── ImageUpload.js   # Multi-file drag-and-drop dropzone
            ├── ModelSelector.js # Dynamic encoder dropdown
            └── AlbumDisplay.js  # Responsive clustered album cards
```

---

## Local Setup & Quick Start

### Prerequisites
- Python 3.9+ (CUDA-enabled GPU optional; automatically falls back to CPU)
- Node.js 16+ and npm

### 1. Start the Backend API
Run from the `backend/` directory so relative paths to `saved_models/` resolve cleanly:
```bash
cd backend
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```
The Flask server launches on `http://localhost:5000`. Verify it with:
```bash
curl http://localhost:5000/api/health
curl http://localhost:5000/api/models
```

### 2. Start the React Frontend
In a second terminal:
```bash
cd frontend
npm install
npm start
```
Open `http://localhost:3000`, drop a folder of images (3+ recommended for multi-cluster grouping), select **SIMCLR** or **DCL**, and click **Process Images**.

---

## Production Scaling Roadmap

To evolve VisionCLR from a local full-stack prototype into a multi-tenant cloud visual asset service:

- **Asynchronous Batch Processing:** Offload embedding extraction to Celery/Redis GPU workers with WebSocket progress streaming for thousand-image collections.
- **Approximate Nearest Neighbor (ANN) Indexing:** Integrate **FAISS** or **Milvus** to enable persistent vector storage, sub-millisecond similarity search, and incremental album updates.
- **Adaptive Cluster Tuning & Interactive Curation:** Expose silhouette-score optimization, user-configurable similarity thresholds (DBSCAN `ε` / distance cutoffs), and manual drag-to-merge album controls in the UI.
- **Cloud Object Storage & Hardening:** Serve assets via presigned S3/GCS URLs instead of inline Base64 payloads, deploy behind Gunicorn/Uvicorn with strict upload quotas, and enforce request-scoped temporary storage cleanup.

---

## Author

**Tanish Agarwal** — [GitHub](https://github.com/TanishAgarwal2006)
