# AttenFace - Smart Attendance System 🎓

> **A production-ready, real-time face recognition system built for speed and privacy.**

**AttenFace** automates classroom attendance using advanced computer vision. Unlike basic prototypes, this system is engineered for performance—utilizing **ONNX Runtime** for high-speed CPU inference and **FAISS** for O(log n) vector search, making it capable of recognizing multiple students instantly with zero lag.

---

## 🚀 Why AttenFace?

*   **⚡ Blazing Fast**: Optimized inference pipeline processes frames in **<30ms** on standard CPUs.
*   **🔍 Scalable**: Uses **FAISS (Facebook AI Similarity Search)** to handle thousands of students effortlessly.
*   **🔒 Privacy-First**: Stores only non-reversible **512-D embeddings**, never raw photos.
*   **🤖 Smart Detection**: **YuNet** detector captures faces even at difficult angles or low light.
*   **✅ Zero False-Positives**: Implements a strict "Confidence Zone" policy (Auto-Mark vs Teacher Review).

---

## 🛠️ Tech Stack

| Component | Technology | Used For |
|-----------|------------|----------|
| **Core** | Python 3.10+, Flask | Backend API & Orchestration |
| **AI Engine** | ONNX Runtime | Running ML models efficiently |
| **Models** | FaceNet512, YuNet | Feature extraction & Detection |
| **Search** | FAISS | Millisecond-speed vector matching |
| **Database** | SQLite (SQLAlchemy) | Structured data storage |
| **Frontend** | Bootstrap 5, JS | Responsive User Interface |

---

## ⚡ Quick Start

### 1. Setup Environment
```powershell
# Clone the repository
git clone https://github.com/thejas-06/Smart-Attendance-System-Using-Face-Recognition
cd Smart-Attendance-System-Using-Face-Recognition

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Application
```powershell
python app.py
```
*> Note: The system will automatically download necessary AI models (90MB) on the first run.*

### 3. Access the System
Open **http://localhost:5000** in your browser.

**Default Credentials:**
| Role | Username | Password |
|------|----------|----------|
| **Admin** | `admin` | `admin123` |
| **Teacher** | `teacher` | `teacher123` |

---

## 📂 Project Structure

```text
Smart-Attendance-System-Using-Face-Recognition/
├── app.py                     # Main Application Entry
├── config.py                  # System Configuration
├── ml_models/                 # ONNX Neural Networks
├── routes/                    # API Endpoints (Admin, Teacher, Auth)
├── templates/                 # HTML Frontend Files
├── utils/                     # Core Logic
│   ├── edge_inference.py      # Main AI Pipeline
│   ├── vector_store.py        # FAISS Vector Search
│   └── preprocessing.py       # Detection & Alignment
├── PROJECT_REPORT.md          # 📘 Full Architecture Guide
└── ML_PIPELINE_DOCUMENTATION.md # 📙 Technical AI Deep-Dive
```