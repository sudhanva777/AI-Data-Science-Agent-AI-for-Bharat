# AI Data Science Employee — SaaS Dashboard

**Premium white minimalist UI** for the AI DS Agent platform, built with React + Vite + Tailwind CSS v4.

Designed for enterprise production use with a clean, distraction-free interface, real-time telemetry, and orchestrated pipeline management.

![Dashboard Preview](./dashboard_pro.png)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **SaaS Layout** | Professional 3-zone shell (TopBar, Sidebar, Main Content) with extensive whitespace |
| **Pipeline Manager** | Drag-and-drop CSV upload, target selection, and **v1/v2 mode toggle** |
| **Live Telemetry** | Real-time health polling (API status, model loaded, version) via `GET /health` |
| **Execution History** | Persistent history of all runs with status, metrics, and download links |
| **Interactive Results** | 4-chart grid: Feature Importance (Bar), Model Comparison (Bar), Dist (Pie), Metrics (Radar) |
| **AI Insights** | Intelligent findings highlighted with success/warning/info semantic tokens |
| **Model Library** | Browse, sort, and download trained model artifacts (`.pkl`) |

---

## 🛠 Tech Stack

- **React 18** + **Vite 6** — Ultra-fast build toolchain
- **React Router v7** — Client-side routing (`/`, `/run`, `/executions`, etc.)
- **Zustand** — Lightweight global state management with localStorage persistence
- **Tailwind CSS v4** — Utility-first styling with custom white-theme design system
- **Lucide React** — Consistent icon set
- **Recharts** — Responsive data visualizations
- **Axios** — Robust API client with interceptors

---

## 🚀 Quick Start

### Prerequisites
- [Node.js](https://nodejs.org/) 18+
- [Python 3.8+](https://www.python.org/) (for backend)

### 1. Start Backend API
```bash
# In project root
python api_server.py
# → Running on http://localhost:8000
```

### 2. Start Dashboard
```bash
cd dashboard-ui

# Install dependencies
npm install

# Start dev server
npm run dev
# → http://localhost:5173
```

---

## 🔌 API Integration

The dashboard connects to the FastAPI backend via proxy (in dev) or direct API calls.

| Page | Endpoint | Purpose |
|------|----------|---------|
| **TopBar** | `GET /health` | Polls every 30s for system status |
| **RunPipeline** | `POST /run-pipeline` | Uploads CSV + starts training (v1 or v2) |
| **Executions** | `localStorage` | Persists run history client-side |
| **Models** | `GET /models` | Lists available trained models |
| **Telemetry** | `GET /metrics` | Fetches system performance metrics |
| **Downloads** | `GET /download` | Secure file retrieval |

### v1 vs v2 Modes
- **v1 Legacy**: Direct execution via `AutonomousExecutor`. Fast, no overhead.
- **v2 Supervisor**: Orchestrated via `SupervisorRouter`. Includes safety checks, telemetry, and fault tolerance.

---

## 📁 Project Structure

```
dashboard-ui/
├── src/
│   ├── components/
│   │   ├── common/         # Primitives (Button, Card, Badge, Skeleton)
│   │   └── layout/         # Shell (TopBar, Sidebar, AppShell)
│   ├── pages/              # Route views
│   │   ├── Dashboard.jsx
│   │   ├── RunPipeline.jsx
│   │   ├── Executions.jsx
│   │   ├── ExecutionDetail.jsx
│   │   ├── Models.jsx
│   │   └── Telemetry.jsx
│   ├── services/           # API client (Axios)
│   ├── store/              # State management (Zustand)
│   ├── utils/              # Formatters & Constants
│   ├── App.jsx             # Routes
│   └── index.css           # Design system variables
└── vite.config.js          # Proxy config
```

---

## 🎨 Design System

**"Clean Slate" Theme**:
- **Backgrounds**: Pure white (`#FFFFFF`) and subtle grays (`#F9FAFB`)
- **Typography**: Inter (UI) + JetBrains Mono (Code/Data)
- **Accents**: Professional Blue (`#2563EB`)
- **Status**: Semantic colors for success (Green), warning (Amber), error (Red)
- **Shadows**: Soft, diffused shadows (`shadow-sm`, `shadow-md`) instead of borders where possible

No glassmorphism. No neon. Just data.
