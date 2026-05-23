# HR Multi-Agent Routing Engine

A state-of-the-art multi-agent HR automation backend built with **FastAPI** and **LangGraph**. A central Orchestrator Agent classifies incoming natural language requests and routes them to one of four specialist sub-agents: Scheduling, Leave, Compliance, or Clarification. All interactions are persisted to an append-only audit log backed by SQLite.

The model integrations are run natively using the Google GenAI SDK powered by **Google Gemini** (e.g. `gemini-2.5-flash` or `gemini-3.5-flash`).

---

## 1. Prerequisites

* **Python 3.11+**
* **pip** (Python package installer)
* A valid **Google Gemini API Key** (optional, fallback mock mode available)

---

## 2. Local Development Setup

Follow these steps to set up the project locally:

### Step 1: Clone the Repository & Navigate to Folder

```bash
git clone <repository_url>
cd hr_engine
```

### Step 2: Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment to isolate project dependencies:

* **On macOS/Linux:**

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

* **On Windows (PowerShell):**

  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Environment Variables

Copy the template `.env.example` file to `.env`:

```bash
cp .env.example .env
```

Open the `.env` file and configure the settings:

* Set `GEMINI_API_KEY` to your active Google Gemini developer key.
* If you do not have an API key, set `GEMINI_API_KEY=gemini-placeholder` to run the project in offline **Mock Mode**.
* Set `SECRET_KEY` to a random 32-character string for JWT encryption.

---

## 3. Running the Server

Start the development server using **Uvicorn** with hot-reloading enabled:

```bash
python -m uvicorn app.main:app --port 8000 --reload
```

* **Interactive API documentation (Swagger UI):** [http://localhost:8000/docs](http://localhost:8000/docs)
* **Health Check Endpoint:** [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)

---

## 4. Testing & Evaluations

### Running Automated Integration Tests

Runs 31 unit and integration tests covering security, database triggers, routing, and memory scopes:

```bash
python -m pytest tests/ -v
```

### Running the Routing and Scoring Evaluation Suite

Runs the 40-case synthetic routing matrix and the significance scoring check. Generates the [eval_report.md](file:///e:/hr_routing_engine/hr_engine/evals/eval_report.md) report:

```bash
python -X utf8 -m evals.run_evals
```

---

## 5. API Quick Reference

All endpoints are documented interactively at `/docs`.

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| **POST** | `/api/v1/auth/login` | No | Obtain JWT token using demo accounts |
| **POST** | `/api/v1/request` | Yes | Submit natural language query to agents |
| **GET** | `/api/v1/audit` | Yes | Retrieve paginated user audit log entries |
| **GET** | `/api/v1/memory/stm` | Yes | Retrieve short-term history for a session |
| **POST** | `/api/v1/memory/ltm` | Yes | Manually insert a verified long-term fact |
| **GET** | `/api/v1/health` | No | Public system health check status |

* **Demo User Profiles:**
  * **Alice:** `alice` / `password123`
  * **Bob:** `bob` / `hunter2`
