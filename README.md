# AFRIS — Autonomous Financial Risk Intelligence System



**Production-grade, multi-agent AI system for automated financial transaction risk analysis and AML (Anti-Money Laundering) compliance.**

## Overview

AFRIS is a comprehensive risk intelligence platform that analyzes financial transactions to detect potential money laundering, fraud, and sanctions violations. The system combines multiple AI agents with rule-based scoring, machine learning, and external data enrichment to provide detailed risk assessments and audit-ready reports.

```
Transaction Input
      │
      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    AFRIS AI Pipeline                                 │
├─────────────────────────────────────────────────────────────────────┤
│ 1. Entity Extraction Agent                                          │
│    - Extract persons, companies, countries, IBANs, currencies       │
│    - Hybrid approach: regex + spaCy NER + LLM fallback              │
│                                                                     │
│ 2. Data Enrichment Agent                                            │
│    - Sanctions & PEP screening                                      │
│    - OpenCorporates lookup                                          │
│    - Jurisdiction risk assessment                                   │
│    - News & adverse media search                                    │
│                                                                     │
│ 3. Risk Scoring Agent                                               │
│    - Rule-based scoring (40+ feature weights)                      │
│    - LLM reasoning for transaction suspiciousness                   │
│    - ML model integration for pattern detection                    │
│    - RAG context from regulatory documents                          │
│                                                                     │
│ 4. Report Generation Agent                                          │
│    - Structured audit report with executive summary                 │
│    - Regulatory reference mapping                                   │
│    - Recommended actions                                            │
└─────────────────────────────────────────────────────────────────────┘
      │
      ▼
PostgreSQL + ChromaDB + MLflow
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Agent Architecture** | 4 specialized AI agents using LangGraph orchestration |
| **Hybrid Analysis** | Combines rule-based, LLM, ML, and RAG approaches |
| **Real-time Analysis** | Async pipeline with progress tracking via WebSocket |
| **Batch Processing** | Process up to 500 transactions in a single request |
| **File Upload** | CSV/Excel import with automatic parsing |
| **ML Training** | Built-in scikit-learn model with experiment tracking |
| **Comprehensive Reporting** | Audit-ready reports with regulatory references |
| **Monitoring** | Prometheus metrics, Grafana dashboards |

## Quick Start

### Prerequisites

- **Python**: 3.11 or higher
- **Docker & Docker Compose** (for full stack deployment)
- **API Keys** (choose one LLM provider):
  - Hugging Face (free) - [Get token](https://huggingface.co/settings/tokens)
  - OpenAI API Key - [Get key](https://platform.openai.com/api-keys)
  - Anthropic API Key - [Get key](https://console.anthropic.com/settings/keys)
  - Google Gemini API Key - [Get key](https://aistudio.google.com/app/apikey)
  - Ollama (local, no API key needed) - [Install](https://ollama.com)

### Installation

```bash
# Clone and enter project
git clone https://github.com/your-organization/afris.git
cd afris

# Create and configure environment
cp .env.example .env
# Edit .env: set at minimum LLM provider and keys

# Install Python dependencies
pip install -r requirements.txt

# Download spaCy language model
python -m spacy download en_core_web_sm

# Start all services (PostgreSQL, Redis, ChromaDB, MLflow, Prometheus, Grafana)
cd docker && docker compose up -d

# Seed the vector store with AML knowledge documents
cd ..
python scripts/seed_vectors.py
```

### Running the Application

```bash
# Start the API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Or run with Docker (from docker/ directory)
docker compose up -d api
```

### API Documentation

Once the server is running, visit:
- **Interactive API docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Usage

### Submit a Transaction for Analysis

```bash
curl -X POST http://localhost:8000/api/v1/transactions/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "id": "tx-001",
      "sender_name": "Acme Corp Ltd",
      "receiver_name": "Phantom Holdings BVI",
      "amount": 500000.00,
      "currency": "USD",
      "description": "Consulting payment to John Smith, Cayman Islands",
      "sender_account": "GB29NWBK60161331926819",
      "receiver_account": "",
      "timestamp": "2024-01-15T10:30:00"
    }
  }'
```

**Response:**
```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "transaction_id": "tx-001",
  "status": "queued",
  "message": "Transaction accepted. Poll /status for results."
}
```

### Poll for Status

```bash
curl http://localhost:8000/api/v1/transactions/tx-001/status
```

### Retrieve Analysis Report

```bash
curl http://localhost:8000/api/v1/reports/{report_id}
```

### Real-time Progress (WebSocket)

```javascript
const ws = new WebSocket('ws://localhost:8000/api/v1/transactions/tx-001/progress');

ws.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.type === 'progress') {
    console.log(`${message.stage}: ${message.progress_pct}%`);
  } else if (message.type === 'done') {
    console.log('Analysis complete!');
  }
};
```

### Batch Submit Transactions

```bash
curl -X POST http://localhost:8000/api/v1/transactions/batch \
  -H "Content-Type: application/json" \
  -d @batch_transactions.json
```

### Upload Transactions File

```bash
curl -X POST http://localhost:8000/api/v1/transactions/upload \
  -F "file=@transactions.xlsx"
```

## Configuration

All settings are controlled via environment variables. See `.env.example` for the full list.

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider: `openai`, `anthropic`, `ollama`, `google`, `huggingface` | `huggingface` |
| `HUGGINGFACE_API_TOKEN` | Hugging Face API token (free tier available) | - |
| `HUGGINGFACE_MODEL` | Hugging Face model ID | `gpt2` |
| `OPENAI_API_KEY` | OpenAI API key | - |
| `OPENAI_MODEL` | OpenAI model to use | `gpt-4o` |
| `ANTHROPIC_API_KEY` | Anthropic API key | - |
| `ANTHROPIC_MODEL` | Anthropic model to use | `claude-3-5-sonnet-20241022` |
| `GOOGLE_API_KEY` | Google Gemini API key | - |
| `GOOGLE_MODEL` | Google model to use | `gemini-2.0-flash` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model to use | `llama3.1` |
| `DATABASE_URL` | PostgreSQL connection string | `postgresql+asyncpg://afris:afris@localhost:5432/afris` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379/0` |
| `VECTOR_STORE_TYPE` | Vector store: `chroma`, `faiss` | `chroma` |
| `RISK_HIGH_THRESHOLD` | Score ≥ this = CRITICAL | `75` |
| `RISK_MEDIUM_THRESHOLD` | Score ≥ this = HIGH | `50` |
| `RISK_LOW_THRESHOLD` | Score ≥ this = MEDIUM | `25` |
| `HIGH_AMOUNT_THRESHOLD` | Transaction > this = high risk | `100000` |
| `VERY_HIGH_AMOUNT_THRESHOLD` | Transaction > this = very high risk | `1000000` |

## Risk Scoring

AFRIS uses a **hybrid scoring system** combining multiple signals:

| Feature | Points | Description |
|---------|--------|-------------|
| Sanctions hit | +40 | Entity found on sanctions lists |
| PEP match | +20 | Entity is a Politically Exposed Person |
| Offshore jurisdiction | +20 | Cayman, BVI, Panama, etc. |
| High-risk country | +15 | Sanctioned/high-risk nation |
| Amount > $1M | +15 | Very large transaction |
| Amount > $100k | +10 | Large transaction |
| Dissolved company | +10 | Company no longer active |
| Missing registration | +10 | No formal registration found |
| No OpenCorporates record | +5 | Company not in database |
| LLM suspicion score | +0–15 | AI judgment of description |
| **Maximum** | **100** | - |

**Risk Levels:**
- **LOW**: 0-24 points
- **MEDIUM**: 25-49 points
- **HIGH**: 50-74 points
- **CRITICAL**: 75-100 points

## Project Structure

```
afris/
├── agents/                    # AI Agent implementations
│   ├── __init__.py
│   ├── base_agent.py          # Base class for all agents
│   ├── entity_extraction_agent.py    # Agent 1: Entity extraction
│   ├── enrichment_agent.py           # Agent 2: Data enrichment
│   ├── risk_scoring_agent.py         # Agent 3: Risk assessment
│   └── report_generation_agent.py    # Agent 4: Report generation
│
├── api/                       # FastAPI application
│   ├── __init__.py
│   ├── main.py                # FastAPI app entry point
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── health.py          # Health check endpoints
│   │   ├── transactions.py    # Transaction analysis API
│   │   ├── reports.py         # Report retrieval API
│   │   └── __init__.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── models.py          # Pydantic models & schemas
│   └── middleware/
│       ├── __init__.py
│       ├── logging.py         # Request logging middleware
│       └── auth.py            # API key authentication
│
├── core/                      # Shared infrastructure
│   ├── __init__.py
│   ├── config.py              # Pydantic Settings configuration
│   ├── database.py            # Async SQLAlchemy & asyncpg
│   ├── vector_store.py        # ChromaDB/FAISS integration
│   └── llm_client.py          # LLM client abstraction
│
├── orchestrator/              # LangGraph pipeline
│   ├── __init__.py
│   └── graph.py               # LangGraph StateGraph definition
│
├── models/                    # Data models
│   ├── __init__.py
│   ├── orm_models.py          # SQLAlchemy ORM models
│   └── risk_model.py          # ML risk prediction model
│
├── integrations/              # External API integrations
│   ├── __init__.py
│   ├── sanctions.py           # Sanctions list checker
│   ├── opencorporates.py      # OpenCorporates API client
│   └── news_api.py            # News/ adverse media search
│
├── evaluation/                # Evaluation framework
│   ├── __init__.py
│   ├── datasets/              # Test datasets
│   ├── entity_eval.py         # Entity extraction evaluation
│   ├── risk_eval.py           # Risk scoring evaluation
│   └── rag_eval.py            # RAG pipeline evaluation
│
├── mlops/                     # ML experiment tracking
│   ├── __init__.py
│   ├── tracking.py            # MLflow integration
│   └── experiment.py          # Experiment management
│
├── scripts/                   # Utility scripts
│   ├── __init__.py
│   ├── seed_vectors.py        # Seed vector store with docs
│   ├── seed_db.py             # Seed database with test data
│   ├── train_model.py         # Train ML risk model
│   └── run_evaluation.py      # Run full evaluation suite
│
├── tests/                     # Test suite
│   ├── __init__.py
│   ├── conftest.py            # Pytest fixtures
│   ├── unit/                  # Unit tests
│   │   ├── __init__.py
│   │   ├── test_entity_extraction.py
│   │   └── test_risk_scoring.py
│   ├── integration/           # Integration tests
│   │   └── __init__.py
│   └── e2e/                   # End-to-end tests
│       └── __init__.py
│
├── docker/                    # Docker configuration
│   ├── Dockerfile             # API container
│   ├── Dockerfile.worker      # Celery worker container
│   ├── docker-compose.yml     # Full stack compose
│   └── prometheus.yml         # Prometheus config
│
├── frontend/                  # Web UI (optional)
│   ├── index.html
│   └── css/styles.css
│
├── data/                      # Data directory
│   ├── sanctions.csv          # Sanctions list data
│   ├── risk_model.pkl         # Trained ML model
│   └── faiss_index/           # FAISS vector index
│
├── alembic/                   # Database migrations
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│
├── .env.example               # Environment template
├── .env                       # Environment variables (gitignored)
├── pyproject.toml             # Project configuration
├── requirements.txt           # Python dependencies
├── smoke_test.py              # Quick smoke test
├── test_pipeline.py           # Pipeline test script
├── test_api_pipeline.py       # API pipeline test
├── test_risk_agent.py         # Risk agent test
└── README.md
```

## Running Tests

```bash
# Unit tests
pytest tests/unit/ -v

# Integration tests (requires running services)
pytest tests/integration/ -v

# Full evaluation suite
python scripts/run_evaluation.py

# With coverage
pytest --cov=agents --cov=core --cov=orchestrator -v
```

## Development

### Train a Custom ML Model

```bash
# Download and prepare IBM AML dataset (kaggle)
python scripts/train_model.py

# The trained model is saved to data/risk_model.pkl
```

### Run a Local LLM with Ollama

```bash
# Pull and run Ollama
docker run -d -p 11434:11434 ollama/ollama:latest

# Pull a model
docker exec -it <ollama-container> ollama pull llama3.1

# Set environment
export OLLAMA_BASE_URL=http://localhost:11434
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=llama3.1
```

### Use Free Hugging Face Inference API

```bash
# Get a free token from https://huggingface.co/settings/tokens

# Configure
export LLM_PROVIDER=huggingface
export HUGGINGFACE_API_TOKEN=your_token_here
export HUGGINGFACE_MODEL=google/flan-t5-large

# Test the integration
python scripts/demo_huggingface.py
```

**Note**: Free Hugging Face tier has rate limits (~30 requests/minute). For production, consider upgrading to a paid tier or using a local Ollama instance.

## Docker Stack

The project includes a full Docker Compose setup for development and deployment:

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI application |
| PostgreSQL | 5432 | Database |
| Redis | 6379 | Task queue & caching |
| ChromaDB | 8001 | Vector store |
| MLflow | 5001 | Experiment tracking |
| Prometheus | 9090 | Metrics collection |
| Grafana | 3000 | Dashboards (admin/afris_admin) |

```bash
# Start all services
cd docker
docker compose up -d

# View logs
docker compose logs -f api

# Stop all services
docker compose down
```

## CI/CD Pipeline

AFRIS uses GitHub Actions for automated testing and deployment:

- **CI Workflow**: Runs linting (ruff, black, mypy), unit tests, integration tests, and Docker builds
- **CD Workflow**: Automated deployment to staging and production with manual approval gates

### Testing Coverage

```bash
# Run tests with coverage
pytest --cov=agents --cov=core --cov=orchestrator -v --cov-report=html

# View coverage report
open htmlcov/index.html
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Support

For questions, issues, or feature requests:
- Open an issue on GitHub
- Join our Discord community
- Email: support@afris.internal

## Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph) for agent orchestration
- Uses [spaCy](https://spacy.io/) for NER
- Powered by [ChromaDB](https://www.chromadb.com/) for vector storage
- Monitored with [Prometheus](https://prometheus.io/) and [Grafana](https://grafana.com/)

---

*AFRIS v1.0.0 - Autonomous Financial Risk Intelligence System*
