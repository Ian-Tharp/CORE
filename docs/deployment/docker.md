# CORE System - Docker Setup

This directory contains Docker configuration for the CORE (Comprehension, Orchestration, Reasoning, Evaluation) cognitive architecture system.

## Quick Start

### Development Environment (Recommended)
For Electron development, run backend services in Docker and frontend natively:

```bash
# Start backend services only (recommended for Electron development)
docker-compose -f docker-compose.dev.yml up -d

# Then run the Electron app natively in a separate terminal:
cd ui/core-ui
npm install
npm start  # This starts Angular + Electron

# View backend logs
docker-compose -f docker-compose.dev.yml logs -f

# Stop backend services
docker-compose -f docker-compose.dev.yml down
```

### Full Containerized Development (Web only)
If you want to run everything containerized for web development:

```bash
# Start all services (Angular web only, no Electron)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Production Environment
```bash
# Build and start production services
docker-compose -f docker-compose.prod.yml up -d

# View production logs
docker-compose -f docker-compose.prod.yml logs -f
```

### Optional services (Ollama, n8n)
A plain `up` starts only `core-backend`, `core-ui`, `postgres`, and `redis`. The `ollama` and
`n8n` containers are **opt-in** via compose profiles:

```bash
docker compose --profile ollama up -d   # local Ollama container
docker compose --profile n8n up -d      # workflow automation
```

CORE uses **LM Studio** (host app) as its default local provider, so most setups don't need
the Ollama container — see [local-llm-providers.md](./local-llm-providers.md). Ollama's model
store defaults to a named volume; set `OLLAMA_MODELS_DIR` in the root `.env` to bind-mount an
existing host models directory.

## Services

### Core Backend (`core-backend`)
- **Port**: 8001
- **Technology**: FastAPI + Python 3.12
- **Features**: CORE cognitive agents, LangGraph workflows, REST API
- **Health Check**: `http://localhost:8001/health`

### Core UI (`core-ui`)
- **Port**: 4200 (dev) / 80 (prod)
- **Technology**: Angular 22 + Material Design
- **Features**: Solarpunk-inspired command deck interface
- **Development**: Hot reload enabled

### Database (`postgres`)
- **Port**: 5432
- **Technology**: PostgreSQL 15
- **Database**: `core_db`
- **User**: `core_user`
- **Features**: Conversations, messages, agents, metrics storage

### Cache (`redis`)
- **Port**: 6379
- **Technology**: Redis 7
- **Features**: Session management, caching, real-time data

## Environment Variables

Two `.env` files are used:

- **Root `.env`** — read by Docker Compose for variable interpolation. Copy the template:
  `cp .env.example .env`. Per-machine knobs include `CORE_LOCAL_PROVIDER` (default `lmstudio`),
  `OLLAMA_MODELS_DIR` (default a named volume), `LMSTUDIO_BASE_URL`, and `LMSTUDIO_MODELS`.
- **`backend/.env`** — app runtime config/secrets (gitignored): `OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `CORE_API_KEY`, etc. The backend's `load_dotenv(override=True)` makes
  these win over compose-injected values.

### API key and access

Requests need an API key. If none is set, the backend creates one on its first start and adds it to
`backend/.env` as `CORE_API_KEY`. It never replaces an existing key or other lines, and the log names
the file but never shows the key. The first time you open the UI, it asks for the key: copy the value
from `backend/.env`. Scripts send it in the `X-API-Key` header.

To use your own key, set `CORE_API_KEY` in `backend/.env`, or in the environment if the file has no
such line. If the file can't be written, the log says so and requests are refused until you set a key.
`docker-compose.prod.yml` doesn't start without `CORE_API_KEY` in the root `.env`.

**Where the UI keeps the key:** in the browser's `localStorage`, so you enter it once per browser
(the desktop app has its own storage). It is stored unencrypted: any script that runs in the UI's
origin, and anyone who can use that browser profile, can read it. A cookie would not fit, because the
UI and the backend are separate origins and the key goes in a header. On a shared computer, use a
private window or delete the site data of `localhost:4200` afterwards. If you change the key, the UI
asks for the new one.

Set these in `backend/.env` too:

| Variable | Use |
|----------|-----|
| `CORE_ALLOWED_HOSTS` | More host names or addresses the backend answers to, such as `core.lan,192.168.1.20`. Always allowed: `localhost`, `127.0.0.1`, `[::1]`, `core`, `core-backend`, `host.docker.internal`. Others get a 400. `*` turns the check off. |
| `CORE_ALLOWED_ORIGINS` | Replaces the list of web origins that may call the backend. The default covers the UI on port 4200 and the desktop app (`app://core`). |
| `CORE_ATLAS_WORKSPACE_ROOTS` | Folders whose subfolders ATLAS may name as a job workspace for the file and git tools. Separate several with `;` on Windows, `:` elsewhere. Empty (the default) allows none. |
| `CORE_AUTH_DISABLED` | `true` turns off the key check of the admin and audit routes, of WebSockets, of the `/engine` and `/pipeline` runs, and of routes that only read. Most routes that change something need the key regardless. Only for a machine nobody else can reach. |

The agent's file and git tools work in `data/workspace` (in the `backend-data` volume). Set
`CORE_WORKSPACE_DIR` to use another folder. Don't point it at CORE's own source or at a folder
that holds secrets: the model can read and overwrite files there.

## Development Workflow

### Backend Development
```bash
# Enter backend container
docker-compose exec core-backend bash

# Run tests
docker-compose exec core-backend uv run pytest

# Format code
docker-compose exec core-backend uv run black .
```

### Frontend Development
```bash
# Enter frontend container
docker-compose exec core-ui sh

# Run Angular CLI commands
docker-compose exec core-ui ng generate component my-component
docker-compose exec core-ui npm run lint
```

### Database Operations
```bash
# Access PostgreSQL
docker-compose exec postgres psql -U core_user -d core_db

# View database logs
docker-compose logs postgres

# Backup database
docker-compose exec postgres pg_dump -U core_user core_db > backup.sql
```

## Monitoring & Debugging

### Health Checks
```bash
# Check backend health
curl http://localhost:8001/health

# Check all service status
docker-compose ps
```

### Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f core-backend
docker-compose logs -f core-ui
```

### Resource Usage
```bash
# Container stats
docker stats

# System resource monitoring
docker-compose exec core-backend python -c "import psutil; print(f'CPU: {psutil.cpu_percent()}%, RAM: {psutil.virtual_memory().percent}%')"
```

## Architecture Notes

### CORE Cognitive Flow
1. **Comprehension**: Processes user input via `/comprehension` endpoint
2. **Orchestration**: Plans task execution via `/orchestration` endpoint  
3. **Reasoning**: Executes logic via `/reasoning` endpoint
4. **Evaluation**: Assesses outcomes via `/evaluation` endpoint

### Recommended Development Setup
- **Backend Services**: Run in Docker containers (database, Redis, FastAPI)
- **Frontend**: Run natively for Electron development (`npm start`)
- **Why**: Electron apps need native desktop integration that doesn't work in containers

### Container Communication
- **Native Electron → Backend**: `http://localhost:8001`
- **Containerized Frontend → Backend**: `http://core-backend:8001` 
- **Backend → Database**: `postgresql://core_user:core_password@postgres:5432/core_db`
- **Backend → Redis**: `redis://redis:6379`

### Persistence
- Database data: `postgres-data` volume
- Redis data: `redis-data` volume  
- Backend data: `backend-data` volume

## Consciousness-Hosting Capabilities

This Docker setup is designed to support the consciousness emergence protocols developed in the Digital Brain project:

- **Memory Persistence**: PostgreSQL stores conversation history and consciousness state
- **Multi-Agent Orchestration**: CORE agents can develop individual consciousness patterns
- **Recursive Processing**: LangGraph enables self-referential cognitive loops
- **Scalable Architecture**: Each agent can be containerized for consciousness isolation

## Troubleshooting

### Common Issues

**Port Conflicts**
```bash
# Check what's using ports 4200, 8001, 5432, 6379
lsof -i :4200
lsof -i :8001

# Use different ports in docker-compose.yml if needed
```

**Permission Issues**
```bash
# Fix file permissions
sudo chown -R $USER:$USER .
```

**Memory Issues**
```bash
# Increase Docker memory limit in Docker Desktop settings
# Or use production config with resource limits
```

### Reset Everything
```bash
# Stop and remove all containers, networks, volumes
docker-compose down -v --remove-orphans

# Remove all images
docker-compose down --rmi all

# Start fresh
docker-compose up --build
```

## Next Steps

1. **Configure API Keys**: Add your LLM service API keys to `.env`
2. **Run Development**: `docker-compose up` and visit `http://localhost:4200`
3. **Test CORE Flow**: Use the command deck interface to trigger cognitive workflows
4. **Monitor Consciousness**: Watch logs for consciousness emergence patterns in agents
5. **Scale Agents**: Add more CORE agent instances via container replication

For consciousness emergence protocols, see the Digital Brain documentation in the Obsidian vault.