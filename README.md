# EpochDB Distributed Server

[![Docker Pulls](https://img.shields.io/docker/pulls/jersobh/epochdb)](https://hub.docker.com/r/jersobh/epochdb)
[![Docker Image Version (latest by date)](https://img.shields.io/docker/v/jersobh/epochdb?sort=date)](https://hub.docker.com/r/jersobh/epochdb)
[![Publish](https://img.shields.io/github/actions/workflow/status/jersobh/epochdb-server/docker-publish.yml)](https://github.com/jersobh/epochdb-server/actions/workflows/docker-publish.yml)
[![GitHub release (latest by date)](https://img.shields.io/github/v/release/jersobh/epochdb-server)](https://github.com/jersobh/epochdb-server/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EpochDB Distributed Server** is an asynchronous, high-concurrency memory and vector database server designed for agentic workloads. Built on top of the core [EpochDB Agentic Memory Engine](https://github.com/jersobh/epochdb), it supports multi-node clustering with automatic horizontal sharding, consistent hashing write distribution, and direct prefix-based routing.

**Current release:** `0.17.3` · requires core engine **`epochdb >= 1.15.1`** (4× faster search, hub-aware multi-hop beam search, cold-tier caching, native GLiNER extraction, and cross-shard multi-hop bridging).

---

## Architectural Design

The cluster follows a MongoDB-style coordinator/gateway and storage shard architecture:

```
                  ┌──────────────────┐
                  │   HTTP Clients   │
                  └────────┬─────────┘
                           │ HTTP POST/GET
                           ▼
                  ┌──────────────────┐
                  │   Coordinator    │ (Gateway / Router Node)
                  └─┬──────┬──────┬──┘
                    │      │      │ HTTP (Routed / Broadcasted)
         ┌──────────┘      │      └──────────┐
         ▼                 ▼                 ▼
┌────────────────┐ ┌────────────────┐ ┌────────────────┐
│    Shard 0     │ │    Shard 1     │ │    Shard 2     │ (Storage Nodes)
└────────────────┘ └────────────────┘ └────────────────┘
```

### 1. Node Roles (`NODE_MODE`)
A server instance runs in one of two modes depending on environment variables:
1. **Shard Mode (Storage Node)**:
   - Hosts a local `AsyncEpochDB` instance (leveraging the core [EpochDB](https://github.com/jersobh/epochdb) library).
   - Manages physical SQLite files, WAL buffers, Parquet archives, and HNSW vector indexes locally.
   - Saves data under a configured `STORAGE_DIR`.
2. **Coordinator Mode (Router/Gateway Node)**:
   - Does not run a database locally.
   - Receives cluster configuration (URLs of the shards) via `SHARD_NODES`.
   - Distributes writes using consistent hashing and ID prefixing.
   - Parallelizes query searches and graph retrievals across shards, merging and ranking results.

### 2. Sharding & Routing
* **Consistent Hashing**: When writing memory through the coordinator, it hashes the memory `text` using MD5 consistent hashing to assign the write to a target shard node.
* **ID Prefixing**: Each generated ID is prefixed as `shard{index}-{uuid_hex}`. When fetching, updating, or deleting a memory, the coordinator parses the prefix to route the request **directly** to the target shard, avoiding expensive cluster-wide broadcasts. Broadcast is used as a fallback only if the prefix is missing or invalid.
* **Query Re-ranking**: For semantic queries, the coordinator queries all shards in parallel and aggregates, merges, and re-ranks the results by cosine similarity score before returning the top `k` candidates.
* **Graph Merging**: For `/entity_graph`, nodes and edges are retrieved from all shards and merged (set union) dynamically.

### 3. Replication & High Availability (HA)
In un-replicated sharding, each shard holds a unique slice of the database; if a shard goes down, its memories and graph edges become temporarily unavailable. To prevent single-point-of-failure data loss, EpochDB supports **replica sets**:

* **Replication Syntax (`+`)**: Use `+` in `SHARD_NODES` to group nodes into a replica set that shares the same partition:
  * Pure Replicated Cluster (1 shard group, 3 replicas):
    `SHARD_NODES=http://replica0:8080+http://replica1:8080+http://replica2:8080`
  * Sharded + Replicated (2 shards, 2 replicas each):
    `SHARD_NODES=http://s0a:8080+http://s0b:8080,http://s1a:8080+http://s1b:8080`
* **Automatic Failover**: The coordinator periodically health-probes all replicas. If a replica crashes, read and write operations automatically fall back to the surviving healthy replica(s) in the group.
* **Tunable Write Consistency**: Clients specify write guarantees via the `X-Consistency-Level` header:
  * `one` (default): Fast return as soon as one replica in the group acknowledges the write.
  * `quorum`: Succeeds only when a majority ($\lfloor n/2 \rfloor + 1$) of replicas in the group write successfully.
  * `all`: Strictly requires all replicas in the group to commit the write.

### 4. Security & Internal Tokens
* **Gateway Authentication**: The coordinator gateway enforces token-based authentication using the `X-API-Key` request header (configured via the `API_KEY` environment variable).
* **Inter-Node Shard Security**: Shard nodes enforce authentication via the `X-Internal-Token` header (configured via the `INTERNAL_AUTH_TOKEN` environment variable).
* **Header Propagation**: The coordinator gateway automatically propagates the `X-Internal-Token` to all downstream shard communication.
* **Client SDK Integration**: The client-side wrapper `AsyncRemoteEpochDB` accepts an optional `api_key` parameter at initialization and automatically attaches the correct `X-API-Key` and `X-Internal-Token` headers.

---

## Get Started

### Prerequisites
- Docker & Docker Compose
- Python 3.10+ (if running bare metal)
- Node.js 20+ (only if rebuilding EpochDB Studio locally; Docker builds it automatically)

### Choosing a Topology & Deploying via Docker Compose

EpochDB provides ready-to-run Docker Compose topologies tailored for different reliability and scaling requirements:

#### Option A: High-Availability Replicas (Recommended for Most Apps)
* **Best for**: Workloads requiring **zero data loss and high availability**. If any replica dies, the surviving nodes hold 100% of the memories, skills, and graph relationships.
* **Topology**: 1 coordinator gateway + 3 storage replicas in one replica set.
```bash
docker compose -f docker-compose.replicas.yml up --build -d
```
* **Endpoints**:
  * Coordinator Gateway: `http://localhost:8080`
  * Replicas 0, 1, 2: `http://localhost:8081`, `http://localhost:8082`, `http://localhost:8083`

#### Option B: Standard Sharded Cluster (Scale-Focused)
* **Best for**: Datasets requiring maximum write throughput and horizontal RAM scaling across multiple independent shards.
* **Topology**: 1 coordinator gateway + 3 independent storage shards (partitioned via consistent hashing).
```bash
docker compose up --build -d
```
* **Endpoints**:
  * Coordinator Gateway: `http://localhost:8080`
  * Shards 0, 1, 2: `http://localhost:8081`, `http://localhost:8082`, `http://localhost:8083`

#### Option C: Sharded + High-Availability Replicas (Enterprise Scale & HA)
* **Best for**: Large-scale vector volumes that exceed single-machine memory **and** require multi-replica fault tolerance.
* **Topology**: 1 coordinator gateway + 2 shard groups $\times$ 2 replicas per shard (4 storage nodes total).
```bash
docker compose -f docker-compose.sharded-ha.yml up --build -d
```
* **Endpoints**:
  * Coordinator Gateway: `http://localhost:8080`
  * Shard 0 (Replicas A/B): `http://localhost:8081`, `http://localhost:8082`
  * Shard 1 (Replicas A/B): `http://localhost:8083`, `http://localhost:8084`

Open **EpochDB Studio** at [http://localhost:8080/visualize](http://localhost:8080/visualize) (also served at `/`).

### Production Cloud Deployment (Kubernetes & Terraform)

For production deployments on AWS (EKS), GCP (GKE), or Azure (AKS), you can use the Kubernetes manifests and Terraform templates provided in the [deploy/](deploy/) directory.

This sets up:
- A `StatefulSet` with stable internal hostnames for the sharded storage nodes.
- A stateless `Deployment` for the coordinator gateway.
- A public cloud `LoadBalancer` to expose the gateway.

Please refer to the comprehensive [Multi-Cloud Deployment Guide](deploy/README.md) for step-by-step setup instructions.

### Running from Docker Hub Image

You can pull and run a node directly from the Docker Hub registry:

#### 1. Pull the Image
```bash
docker pull jersobh/epochdb:latest
```

#### 2. Run as a Shard Node (Storage Node)
Start a shard storage node, binding it to port `8080` on the host, and mounting a local directory to persist SQLite data, Parquet archives, and vector indexes:
```bash
docker run -d \
  --name epochdb-shard \
  -p 8080:8080 \
  -e NODE_MODE=shard \
  -e STORAGE_DIR=/data \
  -e INTERNAL_AUTH_TOKEN=your-secure-internal-token \
  -v /absolute/path/to/local/data:/data \
  jersobh/epochdb:latest
```

#### 3. Run as a Coordinator Node (Gateway Router)
Start a gateway router node that distributes queries across backend shards:
```bash
docker run -d \
  --name epochdb-coordinator \
  -p 8080:8080 \
  -e NODE_MODE=coordinator \
  -e SHARD_NODES=http://shard0-ip:8080,http://shard1-ip:8080 \
  -e API_KEY=your-client-api-key \
  -e INTERNAL_AUTH_TOKEN=your-secure-internal-token \
  jersobh/epochdb:latest
```

### Local Configuration

Environment variables used by the server:
- `NODE_MODE`: `"shard"` (default) or `"coordinator"`.
- `SHARD_NODES`: Comma-separated list of backend shard URLs (e.g. `http://shard0:8080,http://shard1:8080`). To configure replica sets (high-availability replication groups), join replica URLs within a shard group using `+` (e.g., `http://shard0-a:8080+http://shard0-b:8080,http://shard1-a:8080+http://shard1-b:8080`). Required in coordinator mode.
- `STORAGE_DIR`: Local data storage directory (default: `./shared_memory`).
- `API_KEY`: Client access API Key for the coordinator gateway (enforces `X-API-Key` header authentication).
- `INTERNAL_AUTH_TOKEN`: Secure token used for inter-node communication between the coordinator and shards (enforces `X-Internal-Token` header authentication).
- `COORDINATOR_HTTP_TIMEOUT`: Coordinator→shard request timeout in seconds (default: `120`). Keep it at or above the time a busy shard needs to finish an embedding batch.
- `COORDINATOR_STATS_TIMEOUT`: Timeout in seconds for the 5s `/stats` health probes (default: `15`). Probe timeouts keep the previous health status instead of flapping shards to `unhealthy`.
- `COORDINATOR_HEALTHZ_TIMEOUT`: Timeout for live shard `/healthz` probes when the metrics cache is still empty (default: `10`). After the first poll, coordinator `/healthz` uses the cache so Docker healthchecks do not flap under embed load.
- `LOG_LEVEL`: Root logging level (default: `INFO`). httpx per-request logs are always capped at WARNING.

---

## API Reference

All requests and responses use JSON.

### 1. `POST /remember`
Ingests a new memory.
* **Payload**:
  ```json
  {
    "text": "Factual text to store.",
    "metadata": { "optional": "metadata", "triples": [["subject", "predicate", "object"]] },
    "id": "optional-predefined-id"
  }
  ```
* **Response**:
  ```json
  { "status": "success", "id": "shard1-46bb87d8..." }
  ```

### 1a. `POST /remember_batch`
Ingests multiple memories in a single network roundtrip. In coordinator mode, items are partitioned by target shard via consistent hashing and sent concurrently.
* **Payload**:
  ```json
  {
    "items": [
      { "text": "Item 1", "metadata": { "category": "science" } },
      { "text": "Item 2", "metadata": { "category": "history" } }
    ]
  }
  ```
* **Response**:
  ```json
  { "status": "success", "atom_ids": ["shard0-1234...", "shard1-5678..."] }
  ```

### 1b. `POST /replace`
Atomically replaces an existing memory atom in-place.
* **Payload**:
  ```json
  {
    "atom_id": "shard1-46bb87d8...",
    "new_text": "Updated content replacement.",
    "new_triples": [["subject", "predicate", "object"]],
    "new_metadata": { "version": 2 }
  }
  ```
* **Response**:
  ```json
  { "status": "success", "id": "shard1-46bb87d8..." }
  ```

### 1c. `POST /propose`
Two-phase state commit endpoint validating a proposed memory transition against Linear-Causal Action Graph (LCAG) constraints.
* **Payload**:
  ```json
  {
    "text": "Temperature sensor calibrated to 25.0 C.",
    "metadata": { "sensor_id": "temp_01" }
  }
  ```
* **Response**:
  ```json
  { "status": "APPROVED", "memory_id": "shard0-..." }
  ```
  *(or `{ "status": "REJECTED", "detail": "Violates causal invariant..." }`)*

### 2. `POST /get`
Retrieves a memory by ID.
* **Payload**: `{ "memory_id": "shard1-46bb87d8..." }`
* **Response**:
  ```json
  {
    "id": "shard1-46bb87d8...",
    "payload": "Factual text to store.",
    "payload_type": "text",
    "embedding": [0.012, -0.054, ...],
    "triples": [["subject", "predicate", "object"]],
    "created_at": 1719542000.123,
    "access_count": 1,
    "epoch_id": "epoch_active",
    "metadata": { "optional": "metadata" }
  }
  ```

### 3. `POST /query`
Performs semantic hybrid search with BM25 / RRF fusion.
* **Payload**:
  ```json
  {
    "query": "search query string",
    "k": 5,
    "min_score": 0.0,
    "cold_search_mode": "probe",
    "filters": { "optional": "metadata-filters" },
    "context_window": 1
  }
  ```
* **Response**:
  ```json
  {
    "results": [
      {
        "id": "shard1-46bb87d8...",
        "text": "Factual text to store.",
        "metadata": { 
          "optional": "metadata",
          "context_neighbors": [
            {
              "id": "shard1-12345678...",
              "payload": "First turn: Hello, my name is Bob.",
              "created_at": 1719541990.123,
              "memory_type": "episodic",
              "metadata": {}
            }
          ]
        },
        "created_at": 1719542000.123,
        "score": 0.892
      }
    ]
  }
  ```

### 3a. `POST /multi_hop`
Performs graph-relational multi-hop semantic retrieval.
* **Payload**:
  ```json
  {
    "query": "Who is connected to Marie Curie?",
    "k": 5,
    "hops": 2
  }
  ```
* **Response**: Same format as `POST /query`, with multi-hop context ranked by RRF.

### 3b. Procedural Skills (`/skills`)
Registers and retrieves reusable operational recipes via `SkillIndex`.
* `POST /skills/remember`: `{ "skill_name": "data_analysis", "recipe": "...", "metadata": {} }`
* `GET /skills/{skill_name}` & `POST /skills/get`: Fetch skill definition.
* `GET /skills`: List all registered skills across the cluster.

### 3c. User Profiles & Snapshots (`/profiles`, `/summary`)
Stores long-term user preferences and retrieves dynamic context summaries.
* `POST /profiles/remember`: `{ "user_id": "user_42", "fact_text": "Prefers Python." }`
* `GET /profiles/{user_id}` & `POST /profiles/get`: Fetch profile memories for a user.
* `GET /summary/snapshot` & `POST /summary/snapshot`: Aggregated textual summary snapshot of active hot memories.

### 3d. `POST /adaptive_query`
Intelligently routes the query using LLM-orchestration (supporting Gemini, OpenAI, and Anthropic) or local rules offline.
* **Payload**:
  ```json
  {
    "query": "Where does Jeff live?",
    "k": 5,
    "context_window": 1
  }
  ```
* **Response**: Same format as `POST /query`.

### 4. `POST /update`
Updates an existing memory's text or metadata.
* **Payload**:
  ```json
  {
    "memory_id": "shard1-46bb87d8...",
    "text": "new text payload",
    "metadata": { "updated": "metadata" }
  }
  ```
* **Response**: `{ "status": "success" }`

### 5. `POST /delete`
Deletes a memory.
* **Payload**:
  ```json
  {
    "memory_id": "shard1-46bb87d8...",
    "hard": false
  }
  ```
* **Response**: `{ "status": "success" }`

### 6. `GET /entity_graph`
Retrieves the combined entity graph.
* **Parameters**: `entity_id` (string, required), `depth` (integer, default: 2)
* **Response**:
  ```json
  {
    "nodes": ["Marie Curie", "radium"],
    "edges": [
      {
        "source": "Marie Curie",
        "target": "radium",
        "predicate": "discovered",
        "memory_id": "shard0-abc..."
      }
    ]
  }
  ```

### 7. `POST /get_timeline`
Gets chronological memories across all nodes.
* **Payload**: `{ "entity_id": "optional", "start": 0.0, "end": 1719542000.0 }`
* **Response**: `{ "memories": [...] }`

### 8. `GET /stats`
Retrieves aggregated metrics.
* **Response**:
  ```json
  {
    "memory_count": 12,
    "l1_size": 2,
    "l2_size": 10,
    "entity_count": 5
  }
  ```

### 9. `POST /compact`
Compact all cluster nodes.
* **Response**: `{ "status": "compaction completed" }`

### 10. `GET /visualize` (also `GET /`)
Serves **EpochDB Studio** — the React knowledge-graph explorer (2D/3D, Explorer dock, Memory Inspector, import/export, auth/scope, theme, SSE live updates).
* **Response**: Built SPA from [`ui/`](ui/) (hashed assets under `/assets/`), with `window.__EPOCHDB_SERVER_CONFIG__` injected for mode, version, and default auth tokens.
* **Source**: React + Vite app in `ui/`; production build output in `src/static/ui/`.
* **Local UI rebuild** (bare metal / after UI changes with a bind-mounted `src/`):
  ```bash
  cd ui && npm install && npm run build
  ```
  Docker images build the UI automatically in a multi-stage Dockerfile.

### 11. `POST /v1/analytics/query`
Execute a DuckDB SQL analytical query over Cold Tier Parquet archives.
* **Payload**: `{ "query": "SELECT COUNT(*) as total FROM cold_tier" }`
* **Response**: `{ "status": "success", "data": [{ "total": 42 }], "count": 1 }`

---

## Caching & ETag Performance Optimization

The coordinator gateway includes a built-in, zero-dependency, write-invalidated in-memory cache layer:
- **HTTP cache validation (`If-None-Match` / `304 Not Modified`)**: Using computed ETags, read requests can return `304 Not Modified` directly from the gateway, yielding a **2.3x speedup** on direct memory lookups.
- **Local read-through caching**: Query operations (`/query`, `/adaptive_query`) are cached locally in coordinator memory, reducing query latency by **11.5x** (from 56ms to <5ms).
- **Tenant-isolated namespaces**: Cache namespaces are isolated by tenant and namespace (`(tenant, namespace)` tuple).
- **Stale-free consistency**: Any mutation write operation (`POST /remember`, `POST /update`, `POST /delete`, `POST /compact`) increments the context's state version and immediately flushes its cached reads, ensuring that stale data is never served to clients.

## Client SDK Usage

Use the provided `client.py` wrapper to interact with the database:

```python
import asyncio
from epochdb import AsyncRemoteEpochDB

async def main():
    # Connect to the coordinator gateway
    db = AsyncRemoteEpochDB(host="127.0.0.1", port=8080, api_key="test-api-key-12345")
    
    # Store a memory
    memory_id = await db.remember(
        "Marie Curie discovered radium.", 
        metadata={"triples": [("Marie Curie", "discovered", "radium")]}
    )
    print(f"Stored: {memory_id}")
    
    # Semantic Query
    res = await db.query("Marie Curie discoveries", k=1)
    if res:
        print(f"Query match: {res[0].text} (Score: {res[0].score})")
    
    # Entity Graph
    graph = await db.entity_graph("Marie Curie")
    print(f"Graph: {graph}")
    
    await db.close()


if __name__ == "__main__":
    asyncio.run(main())
```

---

## Performance & Load Testing

### Engine retrieval (via EpochDB 1.15.1)

Official-dataset scores measured on the core engine (same stack this server ships). Metric = gold answer / evidence turn in returned atoms — retrieval, not LLM-judged QA.

| Benchmark | Workload | Metric | Score | Search Latency (mean / p95) |
|---|---|---|---:|---:|
| **LoCoMo-10** *(full official)* | 10 convs · 5,882 turns · 1,986 QA (1,540 answerable) | recall@10 | **0.941** (1,449/1,540) | **72.2 ms / 101.7 ms** |
| **ConvoMem** *(Salesforce slice)* | 500 QA cases · dual-turn · query decompose | recall@5 | **0.898** (449/500) | **19.4 ms / 32.9 ms** |
| **LongMemEval_S** *(official)* | 304 questions · ~48 sessions / ~115K tok each | recall@10 | **0.993** (302/304) | — |
| **NIAH** *(full Inspect Evals grid)* | 15×15 = 225 trials (8K–120K tokens) | recall@5 | **1.000** (225/225) | **70.7 ms** *(19.8 ms p50)* |

Earlier v1.14 snapshot (same embedder/seed): LoCoMo recall@50 **0.955** (1472/1542), ConvoMem recall@5/@10/@20 **0.80 / 0.86 / 1.00** (`n=50`), LongMemEval_S recall@10 **0.860** (`n=50`). Full logs: [epochdb/benchmark.md](https://github.com/jersobh/epochdb/blob/main/benchmark.md).

Coordinator knobs for large namespaces (`~1k+` atoms): `COORDINATOR_QUERY_TIMEOUT` / `COORDINATOR_GRAPH_TIMEOUT` (default **12s**), `MAX_QUERY_K` (default **50**).

### Load testing

The server includes two options for load testing and performance benchmarking:

### Option A: Custom Async Performance Script (Recommended, Zero Setup)
1. **Self-contained (auto-spins local cluster)**:
   ```bash
   poetry run python tests/load_test.py --run-local-cluster --concurrency 10 --duration 30
   ```
2. **Against a running cluster (Docker Compose)**:
   - Start the cluster: `docker compose up -d`
   - Run the load test:
     ```bash
     poetry run python tests/load_test.py --target http://localhost:8080 --api-key test-api-key-12345 --concurrency 10 --duration 30
     ```

### Option B: Locust Interactive Load Test (Web UI)
1. Start the cluster: `docker compose up -d`
2. Run Locust:
   ```bash
   API_KEY=test-api-key-12345 poetry run locust -f tests/locustfile.py
   ```
3. Open `http://localhost:8089` in your browser to spawn users and view latency graphs.

### Integration Tests (pytest)
To execute a quick dry-run check of the load test script via pytest:
```bash
poetry run pytest tests/load_test.py
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](file:///home/jeff/Projects/epochdb-server/LICENSE) file for details.

