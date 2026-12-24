# TrainTrack

TrainTrack is a self-hosted platform for running and tracking ML training jobs. You submit a job, a worker runs it on
Kubernetes or on your own machine, and every run keeps its code version, data snapshot, settings, logs, metrics and
output files. It answers which data and settings produced a model, and why a job failed.

Results below come from an Apple Silicon laptop.

![Runs dashboard](docs/screenshots/runs-dashboard.png)

<!-- RESULTS:START -->

## Results

### Training runs

5 runs of a small CNN on MNIST (70,000 images), submitted through the API and trained by the worker on the laptop's GPU ([data](docs/results/training_runs.json)):

| Run | Optimizer | Learning rate | Batch | Epochs | Wall time (s) | Val accuracy | Test accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| `9b3a2bdf` | sgd | 0.01 | 64 | 2 | 39.1 | 98.45% | 98.51% |
| `302871cc` | adam | 0.001 | 64 | 2 | 40.7 | 98.30% | 98.69% |
| `fc1e38b9` | adam | 0.002 | 256 | 2 | 34.7 | 98.23% | 98.22% |
| `483e480d` | adam | 0.0005 | 128 | 2 | 25.0 | 97.70% | 98.28% |
| `2cb95fd1` | adamw | 0.0003 | 512 | 2 | 20.8 | 95.17% | 96.02% |

The run with the best validation accuracy, `9b3a2bdf`, was scored again by a separate evaluation job: 98.51% accuracy and 98.50% macro F1 on 10,000 test images.

The store kept 21 artifacts in 7.95 MiB. Storing identical files once saved 33.26% of the bytes written.

### Kubernetes

2 training runs as Kubernetes Jobs on a local kind cluster, on the CPU ([data](docs/results/k8s_runs.json)). There was one worker, so the second run waited for the first:

| Run | Waiting in queue (s) | Submit to pod running (s) | Pod running (s) | Total (s) | Test accuracy |
|---|---:|---:|---:|---:|---:|
| `e2829cb4` | 0.45 | 1.96 | 174.04 | 174.61 | 97.97% |
| `d2ee183e` | 176.98 | 178.08 | 104.70 | 281.68 | 97.45% |

**NVIDIA GPU jobs are dry-run only.** The API server accepted the manifest that requests `nvidia.com/gpu`, but no job has run on such a node.

### Scheduler throughput

30 jobs that do nothing, sent by 6 clients, then worked off by 1, 2 or 4 workers ([data](docs/results/benchmark.json)). One pass each on a laptop, so treat these as rough:

| Workers | Submitted per second | Submit p50 (ms) | Submit p95 (ms) | Finished per second |
|---:|---:|---:|---:|---:|
| 1 | 76.2 | 65.8 | 134.7 | 13.9 |
| 2 | 66.8 | 79.5 | 146.7 | 25.6 |
| 4 | 74.2 | 79.0 | 98.3 | 46.4 |

### Failures

A job that always fails was tried 2 times, as configured, with 2.1 s between the attempts. It ended as `FAILED` with 1 message in the dead-letter queue ([data](docs/results/reliability.json)).

<!-- RESULTS:END -->

## How it works

```mermaid
flowchart LR
    UI["React 18 + TypeScript\nRedux Toolkit / RTK Query"] -->|REST + SSE| API["Flask API\napp factory + blueprints"]
    API --> PG[("PostgreSQL 16\nruns, transitions,\nmetrics, snapshots,\nartifacts")]
    API --> REDIS[("Redis 7\nleaderboard cache,\nrate limits,\nlog streams,\nresource samples")]
    API -->|publish run| EX{{"RabbitMQ 3.13\nexchange: traintrack"}}
    EX -->|runs.submitted| W["Worker scheduler\nprefetch=1, SELECT FOR UPDATE\nSKIP LOCKED claim"]
    W -.->|TTL retry + backoff| EX
    EX -->|runs.dead| DLQ[("DLQ\nruns.dead")]
    W -->|TRAINTRACK_EXECUTOR=local| LOCAL["LocalExecutor\nsubprocess + timeout"]
    W -->|TRAINTRACK_EXECUTOR=kubernetes| K8S["Kubernetes executor\nbatch/v1 Job\nnvidia.com/gpu when requested"]
    K8S --> POD["Job Pod\n(CPU/MPS or GPU)"]
    LOCAL --> PY["PyTorch train/eval\nreal CNN + metrics"]
    POD --> PY
    PY -->|POST metrics + resources| API
    PY -->|content-addressed writes| CAS[("Artifact store\nsha256 -> artifacts/aa/hash")]
    API -->|/metrics scrape| PROM["Prometheus"] --> GRAF["Grafana"]
```

- **Run states:** a run goes from `QUEUED` to `SCHEDULED`, `RUNNING` and then `SUCCEEDED`, `FAILED` or `CANCELED`.
  Illegal changes raise an error, and every change is recorded with who made it and why.
- **Workers:** each worker claims runs with `SELECT ... FOR UPDATE SKIP LOCKED`, so several can work at once. If one
  dies, its lock expires and the run is retried.
- **Data snapshots:** a snapshot is hashed and checked before any run may use it.
- **Artifacts:** files are stored under their SHA-256, so identical files are kept once. Each evaluation report links
  to its checkpoint, run and snapshot.

## How to run

You need Python 3.11, Docker, and Node.js 20 or newer. The ports are set in `.env`.

```bash
cp .env.example .env
make install
make up          # Postgres, Redis, RabbitMQ, Prometheus, Grafana
make migrate
make snapshot    # downloads MNIST and builds the data snapshot
make api         # http://localhost:8010
make worker      # in a second terminal
cd frontend && npm ci && npm run dev   # dashboard at http://127.0.0.1:5273
```

Submit a run with the dashboard, or with curl:

```bash
export API=http://localhost:8010 TT_KEY=tt_dev_local_key_do_not_use_in_prod
SNAP=$(curl -sS "$API/api/snapshots" -H "X-API-Key: $TT_KEY" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["snapshots"][0]["id"])')
EXP=$(curl -sS -X POST "$API/api/experiments" -H "X-API-Key: $TT_KEY" \
  -H 'Content-Type: application/json' -d '{"name":"my-first-experiment"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -sS -X POST "$API/api/runs" -H "X-API-Key: $TT_KEY" \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: demo-run-001' \
  -d "{\"experiment_id\":\"$EXP\",\"job_kind\":\"train\",\"dataset_snapshot_id\":\"$SNAP\",
       \"hyperparams\":{\"lr\":0.001,\"batch_size\":128,\"epochs\":1,\"optimizer\":\"adam\"}}"
```

For Kubernetes, `make kind-up` builds a local cluster with the API and a worker, and `make kind-down` removes it. It
needs kind, kubectl and about 8 GB of memory for Docker.

```bash
make test lint                               # needs the services from make up
cd frontend && npm test && npm run lint
make bench results                           # rerun the benchmark, refresh the results above
```

## Validated and not validated

Validated: 86 backend and 21 frontend tests. The integration tests run a real job through the API, RabbitMQ, a worker
and PyTorch, and cover a lost broker connection, a worker that dies, and cancelling a running job. CI also deploys to a
kind cluster and trains a model there.

Not validated: CUDA training and GPU scheduling, which have only been dry-run, and more than four workers.

## API

Every endpoint under `/api` needs an `X-API-Key` header. Errors are JSON.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Postgres + Redis readiness |
| `GET` | `/metrics` | Prometheus exposition (no key) |
| `POST` | `/api/experiments` | Create experiment |
| `GET` | `/api/experiments` | List experiments with run counts |
| `GET` | `/api/experiments/<id>` | Experiment detail and runs |
| `GET` | `/api/experiments/<id>/leaderboard` | Best validation score per run, 30s Redis cache, invalidated on metric write |
| `POST` | `/api/runs` | Submit run; requires `Idempotency-Key`; replay returns 200 |
| `GET` | `/api/runs` | Filter by experiment/status/kind with keyset pagination |
| `GET` | `/api/runs/<id>` | Detail, queue position, full transition timeline |
| `POST` | `/api/runs/<id>/cancel` | Cancel queued/scheduled/running run |
| `POST` | `/api/runs/<id>/metrics` | Batch metric ingest (≤1000 points) |
| `GET` | `/api/runs/<id>/metrics` | Metric points, optional `names` filter |
| `POST` | `/api/runs/<id>/resources` | Batch device utilization/memory samples |
| `GET` | `/api/runs/<id>/resources` | Device samples for the utilization panel |
| `GET` | `/api/runs/<id>/logs?tail=N` | Recent log lines |
| `GET` | `/api/runs/<id>/logs/stream` | SSE replay then tail |
| `GET` | `/api/artifacts?run_id=&kind=` | Artifact listing |
| `GET` | `/api/artifacts/<sha>/lineage` | Artifact → run → hyperparams/git_sha → snapshot chain |
| `GET` | `/api/snapshots` | Validated snapshots for the picker |
| `GET` | `/api/snapshots/<id>` | Snapshot manifest detail |
| `GET` | `/api/queue/health` | Work/retry/DLQ depths from RabbitMQ |

Settings are listed in `.env.example`.

## Limitations

- On Apple GPUs the utilization shown is the training process's CPU use, because there is no GPU counter to read.
- Artifacts are kept on a local disk. A real cluster would need shared or object storage.
- The kind setup loses its database when the pod is removed, and uses development passwords
  (`deploy/k8s/secret.yaml`). Replace both before real use.
- If Redis is down, rate limits stop applying, so the API stays available.
- The dashboard is for one operator. Its API key is built into the page, and there are no user accounts or TLS.

## What I learned

- **It worked on my machine because of a file Git was ignoring.** A broad `.gitignore` rule hid a whole package, so CI failed on code
  I could run locally. A clean clone would have shown it at once.
- **More workers help, but not perfectly.** Going from one worker to four raised throughput from 13.9 to 46.4 jobs per second, about
  3.3 times.
- **Queue time and run time are different problems.** With one Kubernetes worker, the second run waited 177 seconds and then ran
  for 105.
- **Content addressing pays for itself.** Storing identical files once saved a third of the bytes written.
- **Accepted is not the same as run.** Kubernetes accepted my GPU job in a dry run, but I have never run one on an NVIDIA node, so I
  label it that way.
- **Documentation can go stale without anyone noticing.** A script now checks that the results in this README match the result
  files.
