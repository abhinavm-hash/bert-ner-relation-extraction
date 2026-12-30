# Runbook

All commands are run from the project root. The Docker and Kubernetes files are a
blueprint: try them once on your own machine before depending on them.

## Run locally
    pip install -r requirements.txt
    python -m nerre.baseline          # creates the models in checkpoints/
    uvicorn nerre.api:app --port 8000

Open http://localhost:8000/docs to try the API from the browser.

## Run with Docker
    docker compose -f deploy/docker-compose.yml up --build

## Kubernetes
    docker build -f deploy/Dockerfile -t nerre-api:1.0 .
    # push the image to your registry and put its address in deploy/k8s.yaml
    kubectl apply -f deploy/k8s.yaml
    kubectl get pods,hpa

The autoscaler needs metrics-server in the cluster.

## Monitoring
* `/health` shows which backend is loaded (`baseline` or `bert`).
* `/metrics` gives request count, error count and total latency for that one pod.
* Each request writes one JSON log line. Document text is never logged.

## Common problems
| Problem | What to do |
|---|---|
| "checkpoints/... is missing" | Run `python -m nerre.baseline` before building the image |
| BERT not being used | Both `ner_bert/` and `relation_bert/` must be inside `checkpoints/` |
| Pod killed for memory | Raise the memory limit; two BERT models need more than the baseline |
| Slow responses with BERT | Use a GPU node, or send shorter documents |

## Updating a model
Train, compare the new numbers in `results/` with the old ones, build an image with a
new tag and apply it. To go back: `kubectl rollout undo deployment/nerre-api`.

## Security
The API has no login. Keep it inside a private network, or put a gateway with
authentication in front of it, especially for clinical text.
