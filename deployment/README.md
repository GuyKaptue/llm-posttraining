# Deployment

Containerized serve surface (vLLM OpenAI-compatible) for the aerospace QA model.

## Build
```bash
docker build -f deployment/Dockerfile -t aerospace-llm:local .
```

## Verify image (no model required)
```bash
docker run --rm aerospace-llm:local python -c "import llmpt; print('ok')"
```

## Run (requires GPU + mounted model)
```bash
docker run --rm --gpus all -p 8000:8000 \
  -v /path/to/merged-model:/models/merged \
  aerospace-llm:local
```

Notes:
- Docker daemon must be running for build/run commands.
- The default command runs `python -m llmpt.serve --config configs/qwen25_0_5b/serve.yaml`.
- Mount a real merged model and point `model_path`/volume accordingly; do not bake weights into the image.
- No live latency/throughput numbers are claimed without a measured run (`outputs/*/impact/impact_report.json`).
