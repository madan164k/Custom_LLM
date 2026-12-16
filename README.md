# Custom LLM

<One-line description: what the model does and for what task.>

![Model performance](model_performance.png)

## Overview

This project covers the full workflow of a custom language model: training, evaluation and serving through an API.

- **Training:** `train.py` <what model it fine-tunes or trains, and on which dataset>
- **Evaluation:** `evaluate.py` <metrics it reports>
- **Serving:** `simple_api.py` exposes the model over HTTP with FastAPI

## Tech Stack

| Area | Tools |
|---|---|
| Modeling | PyTorch, Hugging Face Transformers, Datasets, Accelerate |
| Evaluation | scikit-learn, pandas, NumPy, Matplotlib |
| Serving | FastAPI, Uvicorn, Pydantic, pydantic-settings |
| Demo UI | Gradio |
| Logging | Loguru |

## Project Structure

```text
Custom_LLM/
├── train.py              # model training
├── evaluate.py           # evaluation and metrics
├── simple_api.py         # FastAPI inference server
├── model_performance.png # evaluation results
├── requirements.txt
└── pyproject.toml
```

## Getting Started

Requires Python <version from pyproject.toml>.

```bash
git clone https://github.com/madan164k/Custom_LLM.git
cd Custom_LLM
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Train**
```bash
python train.py
```

**Evaluate**
```bash
python evaluate.py
```

**Run the API**
```bash
uvicorn simple_api:app --host 0.0.0.0 --port 8000
```

Example request:
```bash
curl -X POST http://localhost:8000/<endpoint> \
  -H "Content-Type: application/json" \
  -d '{"<field>": "<example input>"}'
```

## Results

| Metric | Value |
|---|---|
| <metric> | <value> |

See `model_performance.png` for the full chart.

## Limitations

- <Training data size and domain>
- <What the model is not meant for>

## Roadmap

- [ ] Add automated tests
- [ ] Add Dockerfile
- [ ] <your next step>

## License

<MIT or your choice>
