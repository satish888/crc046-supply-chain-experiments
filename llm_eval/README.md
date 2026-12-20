# LLM confidence-gate evaluation (Algorithm 5)

Runs Algorithm 5 in shadow mode on labeled exception cases whose correct action follows from written policies,
fits the isotonic calibration map on the first 70% of cases, and reports on the remaining 30%:
accuracy, expected calibration error of self-reported versus calibrated confidence, and precision and coverage
of autonomous execution at each threshold, with the threshold chosen by the 95% Wilson lower bound rule.

```
pip install numpy scikit-learn
export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY=...
python llm_eval.py --provider anthropic --model claude-haiku-5-5
python llm_eval.py --provider openai --model gpt-4o-mini
```

600 cases x 5 samples = 3,000 API calls. Responses are cached in responses_<model>.jsonl, so an interrupted run resumes.
`--provider mock` tests the pipeline only; its results are not meaningful.

## Free option: run locally with Ollama (no API key, no cost)

```
ollama list                      # check the exact model tag, e.g. qwen2.5:7b
ollama serve                     # only if Ollama is not already running
python3 llm_eval.py --provider ollama --model qwen2.5:7b --cases 400 --workers 2
```

400 cases x 5 samples = 2,000 local calls. On an Apple Silicon laptop with a 7B model this takes roughly
one to three hours. Progress is printed every 50 calls, and the run resumes from the cache if interrupted.
The summary is printed at the end and saved to results_qwen2.5_7b.json.
