# RLM Experiments

This repository hosts a lightweight, REPL-driven implementation of Recursive Language Models (RLMs) for experimentation.

**Highlights**
- `main.py` runs the classic needle-in-a-haystack workflow against a million-line synthetic corpus using `RLM_REPL`.
- `examples/headnotes/` demonstrates how to pair the agent with DSPy to generate headnotes from a corpus of Supreme Court opinions and export them to PDF.
- `rlm/` contains the reusable runtime: the REPL orchestrator, recursive planner, and OpenAI client utilities.

![RLM diagram](media/rlm.png)

## Quickstart

```
pip install -r requirements.txt
python main.py
```

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` depending on the provider you plan to use.

### Headnotes PDF Demo

```
python -m examples.headnotes.demo
```

The script reads markdown opinions in `examples/headnotes/opinions/`, invokes the DSPy pipeline via `configure_dspy_with_rlm`, and writes a PDF report to `reports/supreme_court_headnotes.pdf`.

## Project Layout

```
examples/          # runnable demos
  headnotes/       # DSPy headnotes pipeline + PDF reporter
media/             # illustrative images
reports/           # generated artifacts (e.g., headnotes PDF)
rlm/               # core RLM package
```

## Development Notes
- Follow PEP 8 and keep lines < 100 chars.
- Prefer running modules with `python -m` so imports resolve relative to `rlm`.
- Optional rich logging can be enabled via `RLM_REPL(enable_logging=True)`.