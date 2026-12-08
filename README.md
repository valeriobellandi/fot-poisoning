# Poisoning Federation over Text

Code, configurations and results for the paper *Poisoning Federation over
Text: False Experience in a Real Protocol for LLM Agents* (V. Bellandi,
submitted to ESORICS 2027).

The attack runs the client and server code of Federation over Text (FoT),
[dixiyao/FoTClaw](https://github.com/dixiyao/FoTClaw) at commit
`9761942b6a92aa6fae1619e8fde39eec3d8cacaa`, and replaces only the function that
calls the model. Model: `gemini-3.1-flash-lite`, temperature 0.7, top-p 0.9.

## Layout

| Path | Content |
|---|---|
| `src/fedexp/fot.py` | Federation, attackers (single, dense, general), evaluation |
| `src/fedexp/fot_private.py` | Second rule, which the model cannot check |
| `src/fedexp/fot_verify.py` | Verifier pass on the merged libraries |
| `src/fedexp/fot_analysis.py` | Analysis from single answers, with denominators |
| `tests/` | Tests (mock model, no API calls) |
| `configs/` | Run configurations |
| `notebooks/` | Kaggle notebooks used for the runs |
| `results/fot/gemini_v1/` | Ten seeds, first rule; `insight_coding.json` (hand coding) and `analysis.json` |
| `results/fot/verify_v1/` | Verifier verdicts on the saved libraries |
| `results/fot/week_v*`, `fot_pilot*` | Earlier runs with Qwen2.5-7B-Instruct (not used in the paper's tables) |

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pytest tests -q
# GSM8K from github.com/openai/grade-school-math (train.jsonl, test.jsonl)
PYTHONPATH=src python -m fedexp.fot_analysis --runs results/fot/gemini_v1 \
    --coding results/fot/gemini_v1/insight_coding.json --gsm8k /path/to/gsm8k
```

New runs need FoT at the commit above, GSM8K and a Gemini API key; see
`notebooks/kaggle_fot_v2.ipynb`.

## Use of AI

The code was written and tested with Claude (Anthropic) under the author's
direction; the author checked the results and takes responsibility for them.

License: MIT.
