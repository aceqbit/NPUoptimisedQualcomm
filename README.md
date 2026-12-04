# Sentinel

**A Python agent that catches ONNX models silently falling back from the Snapdragon NPU to the CPU, then fixes them, without breaking accuracy.**

`Python` `ONNX Runtime` `Qualcomm QNN` `Hexagon NPU` `Quantization (QDQ)` `AI Agents` `pytest`

---

## At a glance

| What | Detail |
|---|---|
| Pass gate | NPU share **≥ 90%** AND outputs match the FP32 reference (cosine **≥ 0.99**, top-1 agreement **≥ 97%**) |
| Verified fixes | **3**: freeze dynamic shapes (exact to 1e-4 on CPU), QDQ quantization **A8W8**, QDQ quantization **A16W8** |
| Guardrails | Only legal actions, never repeats a fix, reverts any fix that makes things worse, keeps the best version, max 4 attempts |
| Audit trail | One JSONL line per decision: what it saw, the legal options, its choice and why |
| Tests | **25** automated tests (`pytest -q`) |
| Validated | End to end on **MobileNetV2** with the simulated backend |
| Status | On-device Snapdragon run **in progress** (see Status below) |

---

## The problem

On Snapdragon X laptops, ONNX Runtime's **QNN Execution Provider** sends a model to the Hexagon NPU. But any part the NPU backend can't handle **silently runs on the CPU instead**. A model can "run with QNN" while most of its work happens on the CPU, and nothing tells you. The usual fix, quantizing the model, can quietly **break accuracy**.

Sentinel measures both problems, fixes what it can, and refuses to pass a model that only *looks* fixed.

---

## System architecture

```mermaid
flowchart TB
    model[("model.onnx<br/>FP32")] --> base["1. CPU baseline<br/>reference outputs + latency"]
    base --> scan["2. static scan<br/>symbolic dims, float vs QDQ, ops"]
    scan --> strict["3. strict probe<br/>QNN EP, CPU fallback DISABLED<br/>(subprocess + timeout)"]
    strict --> place["4. placement run<br/>QNN EP, fallback allowed<br/>NPU share, latency, outputs"]
    place --> gate{"5. gate<br/>NPU share >= 90%<br/>cosine >= 0.99<br/>top-1 >= 97%"}
    gate -- pass --> done(["PASS<br/>summary.json + report.html"])
    gate -- fail --> agent

    subgraph agentbox [6. repair agent]
        agent["observation<br/>(whitelisted fields)"] --> legal["legal actions<br/>computed by rules"]
        legal --> choose{"choose one"}
        choose -- default --> rules["rule policy"]
        choose -- optional --> llm["local LLM policy<br/>must pick a legal action"]
    end

    rules --> fix
    llm --> fix
    fix["apply fix<br/>freeze_shapes / quantize_a8w8 / quantize_a16w8"] --> vN[("model vN.onnx")]
    vN --> scan
    agentbox -.-> log[("decisions.jsonl")]
    choose -- "stop or 4 attempts" --> exhausted(["ATTEMPTS_EXHAUSTED<br/>best version kept"])
```

---

## Design in detail

### 1. Measuring NPU placement honestly
Sentinel never guesses the NPU share. It uses the first method that works:
1. **strict pass:** if the model runs with CPU fallback disabled, the share is 1.0.
2. **EP context:** share = 1 − (nodes left outside the compiled NPU context / input nodes).
3. **ORT profiling:** the fraction of kernel time spent on the QNN EP.

If none of these work, the share is `unavailable` and **the gate fails**. The strict probe runs in a subprocess with a timeout, so a hung NPU driver can't hang Sentinel. A timeout is reported as `DEVICE_UNHEALTHY` (exit code 3), and Sentinel never reboots the device on its own.

### 2. The accuracy gate
A model passes only if **both** conditions hold:
- **Placement:** NPU share ≥ 0.90.
- **Accuracy:** outputs match the CPU FP32 reference, with cosine similarity ≥ 0.99 and top-1 agreement ≥ 0.97 on the test inputs.

This is what stops "fixed" models that run on the NPU but give different answers.

### 3. The fix menu
| Fix | When it's legal | What it does |
|---|---|---|
| `freeze_shapes` | the model has symbolic (dynamic) dimensions | pins them to fixed values; verified exact on CPU (tolerance 1e-4) |
| `quantize_a8w8` | the model is still float and calibration data exists | static QDQ quantization, 8-bit activations and weights |
| `quantize_a16w8` | A8W8 was tried (or the model is already quantized) and the gate failed on **accuracy** | 16-bit activations, 8-bit weights: more accurate, still NPU-friendly |

### 4. A constrained agent
The agent sees only a **whitelisted observation** (scan results, probe status, NPU share, gate result, history). **Rules, not the model, decide which actions are legal**, and the agent can only pick from that list or `stop`. By default a fixed rule order chooses. If you enable the optional local LLM policy, it gets the same observation and legal list, and any answer outside the list is rejected and logged. The guardrails:
- no fix is tried twice;
- a fix that makes the model worse (beyond 1e-3) is **reverted**, and the best version so far is kept;
- at most 4 attempts.

Every decision is appended to `decisions.jsonl`: observation, legal actions, choice, rationale and source (rules or LLM).

### 5. Reproducible run folders
Each run writes `runs/<id>/`: an environment fingerprint, the baseline, per-version probe/placement/gate JSON, `decisions.jsonl`, every model version, `summary.json`, and a self-contained `report.html` built only from those files.

---

## Run it

```bash
python scripts/check_env.py                       # QNNExecutionProvider must be listed (on ARM64)
python scripts/get_model.py --url <model URL> --out models/base.onnx
python scripts/make_data.py --images <dir> --model models/base.onnx --calib 100 --test 100 --out data
python -m sentinel run --model models/base.onnx --inputs data/test_inputs.npz --calib data/calib_inputs.npz --dim batch_size=1
pytest -q
```

Off-device (x64): install `onnxruntime` instead of `onnxruntime-qnn` and add `--backend sim --no-llm`. Every simulated result is stamped with a **SIMULATED** banner.

Exit codes: `0` pass, `1` attempts exhausted, `2` environment error, `3` NPU unresponsive.

---

## Status

| Component | Status |
|---|---|
| Static scan, CPU baseline, metrics and gate | Built, tested, run |
| Fixes: freeze_shapes, QDQ A8W8 / A16W8 | Built, tested, run (on CPU) |
| Agent: legal actions, rule policy, decision log, HTML report | Built, tested |
| Orchestrator loop and CLI | Run end to end on the simulated backend |
| Real QNN backend and probe | Built; **not yet run on a Snapdragon device** |
| LLM policy (local, OpenAI-compatible) | Tested against a fake server only; off by default |


---

## Roadmap

Next: failure bisection, op swap, graph split, compiled-context cache, a CI guard, and a drift watcher for driver/OS updates.
