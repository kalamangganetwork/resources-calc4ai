# Universal AI Resource Calculator (UARC) v1.0

Standalone generic calculator with two workflows:

1. **Resource Requirement:** model specification -> resource requirements.
2. **Resource Capability:** hardware specification -> models feasible in CPU-only, GPU-only or hybrid placement.

No hardware collector, LLM connector, runtime connector or external service is required.

## Windows / Python 3.14

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn uarc.main:app --reload --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080. API docs: http://127.0.0.1:8080/docs.

## Linux / macOS

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn uarc.main:app --reload --host 127.0.0.1 --port 8080
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Catalogs

Edit `catalog/models.json` and `catalog/hardware.json`. Included models are generic illustrative profiles, not verified metadata for named models. Replace architecture values with actual model metadata before making deployment decisions.

## Formula and limitations

- Weight estimate: `parameters × effective_bits / 8`. Actual artifact size overrides this estimate when supplied.
- KV cache (conventional Transformer/GQA approximation): `2 × layers × KV_heads × head_dim × context × concurrency × bytes_per_element`.
- RAM and VRAM are separate memory pools, never simply summed.
- Hybrid placement uses a simplified user-selected GPU fraction for weights and KV cache. Actual runtimes may place tensors differently.
- Performance output is a low-confidence memory-bandwidth roofline screening estimate. It is not a benchmark; it omits compute ceilings, KV traffic, kernel efficiency, batching and interconnect effects.
- Feasibility means the memory placement fits the supplied resource envelope under stated assumptions. It does not guarantee runtime/model/accelerator compatibility.
- MLA, sliding-window, recurrent/state-space, shared-KV and other non-standard architectures need specialized KV-cache formulas; do not use the conventional formula blindly.
