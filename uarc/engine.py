from dataclasses import dataclass, asdict

GIB = 1024 ** 3
GB = 10 ** 9

@dataclass
class Model:
    name: str
    parameters_b: float
    effective_bits: float
    layers: int
    kv_heads: int
    head_dim: int
    context_tokens: int
    parallel_sequences: int = 1
    kv_bytes: float = 2.0
    weight_file_gib: float | None = None

@dataclass
class Hardware:
    name: str
    ram_available_gib: float
    vram_available_gib: float
    cpu_bandwidth_gib_s: float = 35.0
    gpu_bandwidth_gib_s: float = 300.0
    cpu_runtime_gib: float = 2.0
    gpu_runtime_gib: float = 1.5
    os_reserve_gib: float = 0.0
    utilization: float = 0.35

def weights(m: Model) -> float:
    if m.weight_file_gib is not None:
        return m.weight_file_gib
    return m.parameters_b * GB * m.effective_bits / 8 / GIB

def kv_cache(m: Model) -> float:
    # Conventional Transformer/GQA approximation.
    return 2 * m.layers * m.kv_heads * m.head_dim * m.context_tokens * m.parallel_sequences * m.kv_bytes / GIB

def memory_status(required: float, capacity: float, reserve: float = 0.0) -> dict:
    usable = max(0.0, capacity - reserve)
    headroom = usable - required
    ratio = headroom / usable if usable else (-1 if required else 1)
    state = 'insufficient' if headroom < -1e-9 else ('comfortable' if ratio >= .20 else 'tight')
    return {'required_gib': round(required, 3), 'available_gib': round(usable, 3), 'headroom_gib': round(headroom, 3), 'status': state}

def performance(m: Model, h: Hardware, gpu_fraction: float) -> dict:
    # Low-confidence roofline screen: one weight read/token; excludes KV traffic and compute ceilings.
    w = weights(m)
    cpu_w, gpu_w = w * (1-gpu_fraction), w * gpu_fraction
    seconds = (cpu_w / h.cpu_bandwidth_gib_s if cpu_w else 0) + (gpu_w / h.gpu_bandwidth_gib_s if gpu_w else 0)
    tps = (1 / seconds * h.utilization) if seconds else 0
    return {'decode_tps_screening_estimate': round(tps, 2), 'confidence': 'low', 'method': 'Memory-bandwidth roofline screening, not a benchmark.'}

def evaluate(m: Model, h: Hardware, mode: str, gpu_fraction: float = .5) -> dict:
    w, kv = weights(m), kv_cache(m)
    if mode == 'cpu':
        cr, gr, f = w + kv + h.cpu_runtime_gib, 0, 0
    elif mode == 'gpu':
        cr, gr, f = 0, w + kv + h.gpu_runtime_gib, 1
    elif mode == 'hybrid':
        f = gpu_fraction
        cr = (w + kv) * (1-f) + h.cpu_runtime_gib
        gr = (w + kv) * f + h.gpu_runtime_gib
    else:
        raise ValueError('mode must be cpu, gpu, or hybrid')
    cpu = memory_status(cr, h.ram_available_gib, h.os_reserve_gib)
    gpu = memory_status(gr, h.vram_available_gib)
    return {'mode': mode, 'gpu_fraction_assumed': f, 'cpu': cpu, 'gpu': gpu,
            'feasible': cpu['status'] != 'insufficient' and gpu['status'] != 'insufficient',
            'performance': performance(m, h, f)}

def best_hybrid(m: Model, h: Hardware) -> dict | None:
    feasible = [evaluate(m, h, 'hybrid', i/20) for i in range(21)]
    feasible = [x for x in feasible if x['feasible']]
    return max(feasible, key=lambda x: x['performance']['decode_tps_screening_estimate']) if feasible else None

def requirement(m: Model, h: Hardware, hybrid_fraction=.5) -> dict:
    w, kv = weights(m), kv_cache(m)
    return {'model': asdict(m), 'weights_gib': round(w, 3), 'kv_cache_gib': round(kv, 3),
            'total_model_memory_gib': round(w+kv, 3), 'storage_planning_gib': round(w*1.1, 3),
            'placements': {k: evaluate(m,h,k,hybrid_fraction if k=='hybrid' else .5) for k in ('cpu','gpu','hybrid')},
            'caveat': 'RAM and VRAM are separate pools. Hybrid split is an assumption, not runtime placement.'}

def capability(models: list[Model], h: Hardware) -> list[dict]:
    out=[]
    for m in models:
        c, g, hy = evaluate(m,h,'cpu'), evaluate(m,h,'gpu'), best_hybrid(m,h)
        candidates = [x for x in (c, g, hy) if x is not None and x['feasible']]
        best = max(candidates, key=lambda x: x['performance']['decode_tps_screening_estimate']) if candidates else None
        mode = best['mode'].upper() if best else 'None'
        out.append({'model':m.name,'parameters_b':m.parameters_b,'effective_bits':m.effective_bits,
                    'weights_gib':round(weights(m),3),'kv_cache_gib':round(kv_cache(m),3),
                    'cpu_feasible':c['feasible'],'gpu_feasible':g['feasible'],'hybrid_feasible':hy is not None,
                    'hybrid_gpu_fraction':hy['gpu_fraction_assumed'] if hy else None,
                    'recommended_mode':mode,'status':'feasible' if best else 'insufficient',
                    'performance_screening':best['performance'] if best else None})
    return out
