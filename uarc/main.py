import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .engine import Model, Hardware, requirement, capability

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title='Universal AI Resource Calculator', version='1.0.0')
app.mount('/static', StaticFiles(directory=str(Path(__file__).parent/'static')), name='static')

class ModelIn(BaseModel):
    name: str = 'Custom model'
    parameters_b: float = Field(gt=0)
    effective_bits: float = Field(gt=0, le=32)
    layers: int = Field(gt=0)
    kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    context_tokens: int = Field(gt=0)
    parallel_sequences: int = Field(default=1, gt=0)
    kv_bytes: float = Field(default=2, gt=0)
    weight_file_gib: float | None = Field(default=None, gt=0)

class HardwareIn(BaseModel):
    name: str = 'Custom hardware'
    ram_available_gib: float = Field(ge=0)
    vram_available_gib: float = Field(ge=0)
    cpu_bandwidth_gib_s: float = Field(default=35, gt=0)
    gpu_bandwidth_gib_s: float = Field(default=300, gt=0)
    cpu_runtime_gib: float = Field(default=2, ge=0)
    gpu_runtime_gib: float = Field(default=1.5, ge=0)
    os_reserve_gib: float = Field(default=0, ge=0)
    utilization: float = Field(default=.35, gt=0, le=1)

def read_json(file):
    with (ROOT/'catalog'/file).open(encoding='utf-8') as f: return json.load(f)

@app.get('/')
def home(): return FileResponse(Path(__file__).parent/'static'/'index.html')
@app.get('/api/health')
def health(): return {'status':'ok','version':'1.0.0'}
@app.get('/api/catalog/models')
def models(): return read_json('models.json')
@app.get('/api/catalog/hardware')
def hardware(): return read_json('hardware.json')
@app.post('/api/requirement')
def calc_requirement(data: dict):
    try: return requirement(Model(**data['model']), Hardware(**data['hardware']), float(data.get('hybrid_fraction',.5)))
    except (KeyError, TypeError, ValueError) as e: raise HTTPException(400,str(e))
@app.post('/api/capability')
def calc_capability(data: dict):
    try: return {'hardware':data['hardware']['name'],'results':capability([Model(**x) for x in data['models']],Hardware(**data['hardware']))}
    except (KeyError, TypeError, ValueError) as e: raise HTTPException(400,str(e))
