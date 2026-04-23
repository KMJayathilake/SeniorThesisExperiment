# Environment Setup (Python + D-Wave Ocean)

## Create and activate virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## D-Wave configuration

1. Copy `.env.example` to `.env`
2. Set `DWAVE_API_TOKEN`

Optional:
- Run `dwave config create` to initialize local Ocean configuration profiles.

## Quick verification

```powershell
python -c "import numpy, scipy, pandas, dimod, dwave.system, dwave.samplers; print('ok')"
pytest -q
```
