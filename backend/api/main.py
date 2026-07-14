"""
api/main.py

FastAPI backend serving simulation output for the dashboard (PRD Flow 1–7).

Run from the `backend/` directory:
    uvicorn api.main:app --reload

Then visit http://localhost:8000/docs for interactive API docs.
"""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="M-Pesa Liquidity API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LOGS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "transaction_logs"
MATRICES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "matrices"


def _load_agent_log(agent_id: int) -> pd.DataFrame:
    path = LOGS_DIR / f"agent_{agent_id}.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No data for agent_id={agent_id}. Run simulator.py first.",
        )
    return pd.read_csv(path)


def _all_agent_ids() -> list[int]:
    if not LOGS_DIR.exists():
        return []
    ids = []
    for f in LOGS_DIR.glob("agent_*.csv"):
        try:
            ids.append(int(f.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(ids)


@app.get("/api/simulation/agents")
def get_agents():
    """List available agent IDs — for populating the dashboard's agent selector."""
    ids = _all_agent_ids()
    return {"agent_ids": ids, "count": len(ids)}


@app.get("/api/simulation/summary")
def get_summary(agent_id: int = 0):
    """
    Summary stats for a single agent (defaults to agent 0).
    """
    df = _load_agent_log(agent_id)
    return {
        "agent_id": agent_id,
        "total_transactions": int(len(df)),
        "stockout_rate": round(float(df["stockout"].mean()), 4),
        "mean_cash": round(float(df["cash"].mean()), 2),
        "mean_float": round(float(df["float"].mean()), 2),
    }


@app.get("/api/simulation/trajectory/{agent_id}")
def get_trajectory(agent_id: int):
    """
    Full (t, cash, float, is_boundary) time series for one agent.
    """
    df = _load_agent_log(agent_id)
    cols = ["t", "cash", "float", "is_boundary"]
    return df[cols].to_dict(orient="records")


@app.get("/api/matrix/transition")
def get_transition_matrix():
    """
    Transition matrix heatmap data.
    """
    path = MATRICES_DIR / "transition_matrix_full.npz"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Transition matrix not found. Run matrix analysis first.",
        )
    data = pd.DataFrame.sparse.from_spmatrix(pd.read_pickle(path))
    return {"matrix": data.values.tolist()}


@app.get("/api/matrix/spectral-gap")
def get_spectral_gap():
    """
    Spectral gap and mixing time bound.
    """
    path = MATRICES_DIR / "spectral_gap.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Spectral gap data not found. Run matrix analysis first.",
        )
    data = pd.read_json(path)
    return data.to_dict()


@app.get("/api/svd/archetypes")
def get_svd_archetypes():
    """
    SVD archetype clustering data.
    """
    path = MATRICES_DIR / "svd_archetypes.npz"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="SVD archetype data not found. Run SVD analysis first.",
        )
    data = pd.read_pickle(path)
    return {"archetypes": data.to_dict()}


@app.get("/api/policy/dqn-training-log")
def get_dqn_training_log():
    """
    DQN training progress log.
    """
    path = MATRICES_DIR / "dqn_training_log.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="DQN training log not found. Run DQN training first.",
        )
    data = pd.read_json(path)
    return data.to_dict()


@app.get("/api/policy/comparison")
def get_policy_comparison():
    """
    Policy comparison data.
    """
    path = MATRICES_DIR / "policy_comparison.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Policy comparison data not found. Run policy benchmarking first.",
        )
    data = pd.read_json(path)
    return data.to_dict()


@app.get("/")
def root():
    return {"status": "ok", "message": "M-Pesa Liquidity API is running. See /docs."}