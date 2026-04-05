from pathlib import Path
import json

import streamlit as st

from agentdoctor.adapters import extract_simulations, normalize_trajectory
from agentdoctor.diagnose import diagnose_trajectory
from agentdoctor.repair import build_repair_plan

st.set_page_config(page_title="AgentDoctor", layout="wide")
st.title("AgentDoctor")
st.caption("Structured failure diagnosis for tool-using agent trajectories")

path = Path(
    st.text_input(
        "τ²-style results JSON",
        "examples/results_sample.json",
    )
)

if not path.exists():
    st.info("Enter the path to a results.json file.")
    st.stop()

payload = json.loads(path.read_text(encoding="utf-8"))
sims = extract_simulations(payload)

options = []
for i, sim in enumerate(sims):
    traj = normalize_trajectory(sim)
    options.append((i, traj.task_id or f"trajectory_{i}"))

selected_label = st.selectbox(
    "Trajectory",
    options,
    format_func=lambda x: x[1],
)
sim = sims[selected_label[0]]
traj = normalize_trajectory(sim)
diagnosis = diagnose_trajectory(traj)
plan = build_repair_plan(traj, diagnosis)

left, right = st.columns(2)
with left:
    st.subheader("Diagnosis")
    st.metric("Primary failure", diagnosis.primary)
    st.metric("Confidence", f"{diagnosis.confidence:.0%}")
    st.write("Labels:", diagnosis.labels)
    st.write("Failed reward components:", diagnosis.unresolved_reward_components)
    for item in diagnosis.evidence:
        st.write("•", item)

with right:
    st.subheader("Targeted retry plan")
    st.write(plan.objective)
    for i, action in enumerate(plan.actions, start=1):
        st.write(f"{i}. {action}")
    st.code(plan.retry_instruction)

st.subheader("Tool calls")
for call in traj.tool_calls:
    st.json(
        {
            "message_index": call.index,
            "name": call.name,
            "arguments": call.arguments,
        }
    )
