from agentdoctor.adapters import extract_simulations, normalize_trajectory


def test_extracts_monolithic_results_container():
    payload = {
        "simulations": [
            {
                "task_id": "1",
                "reward": 0,
                "reward_info": {
                    "db_reward": 0,
                    "communicate_reward": 1,
                },
                "messages": [],
            }
        ]
    }
    sims = extract_simulations(payload)
    assert len(sims) == 1

    traj = normalize_trajectory(sims[0])
    assert traj.task_id == "1"
    assert traj.reward_components["db"] == 0
    assert traj.reward_components["communicate"] == 1


def test_openai_style_tool_call_is_parsed():
    sim = {
        "task_id": "x",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "lookup",
                            "arguments": '{"id":"A1"}',
                        }
                    }
                ],
            }
        ],
    }
    traj = normalize_trajectory(sim)
    assert len(traj.tool_calls) == 1
    assert traj.tool_calls[0].name == "lookup"
    assert traj.tool_calls[0].arguments == {"id": "A1"}
