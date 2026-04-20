# Methodology

## Research question

When a tool-using conversational agent fails, can structured trajectory evidence identify a useful failure category and produce a targeted retry instruction?

AgentDoctor deliberately separates:

```text
task evaluation
from
failure diagnosis
from
retry planning
```

It does not replace the benchmark grader.

## Why τ²-bench?

τ²-bench stores conversational trajectories with tool use and task rewards. Its public documentation distinguishes outcome-based scoring from action-sequence matching.

For the standard airline, retail and telecom tasks, the final reward is typically gated by DB state and required communication. A reference action list can be used to construct the target state without making that exact sequence mandatory.

That distinction matters for diagnosis.

A failed DB reward should produce:

```text
"final environment state is wrong"
```

not automatically:

```text
"the agent failed to copy reference action #3"
```

unless ACTION is explicitly part of the reward basis.

## Normalization layer

`adapters.py` accepts:

- a single trajectory dictionary;
- a list of trajectories;
- common monolithic `results.json` containers.

It normalizes:

- task id
- total reward
- reward components
- termination reason
- messages
- tool calls
- tool results
- evaluation criteria

The adapter is intentionally schema-tolerant because trajectory exports can evolve.

## Failure taxonomy

### `tool_error`

A tool response contains a strong failure signal such as:

```text
error
exception
invalid
not found
failed
denied
```

This is high-confidence local evidence.

### `repeated_tool_loop`

The same normalized tool name + argument signature appears at least three times.

This identifies loops independently of whether the final step limit was reached.

### `step_limit`

Termination reason explicitly reports a max-step / step-limit condition.

### `db_state_mismatch`

The DB reward component is zero.

This says the final environment state did not match the benchmark target under the available reward evidence.

### `no_tool_action_on_db_failure`

The DB component failed and no tool call could be parsed.

This is a more specific subtype of DB failure.

### `missing_required_communication`

The communication reward component is zero.

The retry should focus on the missing user-facing information rather than redo correct environment operations.

### `required_action_missing`

The ACTION component is zero.

Only here does AgentDoctor recommend matching an action-gated requirement.

### `unsuccessful_user_stop`

The interaction ended with a user-stop marker while the final reward remained zero.

This is deliberately lower confidence because user stop alone does not prove an agent error.

## Diagnosis priority

One trajectory can contain several signals.

For example:

```text
tool error
→ same bad call repeated
→ max steps reached
```

AgentDoctor returns all labels but selects one primary diagnosis using a fixed priority so that the retry controller gets one actionable root-cause hypothesis.

Local tool failure is prioritized over downstream symptoms such as hitting the step limit.

## Repair planning

The repair planner is not an LLM.

It maps the diagnosed failure to a structured retry packet containing:

- objective
- ordered actions
- retry instruction
- assumptions to avoid

Example:

```text
tool_error
    ↓
return to last successful result
    ↓
inspect rejected argument
    ↓
change argument/tool
    ↓
do not repeat identical failing signature
```

## Controlled corruption benchmark

A diagnostic system needs labelled failures.

Rather than hand-label real τ²-bench runs and silently introduce subjective judgments, AgentDoctor includes a controlled corruption benchmark.

It begins from successful synthetic tool trajectories and introduces one known failure:

```text
tool error
repeated tool loop
DB mismatch
missing communication
ACTION failure
DB failure with no tool action
step limit
clean pass
```

Because the injected failure is known, top-1 diagnosis accuracy is measurable.

This benchmark validates that the implemented rules detect the patterns they claim to detect.

It does **not** estimate failure prevalence or performance on real benchmark trajectories.

## Real-run analysis

For actual τ²-bench output:

```bash
python scripts/analyze_results.py \
  --input path/to/results.json \
  --output diagnostics.json \
  --failed-only
```

The output should be treated as structured diagnostic evidence, not as a replacement for benchmark reward computation or human review.

## Targeted retry experiment

A full downstream experiment can compare:

```text
blind retry
vs
diagnosis-aware retry
```

by feeding `repair_plan.retry_instruction` into the same agent on a second run.

That requires a model/provider and benchmark environment, so the base repository keeps it optional rather than fabricating retry-success numbers.
