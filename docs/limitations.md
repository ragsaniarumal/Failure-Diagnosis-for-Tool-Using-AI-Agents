# Limitations

## It is not a semantic judge

The base classifier uses explicit trajectory and reward signals.

It can identify patterns such as tool errors, loops and failed reward components, but it cannot understand every subtle policy violation from raw conversation text.

## Reward signals are benchmark-specific

A DB failure means the benchmark's DB outcome check failed. It does not by itself reveal which exact business rule or field was wrong.

## Tool-error detection is lexical

The default detector searches for a configurable set of strong error terms.

A tool can return a semantically bad result without using one of those terms, or use the word "error" in a harmless context.

## Repeated calls can occasionally be legitimate

The same tool may need to be called repeatedly in some tasks.

The repeated-signature rule is therefore a diagnostic signal, not universal proof of faulty reasoning.

## `user_stop` is ambiguous

A user can stop because the task is solved, because the agent failed, or because the simulator behaved unexpectedly.

AgentDoctor only marks an unsuccessful user stop when reward is zero, and assigns lower confidence than direct reward/tool evidence.

## Reference actions are not universally mandatory

For outcome-based tasks, a reference action trajectory can describe one way to reach the target DB state.

AgentDoctor intentionally avoids labelling a missing reference action as failure unless ACTION actually gates the reward.

## Synthetic corruption accuracy is not real-agent accuracy

The included benchmark tests known injected patterns.

High performance there does not establish high diagnostic accuracy on natural agent failures.

## Repair plans are recommendations

The base repository generates targeted retry instructions but does not claim that they improve τ²-bench pass rate without an actual rerun experiment.
