from agentdoctor.benchmark import (
    evaluate_diagnostics,
    generate_corruption_benchmark,
)


def test_corruption_benchmark_is_balanced_and_measurable():
    samples = generate_corruption_benchmark(
        per_class=3,
        seed=7,
    )
    summary, details = evaluate_diagnostics(samples)

    assert summary["classes"] == 8
    assert summary["examples"] == 24
    assert 0 <= summary["top1_diagnosis_accuracy"] <= 1
    assert len(details) == 24
