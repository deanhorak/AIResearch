from ughm.benchmarks.future_utility_recall import FutureUtilityRecall, run_policy_suite


def test_future_utility_benchmark_has_quadrants_and_queries():
    example = FutureUtilityRecall(sequence_length=256, seed=3).sample()
    assert {e.event_type for e in example.events} >= {"A", "B", "C", "D"}
    assert example.queries
    assert len(example.tokens) == 256


def test_future_utility_random_layout_keeps_events_causal():
    example = FutureUtilityRecall(vocab_size=128, sequence_length=128, seed=8,
                                  random_layout=True).sample()
    assert all(event.position < example.queries[0][0] for event in example.events
               if event.query_position is not None)


def test_oracle_beats_surprise_on_useful_recall():
    generator = FutureUtilityRecall(sequence_length=256, seed=4)
    rows = run_policy_suite((generator.sample() for _ in range(10)), capacity=4)
    assert rows["oracle"]["useful_event_recall"] >= rows["surprise"]["useful_event_recall"]
    assert "attention" in rows and "influence" in rows
