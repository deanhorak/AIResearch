from ughm.benchmarks.future_utility_recall import FutureUtilityRecall, evaluate_online_policy


def test_online_oracle_has_causal_recall_metrics():
    example = FutureUtilityRecall(vocab_size=128, sequence_length=128, seed=3).sample()
    result = evaluate_online_policy(example, capacity=6, policy="oracle")
    assert 0 <= result["online_recall"] <= 1
    assert result["queries"] > 0


def test_future_utility_distribution_profiles_change_labels():
    balanced = FutureUtilityRecall(vocab_size=128, sequence_length=64, seed=2,
                                   profile="balanced").sample()
    flipped = FutureUtilityRecall(vocab_size=128, sequence_length=64, seed=2,
                                  profile="utility_flipped").sample()
    assert [e.future_utility for e in balanced.events] != [e.future_utility for e in flipped.events]
