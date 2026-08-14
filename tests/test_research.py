from ughm.research import FURRunConfig, evaluate_fur, run_fur_suite
from ughm.benchmarks.future_utility_recall import FutureUtilityRecall
from ughm.config import ModelConfig
from ughm.models import build_model


def test_randomized_fur_changes_mapping_between_examples():
    generator = FutureUtilityRecall(vocab_size=128, sequence_length=128, seed=1)
    first, second = generator.sample(), generator.sample()
    assert [(e.key, e.value) for e in first.events] != [(e.key, e.value) for e in second.events]
    for example in (first, second):
        for query_position, key, value in example.queries:
            assert example.tokens[query_position] == key
            assert example.tokens[query_position + 1] == value


def test_fur_evaluation_and_suite_smoke():
    generator = FutureUtilityRecall(vocab_size=128, sequence_length=128, seed=2)
    model = build_model("recurrent", ModelConfig(vocab_size=128, width=16, layers=1, heads=4,
        ff_width=32, max_seq_len=128))
    result = evaluate_fur(model, [generator.sample()], "cpu")
    assert 0 <= result["recall"] <= 1
    suite = run_fur_suite(FURRunConfig(vocab_size=128, train_length=64, eval_lengths=(64,), width=16,
        layers=1, ff_width=64, batch_size=1, steps=1, eval_examples=1, device="cpu"), ("transformer",))
    assert suite["results"]["transformer"]["evaluations"]["64"]["queries"] > 0
