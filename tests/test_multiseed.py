from ughm.research import FURRunConfig, run_fur_multiseed


def test_multiseed_runner_records_seed_variance():
    result = run_fur_multiseed(FURRunConfig(vocab_size=64, train_length=64, eval_lengths=(64,),
        width=8, layers=1, ff_width=16, batch_size=1, steps=1, eval_examples=1, device="cpu"),
        [1, 2], ("transformer",))
    assert result["summary"]["transformer"]["64"]["seed_count"] == 2
