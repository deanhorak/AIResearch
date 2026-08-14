from pathlib import Path

from ughm.cli import main
from ughm.data import TextStream, Vocabulary
from ughm.config import ModelConfig, TrainConfig
from ughm.models import build_model
from ughm.training import evaluate_text_stream, train_text_stream, train_corpus_suite
from ughm.experiments import phase3_natural_transfer_report


def test_local_corpus_training_and_evaluation(tmp_path: Path):
    path = tmp_path / "corpus.txt"
    path.write_text(("alpha beta gamma delta epsilon zeta eta theta " * 20), encoding="utf-8")
    vocab = Vocabulary.build([path.read_text()], size=32)
    stream = TextStream(path, vocab, sequence_length=8)
    model = build_model("recurrent", ModelConfig(vocab_size=len(vocab.id_to_token), width=16,
        layers=1, heads=4, ff_width=32, max_seq_len=16))
    result = train_text_stream(model, stream, TrainConfig(batch_size=1, sequence_length=8,
        steps=1, mixed_precision=False), steps=1)
    assert result["tokens"] == 8
    assert evaluate_text_stream(model, stream)["perplexity"] > 0


def test_matched_corpus_suite_is_runnable(tmp_path: Path):
    path = tmp_path / "corpus.txt"
    path.write_text(("alpha beta gamma delta epsilon zeta eta theta " * 20), encoding="utf-8")
    result = train_corpus_suite(str(path), ("transformer", "recurrent"), vocab_size=32,
                                width=8, layers=1, sequence_length=8, batch_size=1,
                                steps=1, device="cpu")
    assert set(result["models"]) == {"transformer", "recurrent"}
    assert result["models"]["recurrent"]["evaluation"]["perplexity"] > 0


def test_natural_teacher_state_transfer_is_runnable(tmp_path: Path):
    path = tmp_path / "transfer.txt"
    path.write_text(("alpha beta gamma delta epsilon zeta eta theta " * 40), encoding="utf-8")
    result = phase3_natural_transfer_report(str(path), steps=1, seed=1, device="cpu")
    assert result["evaluation"]["student_distilled"]["loss"] > 0
