from pathlib import Path

from ughm.data import TextStream, Vocabulary
from ughm.experiments import phase1_memory_report


def test_text_stream_and_memory_report(tmp_path: Path):
    path = tmp_path / "tiny.txt"
    path.write_text("one two three four five six", encoding="utf-8")
    vocab = Vocabulary.build([path.read_text()])
    batches = list(TextStream(path, vocab, sequence_length=3).batches(1))
    assert batches[0].shape == (1, 3)
    rows = phase1_memory_report((128, 8192))
    assert rows["8192"]["memory_reduction"] > rows["128"]["memory_reduction"]
