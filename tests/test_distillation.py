from ughm.config import ModelConfig
from ughm.models import build_model
from ughm.training import train_teacher_student


def test_teacher_student_distillation_path():
    cfg = ModelConfig(vocab_size=64, width=16, layers=1, heads=4, ff_width=32, max_seq_len=16)
    result = train_teacher_student(build_model("transformer", cfg), build_model("recurrent", cfg),
                                   vocab_size=64, sequence_length=8, batch_size=1, steps=1)
    assert result["steps"] == 1
