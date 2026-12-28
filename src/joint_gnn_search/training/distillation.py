"""Train-node-only knowledge distillation, independent of inference."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TrainingDistillation(nn.Module):
    """Compute CE plus KL(teacher || student) on explicitly selected train rows."""

    def __init__(self, teacher_train_logits: Tensor, temperature: float, weight: float):
        super().__init__()
        if temperature <= 0 or not 0 <= weight <= 1 or teacher_train_logits.ndim != 2:
            raise ValueError("Invalid distillation settings")
        self.temperature = temperature
        self.weight = weight
        self.register_buffer("teacher_probs", torch.softmax(teacher_train_logits.detach() / temperature, dim=1))

    def forward(self, student_train_logits: Tensor, training_labels: Tensor) -> Tensor:
        ce = F.cross_entropy(student_train_logits, training_labels)
        if self.weight == 0:
            return ce
        if student_train_logits.shape != self.teacher_probs.shape:
            raise ValueError("Student and teacher must use identical training rows")
        log_probs = F.log_softmax(student_train_logits / self.temperature, dim=1)
        kl = F.kl_div(log_probs, self.teacher_probs, reduction="batchmean")
        return (1 - self.weight) * ce + self.weight * self.temperature**2 * kl
