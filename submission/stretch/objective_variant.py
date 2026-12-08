"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right", Liu et al. 2025), tính tay kèm test.

Dr. GRPO sửa hai "thiên lệch" (bias) của GRPO:
  1. Bias theo độ dài: GRPO chia loss mỗi completion cho độ dài |o_i| của chính nó. Với
     advantage âm (câu sai), completion càng DÀI thì mỗi token bị phạt càng NHẸ -> model có
     xu hướng kéo dài câu trả lời sai. Dr. GRPO chia cho một hằng số (G * max_len), giống nhau
     cho mọi completion.
  2. Bias theo độ khó: GRPO chia advantage cho std của nhóm. Nhóm gần như đồng điểm (bài quá
     dễ/khó) có std nhỏ -> advantage bị phóng to. Dr. GRPO chỉ trừ trung bình (scale="none").

TRL có sẵn loss_type="dr_grpo" và scale_rewards="none". Ở đây tính bằng Python thuần, dùng lại
group_advantages, clipped_token_loss, aggregate_loss của CP2 để so sánh.

Chạy: python -m pytest -q submission/stretch/objective_variant.py
"""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss các token được giữ / (số completion * max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, marks in zip(per_token, mask):
        if len(losses) != len(marks) or len(losses) > max_len:
            raise ValueError("Hàng sai kích thước.")
        total += math.fsum(x for x, m in zip(losses, marks) if m == 1)
    return total / (len(per_token) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int = 4) -> list[float]:
    """Trọng số gradient của MỘT token trong mỗi completion (= d loss / d token_loss)."""
    n, total = len(lengths), sum(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / total for _ in lengths]
    if loss_type == "dr_grpo":
        return [1 / (n * max_len) for _ in lengths]
    raise ValueError(loss_type)


# ---------------------------------------------------------------------------
# Ví dụ tính tay
#
# Hai completion SAI cùng nhóm, advantage A = -1, ratio = 1 (bước đầu, chưa clip)
#   -> loss mỗi token = -min(1 * -1, 1 * -1) = 1.
#   o_1 dài 2 token, o_2 dài 4 token, max_len = 4.
#
#   GRPO   : mean(o_1) = 1, mean(o_2) = 1, loss = (1 + 1) / 2          = 1.0
#            trọng số token: o_1 = 1/(2*2) = 1/4, o_2 = 1/(2*4) = 1/8
#            -> token của câu sai DÀI bị phạt bằng một nửa câu sai ngắn.
#   DAPO   : (2 + 4) / 6                                                = 1.0
#            trọng số token: 1/6 cho mọi token.
#   Dr.GRPO: (2 + 4) / (2 * 4)                                          = 0.75
#            trọng số token: 1/8 cho mọi token, không phụ thuộc độ dài.
#
# Advantage của nhóm [1, 0, 0, 1]:
#   GRPO   : (r - 0.5) / (std mẫu 0.5774 + 1e-4) = ±0.8659
#   Dr.GRPO: (r - 0.5)                           = ±0.5
# Nhóm [1, 0, 0, 0, 0, 0, 0, 0] (bài khó, chỉ 1/8 đúng):
#   std mẫu = sqrt(0.125) = 0.3536 -> GRPO A(đúng) = 0.875 / 0.3537 = 2.474
#   Dr.GRPO A(đúng) = 0.875  -> không phóng to nhóm có std nhỏ.
# ---------------------------------------------------------------------------

TOKENS = [[1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
MASK = [[1, 1], [1, 1, 1, 1]]


def test_hand_example_losses():
    assert clipped_token_loss(1.0, -1.0) == 1.0
    assert aggregate_loss(TOKENS, MASK, "grpo") == 1.0
    assert aggregate_loss(TOKENS, MASK, "dapo") == 1.0
    assert dr_grpo_aggregate(TOKENS, MASK, max_len=4) == 0.75


def test_length_bias_weights():
    grpo = token_weights([2, 4], "grpo")
    assert grpo == [0.25, 0.125], "GRPO: câu sai dài bị phạt nhẹ hơn mỗi token."
    assert token_weights([2, 4], "dapo") == pytest.approx([1 / 6, 1 / 6])
    assert token_weights([2, 4], "dr_grpo") == [0.125, 0.125], "Dr. GRPO: như nhau mọi độ dài."


def test_weights_match_finite_difference():
    """Kiểm trọng số bằng sai phân: tăng loss 1 token của o_2 thêm h, đo loss gộp thay đổi bao nhiêu."""
    h = 1e-6
    bumped = [[1.0, 1.0], [1.0 + h, 1.0, 1.0, 1.0]]
    for loss_type, base, bumped_value in (
        ("grpo", aggregate_loss(TOKENS, MASK, "grpo"), aggregate_loss(bumped, MASK, "grpo")),
        ("dapo", aggregate_loss(TOKENS, MASK, "dapo"), aggregate_loss(bumped, MASK, "dapo")),
        ("dr_grpo", dr_grpo_aggregate(TOKENS, MASK, 4), dr_grpo_aggregate(bumped, MASK, 4)),
    ):
        assert (bumped_value - base) / h == pytest.approx(token_weights([2, 4], loss_type)[1], rel=1e-4)


def test_mask_counts_toward_constant_denominator():
    # Token bị mask không cộng vào tử số, nhưng mẫu số Dr. GRPO vẫn là hằng số.
    assert dr_grpo_aggregate([[2.0, 2.0]], [[1, 0]], max_len=4) == 0.5
    assert dr_grpo_aggregate([], [], max_len=4) == 0.0


def test_difficulty_bias_advantages():
    grpo, _ = group_advantages([1, 0, 0, 1], 4, scale="group")
    dr, _ = group_advantages([1, 0, 0, 1], 4, scale="none")
    assert grpo == pytest.approx([0.8659, -0.8659, -0.8659, 0.8659], abs=1e-4)
    assert dr == [0.5, -0.5, -0.5, 0.5]
    hard_grpo, _ = group_advantages([1, 0, 0, 0, 0, 0, 0, 0], 8, scale="group")
    hard_dr, _ = group_advantages([1, 0, 0, 0, 0, 0, 0, 0], 8, scale="none")
    assert hard_grpo[0] == pytest.approx(0.875 / (math.sqrt(0.125) + 1e-4))
    assert hard_dr[0] == 0.875
    assert hard_grpo[0] / hard_dr[0] > 2.8, "GRPO phóng to advantage của nhóm có std nhỏ."
