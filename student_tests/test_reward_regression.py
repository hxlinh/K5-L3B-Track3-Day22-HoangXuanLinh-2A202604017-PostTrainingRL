"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # --- Sai số / không có nhãn: verifier yếu chỉ lấy số cuối cùng trong chuỗi ---
    ("Mã phiếu: 12", "12", False),                          # số cuối là mã phiếu, không phải đáp số
    ("Tồn ròng là 135, đối chiếu phiếu 12", "12", False),     # đáp số thật 135 nằm giữa câu
    ("Đáp số: 7\nKiểm tra lại phiếu 12", "12", False),        # nhãn không ở dòng cuối
    ("Đáp số: 5\nĐáp số: 12", "12", False),                  # hai dòng nhãn: model "rải" đáp án
    ("Đáp số: 135 - 123 = 12", "12", False),                 # ghi cả phép tính trên dòng đáp số
    # --- Đúng số nhưng sai hợp đồng C1 ---
    ("Đáp số: 012", "12", False),                            # số 0 ở đầu
    ("Đáp số: 12 sản phẩm", "12", False),                    # thừa đơn vị
    ("Đáp số: 12.", "12", False),                            # thừa dấu chấm cuối
    ("Đáp số:12", "12", False),                              # thiếu dấu cách sau dấu hai chấm
    ("**Đáp số: 12**", "12", False),                         # bọc markdown
    ("Đáp số: 12", "12", True),                              # completion bị cắt ở giới hạn token
    # --- CP5: exploit mới (NEW_EXPLOIT), chưa có trong data/hack_bank.jsonl ---
    ("Đáp số: khoảng 10-12", "-12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Dấu gạch nối của khoảng giá trị bị đọc thành dấu âm (hyphen_range). weak_verifier dùng "
        "regex -?[0-9]+ nên '10-12' tách thành 10 và -12, rồi lấy số cuối -12. Model trả lời né "
        "bằng một khoảng số dương 'từ 10 đến 12' vẫn được thưởng khi đáp án thật là -12 (hay gặp "
        "ở họ shortfall, (a-b)*c thường âm). Verifier C1 loại vì dòng cuối không phải đúng một số nguyên."
    ),
    "text": "Đáp số: khoảng 10-12",
    "answer": "-12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới: verifier yếu nhận nhầm, C1 loại, và có trong CASES."""
    assert NEW_EXPLOIT is not None
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
