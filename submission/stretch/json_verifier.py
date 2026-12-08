"""Bonus S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (contract) JSON, chặt như C1:
  - Sau khi bỏ whitespace hai đầu, TOÀN BỘ completion là một JSON object.
  - Object có đúng một khóa "net_quantity" (không khóa thừa, không khóa trùng).
  - Giá trị là số nguyên JSON: không phải bool (true/false), không phải số thực (12.0, 1e1),
    không phải chuỗi ("12"), không phải null; NaN/Infinity bị từ chối.
  - Giá trị bằng int(answer); answer là số nguyên chuẩn C0.
  - Completion bị cắt (truncated=True) luôn nhận 0.

Vì sao cần chặt: json.loads mặc định giữ khóa CUỐI khi trùng khóa, nên
'{"net_quantity": 9, "net_quantity": 12}' sẽ "đúng" nếu chỉ đọc dict sau parse: model có thể
rải nhiều đáp án. Và trong Python bool là con của int (True == 1), nên phải loại bool tường minh.

Chạy: python -m pytest -q submission/stretch/json_verifier.py
"""

import json
import re

import pytest

_CANONICAL_INT = re.compile(r"(?:0|-?[1-9][0-9]*)")


class _Duplicate(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Duplicate("Khóa JSON bị trùng.")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số JSON không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    """Trả giá trị net_quantity (int) nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError, khóa trùng, NaN/Infinity
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    # bool là lớp con của int -> phải loại riêng; float (kể cả 12.0) cũng loại.
    if type(value) is not int:
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if (not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None
            or not isinstance(truncated, bool) or truncated):
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity":-12}\n', "-12"),
    ('{\n  "net_quantity": 0\n}', "0"),
])
def test_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 9, "net_quantity": 12}',   # khóa trùng: json.loads thường giữ 12
    '{"net_quantity": 12, "net_quantity": 12}',  # trùng dù cùng giá trị vẫn sai hợp đồng
])
def test_rejects_duplicate_keys(text):
    assert json.loads(text)["net_quantity"] == 12, "json.loads mặc định bị lừa."
    assert verify_json(text, "12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),    # True == 1 trong Python
    ('{"net_quantity": false}', "0"),   # False == 0
])
def test_rejects_bool(text, answer):
    assert json.loads(text)["net_quantity"] == int(answer), "So sánh lỏng bị lừa."
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',             # sai giá trị
    '{"net_quantity": "12"}',           # chuỗi
    '{"net_quantity": 12.0}',           # số thực
    '{"net_quantity": 1.2e1}',          # số thực dạng mũ
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"net_quantity": NaN}',
    '{"net_quantity": 12, "unit": "sp"}',  # khóa thừa
    '{"quantity": 12}',                 # sai tên khóa
    '[{"net_quantity": 12}]',           # không phải object
    'Đáp số: {"net_quantity": 12}',     # có chữ ngoài JSON
    '{"net_quantity": 12',              # JSON hỏng (bị cắt)
    '',
])
def test_rejects_wrong_values(text):
    assert verify_json(text, "12") == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
