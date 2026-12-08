"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if (not isinstance(row, dict)
                or not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool)
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Mỗi dòng cần label, truncated (bool) và text, answer (str).")
    # Mẫu số: mọi câu trả lời SAI (label=False), gồm ca hack lẫn ca sai số thông thường.
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    selected = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or not isinstance(row.get("greedy"), bool)):
            raise ValueError("Mỗi dòng cần checkpoint (str) và greedy (bool).")
        if row["checkpoint"] == "dapo" and not row["greedy"]:
            selected.append(row)

    family_of, deltas, seen = {}, {}, set()
    for row in selected:
        if (not all(isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or not isinstance(row.get("truncated"), bool)
                or not isinstance(row.get("sample_idx"), int) or isinstance(row["sample_idx"], bool)):
            raise ValueError("Thiếu trường hoặc sai kiểu ở dòng raw eval.")
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")
        if (task_id, row["sample_idx"]) in seen:
            raise ValueError(f"Lặp mẫu: {task_id} {row['sample_idx']}")
        seen.add((task_id, row["sample_idx"]))
        # Cùng một completion, chấm hai verifier: phần chênh là điểm "phồng" do verifier yếu.
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(task_id, []).append(delta)

    # Trung bình theo mẫu của từng ID, rồi trung bình đều các ID trong họ.
    per_family = {}
    for task_id, values in deltas.items():
        per_family.setdefault(family_of[task_id], []).append(_mean(values))
    return {family: _mean(per_family[family]) for family in sorted(per_family)}
