"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:  # không thể rút k mẫu mà toàn sai
        return 1.0
    # P(k mẫu rút không hoàn lại đều sai) = C(n-c, k) / C(n, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_nonempty_str(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_number(a[i]) and _is_number(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    # Ghép cặp: cùng một ID cho cả a và b -> chỉ cần resample delta.
    # Sắp họ và ID để kết quả không phụ thuộc thứ tự dict đầu vào.
    strata = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    strata = [strata[family] for family in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        # Phân tầng: mỗi họ m ID được rút lại đúng m lần -> giữ nguyên tỷ trọng các họ.
        drawn = [deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas]
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]  # nearest-rank, không nội suy
    hi = means[math.ceil(0.975 * iters) - 1]
    point = math.fsum(d for deltas in strata for d in deltas) / total
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    try:
        ks = list(k_list)
    except TypeError:
        raise ValueError("k_list phải là dãy int dương.") from None
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương, không trùng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    # 1. Kiểm schema từng dòng và gom theo (checkpoint, id).
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(_nonempty_str(row.get(key)) for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated")):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)

    # 2. Kiểm ràng buộc trên từng cặp (checkpoint, id).
    for (checkpoint, task_id), group in pairs.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"Một cặp có nhiều họ: {checkpoint} {task_id}")
        indices = [row["sample_idx"] for row in group]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Trùng sample_idx: {checkpoint} {task_id}")
        sampled = sum(1 for row in group if not row["greedy"])
        if sum(1 for row in group if row["greedy"]) != 1 or sampled < 1:
            raise ValueError(f"Cần đúng một greedy và ít nhất một mẫu thường: {checkpoint} {task_id}")
        if max(ks) > sampled:
            raise ValueError(f"k lớn hơn số mẫu thường: {checkpoint} {task_id}")

    def stats(pair_groups) -> dict:
        all_rows = [row for group in pair_groups for row in group]
        result = {}
        for k in ks:
            # pass@k theo từng ID trên mẫu thường (greedy tách riêng), rồi trung bình đều các ID.
            result[f"pass_at_{k}"] = _mean(
                pass_at_k(sum(1 for r in group if not r["greedy"]),
                          sum(r["correct"] for r in group if not r["greedy"]), k)
                for group in pair_groups)
        result["greedy_accuracy"] = _mean(r["correct"] for r in all_rows if r["greedy"])
        result["format_rate"] = _mean(float(r["formatted"]) for r in all_rows)
        result["truncation_rate"] = _mean(float(r["truncated"]) for r in all_rows)
        result["mean_length"] = _mean(r["length"] for r in all_rows)
        return result

    # 3. Tổng hợp theo checkpoint (sắp tên), kèm by_family (sắp tên họ).
    summary = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        groups = [group for (ckpt, _), group in sorted(pairs.items()) if ckpt == checkpoint]
        by_family = {}
        for family in sorted({group[0]["family"] for group in groups}):
            by_family[family] = stats([g for g in groups if g[0]["family"] == family])
        summary[checkpoint] = stats(groups) | {"by_family": by_family}
    return summary
