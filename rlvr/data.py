"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from .prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\r\n"
_SPLITS = ("train_pool", "dev", "heldout")


# ---------------------------------------------------------------------------
# Fingerprint: tokenizer + parser đệ quy (recursive descent)
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list:
    """Tách chuỗi thành token: ("num", int), ("op", "+"/"-"/"*"), ("(",), (")",).

    Dấu "-" là dấu âm (unary) khi đứng đầu, sau "(" hoặc sau một toán tử,
    và khi đó phải dính liền một chữ số ASCII (ví dụ -5). Ngoài ra là phép trừ.
    """
    tokens = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _SPACES:
            i += 1
            continue
        if ch in _DIGITS:
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
            continue
        if ch == "-" and (not tokens or tokens[-1][0] in ("op", "(")):
            # Dấu âm một ngôi: chỉ hợp lệ khi đứng liền trước một literal.
            j = i + 1
            if j >= n or expr[j] not in _DIGITS:
                raise ValueError(f"Dấu âm phải đứng liền trước số nguyên: {expr!r}")
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", -int(expr[i + 1:j])))
            i = j
            continue
        if ch in "+-*":
            tokens.append(("op", ch))
        elif ch in "()":
            tokens.append((ch,))
        else:
            raise ValueError(f"Ký tự không hợp lệ {ch!r} trong {expr!r}")
        i += 1
    return tokens


class _Parser:
    """Ngữ pháp (ưu tiên thông thường, kết hợp trái):
        expr   := term   (("+" | "-") term)*
        term   := factor ("*" factor)*
        factor := NUM | "(" expr ")"
    Cây trả về: int cho lá, hoặc tuple (op, trái, phải).
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def advance(self):
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        tree = self.expr()
        if self.peek() is not None:
            raise ValueError(f"Thừa token: {self.peek()}")
        return tree

    def expr(self):
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.advance()[1]
            node = (op, node, self.term())  # kết hợp trái: ((a-b)-c)
        return node

    def term(self):
        node = self.factor()
        while self.peek() == ("op", "*"):
            self.advance()
            node = ("*", node, self.factor())
        return node

    def factor(self):
        token = self.advance()
        if token[0] == "num":
            return token[1]
        if token[0] == "(":
            node = self.expr()
            if self.advance() != (")",):
                raise ValueError("Thiếu dấu ngoặc đóng.")
            return node
        raise ValueError(f"Token không mong đợi: {token}")


def _canonical(tree) -> str:
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    a, b = _canonical(left), _canonical(right)
    if op in ("+", "*"):  # giao hoán -> sắp từ điển; phép trừ giữ nguyên thứ tự
        a, b = sorted((a, b))
    return f"({a}{op}{b})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tree = _Parser(_tokenize(expr)).parse()
    return _canonical(tree)


# ---------------------------------------------------------------------------
# Chia split
# ---------------------------------------------------------------------------

def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là str: {row.get('id')}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
        raise ValueError(f"prompt phải là danh sách message: {row.get('id')}")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split không hợp lệ: {row.get('split')!r}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout = set(heldout_families)

    # 1. Kiểm tra và xác định split đích của từng dòng.
    entries = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng split là heldout.")
        fingerprint = expr_fingerprint(row["expr"])  # sai cú pháp -> ValueError ngay
        entries.append((row, target, fingerprint))

    # 2. Thứ tự duyệt: id tăng dần; cùng id thì heldout < dev < train_pool,
    #    rồi theo JSON chuẩn của cả dòng (để kết quả không phụ thuộc thứ tự đầu vào).
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    entries.sort(key=lambda e: (e[0]["id"], priority[e[1]],
                                json.dumps(e[0], ensure_ascii=False, sort_keys=True)))

    # 3. Loại trùng theo id, prompt hash, fingerprint (dùng chung cho cả 3 split).
    out = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for row, target, fingerprint in entries:
        p_hash = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or p_hash in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_fps.add(fingerprint)
        out[target].append(copy.deepcopy(row))  # bản sao: không đụng vào rows gốc
    return out


# ---------------------------------------------------------------------------
# Calibration cho DAPO (offline sampling)
# ---------------------------------------------------------------------------

def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict:
    """Kiểm tra dữ liệu pass rate, trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 (int).")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    # Bài "vừa sức": model gốc đúng từ lo đến hi lần trên 8; c gần 4 (p≈0.5) xếp trước.
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # Round-robin theo họ: mỗi vòng lấy phần tử đầu của từng họ (họ theo tên tăng dần).
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp.")
    if not ids:
        return 0.0
    probs = []
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID: {task_id}")
        probs.append(zero_std_prob(by_id[task_id]["c"] / 8, G))
    return math.fsum(probs) / len(probs)
