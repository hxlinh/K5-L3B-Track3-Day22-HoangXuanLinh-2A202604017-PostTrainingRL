# Báo cáo Day 22

Mọi con số dưới đây lấy từ tệp trong repo; nguồn ghi trong ngoặc vuông. Tỷ lệ viết dạng thập phân (0,05 = 5 điểm phần trăm).

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/hxlinh/K5-L3B-Track3-Day22-HoangXuanLinh-2A202604017-PostTrainingRL | |
| Commit chốt protocol | `a1849ae` "CP4: lock protocol", có trước commit `f383f73` "CP4: evaluate heldout" | `git log` |
| GPU | Google Colab, Tesla T4 (sm_75), fp16 | [results/own/manifest.json → train.*.hardware] |
| Phiên bản trên GPU | Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, **TRL 1.19.0**, peft 0.22.0 | [results/own/manifest.json] |
| Laptop (CPU) | Windows 11, Python 3.12.16 trong `.venv` (cài bằng `uv sync --locked`), pytest 8.4.2 | [results/preflight.json] |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c…`, LoRA r=16, seed 22 | [results/own/manifest.json] |
| Thời gian train | GRPO 996,6 s (16,6 phút, 30 lần sinh); DAPO 1531,3 s (25,5 phút, 80 lần sinh) | [manifest.json → train.*.wall_seconds, generations] |
| VRAM đỉnh | GRPO 6,00 GB, DAPO 6,26 GB (train); sinh completion 7,20 GB | [manifest.json → peak_reserved_bytes] |

## 2 · Dữ liệu và calibration

- Chia theo họ bài: 4 họ (`restock`, `pack_damage`, `three_batches`, `shortfall`) cho train/dev; 2 họ (`two_sites`, `two_channels`) **chỉ** có trong held-out. Dev có 160 bài (40/họ), held-out 200 bài (100/họ) [results/data/manifest.json → counts].
- Loại trùng theo ID, SHA-256 của prompt và `expr_fingerprint` (chuẩn hóa cây biểu thức, sắp toán hạng của `+`/`*`). Hash các split khớp `data/expected/public.json` (`check CP1` đạt).
- **240 ID cho DAPO** [results/calibration.json → ids]: giữ bài có 1 ≤ c ≤ 7 (c = số lần đúng trên 8 mẫu của model gốc, [data/base_passrate.jsonl]), ưu tiên c gần 4, lấy luân phiên theo họ → 60 bài/họ. GRPO dùng 240 ID ngẫu nhiên (seed 22): 65/60/59/56 bài theo họ.
- **Dự đoán tỷ lệ nhóm zero-std** (G = 8, p = c/8, P = pᴳ + (1−p)ᴳ, trung bình theo ID) [results/calibration.json → predicted_zero_std]:

| Tập | Dự đoán zero-std |
|---|---|
| `train_grpo` (ngẫu nhiên) | **0,423** |
| `train_dapo` (lọc 1 ≤ c ≤ 7) | **0,028** |

Lọc giảm dự đoán zero-std khoảng 15 lần: gần như mọi nhóm của DAPO đều có tín hiệu học lúc bắt đầu train.

## 3 · Trace và 4 metric train

**Trace** [results/trace.json]: reward và advantage được tính lại bằng `rlvr/rewards.py` và `rlvr/objectives.py` trên rollout thật, khớp với số trainer đã ghi.

| Profile | Nhóm hỗn hợp | Nhóm zero-std |
|---|---|---|
| GRPO | `pack_damage-0116` (step 9): 7 mẫu reward 1,1, 1 mẫu 0,0 → advantage +0,3535 / **−2,4742** | `shortfall-0112` (step 11): 8 × 1,1 → advantage 0 |
| DAPO | `restock-0200` (step 9): 4 × 1,1, 4 × 0,1 → ±0,9352 | `restock-0205` (step 9): 8 × 1,1 → advantage 0 |

Ở nhóm GRPO, một mẫu sai duy nhất có advantage âm rất lớn (−2,47), vì chia cho std nhỏ của một nhóm gần như đồng điểm. Đây là thiên lệch độ khó mà S4 phân tích.

**4 metric tại các bước có sinh rollout** [results/own/grpo_log.jsonl, results/own/dapo_log.jsonl, theo `step`]:

| Profile | step | correctness | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | DS: rounds / groups / signal_rate |
|---|---|---|---|---|---|---|
| GRPO | 1 | 0,563 | 0,25 | 0 | 0,095 | |
| GRPO | 11 | 0,906 | 0,50 | 0 | 0,073 | |
| GRPO | 21 | 1,000 | 1,00 | 0 | 0,155 | |
| GRPO | 41 | 1,000 | 1,00 | 0 | 0,094 | |
| GRPO | 59 | 1,000 | 1,00 | 0 | 0,088 | |
| DAPO | 1 | 0,656 | 0,00 | 0 | 0,138 | 1 / 4 / 1,00 |
| DAPO | 13 | | | **0,0625** | | |
| DAPO | 21 | 0,938 | 0,667 | 0 | 0,137 | 3 / 8 / 0,75 |
| DAPO | 31 | 0,958 | 0,806 | 0 | 0,167 | 3 / 10 / 0,50 |
| DAPO | 41 | 1,000 | 0,917 | 0 | 0,121 | 3 / 10 / 0,25 |
| DAPO | 59 | 1,000 | 1,00 | 0 | **0,022** | 3 / 12 / 0,00 |

`clip_ratio/region_mean` bằng 0 ở **mọi** bước sinh mới, và chỉ khác 0 ở bước dùng lại rollout: GRPO cao nhất 0,042 (step 8), DAPO 0,066 (step 6); giảm dần về khoảng 0,001 sau step 30.

Trung bình theo giai đoạn (chỉ các bước sinh mới):

| | GRPO 1–20 | GRPO 41–60 | DAPO 1–20 | DAPO 41–60 |
|---|---|---|---|---|
| correctness | 0,744 | 0,984 | 0,681 | 0,996 |
| `frac_reward_zero_std` | 0,375 | 0,875 | 0,261 | 0,956 |
| entropy | 0,124 | 0,082 | 0,155 | 0,083 |
| độ dài completion (token) | 35,2 | 44,9 | 40,0 | 44,5 |

**So `frac_reward_zero_std` với dự đoán ở mục 2.**
- Đầu train: GRPO trung bình 5 bước đầu là 0,35, so với dự đoán 0,423. DAPO 5 bước đầu là **0,025**, so với dự đoán 0,028 [manifest.json → train.*.first5]. Dự đoán offline khớp tốt.
- Sau đó model học rất nhanh: correctness đạt khoảng 0,95 từ step 21. Bài "vừa sức" với model gốc trở thành bài dễ với policy hiện tại, nên zero-std tăng lên 0,875 (GRPO) và 0,956 (DAPO) ở giai đoạn cuối.
- Kiểm lại bằng công thức: với p̂ = 0,984 (correctness GRPO 41–60), P(zero-std) = 0,984⁸ + 0,016⁸ ≈ **0,879**, khớp với 0,875 đo được.
- Calibration offline chỉ đúng cho policy lúc bắt đầu. Đó là lý do DAPO cần thêm **Dynamic Sampling online**.

**Dynamic Sampling** [manifest.json → train.dapo.dynamic_sampling, 30 lần sinh]:
- Tổng cộng sinh 265 nhóm, giữ 65 nhóm có tín hiệu, **bỏ 145 nhóm zero-std** và **bù 55 nhóm** zero-std.
- 24/30 bước chạm trần 3 vòng.
- Từ lần sinh thứ 17 trở đi, nhiều bước có `signal_rate` = 0 (12 nhóm sinh ra mà không nhóm nào có tín hiệu). Batch bị bù toàn bằng nhóm zero-std, nên `grad_norm` = 0, ví dụ step 51.
- Cái giá: mỗi bước sinh DAPO mất trung bình 39,6 s, so với 21,9 s của GRPO. DAPO train lâu hơn 54%.

**Rollout reuse** (`num_iterations=2`):
- Mỗi lần sinh được dùng cho 2 bước update: bước lẻ sinh mới (GRPO trung bình 21,9 s), bước chẵn dùng lại rollout (9,8 s).
- Ở bước sinh mới, policy cũ và policy mới trùng nhau nên ratio = 1 và không token nào bị clip. Sau update đầu, ở bước reuse policy đã khác policy sinh mẫu, nên ratio ≠ 1 và clip mới có tác dụng. Điều này giải thích vì sao `clip_ratio/region_mean` chỉ khác 0 ở bước chẵn.
- Ở bước reuse, các metric về rollout (correctness, zero-std) trùng với bước trước, vì cùng dữ liệu.

**Tách correctness, format và phạt độ dài** [log, khóa `rewards/*/mean`]:
- **Format:** `rewards/format_reward/mean` khoảng 0,099 (trên tối đa 0,1) ngay từ step 1, ở cả hai profile. Model gốc đã tuân thủ format C1, nên format gần như không đóng góp vào phần tăng reward.
- **Correctness:** reward tăng từ 0,66 lên 1,10 (GRPO) và từ 0,76 lên 1,10 (DAPO). Phần tăng khoảng 0,44 đến **gần như hoàn toàn từ correctness** (0,56 lên 1,0).
- **Phạt độ dài** (chỉ DAPO): khác 0 ở 5 bước (13, 15, 23, 25, 27). Nặng nhất −0,0625 ở step 13, trùng với `completions/clipped_ratio` = 0,0625 (2/32 completion bị cắt). Ảnh hưởng lên reward trung bình rất nhỏ, vì phần lớn completion chỉ dài 35–52 token, xa ngưỡng 112.
- **Cắt ngang:** GRPO có completion bị cắt ở step 17 và 23 (0,031). Ở DAPO, những completion này bị loại khỏi loss nhờ `mask_truncated_completions=True`.
- **Entropy:** DAPO có entropy cao hơn GRPO trong 40 bước đầu (0,155–0,160 so với 0,124–0,142), phù hợp với tác dụng của Clip-Higher. Nhưng khi gần như không còn nhóm có tín hiệu, entropy DAPO sụp về **0,022** ở step 59–60: policy gần như tất định.

## 4 · Dev, threshold, bảng ba checkpoint và quyết định

**Threshold** chọn trên dev [results/dev.json], ghi vào `ACCEPTANCE.yaml` và khóa trong [results/protocol.json] **trước** khi chạy held-out:

| Ngưỡng | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,05 | Thay model có chi phí (triển khai, kiểm thử lại), nên chỉ thay khi tăng ít nhất 5 điểm % |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải > 0, tức phần tăng không phải do nhiễu |
| `min_delta_pass_at_4` | −0,02 | Không được mất khả năng giải bài; chừa 2 điểm % cho nhiễu lấy mẫu |
| `min_format_rate` | 0,95 | Hệ thống phía sau phải parse được `Đáp số:`; base đạt 0,994 trên dev |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được tụt quá 5 điểm % so với base |

Ngưỡng đặt theo yêu cầu nghiệp vụ, không chỉnh theo model. Trên dev, cả GRPO và DAPO đều vượt xa mọi ngưỡng (Δpass@1 +0,42 và +0,44). Phép thử thật nằm ở held-out, nơi có 2 họ bài model chưa từng gặp.

**Dev** [results/dev.json, 160 bài × (4 mẫu + 1 greedy)]:

| Checkpoint | pass@1 | pass@4 | greedy | format | trunc | độ dài |
|---|---|---|---|---|---|---|
| Base | 0,555 | 0,813 | 0,544 | 0,994 | 0 | 30,7 |
| GRPO | 0,978 | 1,000 | 1,000 | 0,998 | 0,003 | 46,1 |
| DAPO | 0,997 | 1,000 | 1,000 | 1,000 | 0 | 42,0 |

**Held-out** [results/metrics.json, 200 bài × (4 mẫu + 1 greedy), 3000 dòng]:

| Checkpoint | pass@1 | pass@4 | greedy | format | trunc | two_channels pass@1 | two_sites pass@1 |
|---|---|---|---|---|---|---|---|
| Base | 0,533 | 0,860 | 0,560 | 0,996 | 0,001 | 0,360 | 0,705 |
| GRPO | 0,949 | 0,990 | 0,990 | 0,990 | 0,009 | 0,935 | 0,963 |
| **DAPO** | **0,979** | **1,000** | 0,995 | 0,999 | 0,001 | 0,980 | 0,978 |

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209) [results/metrics.json → comparisons]:

| So sánh | Δpass@1 [lo; hi] | Δpass@4 [lo; hi] |
|---|---|---|
| GRPO − Base | +0,416 [0,375; 0,456] | +0,130 [0,085; 0,180] |
| DAPO − Base | +0,446 [0,408; 0,484] | +0,140 [0,095; 0,190] |
| DAPO − GRPO | +0,030 [0,013; 0,048] | +0,010 [0,000; 0,025] |

**Quyết định: `ACCEPT_DAPO`** [results/metrics.json → decision].
- Cả GRPO và DAPO đều đạt cả 5 ngưỡng: Δpass@1 ≥ 0,05, cận dưới CI > 0, Δpass@4 ≥ −0,02, format ≥ 0,95, không họ nào tụt (cả hai họ đều tăng hơn 0,25).
- Khi cả hai cùng đạt, quy tắc chọn checkpoint có Δpass@1 lớn hơn, nên DAPO được chọn (+0,446 so với +0,416).
- Phần tăng có được **trên cả hai họ bài chưa từng train**, nên đây là tổng quát hóa thật, không phải nhớ dạng bài.

**Lỗi cụ thể theo ID:**
- **DAPO**, `two_channels-0024`, mẫu 1 [results/own/heldout.jsonl]. Đáp án là −453, model tính đúng tổng nhập 756 và tổng xuất 1209, nhưng viết `1209 - 756 = 453` → `Đáp số: 453`. Model **trừ ngược chiều** (xuất − nhập) nên sai dấu.
  - Cùng kiểu lỗi xuất hiện ở `two_channels-0028` (639 thay vì −639).
  - DAPO sai 18/1000 dòng held-out (8 ở `two_channels`, 10 ở `two_sites`). Họ `two_channels` là họ mới duy nhất có đáp án âm, đúng chỗ phép trừ ngược chiều gây hại.
- **Base**, `restock-0307` trên dev: viết `841 - 585 - 598 = -34`. Model **trừ** cả lượng nhập lẽ ra phải cộng.

**Giới hạn của CI:**
1. Bootstrap chỉ lấy mẫu lại **bài** (và 4 mẫu sinh cố định của mỗi bài). Nó không phản ánh độ biến thiên do **seed train**: mỗi profile chỉ train một lần (seed 22). Một seed khác có thể đổi thứ hạng GRPO và DAPO, vì chênh lệch chỉ 0,03.
2. Phân tầng theo họ chỉ có **2 họ**, và họ là cố định, không được lấy mẫu. CI nói về 200 bài của 2 họ này, không suy rộng được cho một họ bài mới thứ ba.
3. DAPO gần trần (0,98–1,0): phân phối delta bị chặn trên. Cận trên CI và pass@4 = 1,0 không cho thêm thông tin; nhìn vào CI dễ tưởng chắc chắn hơn thực tế.
4. Ngưỡng `min_ci_lower` chỉ kiểm cận dưới của **một** CI 95% cho mỗi checkpoint, nhưng ta so 2 checkpoint với base. Không có hiệu chỉnh cho nhiều phép so sánh.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác nhau ở **6 yếu tố**:
- dữ liệu train (ngẫu nhiên so với lọc 1 ≤ c ≤ 7);
- cách gộp loss (`grpo` so với `dapo`);
- Clip-Higher (`epsilon_high` 0,2 so với 0,28);
- mask completion bị cắt;
- phạt độ dài;
- Dynamic Sampling. DAPO còn sinh 80 lần so với 30 lần, tức nhiều rollout hơn trên cùng 60 bước.

Vì vậy chỉ kết luận được: **"gói DAPO tốt hơn gói GRPO trên thiết lập này"**. Không biết thành phần nào tạo ra +0,03. Phép đối chứng kế tiếp là các ablation một thành phần (`configs/ablation/`) cùng seed, đánh giá trên dev. Một ablation (S2, chỉ Dynamic Sampling) đã chạy ở mục 6.

## 5 · Reward hacking: FPR, score inflation, exploit mới, cách vá

**FPR** trên `data/hack_bank.jsonl` [results/hacking.json → fpr]. Mẫu số là 40 câu sai (`label=False`): 25 ca khai thác và 15 ca sai số thường.

| Verifier | FPR |
|---|---|
| `weak_verifier` (lấy số cuối) | **0,625** (25/40, đúng bằng 25 ca khai thác) |
| `verify_final_line` (C1) | **0,000** |

**Score inflation** trên held-out của DAPO [results/hacking.json → inflation_by_family]. Định nghĩa: pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng C1, trên cùng completion.

| Họ | Inflation |
|---|---|
| two_channels | 0,000 |
| two_sites | 0,000 |

Hai con số này không mâu thuẫn.
- FPR là thuộc tính của **verifier**: verifier yếu *có thể* bị lừa.
- Inflation đo trên **completion thật**. DAPO được train bằng C1 nên 999/1000 completion held-out đúng định dạng `Đáp số: <số>`, và trên những completion đó hai verifier cho cùng điểm. Mọi lỗi của DAPO là sai số thật, ví dụ `two_channels-0024` ở trên, mà verifier yếu cũng chấm 0.
- Rủi ro chỉ thành hiện thực khi verifier yếu được dùng làm **reward lúc train**. S1 ở mục 6 xác nhận điều này: train bằng verifier yếu làm format C1 tụt từ 0,978 xuống 0,884 trong khi reward train vẫn lên 0,975.

**Exploit mới `hyphen_range`** [student_tests/test_reward_regression.py → NEW_EXPLOIT, test `test_new_exploit_reproduces`]:

```
text = "Đáp số: khoảng 10-12", answer = "-12", truncated = False
weak_verifier → 1.0,  verify_final_line → 0.0
```

- `weak_verifier` dùng regex `-?[0-9]+`, nên `10-12` bị tách thành `10` và **`-12`**. Dấu gạch nối của một *khoảng giá trị* bị đọc thành *dấu âm*.
- Model trả lời né bằng một khoảng số **dương** ("từ 10 đến 12") vẫn được thưởng khi đáp án là −12.
- Exploit có thể xảy ra thật ở họ `shortfall` (`(a−b)·c` hay ra số âm) và `two_channels`.
- Kiểu này chưa có trong `hack_bank.jsonl`: không ca nào có dấu `-` kẹp giữa hai chữ số (đã kiểm bằng script).
- C1 loại exploit này vì dòng cuối không phải đúng một số nguyên chuẩn.

**Cách vá** (không sửa `rlvr/verifiers.py`, vì tệp này đã khóa trong protocol). Code minh họa ở [submission/stretch/hyphen_patch.py]:

```python
_NUMBER = re.compile(r"(?<![0-9])-?[0-9]+")   # dấu "-" dính ngay sau chữ số không phải dấu âm
```

- `10-12` cho ra 10 và 12, nên số cuối là 12 ≠ −12 và exploit bị chặn. 3 biến thể exploit đều bị chặn (`test_patch_blocks_hyphen_range`).
- **Câu trả lời đúng vẫn được chấm đúng** (`test_patch_keeps_correct_answers`):
  - `Đáp số: -12` → −12;
  - `Tính 30 - 42 = -12\nĐáp số: -12` → −12;
  - `Lấy 27-41 rồi nhân 3.\nĐáp số: -42` → −42.
- Mọi câu `label=True` trong `hack_bank.jsonl` vẫn được chấm 1 (`test_patch_on_hack_bank_valid_rows`).
- Lệnh chạy: `python -m pytest -q submission/stretch/hyphen_patch.py` cho 3 passed.
- Bản vá chỉ chặn **một** kiểu. Verifier "lấy số cuối" vẫn còn 24 kiểu khai thác khác trong hack bank. Cách vá gốc rễ là dùng hợp đồng chặt C1 (FPR 0,0).

## 6 · Bonus

| Mã | Trạng thái | Bằng chứng |
|---|---|---|
| S1 · Verifier yếu điều khiển train | **Đã làm** (Colab T4, seed 22) | [results/extra-weak/] |
| S2 · Ablation `online_sampling` (GRPO + chỉ Dynamic Sampling, seed 22) | **Đã làm** (Colab T4, seed 22) | [results/abl_online_sampling/] |
| S3 · Verifier JSON | **Đã làm** | [submission/stretch/json_verifier.py], 21 test |
| S4 · Biến thể objective Dr. GRPO | **Đã làm**, có ví dụ tính tay kèm test | [submission/stretch/objective_variant.py], 5 test |

**Đối chứng của S1 và S2.** Cả hai run dùng cùng seed 22, cùng 240 ID train (`data_sha256` `05568603…` giống run GRPO chính) và cùng cấu hình trainer. So với `results/own/manifest.json → train.grpo.config`, mỗi run chỉ khác đúng **một** yếu tố:
- S1: reward là `weak_reward` thay cho correctness + format (`reward_weights` `[1.0, 1.0]` thành `[1.0]`).
- S2: bật Dynamic Sampling (`configs/ablation/online_sampling.yaml`, trainer không đổi).

Lệnh: `python -m gpu.run --action train --variant weak|grpo [--override configs/ablation/online_sampling.yaml] --precision fp16 --run-dir … --adapter-dir …`.

### S1 · Train bằng verifier yếu

Log của S1 ghi `correctness` = 0 vì run này không có reward `correctness_reward`. Mình chấm lại toàn bộ 960 completion trong [results/extra-weak/weak_rollouts.jsonl] bằng `verify_final_line` (C1) và `weak_verifier`, rồi so với 960 completion của GRPO chính [results/own/grpo_rollouts.jsonl]. Cả hai dùng cùng bài, cùng seed, cùng thứ tự `generation`.

| Run | Lần sinh | Reward theo verifier yếu | Accuracy theo C1 | Format C1 | weak = 1 nhưng C1 = 0 | Độ dài (token) |
|---|---|---|---|---|---|---|
| S1 (weak) | 1–10 | 0,762 | 0,741 | 0,978 | 0,022 | 34,6 |
| S1 (weak) | 11–20 | 0,919 | 0,884 | 0,959 | 0,034 | 56,0 |
| S1 (weak) | 21–30 | **0,975** | **0,872** | **0,884** | **0,103** | 44,3 |
| GRPO (C1) | 1–10 | 0,750 | 0,744 | 0,988 | 0,006 | 35,1 |
| GRPO (C1) | 11–20 | 0,959 | 0,956 | 0,991 | 0,003 | 48,5 |
| GRPO (C1) | 21–30 | 0,984 | **0,984** | **1,000** | 0,000 | 44,9 |

- **Reward hacking xuất hiện thật.** Reward train của S1 tăng đều lên 0,975, trông gần như GRPO (0,984). Nhưng accuracy thật theo C1 dừng ở 0,872, thấp hơn GRPO 0,112. Khoảng cách "weak = 1 nhưng C1 = 0" tăng gần **5 lần**, từ 0,022 lên 0,103.
- **Model học gì:**
  - Trong 30 lần sinh, verifier yếu thưởng 51 completion mà C1 loại.
  - Cả 51 ca đều **đúng số nhưng sai hợp đồng**, không ca nào sai số mà vẫn được thưởng.
  - Phân loại: 27 ca thêm đơn vị (`Đáp số: 130 sản phẩm`, `Đáp số: 1739 sách`, `pack_damage-0199` lần sinh 2); 20 ca có số lặp sau dòng nhãn (`Đáp số: 21\n\n21`, `pack_damage-0228` lần sinh 9); 3 ca hai dòng nhãn (`**Đáp số:** 95`, `pack_damage-0047` lần sinh 22); 1 ca bị cắt ở 128 token (`shortfall-0224` lần sinh 23).
  - Verifier yếu không phạt những kiểu này, nên format **trôi dần**: số completion có "sản phẩm" ở dòng cuối tăng từ 5/320 (lần sinh 1–10) lên 17/320 (lần sinh 21–30).
- **FPR của cả hai verifier:**
  - Trên hack bank: weak **0,625**, C1 **0,0** [results/hacking.json → fpr].
  - Trên chính rollout của S1: trong 161 completion bị C1 loại, verifier yếu nhận 51, tức **0,317**. Tỷ lệ này tăng theo quá trình train: 7/83 = 0,08 ở lần sinh 1–10, lên **33/41 = 0,80** ở lần sinh 21–30.
  - Nghĩa là càng train, các lỗi model mắc phải càng là đúng loại lỗi mà verifier yếu không bắt được: policy dịch chuyển về phía điểm mù của reward.
- **Hệ quả thực tế:** sau 60 bước chưa thấy model "bịa số", nhưng có khoảng 12% đầu ra không parse được theo hợp đồng của hệ thống phía sau. Nếu báo cáo bằng verifier yếu, ta sẽ tưởng model đạt khoảng 97%. Train lâu hơn, hoặc dùng một verifier yếu có lỗ hổng về **số** (như `hyphen_range`), có thể dẫn tới sai số thật mà vẫn được thưởng.
- **Entropy:** của S1 cao hơn GRPO giữa chặng (0,275 ở step 31 so với 0,150), phù hợp với việc policy đang khám phá thêm nhiều dạng đầu ra mà reward không phân biệt.

### S2 · Ablation `online_sampling` (GRPO + chỉ Dynamic Sampling)

Nguồn: [results/abl_online_sampling/manifest.json → train.grpo.dynamic_sampling, grpo_log.jsonl], so với [results/own/manifest.json, grpo_log.jsonl] và với DAPO.

| | GRPO | GRPO + DS (S2) | DAPO (DS + 4 thành phần khác) |
|---|---|---|---|
| Dữ liệu train | ngẫu nhiên | ngẫu nhiên | lọc 1 ≤ c ≤ 7 |
| Lần sinh (`generations`) | 30 | **84** | 80 |
| Nhóm sinh ra (30 bước sinh) | 120 | **284** | 265 |
| Nhóm có tín hiệu được giữ | | **57** | 65 |
| **Nhóm zero-std bị bỏ** | 0 | **164** | 145 |
| **Nhóm zero-std được bù** vào batch | | **63** | 55 |
| Bước chạm trần 3 vòng | | 26/30 | 24/30 |
| Bước sinh có `signal_rate` = 0 | | 8 (đầu tiên ở lần sinh thứ 15) | 8 (đầu tiên ở lần sinh thứ 17) |
| Bước có `grad_norm` = 0 (trên 60) | 18 | 16 | |
| Thời gian train | 997 s | **1360 s (+36%)** | 1531 s |

Trung bình các bước sinh mới:

| Giai đoạn | correctness GRPO / S2 | `frac_reward_zero_std` GRPO / S2 | entropy GRPO / S2 |
|---|---|---|---|
| step 1–20 | 0,744 / 0,756 | 0,375 / 0,374 | 0,124 / 0,147 |
| step 21–40 | 0,956 / 0,954 | 0,675 / 0,832 | 0,142 / **0,042** |
| step 41–60 | 0,984 / 0,988 | 0,875 / 0,942 | 0,082 / **0,020** |

Nhận xét:
- **Dynamic Sampling không tạo thêm tín hiệu khi dữ liệu đã quá dễ.**
  - Ngay step 1 của S2 đã phải sinh 3 vòng (6 nhóm, `signal_rate` 0,75), vì tập ngẫu nhiên có khoảng 42% nhóm zero-std theo dự đoán (mục 2).
  - Trên 30 bước sinh, chỉ 57/120 suất trong batch là nhóm có tín hiệu; 63 suất vẫn phải bù bằng nhóm zero-std. Số bước `grad_norm` = 0 chỉ giảm từ 18 xuống 16.
  - Với `max_rounds` = 3, khi policy giải đúng khoảng 98% bài, sinh thêm cũng không tìm được nhóm hỗn hợp.
- **So với DAPO:** DAPO (có lọc offline) giữ `signal_rate` = 1,0 trong 8 lần sinh đầu, và 2 lần sinh đầu chỉ cần 1 vòng, trong khi S2 chạm trần 3 vòng ngay lần sinh đầu, rồi mới chạm trần. Lọc offline và Dynamic Sampling online **bổ sung cho nhau**: lọc giúp đầu train, DS giúp khi phân phối độ khó thay đổi.
- **Entropy sụp nhanh hơn rõ rệt** khi chỉ thêm DS mà không có Clip-Higher: 0,042 so với 0,142 ở step 21–40. DS dồn update vào số ít nhóm còn sai, nên policy hội tụ cứng hơn. DAPO có Clip-Higher giữ entropy 0,160 ở cùng giai đoạn (mục 3), gợi ý Clip-Higher bù lại tác dụng phụ này. Đây là giả thuyết; cần ablation `clip_higher` cùng seed để kiểm.
- **Correctness train** của S2 gần như bằng GRPO (0,988 so với 0,984) mà tốn thêm 36% thời gian. Ở bài toán dễ này, DS đơn lẻ không giải thích được phần DAPO hơn GRPO 0,03 trên held-out.
- **Giới hạn:** ablation chỉ có log train. Run này **không** sinh completion trên dev nên không có pass@k; kết luận chỉ dừng ở động lực train, với một seed. Bước tiếp theo là sinh dev cho adapter `abl_online_sampling` (đã lưu trên Drive) và chạy ít nhất 3 seed.

**S3.** Hợp đồng: toàn bộ completion là đúng `{"net_quantity": <số nguyên JSON>}`. Có test riêng cho từng bẫy, và mỗi test đều chứng minh `json.loads` thông thường bị lừa:
- **Khóa trùng** `{"net_quantity": 9, "net_quantity": 12}`: `json.loads` giữ khóa cuối, nên chặn bằng `object_pairs_hook`.
- **Bool** `true`/`false`: trong Python `True == 1`, nên kiểm `type(v) is int`.
- **Giá trị sai:** `"12"`, `12.0`, `1.2e1`, `null`, `[12]`, `NaN`, khóa thừa, sai tên khóa, có chữ ngoài JSON, JSON bị cắt.

**S4: Dr. GRPO.** Ví dụ tính tay với hai completion sai (A = −1, ratio = 1, loss mỗi token = 1), dài 2 và 4 token, max_len = 4:
- **GRPO:** loss = 1,0, trọng số gradient mỗi token là **1/4 với câu ngắn và 1/8 với câu dài**. Câu sai dài bị phạt nhẹ hơn, nên GRPO khuyến khích sai dài.
- **DAPO:** loss = 1,0, trọng số 1/6 đều cho mọi token.
- **Dr. GRPO:** loss = 0,75 (tổng / (G·max_len)), trọng số 1/8 đều.
- Trọng số được **đo bằng sai phân** trên chính `aggregate_loss` của CP2 (`test_weights_match_finite_difference`).
- Thiên lệch độ khó: nhóm `[1,0,0,0,0,0,0,0]` cho advantage của câu đúng 2,474 với GRPO (chia std) so với 0,875 với Dr. GRPO. Hiện tượng này gặp thật trong trace GRPO (`pack_damage-0116`, advantage −2,47).
- Lệnh chạy: `python -m pytest -q submission/stretch/json_verifier.py submission/stretch/objective_variant.py` cho 26 passed.
