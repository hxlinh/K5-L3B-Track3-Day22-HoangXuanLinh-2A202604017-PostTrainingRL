# Phản tư (reflection) Day 22

Nguồn số liệu ghi trong ngoặc vuông; chi tiết thêm ở [submission/REPORT.md].

## 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0? So với `frac_reward_zero_std` từ run GPU.

**Lý thuyết.**
- P(zero-std) = p̂⁸ + (1 − p̂)⁸ = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,663**. Khoảng 2/3 số nhóm không dạy được gì.
- Trong nhóm zero-std, mọi reward bằng nhau nên advantage Aᵢ = (rᵢ − mean)/(std + eps) = 0 với mọi i. Gradient policy là Σ Aᵢ·∇log π = **0**.
- Với beta = 0 thì không có số hạng KL, nên tổng gradient của nhóm **đúng bằng 0**. Nhóm đó chỉ tốn compute (sinh 8 completion và một lượt forward/backward).

**Đối chiếu run.** [results/own/grpo_log.jsonl, results/own/dapo_log.jsonl]
- GRPO giai đoạn step 41–60: correctness trung bình 0,984. Công thức cho 0,984⁸ + 0,016⁸ ≈ 0,879, trong khi `frac_reward_zero_std` đo được là **0,875**. Mô hình Bernoulli độc lập khớp tốt.
- Đầu train, dự đoán offline từ model gốc cũng khớp: 5 bước đầu GRPO đo 0,35 so với dự đoán 0,423; DAPO đo 0,025 so với dự đoán 0,028 [results/calibration.json, manifest.json → first5].
- Khi tỷ lệ này lên gần 1, các bước có batch toàn zero-std cho `grad_norm` = 0, ví dụ GRPO step 21, 41, 51 và DAPO step 51. Dynamic Sampling của DAPO sinh tới 12 nhóm/bước mà vẫn không tìm được nhóm có tín hiệu (`ds/signal_rate` = 0 từ lần sinh thứ 17).

## 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính P(đúng | đạt C1).

**Chủ yếu nhờ tính đúng hơn.** Số liệu trên toàn bộ dòng raw (gồm greedy) [results/own/dev.jsonl, results/own/heldout.jsonl, chấm lại bằng `verify_final_line` và `parse_final_line`]:

| Split | Checkpoint | Format rate | P(đúng \| đạt C1) | Accuracy tổng |
|---|---|---|---|---|
| dev | Base | 795/800 = 0,994 | 0,556 | 0,553 |
| dev | GRPO | 798/800 = 0,998 | 0,985 | 0,983 |
| dev | DAPO | 800/800 = 1,000 | 0,998 | 0,998 |
| held-out | Base | 996/1000 = 0,996 | 0,540 | 0,538 |
| held-out | GRPO | 990/1000 = 0,990 | 0,967 | 0,957 |
| held-out | DAPO | 999/1000 = 0,999 | 0,983 | 0,982 |

- Format gần như không đổi (0,994–0,996 lên 0,999–1,0), nhưng P(đúng | đạt C1) tăng từ khoảng 0,55 lên khoảng 0,98. Gần như toàn bộ phần tăng accuracy đến từ việc **tính đúng hơn**.
- Log train xác nhận: `rewards/format_reward/mean` khoảng 0,099 (tối đa 0,1) ngay từ step 1, trong khi `correctness` tăng từ 0,56–0,66 lên 1,0.
- GRPO có format rate trên held-out (0,990) **thấp hơn** base, vì có 9/1000 completion bị cắt ở 128 token (trunc 0,009). Đây là hệ quả của việc câu trả lời dài ra (38,9 lên 57,1 token).

## 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau?

**Lý thuyết.**
- pass@1 đo **độ tin cậy**: hỏi một lần thì đúng không. pass@4 đo **phạm vi khả năng**: trong 4 lần, có lần nào đúng không.
- RL "mài sắc" phân phối: dồn xác suất vào lời giải đã biết đúng, nên entropy giảm. Việc này làm pass@1 tăng mạnh, nhưng có thể làm *giảm* pass@k với k lớn, vì model mất đa dạng và không còn "thử hướng khác".
- Một model entropy cao (như base) có thể có pass@1 thấp mà pass@k cao. Vì vậy thứ hạng theo hai metric có thể đảo nhau.

**Đối chiếu run.** [results/metrics.json, results/own/*_log.jsonl]
- Base có khoảng cách pass@4 − pass@1 lớn: held-out 0,860 so với 0,533. Model gốc *có khả năng* giải 86% số bài nhưng không ổn định.
- Sau RL, khoảng cách gần như biến mất: DAPO 1,000 so với 0,979. Phần tăng chủ yếu là biến "đôi khi đúng" thành "luôn đúng".
- Entropy DAPO giảm từ 0,138 (step 1) xuống **0,022** (step 59–60). Với 4 mẫu, hai model RL hòa ở pass@4 trên dev (1,0 = 1,0), nên pass@4 không xếp hạng được chúng; pass@1 thì phân biệt được (0,978 so với 0,997).
- Ở đây k = 4 quá nhỏ và bài toán quá dễ để thấy pass@k của RL tụt dưới base. Với k lớn hơn (ví dụ 64) trên bài khó hơn, thứ hạng có thể đảo.

## 4 · CI 95% DAPO − GRPO chứa 0 hay không? Xấp xỉ sai số chuẩn với 200 bài, ước lượng cỡ mẫu cho 3 điểm %.

**CI của run.** [results/metrics.json → comparisons.dapo_minus_grpo] Δpass@1 = +0,030, CI [**0,0125; 0,0475**], **không chứa 0**. Trên dev cũng không chứa 0: +0,019, CI [0,006; 0,033]. Riêng Δpass@4 = +0,010, CI [0,000; 0,025], có cận dưới chạm 0.

**Sai số chuẩn với 200 bài.**
- **Không ghép cặp**, mỗi bài một mẫu, p khoảng 0,5: SE(pass@1) = √(0,25/200) ≈ 0,035; hiệu của hai model độc lập có SE ≈ √2 · 0,035 ≈ 0,05. Như vậy không phát hiện nổi chênh lệch 3 điểm %.
- **Ghép cặp** (cùng bài cho hai model): SE(Δ) = sd(δᵢ)/√n. Trên held-out, độ lệch chuẩn của delta theo bài DAPO − GRPO là 0,124, nên SE ≈ 0,124/√200 ≈ **0,0088**. Con số này khớp với nửa độ rộng CI bootstrap: (0,0475 − 0,0125)/3,92 ≈ 0,0089.
- Ghép cặp và dùng 4 mẫu/bài giảm SE khoảng 5 lần, vì độ khó riêng của từng bài bị triệt tiêu.

**Cỡ mẫu cho chênh lệch 3 điểm %** (kiểm định hai phía α = 0,05, power 80%): n ≈ (1,96 + 0,84)² · σ_d² / 0,03².

**Giả định:**
1. Các bài độc lập.
2. σ_d giữ như run này.
3. Delta theo bài có phân phối đủ "đẹp" để dùng xấp xỉ chuẩn.

| σ_d | Ngữ cảnh | n cần |
|---|---|---|
| 0,124 | DAPO − GRPO đo được (hai model gần nhau) | **khoảng 135 bài** |
| 0,325 | DAPO − Base đo được (hai model khác nhau nhiều) | khoảng 920 bài |

**Kết luận:** 200 bài đủ cho so sánh DAPO và GRPO ở thiết lập này. Nhưng CI không tính đến **độ biến thiên do seed train** (mỗi profile chỉ train 1 lần), nên cần thêm seed trước khi khẳng định DAPO tốt hơn GRPO nói chung.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu, và phép đối chứng kế tiếp trên dev là gì?

**Kết luận được:**
- Trên thiết lập này (Qwen3.5-2B, LoRA, 60 bước, seed 22), **cả gói DAPO** cho pass@1 held-out cao hơn **cả gói GRPO** 0,030 [0,013; 0,048].
- Cả hai đều vượt base khoảng 0,42–0,45, kể cả trên 2 họ bài chưa train.

**Không kết luận được:**
- Thành phần nào gây ra +0,03. Hai profile khác nhau ở 6 yếu tố: dữ liệu (lọc 1 ≤ c ≤ 7), `loss_type`, `epsilon_high`, `mask_truncated_completions`, `overlong_penalty`, Dynamic Sampling.
- Ngoài ra DAPO được **sinh nhiều rollout hơn**: 80 lần sinh so với 30, 265 nhóm so với 120 nhóm [manifest.json]. Lợi thế có thể chỉ đến từ việc thấy nhiều dữ liệu hơn, không phải từ thuật toán.

**Phép đối chứng kế tiếp trên dev.** Ablation thêm **một** thành phần vào GRPO, giữ mọi thứ khác (`configs/ablation/`):
- `offline_sampling`: chỉ đổi dữ liệu.
- `online_sampling`: chỉ thêm Dynamic Sampling.
- `clip_higher`, `token_loss`, `overlong`: mỗi cấu hình thêm một thành phần còn lại.

Yêu cầu cho phép đối chứng:
- Cùng seed, cùng 60 bước, **đánh giá trên dev**. Held-out đã dùng cho quyết định nên không được dùng để chọn tiếp.
- Mỗi cấu hình chạy ít nhất 3 seed để tách hiệu ứng thật khỏi nhiễu train.
- Thêm một đối chứng **cân bằng compute**: GRPO với số lần sinh bằng DAPO (80 lần), để tách "thuật toán tốt hơn" khỏi "được nhiều rollout hơn".

**Đã chạy một phép đối chứng như vậy (S2, REPORT mục 6):** GRPO cộng **chỉ** Dynamic Sampling, cùng seed và cùng dữ liệu [results/abl_online_sampling/].
- Kết quả: bỏ 164 nhóm zero-std, bù 63 nhóm, sinh 84 lần thay vì 30, tốn thêm 36% thời gian. Nhưng correctness train gần như không đổi (0,988 so với 0,984 ở step 41–60), còn entropy sụp nhanh hơn (0,020 so với 0,082).
- Kết luận: riêng DS chưa đủ giải thích phần DAPO hơn GRPO. Ứng viên tiếp theo cần ablation trên dev là lọc dữ liệu offline (`offline_sampling`) và Clip-Higher (`clip_higher`).

## 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận?

**Metric báo động:**
1. **Chênh lệch giữa reward train và accuracy chấm bằng verifier chặt (C1) trên dev.** Reward train (verifier yếu) tăng trong khi pass@1 theo C1 đứng yên hoặc giảm: model đang học cách lừa verifier.
2. **Score inflation** = pass@1(weak) − pass@1(strict) theo họ bài. Run của mình train bằng C1 cho inflation 0,000 ở cả hai họ [results/hacking.json]. Train bằng verifier yếu thì con số này sẽ tăng.
3. **`format_rate` theo C1 giảm**, và **độ dài hoặc cấu trúc completion đổi bất thường**: nhiều số ở cuối, đơn vị, markdown, khoảng giá trị kiểu `10-12`.
4. **FPR trên hack bank:** verifier yếu là 0,625 so với 0,0 của C1 [results/hacking.json → fpr]. Nghĩa là có tới 25 kiểu đường tắt để model tìm ra.

**Vì sao reward train tăng chưa đủ:**
- Reward là **thước đo đại diện** (proxy) do chính verifier định nghĩa; RL tối ưu đúng thứ được đo (Goodhart). Verifier yếu thưởng 1 cho `Mã phiếu: 12`, nên reward có thể tăng vì model học in số đúng **ở cuối**, chứ không phải vì nó tính đúng.
- Reward train đo trên **dữ liệu train**, nên không nói gì về tổng quát hóa.

Luôn phải đánh giá bằng một verifier chặt và độc lập, trên dev hoặc held-out, kèm đọc tay completion. **Đối chiếu run thật (S1, REPORT mục 6):** train GRPO bằng `weak_verifier`, cùng seed và cùng dữ liệu [results/extra-weak/]; chấm lại 960 rollout bằng C1.
- Reward train lên **0,975** ở lần sinh 21–30, gần bằng GRPO (0,984), nên nhìn reward không thấy vấn đề.
- Nhưng accuracy theo C1 chỉ **0,872** (GRPO 0,984), format C1 tụt từ 0,978 xuống 0,884, và tỷ lệ "weak = 1 nhưng C1 = 0" tăng từ 0,022 lên **0,103**.
- Trong các completion bị C1 loại, tỷ lệ verifier yếu nhận tăng từ 0,08 (lần sinh 1–10) lên **0,80** (lần sinh 21–30): policy dịch về đúng điểm mù của reward.
- Cả 51 ca hack đều là đúng số nhưng sai hợp đồng: thêm đơn vị `sản phẩm`, lặp số sau nhãn, hai dòng nhãn.
- Metric báo động thực tế trong run này là **format rate theo C1 giảm** và **khoảng cách reward train so với accuracy C1 tăng**. Reward train tự nó không báo gì.

## 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu được.

| Phương pháp | Khi nào chọn | Tín hiệu cần | Ví dụ thực tế |
|---|---|---|---|
| **RLVR** | Đáp án **kiểm chứng tự động được**, rẻ và chính xác; model gốc đã giải đúng *đôi khi* (pass@k > 0) | Hàm verifier: so số, chạy unit test, thực thi SQL rồi so kết quả, kiểm schema JSON | Tính tồn kho ròng (bài này), sinh SQL báo cáo, sửa code có test |
| **SFT** | Có (hoặc tạo được) **lời giải mẫu** chất lượng; cần dạy format hoặc kỹ năng mới mà model gốc gần như chưa bao giờ làm đúng (pass@k ≈ 0, RL không có tín hiệu) | Cặp (prompt, câu trả lời chuẩn) do chuyên gia viết hoặc từ log đã duyệt | Soạn biên bản kiểm kê theo mẫu công ty, trích xuất trường từ phiếu nhập |
| **DPO** | Chất lượng **không có đáp án đúng duy nhất**, chỉ so sánh được "câu nào tốt hơn" | Cặp ưu tiên (chosen, rejected) từ người đánh giá hoặc từ A/B test | Giọng văn email trả lời khách về hàng thiếu, tóm tắt báo cáo cho quản lý |

**Kết hợp thường gặp:**
- SFT trước, để model nắm format và có pass@k > 0. Sau đó RLVR để tăng độ tin cậy, như bài này: base đã có format 0,99 và pass@4 0,86 nên RLVR hiệu quả ngay.
- DPO cho các khía cạnh chủ quan mà verifier không đo được.

## Khai báo AI

| Mục | Nội dung |
|---|---|
| Công cụ | Claude Code |
| Phần việc đã dùng | Giải thích các kiến thức, nội dung trong bài lab; hỗ trợ viết code và viết báo cáo|
| Phần tự làm | Chạy train và sinh completion trên Colab; đọc và duyệt code, threshold, báo cáo, trả lời câu hỏi, suy nghĩ ý tưởng cùng AI |
| Cách kiểm lại | `python run.py check CP0`…`CP5` (thêm `--with-own`), `python run.py test`, test ẩn được giả lập bằng các ca biên tự viết; `trace` khớp reward và advantage của run thật; `evaluate.py`; mọi số trong báo cáo được trích từ tệp kết quả bằng script, không chép tay |
