# 4. DTQRW như một tầng khả vi: gradient qua tiến hóa unitary

## 4.1. Vì sao cần

Trong phần hiệu chỉnh cổ điển của dự án, mỗi sự kiện khủng hoảng có bộ tham số riêng
`(θ, φ, α)` khớp bằng L-BFGS. Cách đó **không điều kiện hoá được**: coin là tham số tự do
theo từng sự kiện, nên không có ánh xạ nào đi từ quan sát tiền-khủng-hoảng sang hình dạng
khủng hoảng. Kết quả âm đã đo được — không đặc trưng thủ công nào dự báo được coin — chỉ
kiểm định giả thuyết đó trên 15 đặc trưng và 13 sự kiện.

Ghi chú này xây dựng dạng khả vi, để một encoder học được có thể xuất `(θ, φ, α)` và
gradient chảy ngược **xuyên qua** tiến hóa unitary tới encoder đó.

## 4.2. Toàn bộ tiến hóa là hợp của các ánh xạ khả vi

Nhắc lại quy ước ở [§1](01_dtqrw_formalism.md). Một bước là `U = S · (C ⊗ I)`, với

$$
C(\theta,\varphi)=
\begin{pmatrix}
\cos\theta & e^{i\varphi}\sin\theta\\
e^{-i\varphi}\sin\theta & -\cos\theta
\end{pmatrix}
$$

Ba nhận xét cho tính khả vi:

1. **`C` khả vi theo `(θ, φ)`.** Mọi phần tử là hợp của `cos`, `sin`, `exp(i·)` — trơn
   trên toàn miền. `∂C/∂θ` và `∂C/∂φ` tồn tại và bị chặn.
2. **`S` là hằng số và tuyến tính.** Conditional shift chỉ dịch chỉ số; trong cài đặt nó
   là phép cắt lát cộng đệm, tức một ma trận thưa **không phụ thuộc tham số**. Đạo hàm
   của nó theo `(θ, φ)` bằng không, nên nó chỉ truyền gradient chứ không tạo thêm.
3. **Born rule khả vi.** `p_x = Σ_c |ψ_{c,x}|²`, và `|z|² = z z̄` khả vi thực theo phần
   thực và ảo. Đây là chỗ duy nhất số phức trở về số thực.

Do đó `p = B(U^n ψ₀)` là hợp của `n` ánh xạ tuyến tính phụ thuộc tham số trơn, rồi một
dạng toàn phương. **Không có phép chiếu, không có phép đo trung gian, không có lấy mẫu** —
đó chính là lý do gradient tồn tại. Nếu đo ở bước giữa, chuỗi sẽ đứt.

## 4.3. Subordination cũng khả vi

Số sự kiện hiệu dụng `T` được lấy theo Pareto rời rạc bị cắt:

$$
P(T=k)=\frac{k^{-(\alpha+1)}}{\sum_{j=1}^{n} j^{-(\alpha+1)}},\qquad k=1,\dots,n
$$

Luật cuối là hỗn hợp `p = Σ_k P(T=k) · p^{(k)}`, với `p^{(k)}` là luật sau `k` bước.

Hai điều đáng chú ý:

- `∂P(T=k)/∂α` tồn tại: `k^{-(α+1)} = exp(-(α+1)ln k)`, trơn theo `α`. Chuẩn hoá là
  thương của hai tổng trơn.
- **Chi phí không tăng.** Một lần chạy walk sinh ra *toàn bộ* `p^{(1)},…,p^{(n)}`, nên
  hỗn hợp tốn đúng một lần tiến hóa chứ không phải `n` lần. Đây là lý do
  `step_laws` trả về cả dãy thay vì chỉ điểm cuối.

Vì `T` xuất hiện qua **trọng số**, không qua một phép rút mẫu, nên không cần
reparameterization trick hay REINFORCE. Hỗn hợp là tổng có trọng số xác định.

## 4.4. Ràng buộc miền và chỗ gradient chết

Walk chỉ xác định với `θ ∈ (0, π/2)` và `α > 0`. Mạng có thể xuất bất kỳ số thực nào, nên
tham số được ép qua sigmoid có chặn thay vì `clamp`:

$$
\theta = \theta_{\min} + (\theta_{\max}-\theta_{\min})\,\sigma(z)
$$

`clamp` cho gradient **đúng bằng không** trên cả một nửa đường thẳng: một unit bị đẩy ra
ngoài miền sẽ không bao giờ quay lại. Sigmoid cho gradient suy giảm trơn.

Đây **không phải bảo đảm tuyệt đối**: quá `|z| ≈ 700`, sigmoid underflow trong float64 và
cả giá trị lẫn gradient nằm đúng trên biên. Vì thế `θ_min = 0.02` được chọn *nằm trong*
miền `(0, π/2)` chứ không bằng biên — một unit bão hoà vẫn sinh coin hợp lệ, chỉ là ngừng
học. Đó cũng là lý do encoder chuẩn hoá đầu vào thay vì trông cậy vào cơ chế này.

## 4.5. Rò rỉ biên: ràng buộc cứng làm mềm

Lattice hữu hạn và **không cuộn vòng**. Nếu biên độ chạm mép, walk không còn unitary.
Bản numpy `raise` trong trường hợp đó. Trong huấn luyện, một exception sẽ giết cả epoch,
nên tầng khả vi **đo** lượng rò rỉ

$$
L=\sum_{t=1}^{n}\Big(|(C\psi_t)_{0,\,x_{\max}}|^{2}+|(C\psi_t)_{1,\,x_{\min}}|^{2}\Big)
$$

và trả về cùng luật xác suất. Hàm mất mát cộng `10³·L`, biến ràng buộc cứng thành phạt
mềm. Với `n_positions ≥ 2n+3` thì `L` bằng 0 tới sai số máy; số hạng này chỉ tồn tại để
một cấu hình sai **hiện ra** thay vì âm thầm tiến hóa một walk phi-unitary.

## 4.6. Vì sao đặt walk vào giữa mạng

`dsqw` có 20.869 tham số nhưng chỉ **ba** ở chỗ quyết định phân phối. Với vài trăm sự kiện
khủng hoảng, đó là khác biệt giữa một mô hình khớp được và một mô hình học thuộc.

Đối chứng `direct` dùng **cùng encoder, cùng support, cùng loss**, chỉ thay tầng walk bằng
softmax trên 101 điểm. Nó có 24.103 tham số, trong đó 101 ở chỗ quyết định phân phối. So
sánh `dsqw` với `direct` vì thế cô lập đúng một thứ: **ràng buộc lượng tử có đóng góp
không, hay chỉ là nút thắt mà một decoder tự do sẽ bỏ qua.**

## 4.7. Kiểm chứng

Tầng khả vi được ràng buộc với bản numpy, chứ không thay thế nó:

| kiểm tra | ngưỡng |
|---|---|
| Luật cuối khớp `terminal_position_law` | `atol = 1e-12` |
| Luật ở **mọi bước trung gian** khớp `_step_laws` | `atol = 1e-12` |
| Trọng số Pareto khớp `activity_weights` | `atol = 1e-12` |
| `torch.autograd.gradcheck` trên `(θ, φ, α)` | `eps=1e-6, atol=1e-6` |
| Coin unitary và bằng Hadamard tại `(π/4, 0)` | `atol = 1e-12` |
| Batch bằng chạy từng phần tử | `atol = 1e-12` |

`gradcheck` là điểm mấu chốt: nó đối chiếu gradient giải tích với sai phân hữu hạn, nên
một lỗi dấu trong phép dịch hay trong liên hợp phức sẽ lộ ra chứ không âm thầm huấn luyện
sai mô hình.

Cài đặt: [`src/models/qrw_torch.py`](../../src/models/qrw_torch.py).
Kiểm thử: [`tests/test_qrw_torch.py`](../../tests/test_qrw_torch.py).
