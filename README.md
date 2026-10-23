# Custom Multi-Scale Face Detector – Mô hình phát hiện khuôn mặt đa tỉ lệ

**Mô hình phát hiện khuôn mặt gọn nhẹ, lấy cảm hứng từ FCOS, được xây dựng bằng PyTorch và huấn luyện trên bộ dữ liệu WIDER FACE.**

Dự án tập trung vào việc tự xây dựng các thành phần cốt lõi của bài toán phát hiện đối tượng: trích xuất đặc trưng bằng mạng tích chập, kết hợp đặc trưng từ nhiều mức độ phân giải, gán nhãn theo kích thước đối tượng, tối ưu hóa hàm mất mát phân loại và hồi quy bounding box, cũng như suy luận trên từng khung hình. Đây là **một kiến trúc tùy chỉnh theo hướng FCOS-like**, không phải bản tái hiện đầy đủ mọi thành phần của bài báo FCOS gốc.

**Công nghệ:** Python | PyTorch | Torchvision | OpenCV | NumPy  
**Bài toán:** Phát hiện khuôn mặt (1 lớp) | **Đầu vào:** Ảnh mức xám (grayscale) | **Dữ liệu huấn luyện:** WIDER FACE

## Những thành phần đã triển khai

- **Backbone CNN** gọn nhẹ với 5 stage khi sử dụng cấu hình mặc định `stage_num=4`.
- **Feature pyramid** theo hướng top-down, sử dụng phép chiếu `1 x 1`, upsampling theo nearest-neighbor và tích chập `3 x 3` để làm mượt đặc trưng.
- **Prediction head** dùng chung cho các mức đặc trưng, gồm các nhánh riêng cho phân loại và hồi quy bounding box.
- Cơ chế **gán nhãn đa tỉ lệ** và mã hóa bounding box theo khoảng cách `l, t, r, b`.
- **Focal Loss** cho phân loại khuôn mặt/objectness và hàm mất mát hồi quy dựa trên **IoU**.
- Pipeline nạp WIDER FACE, huấn luyện, lưu checkpoint, giải mã bounding box và **Non-Maximum Suppression (NMS)** tự triển khai.

## Kiến trúc mô hình

```mermaid
flowchart TD
    A["Ảnh grayscale: B x 1 x H x W"] --> B["Backbone CNN tùy chỉnh"]
    B --> C["Chọn feature map ở stride 8, 16, 32"]
    C --> D["Feature pyramid top-down"]
    D --> E["Nhánh phân loại dùng chung"]
    D --> F["Nhánh hồi quy box dùng chung"]
    E --> G["Logit khuôn mặt / objectness"]
    F --> H["Khoảng cách l, t, r, b dạng thô"]
    G --> I["Lọc score và giải mã bounding box"]
    H --> I
    I --> J["Lọc Top-K và NMS"]
    J --> K["Các bounding box khuôn mặt"]
```

Mô hình được ghép trong [`cnn/facedetector.py`](cnn/facedetector.py). Các thành phần được tách thành [backbone](cnn/backbone.py), [neck](cnn/neck.py), [head](cnn/head.py) và [loss functions](cnn/lossfunction.py). Head trả về danh sách tensor tương ứng với từng mức đặc trưng được chọn; mỗi tensor có thứ tự kênh `[objectness_logit, l, t, r, b]`.

### Gán nhãn theo tỉ lệ đối tượng

Pipeline trong [`train_widerface.py`](train_widerface.py) resize ảnh về kích thước vuông (mặc định `256 x 256`) và điều chỉnh tọa độ nhãn tương ứng. Mỗi khuôn mặt được gán vào một mức feature pyramid dựa trên cạnh dài hơn của bounding box:

| Kích thước khuôn mặt sau resize | Feature stride |
| --- | ---: |
| Không quá 64 pixel | 8 |
| Trên 64 đến 128 pixel | 16 |
| Trên 128 pixel | 32 |

Ở mức được chọn, ô lưới chứa tâm bounding box sẽ được đánh dấu là **positive**. Bốn khoảng cách từ tâm ô lưới đến các cạnh của bounding box được chia cho stride tương ứng. Khi nhiều khuôn mặt cùng được gán vào một vị trí, code hiện tại ưu tiên bounding box có diện tích nhỏ hơn.

Đây là chiến lược gán nhãn có chủ đích để giữ việc triển khai đơn giản, nhưng có thể bỏ sót một số khuôn mặt khi các đối tượng quá gần hoặc chồng lấn nhau.

### Hàm mất mát và tối ưu hóa

Hàm mất mát kết hợp hai thành phần:

$$
L = L_{\mathrm{focal}} + \lambda_{\mathrm{box}} L_{\mathrm{IoU}}
$$

- **Objectness:** Binary Focal Loss với `gamma=2.0` và `alpha=0.25`.
- **Hồi quy:** Negative log IoU, tính từ các khoảng cách dương `l, t, r, b` tại vị trí positive.
- **Chuẩn hóa:** Cả hai thành phần được chuẩn hóa theo số vị trí positive; cấu hình huấn luyện đi kèm sử dụng `lambda_box=5.0`.
- **Tối ưu hóa:** AdamW, gradient clipping và lưu checkpoint sau mỗi epoch.

Trong bước suy luận, decoder lấy hàm mũ của giá trị hồi quy thô sau khi clamp, nhân với stride tương ứng, sau đó lọc theo score, chọn Top-K và áp dụng NMS.

## Cấu trúc repository

```text
cnn/
  backbone.py         # Backbone CNN nhiều stage
  neck.py             # Feature pyramid theo hướng top-down
  head.py             # Nhánh objectness và hồi quy bounding box
  facedetector.py     # Kết hợp các thành phần thành mô hình hoàn chỉnh
  lossfunction.py     # Focal Loss, IoU Loss và detection loss
train_widerface.py    # Đọc WIDER FACE, mã hóa nhãn và vòng lặp huấn luyện
train_config.json     # Cấu hình huấn luyện
faces.py              # Bản thử nghiệm suy luận trên từng khung hình
checkpoints/          # Các checkpoint mô hình đã được lưu
```

## Hướng dẫn huấn luyện

### 1. Chuẩn bị môi trường

Sử dụng môi trường Python đã cài PyTorch và Torchvision phù hợp với CPU/CUDA của máy. Repository hiện chưa cung cấp file khóa phiên bản dependency. Các thư viện được script sử dụng bao gồm:

```bash
python -m pip install torch torchvision opencv-python numpy requests
```

### 2. Chuẩn bị dữ liệu WIDER FACE

Tải ảnh và annotation huấn luyện từ [WIDER FACE](http://shuoyang1213.me/WIDERFACE/), rồi sắp xếp theo cấu trúc mà script yêu cầu:

```text
data/widerface/
  WIDER_train/images/...
  wider_face_split/wider_face_train_bbx_gt.txt
```

Script cũng thử tự tải dữ liệu còn thiếu thông qua `torchvision.datasets.WIDERFace`. Nếu bước tải tự động không hoạt động trong môi trường của bạn, hãy chuẩn bị dữ liệu thủ công.

### 3. Bắt đầu huấn luyện

```bash
python train_widerface.py --config train_config.json
```

Có thể ghi đè một số tham số khi chạy:

```bash
python train_widerface.py --config train_config.json --epochs 20 --batch_size 16 --img_size 256
```

Cấu hình hiện có sử dụng `stage_num=4`, `base_channels=8`, `neck_channels=32`, 3 mức đầu ra và learning rate `1e-4`. Sau mỗi epoch, script lưu trọng số, trạng thái optimizer, số epoch và thông tin cấu hình vào `checkpoints/`.

**Kiểm tra nhanh việc xây dựng kiến trúc (chưa phải kiểm tra độ chính xác):**

```bash
python -c "import torch; from cnn.facedetector import FaceDetector; m=FaceDetector(stage_num=4,base_channels=8,neck_channels=32); print([tuple(x.shape) for x in m(torch.zeros(1,1,256,256))])"
```

## Bản thử nghiệm suy luận

File [`faces.py`](faces.py) minh họa việc đọc ảnh từ HTTP snapshot endpoint, chuyển sang grayscale, giải mã kết quả mô hình và hiển thị bounding box bằng OpenCV.

**Bản demo này hiện chưa thể chạy ngay mà không chỉnh sửa:** script vẫn tham chiếu module cũ `fcos_like`, chứa endpoint camera nội bộ được ghi cứng và sử dụng tham số mô hình khác `train_config.json`.

Trước khi chạy, cần sửa import, thay bằng nguồn ảnh/video của bạn và nạp checkpoint với **kiến trúc có cấu hình tương ứng**. Chỉ số FPS hiển thị trong demo không nên được xem là một phép benchmark hiệu năng có kiểm soát.

## Kết quả và trạng thái đánh giá

**Repository hiện chưa công bố kết quả đánh giá chính thức trên tập validation WIDER FACE, script tính AP hoặc báo cáo độ trễ suy luận có thể tái lập.** Việc có checkpoint không đồng nghĩa với việc đã xác minh độ chính xác của mô hình.

| Hạng mục | Trạng thái |
| --- | --- |
| Pipeline huấn luyện và checkpoint | Đã có |
| Ví dụ kết quả phát hiện khuôn mặt | Chưa được tài liệu hóa |
| AP trên WIDER FACE Easy / Medium / Hard | Chưa báo cáo |
| Precision–Recall / phân tích false positive | Chưa báo cáo |
| Độ trễ suy luận kèm cấu hình phần cứng và batch size | Chưa báo cáo |

## Giới hạn và hướng phát triển

1. Đồng bộ cấu hình và đường dẫn suy luận với checkpoint huấn luyện.
2. Bổ sung script đánh giá và công bố chỉ số Easy / Medium / Hard theo đúng protocol chính thức của WIDER FACE.
3. Phân tích hiện tượng nhiều box cùng được gán một ô, khuôn mặt kích thước nhỏ và biến dạng khi resize ảnh vuông.
4. Bổ sung thông tin tái lập thực nghiệm (random seed, phiên bản thư viện, phần cứng) và hình minh họa cả dự đoán đúng lẫn sai.
5. Bổ sung smoke test tự động và file quản lý phiên bản dependency.

## Tác giả

Dự án thực hành Computer Vision và Object Detection được phát triển bởi [Đào Khôi Nguyên](https://github.com/nguyendao16).

> Repository hiện chưa khai báo giấy phép mã nguồn mở ở cấp thư mục gốc. Vui lòng liên hệ tác giả trước khi mặc định rằng mã nguồn được phép tái sử dụng.
