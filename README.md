# Image Captioning với BLIP (Transformer) trên Flickr8k

Dự án này xây dựng một hệ thống sinh mô tả ảnh tự động (Image Captioning) bằng cách tinh chỉnh (fine-tuning) kiến trúc đa phương thức hiện đại **BLIP (Bootstrapping Language-Image Pre-training)**. 

Thay vì sử dụng kiến trúc truyền thống CNN + LSTM, dự án tận dụng sức mạnh của **Vision Transformer (ViT)** kết hợp với **BERT Decoder** qua cơ chế **Cross-Attention**, mang lại khả năng thấu hiểu ngữ nghĩa hình ảnh và sinh văn bản tự nhiên vượt trội.

---

## Cấu trúc thư mục

* `image-captioning.ipynb`: Mã nguồn chính chứa toàn bộ pipeline từ tiền xử lý, huấn luyện (fine-tuning), cấu hình Early Stopping đến đánh giá và trực quan hóa mô hình.
* `dataset.zip`: Tập dữ liệu chuẩn Flickr8k, bao gồm thư mục hình ảnh và file văn bản chứa các nhãn (captions) do con người viết.
* `README.md`: File tài liệu hướng dẫn cấu hình và chạy dự án.

---

## Kỹ thuật nổi bật đã áp dụng

* **Automatic Mixed Precision (AMP):** Tích hợp `autocast` và `GradScaler` giúp tối ưu hóa bộ nhớ VRAM và tăng tốc độ huấn luyện trên GPU mà không làm mất độ chính xác.
* **Early Stopping & LR Scheduler:** Tự động ngắt quá trình huấn luyện để tránh Overfitting (bám sát chỉ số CIDEr) và điều chỉnh tốc độ học mượt mà qua các bước Warmup.
* **Đánh giá chuẩn MS COCO:** Tích hợp thư viện `pycocoevalcap` để tính toán chuẩn xác các chỉ số khắt khe nhất: BLEU (1-4), METEOR, ROUGE-L, và đặc biệt là CIDEr.
* **Tối ưu hóa Inference:** Sử dụng thuật toán **Beam Search** (`beam_size=5`) kết hợp chặn lặp từ (`no_repeat_ngram_size=3`) giúp câu mô tả sinh ra mượt mà và giống con người nhất.

---

## Hướng dẫn chạy mô hình trên Kaggle

Môi trường Kaggle là nền tảng lý tưởng để chạy dự án này do được hỗ trợ GPU miễn phí (Tesla T4). Hãy làm theo các bước sau để thiết lập và huấn luyện mô hình:

### Bước 1: Khởi tạo Notebook
1. Đăng nhập vào [Kaggle](https://www.kaggle.com/), chọn **Create** -> **New Notebook**.
2. Chọn mục **File** -> **Import Notebook** và tải lên file `image-captioning.ipynb` của dự án.
3. Ở bảng điều khiển bên phải (Notebook options), tìm mục **Accelerator** và chọn **GPU T4 x2** (hoặc GPU P100) để kích hoạt card đồ họa.

### Bước 2: Chuẩn bị Dữ liệu (Dataset)
Bạn có thể đưa tập dữ liệu Flickr8k vào Kaggle Notebook bằng **1 trong 2 cách** sau:

**Cách 1: Sử dụng bộ dữ liệu có sẵn trực tiếp trên Kaggle (Nhanh nhất)**
1. Ở bảng điều khiển bên phải của Notebook, tìm mục **Input** và nhấp vào nút **Add Data**.
2. Gõ từ khóa `Flickr8k` vào ô tìm kiếm.
3. Chọn một bộ dữ liệu Flickr8k chuẩn (ví dụ bộ của tác giả *adityajn105*) và nhấn nút **+ (Add)** để thêm vào Notebook.

**Cách 2: Tự tải lên và giải nén từ file `dataset.zip` đính kèm của dự án**
1. Mở một tab Kaggle mới, chuyển đến mục **Datasets** (menu bên trái) -> Chọn **New Dataset**.
2. Tải file `dataset.zip` từ máy tính của bạn lên. Điền tên cho dataset (ví dụ: `my-flickr8k-dataset`) và nhấn **Create**.
   > *Lưu ý: Kaggle sẽ tự động giải nén file zip này thành các thư mục hình ảnh và file text.*
3. Quay lại giao diện Notebook của bạn, vào **Input** -> **Add Data** -> chuyển sang tab **Your Datasets**, tìm tên dataset bạn vừa tạo và nhấn **+ (Add)**.

### Bước 3: Cấu hình Đường dẫn (Quan trọng)
Sau khi đã Add dữ liệu thành công, bạn cần sửa đường dẫn trong code để khớp với thư mục của Kaggle:
1. Mở rộng cây thư mục trong mục **Input** ở panel bên phải, tìm đến thư mục chứa ảnh và file `captions.txt`. Bạn có thể bấm vào icon Copy bên cạnh tên file để lấy đường dẫn chính xác.
2. Tìm đến ô chứa `class Config` trong notebook và cập nhật lại đường dẫn. Ví dụ:
   ```python
   IMAGE_DIR = '/kaggle/input/flickr8k/Images' 
   CAPTION_FILE = '/kaggle/input/flickr8k/captions.txt'

### Bước 4: Bắt đầu Huấn luyện (Training)
1. Nhấn nút **Run All** để hệ thống tự động cài đặt các thư viện cần thiết (`transformers`, `pycocoevalcap`), tiền xử lý ảnh và bắt đầu quá trình Fine-tuning.
2. Hệ thống sẽ tự động chấm điểm trên tập Validation sau mỗi Epoch. Phiên bản mô hình xuất sắc nhất (Best Model) sẽ được lưu tự động vào thư mục đầu ra `/kaggle/working/best_model`.

---

## Kết quả đạt được

Kết quả trên tập Test của Flickr8k cho thấy mô hình BLIP Fine-tuned đè bẹp hoàn toàn Baseline kinh điển **CNN+LSTM** (Show and Tell, Vinyals et al., 2015).

| Metric | Baseline (CNN+LSTM) | BLIP (Đề xuất) | % Cải thiện |
| :--- | :--- | :--- | :--- |
| **BLEU-4** | 0.174 | **0.3479** | +99.9% |
| **METEOR** | 0.198 | **0.5765** | +191.2% |
| **CIDEr** | 0.412 | **0.6119** | +48.5% |

*Đặc biệt, chỉ số CIDEr tăng minh chứng rõ rệt khả năng thấu hiểu ngữ cảnh và nhận diện đúng các từ khóa quan trọng của kiến trúc Transformer so với RNN.*

---
**Tác giả:** Ngô Ý Nhi -  Đại học Sư phạm TP.HCM (HCMUE).