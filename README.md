# Image Captioning với BLIP (Transformer) trên Flickr8k

Dự án này xây dựng một hệ thống sinh mô tả ảnh tự động (Image Captioning) bằng cách tinh chỉnh (fine-tuning) kiến trúc đa phương thức hiện đại **BLIP (Bootstrapping Language-Image Pre-training)**.

Thay vì sử dụng kiến trúc truyền thống CNN + LSTM, dự án tận dụng sức mạnh của **Vision Transformer (ViT)** kết hợp với **BERT-based Decoder** thông qua cơ chế **Cross-Attention**, giúp mô hình nắm bắt ngữ nghĩa hình ảnh và sinh mô tả tự nhiên, chính xác hơn.

---

## Cấu trúc thư mục

* `image-captioning.ipynb`: Notebook chính chứa toàn bộ pipeline từ preprocessing, training, evaluation đến inference.
* `README.md`: Tài liệu hướng dẫn sử dụng và mô tả dự án.

---

## Kỹ thuật nổi bật

* **Automatic Mixed Precision (AMP):** Sử dụng `autocast` và `GradScaler` để tối ưu VRAM và tăng tốc huấn luyện.
* **Early Stopping & Learning Rate Scheduler:** Ngăn overfitting dựa trên chỉ số CIDEr và ổn định quá trình học với warmup.
* **Đánh giá theo chuẩn MS COCO:** Sử dụng `pycocoevalcap` để tính BLEU, METEOR, ROUGE-L và CIDEr.
* **Tối ưu Inference:** Áp dụng **Beam Search (beam_size=5)** và **no_repeat_ngram_size=3** để giảm lặp từ và tăng độ tự nhiên của câu sinh ra.

---

## Hướng dẫn chạy trên Kaggle (Khuyến nghị)

### Bước 1: Tạo Notebook

1. Truy cập Kaggle → **Create → New Notebook**
2. Import file `image-captioning.ipynb`
3. Bật GPU (Tesla T4 hoặc P100)

---

### Bước 2: Thêm Dataset Flickr8k

1. Trong Notebook, vào mục **Input → Add Data**
2. Tìm từ khóa: `Flickr8k`
3. Chọn dataset và Add vào

---

### Bước 3: Cấu hình đường dẫn

Cập nhật đường dẫn trong notebook đúng với đường dẫn trên thiết bị:

```python
IMAGE_DIR = '/kaggle/input/flickr8k/Images'
CAPTION_FILE = '/kaggle/input/flickr8k/captions.txt'
```

---

### Bước 4: Training

* Nhấn **Run All**
* Model sẽ tự:

  * Train
  * Validate mỗi epoch
  * Lưu best model tại `/kaggle/working/best_model`

---

## Kết quả

| Metric | CNN+LSTM | BLIP (Proposed) | Improvement |
| ------ | -------- | --------------- | ----------- |
| BLEU-4 | 0.174    | **0.3479**      | +99.9%      |
| METEOR | 0.198    | **0.5765**      | +191.2%     |
| CIDEr  | 0.412    | **0.6119**      | +48.5%      |

Mô hình BLIP fine-tuned cho thấy khả năng vượt trội trong việc hiểu ngữ cảnh và sinh mô tả chính xác hơn so với các phương pháp truyền thống dựa trên RNN.

---

## Ghi chú

* Sử dụng dataset trực tiếp từ Kaggle để đảm bảo khả năng tái lập kết quả.

---

**Tác giả:** Ngô Ý Nhi
Trường Đại học Sư phạm TP.HCM (HCMUE)
