from ultralytics import YOLO
import torch

# Dòng này BẮT BUỘC phải có trên Windows để tránh lỗi đa luồng (multiprocessing)
if __name__ == '__main__':
    
    # 1. Load model pre-trained (bản nano nhẹ nhất)
    model = YOLO('yolov8n.pt') 

    # 2. Kiểm tra và sử dụng GPU nếu có (card rời)
    if torch.cuda.is_available():
        device = 0  # Sử dụng GPU đầu tiên (card rời)
        print("Sử dụng GPU (card rời) để huấn luyện.")
    else:
        device = 'cpu'  # Nếu không có GPU, sử dụng CPU
        print("Không tìm thấy GPU, sử dụng CPU để huấn luyện.")

    # 3. Chạy lệnh Train
    # Vì file py và yaml nằm cùng chỗ, bạn chỉ cần gõ tên file 'data.yaml'
    results = model.train(
        data='data.yaml',   # Đường dẫn tương đối
        epochs=50,          # Số lượt học
        imgsz=640,          # Kích thước ảnh
        batch=16,           # Số ảnh học 1 lần (nếu lỗi tràn RAM thì giảm xuống 8 hoặc 4)
        device=device       # Sử dụng thiết bị đã chọn
    )