import cv2
import numpy as np
from ultralytics import YOLO
import os
import time

# --- CẤU HÌNH ---
IMAGE_PATH = 'cut.jpg'
# Đường dẫn model biển số của bạn (Best.pt)
PATH_PLATE_MODEL = r'trainbienso/runs/detect/train/weights/best.pt' 

# --- HÀM XOAY ẢNH ---
def rotate_image(image, angle):
    # Xoay toàn bộ ảnh và mở rộng khung hình để không mất chi tiết
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY
    return cv2.warpAffine(image, M, (nW, nH), borderValue=(128, 128, 128))

# --- MAIN ---
if not os.path.exists(PATH_PLATE_MODEL): exit("Lỗi: Thiếu file best.pt")
print("-> Đang tải model biển số...")
plate_model = YOLO(PATH_PLATE_MODEL)

img = cv2.imread(IMAGE_PATH)
if img is None: exit("Lỗi đọc ảnh")

print("\n-> Bắt đầu quét đa góc trên ảnh gốc...")
start_time = time.time()

# Quét từ -45 đến 45 độ
angles_to_try = range(-45, 46, 5) 

best_conf = 0.0
best_angle = 0
best_plate_crop = None
debug_img_best_angle = None # Lưu lại ảnh toàn cảnh ở góc tốt nhất để xem

for angle in angles_to_try:
    # 1. Xoay ảnh gốc
    if angle == 0:
        current_img = img
    else:
        current_img = rotate_image(img, angle)
    
    # 2. Detect trực tiếp
    results = plate_model.predict(current_img, conf=0.1, verbose=False)
    
    # 3. Phân tích kết quả
    if len(results[0].boxes) > 0:
        # Lấy box có điểm cao nhất trong lần quét này
        box = max(results[0].boxes, key=lambda x: x.conf[0])
        conf = float(box.conf[0])
        
        # Nếu tìm thấy biển số xịn hơn kỷ lục cũ -> Cập nhật
        if conf > best_conf:
            best_conf = conf
            best_angle = angle
            
            # Cắt biển số ra ngay tại góc xoay này (Biển sẽ thẳng)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            best_plate_crop = current_img[y1:y2, x1:x2]
            
            # Lưu ảnh toàn cảnh để vẽ khung (phục vụ hiển thị)
            debug_img = current_img.copy()
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(debug_img, f"Conf: {conf:.2f}", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            debug_img_best_angle = debug_img
            
            print(f"   + Góc {angle} độ: Tốt hơn! (Conf: {conf:.2f})")

print(f"\n-> Hoàn thành sau {time.time() - start_time:.2f}s")

# --- KẾT QUẢ ---
if best_plate_crop is not None:
    print(f"==> KẾT QUẢ: Góc {best_angle} độ là đẹp nhất (Conf: {best_conf:.2f})")
    
    # Hiển thị
    cv2.imshow("1. Anh Goc O Goc Xoay Tot Nhat", debug_img_best_angle)
    cv2.imshow("2. BIEN SO CUOI CUNG (Thang)", best_plate_crop)
    
    # Lưu ảnh
    cv2.imwrite("ket_qua_plate_thang.jpg", best_plate_crop)
else:
    print("!!! Không tìm thấy biển số nào dù đã xoay đủ vòng.")

cv2.waitKey(0)
cv2.destroyAllWindows()