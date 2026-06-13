from deepface import DeepFace
import cv2
import matplotlib.pyplot as plt

# โหลดภาพต้นฉบับ
img_path = "jennieface.jpg"

# ตรวจจับและดึงใบหน้าออกมา (ส่งคืนเป็น list ของ dict)
faces = DeepFace.extract_faces(
img_path=img_path,
detector_backend="retinaface", # เลือกโมเดลตรวจจับ
enforce_detection=False
)

print(f"พบใบหนา้ท้งัหมด: {len(faces)} ใบหน้า")

# วนลูปเพื่อแสดงผลแต่ละใบหน้าที่ตรวจจับได้
for i, face in enumerate(faces):
 face_img = face["face"] # คืนค่าเป็น numpy array ของใบหน้า
 confidence = face["confidence"]
 print(f"ใบหน้า {i+1}: confidence = {confidence:.2f}")
 plt.imshow(face_img)
 plt.title(f"Face {i+1}")
 plt.show()