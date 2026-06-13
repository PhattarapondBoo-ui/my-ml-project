from deepface import DeepFace

# โครงสร้างโฟลเดอร์ฐานข้อมูล:
# database/
# ├── banyapon/photo1.jpg, photo2.jpg
# └── student_a/photo1.jpg
# ค้นหาว่าใบหน้าในรูปภาพคือใครในฐานข้อมูล
results = DeepFace.find(
 img_path="jisoo.jpg",
 db_path="database/",
 model_name="ArcFace",
 detector_backend="retinaface"
)


# ตรวจสอบว่าพบผลลัพธ์ที่ตรงกันหรือไม่
if len(results[0]) > 0:
 best_match = results[0].iloc[0]
 print(f"พบใบหน้าที่ตรงกัน: {best_match['identity']}")
 print(f"Distance: {best_match['distance']:.4f}")
else:
 print("ไม่พบใบหน้าที่ตรงกันในฐานข้อมูล")