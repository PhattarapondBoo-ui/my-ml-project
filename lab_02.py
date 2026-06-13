from deepface import DeepFace

# เปรียบเทียบภาพ 2 ภาพว่าเป็นคนเดียวกันหรือไม่
result = DeepFace.verify(
 img1_path="jennieface.jpg",
 img2_path="lisa.jpg",
 model_name="ArcFace", # โมเดลความแม่นยำสูง
 detector_backend="retinaface",
 distance_metric="cosine"
)

if result["verified"]:
 print("ผลลัพธ์: เป็นคนเดียวกัน!")
else:
 print("ผลลัพธ์: ไม่ใช่คนเดียวกัน")
 print(f"Distance: {result['distance']:.4f}")
 print(f"Threshold: {result['threshold']:.4f}")
