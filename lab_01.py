from deepface import DeepFace

# วิเคราะห์ใบหน้าในภาพ (ส่งคืนเป็น list ของ dict)
result = DeepFace.analyze(
 img_path="jennieface.jpg",
 actions=["age", "gender", "emotion", "race"],
 detector_backend="retinaface",
 enforce_detection=False
)

# วนลูปแสดงผลลัพธ์ของแต่ละใบหน้าที่ตรวจพบ
for face in result:
 print(f"อายุโดยประมาณ: {face['age']} ปี")
 print(f"เพศ: {face['dominant_gender']}")
 print(f"อารมณ์เด่น: {face['dominant_emotion']}")
 print(f"เชื้อชาติเด่น: {face['dominant_race']}")
 print(f"ตำแหน่งใบหน้า: {face['region']}")
