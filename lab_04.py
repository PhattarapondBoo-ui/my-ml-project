import cv2

from deepface import DeepFace

# เปิดกล้อง Webcam และตั้งค่าตัวนับเฟรม

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ไม่สามารถเปิดกล้องได้")

    exit()

frame_count = 0

results = []  # เก็บผลลัพธ์ล่าสุดไว้ใช้วาดข้ามเฟรม

while True:

    # อ่านเฟรมจากกล้อง

    ret, frame = cap.read()

    if not ret:

        print("ไม่สามารถอ่านเฟรมจากกล้องได้")

        break

    frame_count += 1

    

    # --- ส่วนของการวิเคราะห์ ---

    # วิเคราะห์ทุกๆ 10 เฟรม (เพื่อลดภาระการทำงานของ CPU/GPU)

    if frame_count % 10 == 0:

        try:

            # เรียกใช้ฟังก์ชันวิเคราะห์คุณลักษณะใบหน้า

            # ใช้ silent=True เพื่อไม่ให้ DeepFace พิมพ์ log ที่ไม่จำเป็นออกมา

            # ผลลัพธ์จะถูกเก็บไว้ในตัวแปร results

            results = DeepFace.analyze(

                img_path=frame,

                actions=["emotion", "age", "gender"],

                detector_backend="yunet",  # โมเดลตรวจจับที่เน้นความเร็ว

                enforce_detection=False,   # ไม่บังคับว่าต้องเจอใบหน้าเสมอไป

                silent=True

            )

        except Exception:

            # หากไม่เจอใบหน้าหรือเกิดข้อผิดพลาด ให้เคลียร์ผลลัพธ์เก่า

            results = []

 

    # --- ส่วนของการแสดงผล ---

    # วาดผลลัพธ์ล่าสุด (results) ลงบนเฟรมปัจจุบันเสมอ

    # ทำให้ถึงแม้จะไม่ได้วิเคราะห์เฟรมนี้ แต่กรอบและข้อมูลยังคงแสดงอยู่

    if results:

        for face in results:

            r = face["region"]

            x, y, w, h = r["x"], r["y"], r["w"], r["h"]

            # วาดกรอบสี่เหลี่ยมสีเขียวรอบใบหน้า

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # ดึงข้อมูลอารมณ์เด่น, อายุ, และเพศ

            emotion = face["dominant_emotion"]

            age = face["age"]

            gender = face["dominant_gender"].title() # ทำให้เป็นตัวพิมพ์ใหญ่ตัวแรก

            label = f"{gender}, {age}y, {emotion.title()}"

            # วาดแถบพื้นหลังทึบสีเขียวสำหรับเขียนข้อความ

            cv2.rectangle(frame, (x, y - 30), (x + w, y), (0, 255, 0), cv2.FILLED)

            # ใส่ข้อความแสดงผลลัพธ์ลงบนเฟรม

            cv2.putText(frame, label, (x + 5, y - 8),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # แสดงผลเฟรมวิดีโอที่ได้

    cv2.imshow("Face Analysis", frame)

    # กด 'q' เพื่อออกจากโปรแกรม

    if cv2.waitKey(1) & 0xFF == ord('q'):

        break

# คืนทรัพยากรและปิดหน้าต่างทั้งหมดหลังจากออกจากลูป

cap.release()

cv2.destroyAllWindows()
