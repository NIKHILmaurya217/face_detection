import cv2
import os

cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_eye.xml')
face_cap = cv2.CascadeClassifier(cascade_path)

video_cap = cv2.VideoCapture(0)
while True:
    ret , video_data = video_cap.read()
    mirror_frame = cv2.flip(video_data, 1)
    col = cv2.cvtColor(mirror_frame, cv2.COLOR_BGR2GRAY)
    faces = face_cap.detectMultiScale(
        col ,
        scaleFactor=1.1,
        minNeighbors=5 ,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    for (x, y, w, h) in faces:
        cv2.rectangle(mirror_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.imshow("video_live", mirror_frame)
    if cv2.waitKey(10) == ord('q'):
        break

video_cap.release()
# print(cascade_path)
# video_cap = cv2.VideoCapture(0)
# while True:
#     ret , video_data = video_cap.read()
#     col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)
#     faces = face_cap.detectMultiScale(
#         col ,
#         scaleFactor=1.1,
#         minNeighbors=5 ,
#         minSize=(30, 30),
#         flags=cv2.CASCADE_SCALE_IMAGE
#     )
#     for (x, y, w, h) in faces:
#         cv2.rectangle(video_data, (x, y), (x+w, y+h), (0, 255, 0), 2)
#     cv2.imshow("video_live", video_data)
#     if cv2.waitKey(10) == ord('q'):
#         break

# video_cap.release()