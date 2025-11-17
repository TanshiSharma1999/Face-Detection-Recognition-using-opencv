import cv2, os

# Use built-in cascade path
haar_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

datasets = os.path.join(os.getcwd(), 'datasets')
sub_data = 'Tester2'
path = os.path.join(datasets, sub_data)

if not os.path.isdir(path):
    os.makedirs(path)

(width, height) = (130, 100)
face_cascade = cv2.CascadeClassifier(haar_file)
webcam = cv2.VideoCapture(0)

count = 1
while count <= 30:
    ret, im = webcam.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 4)

    for (x, y, w, h) in faces:
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (width, height))
        cv2.imwrite(f'{path}/{count}.png', face_resize)
        count += 1
        print(f"Image {count-1} saved")

    cv2.imshow('OpenCV', im)
    key = cv2.waitKey(10)
    if key == 27:  # ESC to exit
        break

webcam.release()
cv2.destroyAllWindows()
