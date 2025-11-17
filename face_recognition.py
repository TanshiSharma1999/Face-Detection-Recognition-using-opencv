import cv2
import numpy
import os

# Use OpenCV's built-in Haar Cascade path (this fixes the file not found error)
haar_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

datasets = 'datasets'  # Folder where all face datasets are stored
(width, height) = (130, 100)  # Resize dimensions for training images

# -----------------------------
# Part 1: Prepare Training Data
# -----------------------------
print('Recognizing Face — Please ensure sufficient lighting...')

(images, labels, names, id) = ([], [], {}, 0)

# Walk through all dataset folders and load images
for (subdirs, dirs, files) in os.walk(datasets):
    for subdir in dirs:
        names[id] = subdir  # Map numeric label to person's name
        subjectpath = os.path.join(datasets, subdir)
        for filename in os.listdir(subjectpath):
            path = os.path.join(subjectpath, filename)
            label = id
            # Read the image in grayscale
            images.append(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
            labels.append(int(label))
        id += 1

# Convert to NumPy arrays
(images, labels) = [numpy.array(lis) for lis in [images, labels]]

# Create and train the LBPH Face Recognizer
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images, labels)

# -----------------------------
# Part 2: Real-time Recognition
# -----------------------------
face_cascade = cv2.CascadeClassifier(haar_file)
webcam = cv2.VideoCapture(0)

if not webcam.isOpened():
    print("Error: Could not access the webcam.")
    exit()

while True:
    ret, im = webcam.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 2)
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (width, height))

        # Predict the identity of the face
        prediction = model.predict(face_resize)
        label_text = "Not recognized"

        # Lower confidence value means better match
        if prediction[1] < 500:
            name = names[prediction[0]]
            confidence = int(100 * (1 - prediction[1] / 500))
            label_text = f"{name} ({confidence}%)"

        cv2.putText(im, label_text, (x - 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show the camera feed with recognition results
    cv2.imshow('Face Recognition', im)

    key = cv2.waitKey(10)
    if key == 27:  # ESC key to exit
        break

webcam.release()
cv2.destroyAllWindows()
