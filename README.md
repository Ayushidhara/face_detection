# AI Face Detection and Recognition System

CodSoft Artificial Intelligence Internship - Task 5

This application uses OpenCV Haar Cascade for face detection and OpenCV LBPH for local, consent-based face recognition. It runs on Windows, macOS, and Linux with a Streamlit interface.

## Features

- Upload JPG, JPEG, or PNG images
- Detect multiple faces and draw bounding boxes
- Show the number of detected faces
- Register consenting individuals with multiple reference images
- Train and load an LBPH recognition model locally
- Label matched individuals and identify unregistered faces as Unknown
- Process multiple images in one session
- Delete an identity or all registered face data
- Provide clear privacy guidance and adjustable recognition strictness

## Project Structure

```text
Task5_Face_Detection_Recognition/
├── app.py
├── face_detection.py
├── face_recognition.py
├── requirements.txt
├── README.md
├── tests/
│   └── test_face_modules.py
├── dataset/
│   └── registered_faces/
├── models/
├── output/
└── screenshots/
```

## Windows Installation

### 1. Install Python

Install Python 3.10 or 3.11 from https://www.python.org/downloads/windows/ and enable **Add python.exe to PATH**.

Open Command Prompt and verify:

```bat
python --version
python -m pip --version
```

### 2. Create and enter the project

```bat
cd "%USERPROFILE%\Desktop\Face Detection and Recognition"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. VS Code setup

1. Open VS Code.
2. Choose **File > Open Folder** and select this project folder.
3. Open **Terminal > New Terminal**.
4. Activate the environment:

   ```bat
   .venv\Scripts\activate
   ```

5. Select **Python: Select Interpreter** and choose `.venv\Scripts\python.exe`.
6. Install the VS Code Python extension if prompted.

## Run the Application

```bat
streamlit run app.py
```

The application opens at `http://localhost:8501`.

Stop the server with `Ctrl+C`.

## Register and Recognize Faces

1. Open the **Register a Person** tab.
2. Enter a name.
3. Confirm the consent checkbox.
4. Upload clear front-facing JPG/JPEG/PNG reference images.
5. Select **Save and Train**.
6. Open **Process Images**.
7. Upload one or more test images.
8. Select **Detect Faces** or **Recognize Faces**.

Good reference images are evenly lit, front-facing, uncropped, and from a consenting person. LBPH works better with three or more clear samples per person.

## Algorithm Explanation

### Haar Cascade Face Detection

A Haar Cascade is a trained classifier that scans an image at different positions and scales. It applies Haar-like features to detect patterns such as edges and changes in light intensity. Cascade stages quickly reject regions that are unlikely to contain a face, while potentially useful regions pass to later stages.

In this project:

1. RGB images are converted to grayscale.
2. Histogram equalization improves contrast.
3. `detectMultiScale` searches the image at multiple scales.
4. The function returns `(x, y, width, height)` rectangles.
5. OpenCV draws those rectangles on the original RGB image.

Detection finds face locations. It does not determine who the person is.

### LBPH Face Recognition

LBPH means Local Binary Patterns Histograms. It:

1. Converts a detected face to grayscale.
2. Resizes and equalizes it.
3. Divides it into local regions.
4. Encodes texture patterns in each region.
5. Creates a histogram for comparison.
6. Predicts the closest stored identity.

LBPH returns a distance. A smaller distance is a closer match. The configured threshold determines whether a prediction is accepted or labelled Unknown. The default is 85; stricter values are lower and more permissive values are higher.

LBPH recognition is suitable for a local educational project but is less robust than modern deep-learning embeddings for pose changes, poor light, or small training sets.

### Detection vs. Recognition

| Face detection | Face recognition |
|---|---|
| Answers “Where is a face?” | Answers “Whose face is this?” |
| Uses Haar Cascade | Uses LBPH |
| Runs without registration | Requires registered training samples |
| No identity is assigned | A name or Unknown is assigned |

## Privacy and Security

- Register only images for which there is informed consent.
- Reference face images are stored locally in `dataset/registered_faces`.
- There is no external face-recognition API or cloud upload.
- Delete an identity from the sidebar or delete all data with **Delete all data**.
- Recognition may be incorrect and must not be used as proof of identity.
- Do not use this project for unauthorized surveillance or discrimination.

## Testing

Run unit tests:

```bat
python -m unittest discover -s tests -v
```

Test cases should include:

| Test | Expected result |
|---|---|
| Valid JPG with one face | One bounding box and face count |
| Valid PNG with multiple faces | Multiple boxes and correct count |
| Image with no person | Zero faces and warning |
| Registered identity | Name and LBPH distance displayed |
| Unregistered identity | Unknown label |
| Invalid file | Clear error and no crash |
| Multiple uploads | Every image processed separately |
| Registration without consent | Error shown |
| Delete identity | Identity and model retrained |

## Sample Demonstration

1. Upload a JPG containing two faces.
2. Select **Detect Faces**.
3. Show detected count and green or blue boxes.
4. Register a person with at least three front-facing images.
5. Upload a test image of that person.
6. Select **Recognize Faces**.
7. Show the registered name and LBPH distance.
8. Upload an unregistered person's image and demonstrate Unknown.
9. Demonstrate deletion of a registered identity.

Save polished screenshots under `screenshots/` and processed demonstrations under `output/`.

## Project Demonstration Video Script

0:00-0:20 - Introduce the objective and technology stack.

0:20-0:45 - Explain Haar Cascade face detection and LBPH recognition.

0:45-1:10 - Show consent and face registration.

1:10-1:35 - Upload a test image and detect multiple faces.

1:35-2:00 - Recognize a registered person and explain LBPH distance.

2:00-2:20 - Demonstrate Unknown for an unregistered face.

2:20-2:35 - Demonstrate clear, reset, and delete-data features.

2:35-3:00 - Discuss limitations, privacy, testing, and future work.

## Possible Viva and Interview Questions

**1. What is the difference between detection and recognition?**

Detection locates faces; recognition compares a detected face with stored identities.

**2. How does Haar Cascade work?**

It uses trained Haar-like features and a cascade of classifiers. Every stage rejects obvious non-face regions and passes likely faces to later, more detailed stages.

**3. Why convert an image to grayscale?**

Many vision operations need intensity rather than color. Grayscale reduces computation and allows Haar Cascade to detect structural patterns consistently.

**4. What is LBPH?**

LBPH describes the local binary texture pattern of an image and summarizes it using histograms for identity comparison.

**5. What does LBPH distance mean?**

It is a similarity score calculated for the closest stored face model. Lower means more similar. It is not a probability.

**6. How is an Unknown face identified?**

The name is replaced with Unknown when no model label exists or the predicted distance exceeds the threshold.

**7. Why use multiple registration images?**

They improve sample diversity and reduce false predictions caused by pose, expression, or lighting changes.

**8. Is this application highly accurate?**

No. It is an educational implementation using classical computer vision. Accuracy depends on data quality and environmental conditions.

**9. What external database is used?**

None. This project uses only locally stored reference images and models.

**10. How can accuracy be improved?**

Collect more consented samples, improve lighting, align faces, tune thresholds, and use multiple face angles. A modern embedding model could improve robustness.

**11. How are invalid images handled?**

Pillow validates image loading, and application exceptions show clear errors instead of crashing.

**12. How are no-face images handled?**

The detector returns an empty list and the interface displays a warning.

**13. What does `detectMultiScale` do?**

It searches the grayscale image at multiple scales and positions, filtering detections using scale, neighbor, and minimum-size parameters.

**14. Why is personal-face recognition sensitive?**

It involves biometric data. Consent, local storage, transparency, security, deletion, and fair use are required.

**15. What is a false positive?**

A face is incorrectly matched to a registered identity.

**16. What is a false negative?**

A registered face is incorrectly identified as Unknown.

**17. How can users reset results?**

Use **Clear Results** to close the current file selection state and return to a fresh upload.

**18. Is the recognition model stored permanently?**

Yes, locally in `models/lbph_face_model.yml` together with `models/lbph_labels.json`, until it is deleted or retrained.

**19. What happens if the training folder is empty?**

The model files are removed and recognition remains disabled or identifies faces as Unknown.

**20. Which library provides LBPH?**

OpenCV Contrib provides `cv2.face.LBPHFaceRecognizer_create`.

## GitHub Upload

Initialize and upload from the project directory:

```bat
git init
git add .
git commit -m "Add CodSoft face detection and recognition project"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

Before committing, confirm that no personal face images or private data have been added. It is recommended to keep `dataset/registered_faces/` and `models/` out of Git. Add them with a `.gitignore` if the repository should be portable without personal samples.
