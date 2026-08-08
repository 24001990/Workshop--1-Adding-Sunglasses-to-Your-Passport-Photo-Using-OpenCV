## Sturdy-Octo-Disco-Adding-Sunglasses-for-a-Cool-New-Look
Sturdy Octo Disco is a fun project that adds sunglasses to photos using image processing.

Welcome to Sturdy Octo Disco, a fun and creative project designed to overlay sunglasses on individual passport photos! This repository demonstrates how to use image processing techniques to create a playful transformation, making ordinary photos look extraordinary. Whether you're a beginner exploring computer vision or just looking for a quirky project to try, this is for you!

## Features:

 Detects the face in an image.

 Places a stylish sunglass overlay perfectly on the face.

 Works seamlessly with individual passport-size photos.

 Customizable for different sunglasses styles or photo types.

## Technologies Used:

Python

OpenCV for image processing

Numpy for array manipulations

## How to Use:

Clone this repository.

Add your passport-sized photo to the images folder.

Run the script to see your "cool" transformation!

## Program:
```
Name: Dodla Susmitha
Reg no: 212224110016
```

```
# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Load the Face Image
faceimage=cv2.imread("img1.png")
plt.imshow(faceimage[:,:,::-1]);plt.title("face")
```

<img width="311" height="433" alt="108448be-4125-4341-a6e5-6e933d33874b" src="https://github.com/user-attachments/assets/06632b7e-7d95-44d4-a613-d871cd2904fc" />

```
faceimage.shape
```

(1200, 800, 3)

```
#resized_faceImage.shape
faceimage.shape
```

(1200, 800, 3)

```
# Load the Sunglass image with Alpha channel
# (http://pluspng.com/sunglass-png-1104.html)
glasspng=cv2.imread('img2.png',-1)
plt.imshow(glasspng[:,:,::-1]);plt.title("GLASSPNG")
```

<img width="552" height="297" alt="d3e98299-b60e-4e2b-aa8f-f688823aafcb" src="https://github.com/user-attachments/assets/96e23d1c-7855-4439-897d-877db97e84f3" />

```
# Resize the image to fit over the eye region
glasspng=cv2.resize(glasspng,(170,80))
print("image Dimension={}".format(glasspng.shape))
```

image Dimension=(80, 170, 4)

```
import cv2
import matplotlib.pyplot as plt

# Load sunglasses (only BGR since no alpha channel exists in your file)
glasspng = cv2.imread("img2.png")

# Split BGR channels
b, g, r = cv2.split(glasspng)
glass_bgr = cv2.merge((b, g, r))

# Convert to grayscale to prepare alpha mask
gray = cv2.cvtColor(glasspng, cv2.COLOR_BGR2GRAY)

# Threshold to create alpha mask (tune threshold=240 depending on bg color)
_, glass_alpha = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

print("BGR shape:", glass_bgr.shape)
print("Alpha shape:", glass_alpha.shape)

# Show sunglasses BGR
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(glass_bgr, cv2.COLOR_BGR2RGB))
plt.title("Sunglass BGR")
plt.axis("off")

# Show generated alpha mask
plt.subplot(1,2,2)
plt.imshow(glass_alpha, cmap="gray")
plt.title("Generated Alpha Mask")
plt.axis("off")

plt.show()
```

BGR shape: (275, 584, 3)
Alpha shape: (275, 584)


<img width="515" height="146" alt="f9ad30b6-6f45-4077-a2c7-294c96417015" src="https://github.com/user-attachments/assets/bf1287fe-dc4f-4e7d-b55e-28a3152d08e4" />

```
import cv2
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------------
# 1. Load images
# -----------------------------------------
faceimage = cv2.imread("img1.png")
glass = cv2.imread("img2.png", cv2.IMREAD_UNCHANGED)

if faceimage is None:
    raise FileNotFoundError("img1.png not found")

if glass is None:
    raise FileNotFoundError("img2.png not found")


# -----------------------------------------
# 2. Load Haar Cascade classifiers
# -----------------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


# -----------------------------------------
# 3. Detect face
# -----------------------------------------
gray = cv2.cvtColor(faceimage, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(80, 80)
)

if len(faces) == 0:
    raise Exception("Face not detected")

# Select the largest face
x, y, w, h = max(faces, key=lambda r: r[2] * r[3])


# -----------------------------------------
# 4. Detect eyes inside face
# -----------------------------------------
face_gray = gray[y:y+h, x:x+w]

eyes = eye_cascade.detectMultiScale(
    face_gray,
    scaleFactor=1.1,
    minNeighbors=8,
    minSize=(20, 20)
)

if len(eyes) < 2:
    raise Exception("Could not detect both eyes")


# -----------------------------------------
# 5. Select two eyes
# -----------------------------------------
# Convert eye coordinates to original image coordinates
eye_centers = []

for (ex, ey, ew, eh) in eyes:
    center_x = x + ex + ew // 2
    center_y = y + ey + eh // 2

    eye_centers.append((center_x, center_y, ew, eh))


# Sort eyes from left to right
eye_centers = sorted(eye_centers, key=lambda p: p[0])

# Take the two most suitable eyes
left_eye = eye_centers[0]
right_eye = eye_centers[1]


# -----------------------------------------
# 6. Calculate eye distance
# -----------------------------------------
left_x, left_y = left_eye[0], left_eye[1]
right_x, right_y = right_eye[0], right_eye[1]

eye_distance = right_x - left_x

# Center between the two eyes
center_x = (left_x + right_x) // 2
center_y = (left_y + right_y) // 2


# -----------------------------------------
# 7. Calculate spectacles size
# -----------------------------------------
# Spectacles should be wider than the eye distance
glass_width = int(eye_distance * 2.6)

# Keep original spectacles aspect ratio
gh, gw = glass.shape[:2]

glass_height = int(glass_width * gh / gw)

# Resize spectacles
glass = cv2.resize(
    glass,
    (glass_width, glass_height),
    interpolation=cv2.INTER_AREA
)


# -----------------------------------------
# 8. Calculate spectacles position
# -----------------------------------------
# Move spectacles slightly upward so lenses
# are centered properly over the eyes
top_x = int(center_x - glass_width / 2)

top_y = int(center_y - glass_height * 0.42)


# -----------------------------------------
# 9. Make sure spectacles stay inside image
# -----------------------------------------
img_h, img_w = faceimage.shape[:2]

top_x = max(0, min(top_x, img_w - glass_width))
top_y = max(0, min(top_y, img_h - glass_height))


# -----------------------------------------
# 10. Overlay spectacles
# -----------------------------------------

# If PNG has transparency
if glass.shape[2] == 4:

    glass_rgb = glass[:, :, :3]
    alpha = glass[:, :, 3] / 255.0

    for c in range(3):
        faceimage[
            top_y:top_y+glass_height,
            top_x:top_x+glass_width,
            c
        ] = (
            alpha * glass_rgb[:, :, c]
            +
            (1 - alpha) *
            faceimage[
                top_y:top_y+glass_height,
                top_x:top_x+glass_width,
                c
            ]
        ).astype(np.uint8)

else:

    # If img2.png does NOT have transparency,
    # remove approximately white background
    glass_rgb = glass

    hsv = cv2.cvtColor(glass_rgb, cv2.COLOR_BGR2HSV)

    # Create mask for non-white pixels
    mask = np.any(glass_rgb < 240, axis=2).astype(np.uint8) * 255

    # Smooth mask
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    roi = faceimage[
        top_y:top_y+glass_height,
        top_x:top_x+glass_width
    ]

    mask_float = mask.astype(float) / 255.0

    for c in range(3):
        roi[:, :, c] = (
            mask_float * glass_rgb[:, :, c]
            +
            (1 - mask_float) * roi[:, :, c]
        ).astype(np.uint8)

    faceimage[
        top_y:top_y+glass_height,
        top_x:top_x+glass_width
    ] = roi


# -----------------------------------------
# 11. Display result
# -----------------------------------------
plt.figure(figsize=(6, 8))

plt.imshow(cv2.cvtColor(faceimage, cv2.COLOR_BGR2RGB))

plt.axis("off")
plt.show()
```

<img width="430" height="636" alt="3f9d4d48-b7b5-4b32-b75d-47102c19d9d0" src="https://github.com/user-attachments/assets/0b189562-db5c-4b75-b988-61f3f2dd52e5" />

```
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------------- Load images ----------------

faceimage = cv2.imread("img1.png")
glasspng = cv2.imread("img2.png", cv2.IMREAD_UNCHANGED)

if faceimage is None:
    raise FileNotFoundError("Could not load Photo.png")

if glasspng is None:
    raise FileNotFoundError("Could not load sun.png")


# ---------------- Process sunglasses ----------------

if len(glasspng.shape) == 3 and glasspng.shape[2] == 4:
    # Has alpha channel
    b, g, r, a = cv2.split(glasspng)

    glassbgr = cv2.merge((b, g, r))
    glassmask1 = a

else:
    # No alpha channel
    glassbgr = glasspng.copy()

    gray = cv2.cvtColor(
        glassbgr,
        cv2.COLOR_BGR2GRAY
    )

    _, glassmask1 = cv2.threshold(
        gray,
        240,
        255,
        cv2.THRESH_BINARY_INV
    )


# =========================================================
# Eye region coordinates
# =========================================================
# For your Photo.png
# Change these slightly if required.

x1, x2 = 300, 520
y1, y2 = 280, 370


# ---------------- Resize glasses ----------------

glassbgr = cv2.resize(
    glassbgr,
    (x2 - x1, y2 - y1),
    interpolation=cv2.INTER_AREA
)

glassmask1 = cv2.resize(
    glassmask1,
    (x2 - x1, y2 - y1),
    interpolation=cv2.INTER_AREA
)


# ---------------- Make 3-channel mask ----------------

glassmask = cv2.merge(
    (glassmask1, glassmask1, glassmask1)
)

glassmask = glassmask.astype(float) / 255.0


# ---------------- Extract Eye ROI ----------------

eyeroi = faceimage[
    y1:y2,
    x1:x2
].astype(float)


# ---------------- Masked regions ----------------

maskedeye = (
    eyeroi * (1 - glassmask)
).astype(np.uint8)

maskedglass = (
    glassbgr * glassmask
).astype(np.uint8)


# ---------------- Final augmented region ----------------

eyeroifinal = cv2.add(
    maskedeye,
    maskedglass
)


# ---------------- Put it back into face ----------------

face_with_glasses = faceimage.copy()

face_with_glasses[
    y1:y2,
    x1:x2
] = eyeroifinal


# =========================================================
# Show results
# =========================================================

plt.figure(figsize=(15, 5))


# 1. Original eye region
plt.subplot(141)

plt.imshow(
    cv2.cvtColor(
        eyeroi.astype(np.uint8),
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Original Eye ROI")
plt.axis("off")


# 2. Masked eye
plt.subplot(142)

plt.imshow(
    cv2.cvtColor(
        maskedeye,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Masked Eye Region")
plt.axis("off")


# 3. Masked sunglasses
plt.subplot(143)

plt.imshow(
    cv2.cvtColor(
        maskedglass,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Masked Sunglass Region")
plt.axis("off")


# 4. Final result
plt.subplot(144)

plt.imshow(
    cv2.cvtColor(
        face_with_glasses,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Augmented Eye + Sunglass")
plt.axis("off")


plt.tight_layout()
plt.show()
```

<img width="1462" height="492" alt="e5eb39d2-82fb-44b1-99cb-733ebb4d0311" src="https://github.com/user-attachments/assets/edfcfab2-3af2-44e2-a201-ee2226da5efa" />

```
import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# 1. Load face image
# =========================================================

face = cv2.imread("img1.png")

if face is None:
    raise FileNotFoundError("Could not load img1.png")


# =========================================================
# 2. Load sunglasses image
# =========================================================

glass = cv2.imread(
    "img2.png",
    cv2.IMREAD_UNCHANGED
)

if glass is None:
    raise FileNotFoundError("Could not load img2.png")


# =========================================================
# 3. Detect face
# =========================================================

gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(80, 80)
)

if len(faces) == 0:
    raise Exception("Face not detected")


# Select largest face
fx, fy, fw, fh = max(
    faces,
    key=lambda r: r[2] * r[3]
)


# =========================================================
# 4. Detect eyes inside face
# =========================================================

face_gray = gray[
    fy:fy + int(fh * 0.65),
    fx:fx + fw
]

eyes = eye_cascade.detectMultiScale(
    face_gray,
    scaleFactor=1.1,
    minNeighbors=8,
    minSize=(20, 20)
)

if len(eyes) < 2:
    raise Exception(
        "Could not detect both eyes"
    )


# =========================================================
# 5. Get eye centers
# =========================================================

eye_centers = []

for (ex, ey, ew, eh) in eyes:

    center_x = fx + ex + ew // 2
    center_y = fy + ey + eh // 2

    eye_centers.append(
        (center_x, center_y, ew, eh)
    )


# Sort eyes from left to right
eye_centers.sort(key=lambda e: e[0])

left_eye = eye_centers[0]
right_eye = eye_centers[-1]


# =========================================================
# 6. Calculate distance between eyes
# =========================================================

left_x = left_eye[0]
left_y = left_eye[1]

right_x = right_eye[0]
right_y = right_eye[1]

eye_distance = right_x - left_x


# Center between eyes
center_x = (left_x + right_x) // 2
center_y = (left_y + right_y) // 2


# =========================================================
# 7. Calculate sunglasses size
# =========================================================

# Width of sunglasses relative to eye distance
glass_width = int(eye_distance * 2.4)

# Keep original aspect ratio
gh, gw = glass.shape[:2]

glass_height = int(
    glass_width * gh / gw
)


# Resize sunglasses
glass_resized = cv2.resize(
    glass,
    (glass_width, glass_height),
    interpolation=cv2.INTER_AREA
)


# =========================================================
# 8. Calculate sunglasses position
# =========================================================

# Center horizontally over eyes
x = int(
    center_x - glass_width / 2
)

# Position vertically over eyes
y = int(
    center_y - glass_height * 0.45
)


# =========================================================
# 9. Make sure sunglasses stay inside image
# =========================================================

img_h, img_w = face.shape[:2]

x = max(0, x)
y = max(0, y)

if x + glass_width > img_w:
    glass_width = img_w - x

if y + glass_height > img_h:
    glass_height = img_h - y

glass_resized = cv2.resize(
    glass_resized,
    (glass_width, glass_height),
    interpolation=cv2.INTER_AREA
)


# =========================================================
# 10. Make a copy for overlay
# =========================================================

face_with_glasses = face.copy()


# =========================================================
# 11. Overlay sunglasses
# =========================================================

if len(glass_resized.shape) == 3 and glass_resized.shape[2] == 4:

    # -----------------------------------------
    # Sunglasses have transparency
    # -----------------------------------------

    alpha_s = (
        glass_resized[:, :, 3] / 255.0
    )

    alpha_f = 1.0 - alpha_s

    roi = face_with_glasses[
        y:y + glass_height,
        x:x + glass_width
    ]

    for c in range(3):

        roi[:, :, c] = (
            alpha_s * glass_resized[:, :, c]
            +
            alpha_f * roi[:, :, c]
        )

    face_with_glasses[
        y:y + glass_height,
        x:x + glass_width
    ] = roi.astype(np.uint8)


else:

    # -----------------------------------------
    # No alpha channel
    # Remove white background
    # -----------------------------------------

    glass_bgr = glass_resized

    glass_gray = cv2.cvtColor(
        glass_bgr,
        cv2.COLOR_BGR2GRAY
    )

    # White pixels become transparent
    mask = cv2.threshold(
        glass_gray,
        235,
        255,
        cv2.THRESH_BINARY_INV
    )[1]

    mask = cv2.merge(
        (mask, mask, mask)
    )

    mask = mask.astype(float) / 255.0

    roi = face_with_glasses[
        y:y + glass_height,
        x:x + glass_width
    ].astype(float)

    glass_float = glass_bgr.astype(float)

    result = (
        roi * (1 - mask)
        +
        glass_float * mask
    )

    face_with_glasses[
        y:y + glass_height,
        x:x + glass_width
    ] = result.astype(np.uint8)


# =========================================================
# 12. Display result
# =========================================================

plt.figure(figsize=(10, 5))


# Original
plt.subplot(1, 2, 1)

plt.imshow(
    cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Original Image")
plt.axis("off")


# Sunglasses
plt.subplot(1, 2, 2)

plt.imshow(
    cv2.cvtColor(
        face_with_glasses,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("With Sunglasses")
plt.axis("off")


plt.tight_layout()
plt.show()
```

<img width="764" height="490" alt="157e9b19-cdbb-479f-94e9-83ac7a5b1323" src="https://github.com/user-attachments/assets/5632ded4-96d2-4ef9-bbe9-0e5d20b71d7e" />

## Applications:
Learning basic image processing techniques.
Adding flair to your photos for fun.
Practicing computer vision workflows.
Feel free to fork, contribute, or customize this project for your creative needs!
