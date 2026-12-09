# WORKSHOP - 5: License Plate Detection using OpenCV and Haar Cascade Classifier
## NAME : JANANI D
## REG NO : 212225040142

# AIM : 
To detect license plate using opencv and harr cascade classifier

 ## Procedure:
 
1. Install the required Python libraries, such as OpenCV and NumPy, using the pip command.

2. Import the necessary libraries, including `cv2` for image processing and `matplotlib.pyplot` for displaying images.

3. Load the input image containing a vehicle using OpenCV's `imread()` function.

4. Convert the original colour image into a grayscale image using the `cvtColor()` function to simplify image processing.

5. Load the pre-trained Haar Cascade classifier using OpenCV's `CascadeClassifier()` function.

6. Apply the `detectMultiScale()` function to the grayscale image to identify possible license plate regions.

7. Specify suitable parameters such as scale factor, minimum neighbours and minimum size to improve detection accuracy.

8. Identify the coordinates of the detected license plate regions and calculate their width and height.

9. Draw rectangular bounding boxes around the detected license plates using the `rectangle()` function.

10. Display the final output image containing the detected license plate regions using `imshow()` or Matplotlib.

11. Save the processed image using OpenCV's `imwrite()` function for future reference.

12. Verify the output by testing the program with different vehicle images and observing the detection results.



# PROGRAM:
```
import cv2
import matplotlib.pyplot as plt

cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

plate_cascade = cv2.CascadeClassifier(cascade_path)

# Step 2: Read the car image
image = cv2.imread("car.jpg")

if image is None:
    raise FileNotFoundError("car.png not found. Check the image location.")

# Step 3: Display the original image
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Car Image")
plt.axis("off")
plt.show()

# Step 4: Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 5: Apply histogram equalization
gray = cv2.equalizeHist(gray)

# Step 6: Detect license plates
plates = plate_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=3,
    minSize=(20, 20)
)

# Step 7: Draw bounding boxes and crop plates
output_image = image.copy()

if len(plates) == 0:
    print("No license plate detected. Try a clearer car image.")
else:
    print("License plate detected:", len(plates))

    for i, (x, y, w, h) in enumerate(plates, start=1):

        # Draw rectangle around the plate
        cv2.rectangle(
            output_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        # Crop the detected plate
        plate_crop = image[y:y+h, x:x+w]

        # Save cropped plate
        cv2.imwrite(f"detected_plate_{i}.png", plate_crop)

        # Display cropped plate
        plt.figure(figsize=(6, 3))
        plt.imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
        plt.title("Cropped License Plate")
        plt.axis("off")
        plt.show()

    # Step 8: Save the final output
    cv2.imwrite("license_plate_output.png", output_image)
    
    # Step 9: Display the detected image
    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    plt.title("License Plate Detection Output")
    t.axis("off")
    plt.show()
```

## OUTPUT:

  <img width="662" height="488" alt="image" src="https://github.com/user-attachments/assets/9d687dfa-7db8-4a1f-8bd6-7a70a43aa497" />

    <img width="487" height="187" alt="image" src="https://github.com/user-attachments/assets/f3be126a-8b4c-43e9-886c-1ded21f121b7" />

<img width="645" height="462" alt="image" src="https://github.com/user-attachments/assets/261fd0f1-2667-4aa7-aab6-fd58f574bf57" />

## RESULT:

The license plate detection experiment was performed using OpenCV and the Haar Cascade Classifier.
