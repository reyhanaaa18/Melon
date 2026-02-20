import albumentations as alb
from albumentations.pytorch import ToTensorV2
import os
import cv2

augmentor = alb.Compose(
    [
        alb.Resize(width=450, height=450),
        alb.HorizontalFlip(p=0.5),
        alb.RandomBrightnessContrast(p=0.2),
        alb.RandomGamma(p=0.2),
        alb.RGBShift(p=0.2),
        #alb.VerticalFlip(p=0.5),
    ],
)

# Function to process a single image and its XML annotation
def process_image(image_path):
    # Load the image
    image = cv2.imread(image_path)

    for x in range(10):
        # Apply the augmentation
        augmented = augmentor(image=image)

        augmented_image = augmented["image"]

        # Save the augmented image and create a new XML file with the updated bounding boxes
        augmented_image_path = image_path.replace("/content/drive/MyDrive/Melon", "/content/drive/MyDrive/Melon_augmented")
        augmented_image_path = augmented_image_path.replace(".jpg", f"{x}.jpg")

        os.makedirs(os.path.dirname(augmented_image_path), exist_ok=True)

        cv2.imwrite(augmented_image_path, augmented_image)

        