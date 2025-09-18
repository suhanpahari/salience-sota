# import os

# from config import DATA_PATH, IMAGE_DIR, MASK_DIR

# def check_dataset_files():
#     image_dir = os.path.join(DATA_PATH, IMAGE_DIR)
#     mask_dir = os.path.join(DATA_PATH, MASK_DIR)

#     print(f"Checking image directory: {image_dir}")
#     print(f"Checking mask directory: {mask_dir}")

#     if not os.path.exists(image_dir):
#         print("Image directory does NOT exist!")
#     else:
#         images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
#         print(f"Found {len(images)} image files.")
#         if images:
#             print("Sample image file:", images[0])

#     if not os.path.exists(mask_dir):
#         print("Mask directory does NOT exist!")
#     else:
#         masks = [f for f in os.listdir(mask_dir) if f.lower().endswith('.png')]
#         print(f"Found {len(masks)} mask files.")
#         if masks:
#             print("Sample mask file:", masks[0])

# if __name__ == "__main__":
#     check_dataset_files()


