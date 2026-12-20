"""Shared settings for training, evaluation and prediction.

These match the values used in train_plant_disease_model.ipynb, so the scripts
and the notebooks build the same model and read the data in the same way.
"""

from pathlib import Path

IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (*IMAGE_SIZE, 3)
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4

TRAIN_DIR = Path("train")
VALID_DIR = Path("valid")
TEST_DIR = Path("test/test")
MODEL_PATH = Path("trained_plant_disease_model.keras")
HISTORY_PATH = Path("training_hist.json")

# The 38 classes in the order Keras infers them from the dataset folders
# (alphabetical), which is the order of the model's softmax outputs.
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

NUM_CLASSES = len(CLASS_NAMES)


def pretty_label(class_name: str) -> str:
    """Turn a folder name such as 'Tomato___Early_blight' into 'Tomato: Early blight'."""
    crop, _, condition = class_name.partition("___")
    crop = crop.replace("_", " ").replace(",", "").strip()
    condition = condition.replace("_", " ").strip()
    return f"{crop}: {condition}" if condition else crop
