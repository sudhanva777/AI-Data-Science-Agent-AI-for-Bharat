import os

DATASET_DIR = "datasets"

def save_uploaded_file(uploaded_file):
    if uploaded_file is None:
        raise ValueError("No file uploaded")

    os.makedirs(DATASET_DIR, exist_ok=True)

    file_path = os.path.join(DATASET_DIR, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return file_path


def validate_dataset_path(path):
    if not path:
        raise ValueError("Dataset path is empty")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    return True
