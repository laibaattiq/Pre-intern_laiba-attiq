"""Project configuration for the 5-Fruit Health & Disease CNN Classifier."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATASET_DIR = DATA_DIR / "prepared_5fruits"
ARTIFACTS_DIR = ROOT_DIR / "models"

CHECKPOINT_PATH = ARTIFACTS_DIR / "crop_cnn_model.pt"
METRICS_JSON_PATH = ARTIFACTS_DIR / "metrics.json"

IMG_SIZE = 128
SAMPLES_PER_CLASS = 160
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 3e-4
SEED = 42

CARE_RECOMMENDATIONS = {
    "Healthy": "Fruit is healthy with no visible disease symptoms. Maintain clean storage and routine care.",
    "Blotch": "Isolate affected apples, improve orchard sanitation, and apply copper or captan fungicide.",
    "Rot": "Remove rotten fruits immediately to prevent spread; store in a cool, dry environment.",
    "Scab": "Clear fallen leaves, increase canopy airflow, and apply a protective scab fungicide.",
    "Cordana": "Trim infected banana leaves, improve field drainage, and apply mancozeb fungicide.",
    "Pestalotiopsis": "Prune damaged foliage and maintain balanced potassium and nitrogen nutrition.",
    "Sigatoka": "Thin overcrowded leaves, reduce excess humidity, and apply systemic fungicide.",
    "Alternaria": "Use post-harvest warm water treatment or fungicide dip and store in dry conditions.",
    "Anthracnose": "Apply pre-harvest copper spray and separate spotted mangoes during sorting.",
    "Black Mould Rot": "Keep storage cool and dry; avoid packing bruised or injured mangoes.",
    "Blackspot": "Remove infected oranges, prune dead twigs, and apply copper-based spray.",
    "Canker": "Prune affected branches and apply a recommended copper bactericide.",
    "Greening": "Control citrus psyllid vectors and monitor or remove severely infected trees.",
    "Powdery Mildew": "Apply sulfur or potassium bicarbonate spray and improve sunlight and airflow.",
}
