"""Single source of truth for classes and preprocessing.

Every script (prepare, train, evaluate, predict, web app) imports from here.
In v1 the scripts disagreed: `train_model.py` used [NORMAL, PNEUMONIA, LUNGCANCER]
while `torchvision.datasets.ImageFolder` sorts folders alphabetically
([LUNGCANCER, NORMAL, PNEUMONIA]), so the reported plots mixed up classes.
The class order is now also stored inside every checkpoint.
"""

CLASSES = ["NORMAL", "PNEUMONIA", "LUNG_LESION"]

# Display names (Bahasa Indonesia) used in the web UI and reports.
DISPLAY_NAMES = {
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "LUNG_LESION": "Lesi paru (nodul/massa) - curiga kanker",
}

# Labels from NIH ChestX-ray14 that define each class.
# LUNG_LESION = Mass or Nodule. A radiographic nodule/mass is the standard
# chest-X-ray finding that triggers a lung-cancer work-up (CT, biopsy).
# The NIH labels do NOT confirm malignancy, so the class is named "lesion",
# not "cancer". JSRT is the only public CXR set with biopsy-confirmed labels.
NIH_LABEL_RULES = {
    "NORMAL": {"No Finding"},
    "PNEUMONIA": {"Pneumonia"},
    "LUNG_LESION": {"Mass", "Nodule"},
}

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
