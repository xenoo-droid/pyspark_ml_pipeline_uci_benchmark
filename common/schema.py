# Skema dataset UCI Covertype dan pengurai baris CSV

NUMERIC_COLS = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
WILDERNESS_COLS = [f"Wilderness_Area{i}" for i in range(1, 5)]
SOIL_COLS = [f"Soil_Type{i}" for i in range(1, 41)]
BINARY_COLS = WILDERNESS_COLS + SOIL_COLS
FEATURE_COLS = NUMERIC_COLS + BINARY_COLS
RAW_LABEL_COL = "Cover_Type"
LABEL_COL = "label"
N_FEATURES = len(FEATURE_COLS)
N_FIELDS = N_FEATURES + 1
N_CLASSES = 7
CLASS_NAMES = [
    "Spruce/Fir",
    "Lodgepole Pine",
    "Ponderosa Pine",
    "Cottonwood/Willow",
    "Aspen",
    "Douglas-fir",
    "Krummholz",
]


# Urai satu baris CSV Covertype menjadi tuple integer
def parse_line(line):
    return tuple(int(x) for x in line.split(","))
