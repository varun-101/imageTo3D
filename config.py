# Directories
INPUT_DIR = "input"
OUTPUT_DIR = "output"

# API configuration
API_HOST = "0.0.0.0"
API_PORT = 7860
API_RELOAD = False
CORS_ALLOW_ORIGINS = ["*"]

# Model configurations
SHAP_E_TRANSMITTER_MODEL = 'transmitter'
SHAP_E_IMAGE_MODEL = 'image300M'
SHAP_E_DIFFUSION_CONFIG = 'diffusion'

# Image preprocessing
TARGET_IMAGE_SIZE = (256, 256)

# Shap-E generation parameters
DEFAULT_GUIDANCE_SCALE = 3.0
BATCH_SIZE = 1
KARRAS_STEPS = 64
SIGMA_MIN = 1e-3
SIGMA_MAX = 160
S_CHURN = 0

# Visualization
VIEWPORT_WIDTH = 640
VIEWPORT_HEIGHT = 480