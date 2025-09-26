import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging

from utils import (
    load_image,
    remove_background,
    preprocess_image,
    load_shap_e_models,
    generate_3d_mesh_shap_e,
    save_mesh
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define allowed file types and max size
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Create directories if they don't exist
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Load models once at startup
try:
    device, xm, model, diffusion = load_shap_e_models()
except Exception as e:
    logger.error(f"Error loading models: {e}")
    # Depending on the desired behavior, you might want to exit the application
    # For now, we'll log the error and continue, but 3D generation will fail
    device, xm, model, diffusion = None, None, None, None


def is_allowed_file(filename: str):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    # Input validation: Check file type
    if not is_allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PNG, JPG, and JPEG are allowed.")

    # Input validation: Check file size
    file_content = await file.read()
    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File size exceeds the limit of {MAX_FILE_SIZE / (1024*1024)} MB.")
    
    # Reset file pointer after reading
    await file.seek(0)

    # Generate a unique ID for this session
    session_id = str(uuid.uuid4())
    input_path = f"input/{session_id}.png"
    nobg_path = f"output/{session_id}_nobg.png"
    obj_path = f"output/{session_id}.obj"

    # Save uploaded image
    with open(input_path, "wb") as f:
        f.write(file_content)

    try:
        # Load and process image
        image = load_image(input_path)
        image_nobg = remove_background(image)
        
        # Save background-removed image
        from PIL import Image
        im = Image.fromarray(image_nobg)
        im.save(nobg_path)

        # Preprocess for model
        image_proc = preprocess_image(image_nobg)
        
        # Check if models loaded correctly
        if not all([device, xm, model, diffusion]):
             raise HTTPException(status_code=500, detail="3D models are not available.")

        # Generate mesh
        mesh = generate_3d_mesh_shap_e(
            image_proc, device, xm, model, diffusion
        )
        # Save mesh
        save_mesh(mesh, obj_path)

    except Exception as e:
        logger.error(f"Error processing image {session_id}: {e}")
        raise HTTPException(status_code=500, detail="An error occurred during image processing.")


    return JSONResponse({
        "id": session_id,
        "nobg_url": f"/image/{session_id}_nobg.png",
        "obj_url": f"/model/{session_id}.obj"
    })

@app.get("/image/{filename}")
def get_image(filename: str):
    # Security: Prevent path traversal attacks
    # Ensure the filename is just a name and not a path
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    path = os.path.join("output", filename)
    
    # Security: Double-check that the resolved path is still within the 'output' directory
    if not os.path.abspath(path).startswith(os.path.abspath("output")):
        raise HTTPException(status_code=400, detail="Invalid path.")

    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path)

@app.get("/model/{filename}")
def get_model(filename: str):
    # Security: Prevent path traversal attacks
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    path = os.path.join("output", filename)

    # Security: Double-check that the resolved path is still within the 'output' directory
    if not os.path.abspath(path).startswith(os.path.abspath("output")):
        raise HTTPException(status_code=400, detail="Invalid path.")

    if not os.path.exists(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path)