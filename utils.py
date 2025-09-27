import cv2
import numpy as np
from rembg import remove
from PIL import Image
import trimesh
import pyrender
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from shap_e.diffusion.sample import sample_latents
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.models.download import load_model, load_config
from shap_e.util.notebooks import decode_latent_mesh
import os
import uuid

def load_shap_e_models():
    """
    Load the Shap-E models required for 3D generation.
    
    Returns:
        tuple: (device, xm, model, diffusion) needed for generation
    Raises:
        RuntimeError: If any of the models fail to load.
    """
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        xm = load_model('transmitter', device=device)
        model = load_model('image300M', device=device)
        diffusion = diffusion_from_config(load_config('diffusion'))
        
        return device, xm, model, diffusion
    except Exception as e:
        raise RuntimeError(f"Failed to load Shap-E models: {e}")

def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from the given path.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        np.ndarray: Loaded image in BGR format
    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the image cannot be loaded.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}. It might be corrupted or in an unsupported format.")
    return img

def remove_background(image: np.ndarray, output_dir: str = "output") -> np.ndarray:
    """
    Remove background from the input image.
    
    Args:
        image (np.ndarray): Input image in BGR format
        output_dir (str): Directory to save the output image (if needed for debugging)
        
    Returns:
        np.ndarray: Image with background removed (RGBA)
    Raises:
        RuntimeError: If background removal fails.
    """
    try:
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        # Remove background
        output_pil = remove(pil_image)
        
        # Convert back to numpy array and return
        return np.array(output_pil)
    except Exception as e:
        raise RuntimeError(f"Failed to remove background: {e}")


def preprocess_image(image: np.ndarray, target_size: tuple = (256, 256)) -> Image.Image:
    """
    Preprocess image for Shap-E model.
    
    Args:
        image (np.ndarray): Input image
        target_size (tuple): Target size for resizing
        
    Returns:
        PIL.Image: Preprocessed image
    """
    if not isinstance(image, (np.ndarray, Image.Image)):
        raise TypeError("Input image must be a numpy array or a PIL Image.")

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    return image.resize(target_size, Image.Resampling.LANCZOS)

def generate_3d_mesh_shap_e(image: Image.Image, device: torch.device, xm, model, diffusion, guidance_scale: float = 3.0):
    """
    Generate a 3D mesh using Shap-E from the preprocessed image.
    
    Args:
        image (PIL.Image): Preprocessed image
        device (torch.device): Device to run the model on
        xm: Transmitter model
        model: Image model
        diffusion: Diffusion model
        guidance_scale (float): Guidance scale for generation
        
    Returns:
        trimesh.Trimesh: Generated 3D mesh
    Raises:
        RuntimeError: If mesh generation fails.
    """
    try:
        batch_size = 1
        
        latents = sample_latents(
            batch_size=batch_size,
            model=model,
            diffusion=diffusion,
            guidance_scale=guidance_scale,
            model_kwargs=dict(images=[image] * batch_size),
            progress=True,
            clip_denoised=True,
            use_fp16=True,
            use_karras=True,
            karras_steps=64,
            sigma_min=1e-3,
            sigma_max=160,
            s_churn=0,
        )
        
        mesh = decode_latent_mesh(xm, latents[0])
        
        vertices = mesh.verts.cpu().numpy()
        faces = mesh.faces.cpu().numpy()
        
        return trimesh.Trimesh(vertices=vertices, faces=faces)
    except Exception as e:
        raise RuntimeError(f"Failed to generate 3D mesh with Shap-E: {e}")

def visualize_3d_model(mesh_path: str, save_path: str = None):
    """
    Visualize a 3D model using pyrender.
    
    Args:
        mesh_path (str): Path to the 3D model file
        save_path (str, optional): Path to save the visualization
    Raises:
        FileNotFoundError: If the mesh file does not exist.
        ValueError: If the mesh file is invalid.
        RuntimeError: If visualization fails.
    """
    try:
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(f"Mesh file not found at {mesh_path}")
            
        mesh = trimesh.load(mesh_path)
        
        render_mesh = pyrender.Mesh.from_trimesh(mesh)
        
        scene = pyrender.Scene()
        scene.add(render_mesh)
        
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
        scene.add(light)
        
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        s = np.sqrt(2)/2
        camera_pose = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, s, -s, -2.0],
            [0.0, s, s, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        scene.add(camera, pose=camera_pose)
        
        r = pyrender.OffscreenRenderer(viewport_width=640, viewport_height=480)
        color, _ = r.render(scene)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(color)
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()
        plt.close()
    except trimesh.TrimeshError as e:
        raise ValueError(f"Invalid mesh file at {mesh_path}: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to visualize 3D model: {e}")


def save_mesh(mesh: trimesh.Trimesh, output_path: str):
    """
    Save the generated mesh to a file.
    
    Args:
        mesh (trimesh.Trimesh): Mesh to save
        output_path (str): Path to save the mesh
    Raises:
        ValueError: If the file format is unsupported.
        IOError: If the file cannot be written.
    """
    ext = Path(output_path).suffix.lower()
    
    if ext not in ['.obj', '.stl']:
        raise ValueError(f"Unsupported file format: {ext}. Use .obj or .stl")
        
    try:
        mesh.export(output_path, file_type=ext[1:])
    except Exception as e:
        raise IOError(f"Could not save mesh to {output_path}: {e}")