import os
import shutil

def reset_models():
    """Delete all saved models to start fresh training"""
    models_dir = "models"
    
    # Check if the directory exists
    if os.path.exists(models_dir):
        # Option 1: Delete the entire directory
        print(f"Deleting all models in {models_dir}")
        shutil.rmtree(models_dir)
        
        # Recreate the directory
        os.makedirs(models_dir, exist_ok=True)
        print(f"Created fresh models directory")
    else:
        print(f"No models directory found. Creating one.")
        os.makedirs(models_dir, exist_ok=True)
    
    print("All models have been reset. You can now start fresh training.")

if __name__ == "__main__":
    reset_models()
