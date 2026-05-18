import torch
import os
try:
    from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import clip
except ImportError:
    clip = None

try:
    import open_clip
except ImportError:
    open_clip = None

from PIL import Image
import torch.nn.functional as F

class CLIPHandler:
    def __init__(self, model_id="openai/clip-vit-base-patch32", device="cuda", local_dir="./models/clip"):
        """
        model_id: HuggingFace model ID (e.g., "openai/clip-vit-base-patch32")
        local_dir: Local directory to save/load the model.
        """
        self.device = device
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.backend = None
        
        # Determine specific folder for this model_id
        safe_name = model_id.replace("/", "_")
        self.save_path = os.path.join(local_dir, safe_name)

        if TRANSFORMERS_AVAILABLE:
            try:
                if os.path.exists(self.save_path):
                    print(f"Loading CLIP from local directory: {self.save_path}")
                    self.model = CLIPModel.from_pretrained(self.save_path, local_files_only=True).to(device)
                    self.processor = CLIPProcessor.from_pretrained(self.save_path, local_files_only=True)
                    self.tokenizer = CLIPTokenizer.from_pretrained(self.save_path, local_files_only=True)
                else:
                    print(f"Model not found locally. Downloading {model_id} and saving to {self.save_path}...")
                    os.makedirs(self.save_path, exist_ok=True)
                    self.model = CLIPModel.from_pretrained(model_id).to(device)
                    self.processor = CLIPProcessor.from_pretrained(model_id)
                    self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
                    
                    # Save for future use
                    self.model.save_pretrained(self.save_path)
                    self.processor.save_pretrained(self.save_path)
                    self.tokenizer.save_pretrained(self.save_path)
                    print("Download and save complete.")
                
                self.backend = "transformers"
            except Exception as e:
                print(f"Transformers load failed: {e}")

        # Fallback to OpenCLIP or OpenAI CLIP if transformers fails
        if self.model is None and open_clip:
            # Note: open_clip doesn't have an easy 'save_pretrained' like transformers
            # It will still use its default cache, but we try to respect local_dir
            try:
                oc_name = "ViT-B-32"
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(oc_name, pretrained='laion2b_s34b_b79k')
                self.tokenizer = open_clip.get_tokenizer(oc_name)
                self.model.to(device)
                self.backend = "open_clip"
            except Exception as e:
                print(f"OpenCLIP load failed: {e}")

        if self.model is not None:
            self.model.eval()
        else:
            print("Error: Could not load any CLIP model.")

    @torch.no_grad()
    def encode_image(self, image):
        if self.model is None: return None
        if self.backend == "transformers":
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            features = self.model.get_image_features(**inputs)
        else: # open_clip / clip
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            features = self.model.encode_image(image_input)
        return F.normalize(features, p=2, dim=-1)

    @torch.no_grad()
    def encode_text(self, text):
        if self.model is None: return None
        if self.backend == "transformers":
            inputs = self.tokenizer([text], padding=True, return_tensors="pt").to(self.device)
            features = self.model.get_text_features(**inputs)
        else: # open_clip / clip
            text_input = self.tokenizer([text]).to(self.device) if self.backend == "open_clip" else clip.tokenize([text]).to(self.device)
            features = self.model.encode_text(text_input)
        return F.normalize(features, p=2, dim=-1)
