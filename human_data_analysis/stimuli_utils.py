import pandas as pd
from common.paths import *
import json
from PIL import Image
from sklearn.decomposition import PCA
import numpy as np
from pathlib import Path
import json
from collections import defaultdict

class StimuliDataset:
    def __init__(self, subset1='Animate', subset2='Object',
                 text_source='name', caption_model='gemini-4-argon'):
        self.main_dir= DATASETS / "osfstorage-archive"
        self.naming_data_dir = self.main_dir / "Name-Index"
        self.subset1 = subset1
        self.subset2 = subset2
        self.names = pd.read_excel(self.naming_data_dir/f"{subset1}.xlsx",header=None).to_dict()[1]

        # Text given to the text embedders: the image name or a VLM caption
        if text_source == 'name':
            self.texts = self.names
            self.text_tag = 'text'
        elif text_source == 'caption':
            with open(f"data/stimuli_captions_{caption_model}.json", encoding="utf-8") as f:
                self.texts = {int(k): v for k, v in json.load(f)[subset1].items()}
            if set(self.texts) != set(self.names) or not all(self.texts.values()):
                raise ValueError(f"Missing or empty captions for {subset1}")
            self.text_tag = f'caption_{caption_model}'
        else:
            raise ValueError("text_source must be 'name' or 'caption'")

        self.images_paths = {i:self.main_dir/f"Stimuli/Stimuli/{subset1} {subset2}/{subset1}{i}.jpg" for i in self.names.keys()}
        self.no_bg_images_paths =  {i:self.main_dir/f"Stimuli/Stimuli/Animate_Transparent/{subset1}{i}.png" for i in self.names.keys()}
        
        self.images = {i:Image.open(filepath) for i,filepath in self.images_paths.items()}
        if subset1 == 'Animate':
            self.no_bg_images = {i:Image.open(filepath) for i,filepath in self.no_bg_images_paths.items()}
            with open("data/animate_categories.json", "r", encoding="utf-8") as f:
                self.categories = json.load(f)
                self.categories  = {int(k): v for k, v in self.categories.items()}
    
            self.inverted_categories = defaultdict(list)
            
            for idx, categories in self.categories.items():
                for category in categories:
                    self.inverted_categories[category].append(idx)
            
            self.inverted_categories = dict(self.inverted_categories)
    def jinav4_image_cosine_distances(self,force_reembed : bool = False):
        path_str = f"data/jinav4_image_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/img_text/jinav4_4bit.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.images_paths.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.IMAGE,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D

            
    def jina_cosine_distances(self,force_reembed : bool = False):
        path_str = f"data/jina_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/img_text/jinav5_omni_small.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.images_paths.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.IMAGE,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
        
    def text_cosine_distances_jina(self,force_reembed : bool = False):
        path_str = f"data/jina_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/jinav5_omni_small_onlytext.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
        
    def openclip_cosine_distances(self,force_reembed : bool = False):
        
        path_str = f"data/openclip_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/img_text/openclip_img_c_text_q.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.images_paths.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.IMAGE,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
        
    def text_cosine_distances_minilm(self,force_reembed : bool = False):
        path_str = f"data/minilm_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/miniml_bm25.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
    def text_cosine_distances_te3l(self,force_reembed : bool = False):
        path_str = f"data/te3l_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/openailarge_bm25.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D

    def text_cosine_distances_te3s(self,force_reembed : bool = False):
        path_str = f"data/te3s_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/openaismall_bm25.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
    def text_cosine_distances_openclip(self,force_reembed : bool = False):
        path_str = f"data/openclip_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/openclip_onlytext.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D

    def text_cosine_distances_gemini(self,force_reembed : bool = False):
        path_str = f"data/gemini_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/gemini2_bm25_text.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
        
    def gemini_cosine_distances(self,force_reembed : bool = False):
        
        path_str = f"data/gemini_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/only_img/gemini2_image.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.images_paths.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.IMAGE,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D

    def dinov2_cosine_distances(self, force_reembed: bool = False):
        
        path_str = f"data/dinov2_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
    
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType, MediaType, DenseEmbeddingInput
    
        config = ROOT / "configs/only_img/dinov2.yaml"
    
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
    
            embedder = Embedder(
                backend=cfg["embedder"]["backend"],
                dense_name=cfg["embedder"]["dense"],
                vector_size=cfg["embedder"]["dense_vector_size"],
                sparse_name=cfg["embedder"]["sparse"],
            )
    
            for idx, image_path in self.images_paths.items():
                img_input_to_emb = DenseEmbeddingInput(
                    str(image_path),
                    MediaType.IMAGE,
                    prompt_type=PromptType.PASSAGE,
                )
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]["dense"]
                img_embeddings[idx] = img_embedding
    
            return img_embeddings
    
        img_embeddings = embed_all_images(config)
    
        X = [img_embeddings[idx] for idx in self.images_paths]
    
        from sklearn.metrics.pairwise import cosine_distances
    
        X = np.array(X)
    
        D = cosine_distances(X)
    
        np.save(path_str, D)
    
        return D
        
    def text_cosine_distances(self,force_reembed : bool = False):
        path_str = f"data/bge_{self.text_tag}_cos_dist_{self.subset1}_{self.subset2}.npy" 
        cache_file = Path(path_str)
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
            
        from benchmark_app.embedder import Embedder
        from common.utils import load_yaml_config
        from common.types import PromptType,MediaType,DenseEmbeddingInput
        config = ROOT / "configs/bge_bm25.yaml"
        def embed_all_images(config):
            img_embeddings = dict()
            cfg = load_yaml_config(config)
            embedder = Embedder(
                backend=cfg['embedder']['backend'],
                dense_name=cfg['embedder']['dense'],
                vector_size=cfg['embedder']['dense_vector_size'],
                sparse_name=cfg['embedder']['sparse']
            )
            for idx,image_path in self.texts.items():
                img_input_to_emb = DenseEmbeddingInput(str(image_path),MediaType.TEXT,prompt_type=PromptType.PASSAGE)
                img_embedding = embedder.embed_batch([img_input_to_emb])[0]['dense']
                img_embeddings[idx] = img_embedding
            return img_embeddings
        img_embeddings = embed_all_images(config)
        
        X = [img_embeddings[idx] for idx in self.images_paths]
        
        from sklearn.metrics.pairwise import cosine_distances
        
        X = np.array(X)
        
        D = cosine_distances(X)
        np.save(path_str, D)
        
        return D
    def resnet_cosine_distances(self, force_reembed: bool = False):
        from pathlib import Path
        import numpy as np
    
        path_str = f"data/resnet50_cos_dist_{self.subset1}_{self.subset2}.npy"
        cache_file = Path(path_str)
    
        if cache_file.exists() and not force_reembed:
            return np.load(cache_file)
    
        import torch
        import torchvision.transforms as T
        from torchvision.models import resnet50, ResNet50_Weights
        from PIL import Image
        from sklearn.metrics.pairwise import cosine_distances
    
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
        # Pretrained ResNet50
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
    
        # Remove classifier -> output is (batch, 2048)
        model.fc = torch.nn.Identity()
        model.eval().to(device)
    
        preprocess = weights.transforms()
    
        embeddings = []
    
        with torch.no_grad():
            for idx in self.images_paths:
                img = Image.open(self.images_paths[idx]).convert("RGB")
                x = preprocess(img).unsqueeze(0).to(device)
    
                feat = model(x).squeeze(0)
    
                # L2 normalize
                feat = torch.nn.functional.normalize(feat, dim=0)
    
                embeddings.append(feat.cpu().numpy())
    
        X = np.stack(embeddings)
    
        D = cosine_distances(X)
    
        np.save(path_str, D)
    
        return D
    def human_raw_ratings(self):
        df = pd.read_csv(DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Semantic_Ratings.csv")
        return df 


    def human_pairwise_distances_single_rater(self, rater_id: int):
        rating_col = f"Rating_{rater_id}"
    
        # --- Semantic ---
        df = pd.read_csv(DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Semantic_Ratings.csv")
    
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
    
        D[df["left"], df["right"]] = df[rating_col]
        D = np.where(np.isnan(D), D.T, D)
    
        np.fill_diagonal(D, 0)
        D_semantic = D
    
        # --- Visual ---
        df = pd.read_csv(DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Visual_Ratings.csv")
    
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
    
        D[df["left"], df["right"]] = df[rating_col]
        D = np.where(np.isnan(D), D.T, D)
    
        np.fill_diagonal(D, 0)
        D_visual = D
    
        return D_semantic, D_visual
    def human_pairwise_distances(self):
        df = pd.read_csv(DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Semantic_Ratings.csv")
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
        D[df["left"], df["right"]] = df["mean"]
        D = np.where(np.isnan(D), D.T, D)
        np.fill_diagonal(D, 0)
        D_semantic = D
        
        df = pd.read_csv(DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Visual_Ratings.csv")
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
        D[df["left"], df["right"]] = df["mean"]
        D = np.where(np.isnan(D), D.T, D)
        np.fill_diagonal(D, 0)
        D_visual = D
        return D_semantic,D_visual
    
    def human_pairwise_variances(self):
        df = pd.read_csv(
            DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Semantic_Ratings.csv"
        )
    
        rating_cols = [c for c in df.columns if c.startswith("Rating_")]
        df["variance"] = df[rating_cols].var(axis=1, ddof=1)  # sample variance
    
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
        D[df["left"], df["right"]] = df["variance"]
    
        D = np.where(np.isnan(D), D.T, D)
        np.fill_diagonal(D, 0)
        D_semantic_var = D
    
        df = pd.read_csv(
            DATASETS/f"osfstorage-archive/Rating Data/{self.subset1}_Visual_Ratings.csv"
        )
    
        rating_cols = [c for c in df.columns if c.startswith("Rating_")]
        df["variance"] = df[rating_cols].var(axis=1, ddof=1)
    
        n = max(df["left"].max(), df["right"].max()) + 1
        D = np.full((n, n), np.nan)
        D[df["left"], df["right"]] = df["variance"]
    
        D = np.where(np.isnan(D), D.T, D)
        np.fill_diagonal(D, 0)
        D_visual_var = D
    
        return D_semantic_var, D_visual_var
    def human_pairwise_MDS(self):
        df_semantic = pd.read_csv(DATASETS / "osfstorage-archive/MDS Solutions in Different Dimensions/Animate Semantic/Animate_Semantic_MDS_2D.csv")
        coords_semantic =  df_semantic[['D1', 'D2']].values
        df_visual = pd.read_csv(DATASETS / "osfstorage-archive/MDS Solutions in Different Dimensions/Animate Visual/Animate_Visual_MDS_2D.csv")
        coords_visual =  df_visual[['D1', 'D2']].values
        return coords_semantic,coords_visual

    
def top_k_closest(D, k=5, exclude_self=True):
    S = D.copy()

    if exclude_self:
        np.fill_diagonal(S, np.inf)

    topk_idx = np.argpartition(S, k, axis=1)[:, :k]

    row_idx = np.arange(S.shape[0])[:, None]

    topk_idx = topk_idx[
        row_idx,
        np.argsort(S[row_idx, topk_idx], axis=1)
    ]

    return topk_idx
        
def ndcg_single(gt, pred):
    k = len(gt)

    rel_map = {item: k - i for i, item in enumerate(gt)}

    rel = np.array([rel_map.get(item, 0) for item in pred])

    discounts = np.log2(np.arange(2, k + 2))

    dcg = np.sum(rel / discounts)

    ideal_rel = np.arange(k, 0, -1)
    idcg = np.sum(ideal_rel / discounts)

    return (dcg / idcg).item()
    
def symmetric_ndcg(a, b):
    l = ndcg_single(gt=a,pred=b)
    r = ndcg_single(gt=b,pred=a)
    return (l+r)/2
    
def compute_discordances(sd,D1,D2,K):
    discordances = dict()
    for animal_idx in sd.names:
        discordances[animal_idx] = 1-symmetric_ndcg(top_k_closest(D1,k=K)[animal_idx],top_k_closest(D2,k=K)[animal_idx])

    return discordances
    
def compute_most_discordants(sd,D1,D2,K):
    discordances = compute_discordances(sd,D1,D2,K)
    most_discordants = sorted(discordances.items(), key=lambda x: x[1], reverse=True)
    return most_discordants
# def get_name(image_name):
#     image_name = str(image_name).lower()
#     df = pd.read_excel(DATASETS / "osfstorage-archive/NamingData_All.xlsx")
#     x = df.loc[df['Image']==image_name]['Name1']
#     #print(x)
#     return x.item()
    

# def get_all_names():
#     df = pd.read_excel(DATASETS / "osfstorage-archive/NamingData_All.xlsx")

#     name_cols = [col for col in df.columns if col.startswith("Name")]

#     return {
#         row["Image"]: row[name_cols].dropna().tolist()
#         for _, row in df.iterrows()
#     }

# def get_animate_categories():
#     with open("animate_categories.json", "r", encoding="utf-8") as f:
#         categories = json.load(f)
#         return categories


