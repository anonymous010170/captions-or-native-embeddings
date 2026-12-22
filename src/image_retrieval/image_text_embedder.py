from common.utils import * 
from common.types import * 
from PIL import Image
import torch
import open_clip
from transformers import AutoModel, AutoProcessor, AutoImageProcessor, BitsAndBytesConfig



class ImageTextEmbedder:
    def __init__(
        self,
        backend: str,
        model_name: str,
        batch_size: int = 64,
    ):
        self.backend = backend
        self.batch_size = batch_size

        self.device = get_device()

        if backend == "openclip":
            arch, pretrained = model_name.split("/", 1)

            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name=arch,
                pretrained=pretrained
            )
            self.tokenizer = open_clip.get_tokenizer(arch)
            self.model = self.model.to(self.device)
            self.model.eval()

        elif backend == "jinav4":

            # quantization 
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                quantization_config=bnb_config,
                device_map="auto",
                attn_implementation="sdpa",
            )

            self.model.eval()

        elif backend == "jinav5":
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True, 
                default_task="retrieval"
            ).to(self.device).eval()
            self.proc  = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True,
                modality="vision" # saves memory by not loading video and audio towers
            )
        elif backend == "dinov2":
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.model.eval()
        else:
            raise ValueError("Only backend='openclip', 'jinav4', 'jinav5' or 'dinov2' supported")


    def _load_image(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")


    def _encode_images(self, image_paths: list[str],prompt_type:PromptType|None) -> list[list[float]]:
        embeddings = []

        with torch.no_grad():
            for i in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[i:i + self.batch_size]

                if self.backend == "openclip":
                    images = [self.preprocess(self._load_image(p)) for p in batch_paths]
                    image_tensor = torch.stack(images).to(self.device)
                    feats = self.model.encode_image(image_tensor)
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    embeddings.append(feats.cpu())

                elif self.backend == "jinav4":
                    # encode_image returns already-normalized numpy arrays
                    feats = self.model.encode_image(
                        images=batch_paths,
                        task="retrieval",
                    )
                    embeddings.append(torch.stack(feats).cpu())

                elif self.backend == "jinav5":
                    to_prepend = "Query: " if prompt_type == PromptType.QUERY else "Document: "
                    feats= self.model.embed(
                        **self.proc(
                            images=batch_paths,
                            text=[to_prepend + "<|vision_start|><|image_pad|><|vision_end|>"]*len(batch_paths),
                            return_tensors="pt",
                            padding=True
                            ).to(self.device)
                    )
                    embeddings.append(feats.cpu())
                elif self.backend == "dinov2":
                    images = [self._load_image(p) for p in batch_paths]
                    inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                    outputs = self.model(**inputs)
                    feats = outputs.last_hidden_state[:, 0, :]
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    embeddings.append(feats.cpu())

        return torch.cat(embeddings, dim=0).tolist()


    def _encode_texts(self, texts: list[str],prompt_type:PromptType|None) -> list[list[float]]:
        if self.backend == "dinov2":
            raise NotImplementedError("Dinov2 is a vision-only model and does not support text encoding.")
        embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]

                if self.backend == "openclip":
                    text_tokens = self.tokenizer(batch_texts).to(self.device)
                    feats = self.model.encode_text(text_tokens)
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    embeddings.append(feats.cpu())

                elif self.backend == "jinav4":
                    feats = self.model.encode_text(
                        texts=batch_texts,
                        task="retrieval",
                        prompt_name="query" if prompt_type == PromptType.QUERY else "passage",
                    )
                    embeddings.append(torch.stack(feats).cpu())

                elif self.backend == "jinav5":
                    to_prepend = "Query: " if prompt_type == PromptType.QUERY else "Document: "
                    prompted_batch_texts = [to_prepend+text for text in batch_texts]
                    feats = self.model.embed(
                        **self.proc(
                            text= prompted_batch_texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True
                        ).to(self.device))

                    embeddings.append(feats.cpu())

        return torch.cat(embeddings, dim=0).tolist()


    def embed_batch(self, emb_inputs: list[DenseEmbeddingInput]) -> list[list[float]]:
        """
        Embeds inputs based on MediaType:
        Args:
            emb_inputs: list of DenseEmbeddingInput
        """

        if len(emb_inputs) == 0:
            return []

        # in theory all inputs from retriever should only be all 
        # images or all text
        text_inputs = []
        image_inputs = []

        prompt_types = {item.prompt_type for item in emb_inputs}
        if len(prompt_types) != 1:
            raise ValueError("All prompt_type values must be the same")
        prompt_type = prompt_types.pop()

        for item in emb_inputs:
            if item.media_type == MediaType.TEXT:
                if not isinstance(item.content, str):
                    raise ValueError(f"TEXT content must be a string, not {type(item.content)}")
                text_inputs.append(item.content)

            elif item.media_type == MediaType.IMAGE:
                if not isinstance(item.content, str):
                    raise ValueError(f"IMAGE content must be a filepath string, not {type(item.content)}")
                image_inputs.append(item.content)

            else:
                raise ValueError(f"Unsupported MediaType: {item.media_type}")

        text_embs = self._encode_texts(text_inputs,prompt_type) if text_inputs else []
        image_embs = self._encode_images(image_inputs,prompt_type) if image_inputs else []

        text_i = 0
        image_i = 0
        outputs = []

        for item in emb_inputs:
            if item.media_type == MediaType.TEXT:
                outputs.append(text_embs[text_i])
                text_i += 1
            else:
                outputs.append(image_embs[image_i])
                image_i += 1

        return outputs


