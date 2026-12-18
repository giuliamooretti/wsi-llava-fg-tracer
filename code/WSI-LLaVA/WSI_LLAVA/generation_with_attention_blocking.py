import sys
sys.path.append('./')

import torch
import torch.nn as nn
from typing import List, Optional

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token


def load_wsi_features(pt_path):
    """Load a single slide's pre-extracted feature tensor.
    """
    features = torch.load(pt_path, map_location="cpu")
    if features.dim() != 2:
        raise ValueError(
            f"Expected a (num_tokens, hidden_dim) tensor, got shape {tuple(features.shape)} "
            f"from {pt_path}. Check that this .pt file really is a slide feature tensor."
        )
    return features


class Predictor(nn.Module):
    def __init__(self, model_path="", model_base=None, model_name="llava-v1.5-7b-lora", conv_mode="llava_v1"):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Loading WSI-LLaVA")
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
            model_path,
            model_base=model_base,
            model_name=model_name,
            load_8bit=False,
            load_4bit=False,
            use_flash_attn=False,       # never flash_attention_2: it ignores our custom mask
            attn_implementation="eager",  # required: the custom masks only work with eager attention
        )
        
        self.model.eval()
        self.conv_mode = conv_mode

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        print("Loading WSI-LLaVA Done")

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        wsi_features,
        max_gen_tokens=2048,
    ):
        """Plain (non-blocking) generation: produces the report/answer whose
        tokens will later be fed to `generate_multimodal_with_attention_blocking`.
        Always call this with do_sample=False at the call site for reproducibility.
        """
        conv = conv_templates[self.conv_mode].copy()
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        input_text = conv.get_prompt()

        input_ids = tokenizer_image_token(input_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
        # wsi_features: (576, 1024) -> (1, 576, 1024), same convention as WSI-LLaVA's own eval/model_vqa.py
        images = wsi_features.unsqueeze(0).half().to(self.device)

        output = self.model.generate(
            inputs=input_ids,
            images=images,
            image_sizes=[None],
            max_new_tokens=max_gen_tokens,
            do_sample=False,
        )[0]

        output_text = self.tokenizer.decode(
            output,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
            add_special_tokens=False,
        )
        response = output_text.strip()
        return response, output

    @torch.inference_mode()
    def generate_multimodal_with_attention_blocking(
        self,
        prompt,
        answer_tokens,
        wsi_features,
        thought_answer=None,
        temperature: float = 1.0,  # keep at 1.0, so the model's own probabilities are used
        max_gen_len: Optional[int] = None,
        block_types: List[str] = None,
        k: int = 9,
    ):
        conv = conv_templates[self.conv_mode].copy()
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt
        if thought_answer is not None:
            inp += thought_answer
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        input_text = conv.get_prompt()

        input_ids = tokenizer_image_token(input_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
        params = self.model.config
        if max_gen_len is None or max_gen_len == 0 or max_gen_len >= params.max_position_embeddings:
            max_gen_len = params.max_position_embeddings - 1

        images = wsi_features.unsqueeze(0).half().to(self.device)

        answer_tokens = torch.tensor(answer_tokens, device=self.device).unsqueeze(0)
        prompt_len = input_ids.shape[1]
        bsz = input_ids.shape[0]

        if prompt_len >= params.max_position_embeddings:
            print(f"Out of token budget {prompt_len} vs {params.max_position_embeddings}")
            return

        total_len = min(max_gen_len + prompt_len, params.max_position_embeddings)
        pad_id = self.tokenizer.pad_token_id
        tokens = torch.full((bsz, total_len), pad_id, dtype=torch.long, device=self.device)
        for j, t in enumerate(input_ids):
            tokens[j, : len(t)] = t.clone().detach()

        assert temperature > 0, "temperature must be positive"
        assert bsz == 1, f"attention blocking only supports batch_size=1, got {bsz}"

        prob_layers_type = {}
        if block_types is not None:
            for block_type in block_types:
                prev_pos = 0
                cur_pos = prompt_len

                if block_type in ['last_to_last', 'image_to_last', 'question_to_last', 'image_to_question', 'full_attention', 'layers_pred']:
                    prob_layers_type[block_type] = []
                    for i in range(answer_tokens.shape[2]):
                        answer_token = answer_tokens[:, :, i].unsqueeze(-1)
                        a_token = answer_token.item()
                        if a_token == self.tokenizer.eos_token_id or a_token == self.tokenizer.bos_token_id:
                            tokens[:, cur_pos] = answer_tokens[0, :, i]
                            cur_pos += 1
                            continue
                        logits = self.model.forward_with_attention_blocking(
                            input_ids=tokens[:, prev_pos:cur_pos],
                            images=images,
                            image_sizes=[None],
                            block_type=block_type,
                            k=k,
                        )

                        if block_type in ['last_to_last', 'image_to_last', 'question_to_last', 'image_to_question', 'layers_pred']:
                            probs = torch.softmax(logits / temperature, dim=-1)
                            indices = answer_token.expand_as(logits[..., :answer_token.shape[2]])
                            new_prob = probs.gather(dim=2, index=indices).squeeze(-1).transpose(0, 1)
                            word = self.tokenizer.decode([a_token])
                            prob_layers_type[block_type].append((word, new_prob))

                        elif block_type == 'full_attention':
                            probs = torch.softmax(logits.squeeze(0) / temperature, dim=-1)
                            indices = answer_token.squeeze(0)
                            new_prob = probs.gather(dim=1, index=indices).squeeze(-1)
                            word = self.tokenizer.decode([a_token])
                            prob_layers_type[block_type].append((word, new_prob))
                        else:
                            raise NotImplementedError

                        tokens[:, cur_pos] = answer_tokens[0, :, i]
                        cur_pos += 1
                else:
                    raise NotImplementedError

        print(list(prob_layers_type.keys()))
        return prob_layers_type