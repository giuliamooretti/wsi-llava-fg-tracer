"""
Smoke-test the attention-blocking patch using a small randomly initialized
model and synthetic WSI features. Checks that all five block types run
without errors and produce finite probabilities with the expected shapes.

This does not validate results from the real checkpoint or real WSI data.

Usage:
    python tracing_information_flow/sanity_check_attention_blocking.py
"""
import sys
sys.path.append('./')
import torch

from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from llava.constants import IMAGE_TOKEN_INDEX


def build_tiny_model():
    config = LlavaConfig(
        vocab_size=200,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"

    model = LlavaLlamaForCausalLM(config)
    model.eval()
    return model, config


def main():
    torch.manual_seed(0)
    model, config = build_tiny_model()

    n_wsi_tokens = 576  # same count as the real pipeline
    fake_wsi_feature_dim = 32 
    text_len = 10
    answer_len = 5

    # Fake merged sequence of text tokens with a single IMAGE_TOKEN_INDEX in the middle.
    input_ids = torch.randint(3, config.vocab_size, (1, text_len))
    input_ids[0, text_len // 2] = IMAGE_TOKEN_INDEX

    # Fake pre-extracted "WSI" features 
    fake_wsi_features = torch.randn(1, n_wsi_tokens, fake_wsi_feature_dim)

    projector = torch.nn.Linear(fake_wsi_feature_dim, config.hidden_size)
    model.encode_images = lambda images: projector(images)
    model.get_model().get_vision_tower = lambda: (lambda x: x)  
    
    fake_answer_tokens = torch.randint(3, config.vocab_size, (1, 1, answer_len)).tolist()[0]

    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    block_types = ['last_to_last', 'image_to_last', 'question_to_last', 'image_to_question', 'full_attention']

    print("Running forward_with_attention_blocking for each block type...")
    all_ok = True
    with torch.no_grad():
        for block_type in block_types:
            try:
                logits = model.forward_with_attention_blocking(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    images=fake_wsi_features,
                    image_sizes=[None],
                    block_type=block_type,
                    k=9,
                )
            except Exception as e:
                all_ok = False
                print(f"  {block_type:20s} -> FAILED: {type(e).__name__}: {e}")
                continue

            probs = torch.softmax(logits, dim=-1)
            finite = torch.isfinite(probs).all().item()
            if not finite:
                all_ok = False
            print(f"  {block_type:20s} -> logits shape {tuple(logits.shape)}, all probabilities finite: {finite}")

    print()
    if all_ok:
        print("All block types ran without errors and produced finite probabilities.")
    else:
        print("At least one block type failed or produced non-finite values: see above.")
    print("Reminder: this only checks that the patched code runs end to end with")
    print("WSI-LLaVA's own class hierarchy, not that the real checkpoint's outputs")
    print("are correct.")


if __name__ == "__main__":
    main()