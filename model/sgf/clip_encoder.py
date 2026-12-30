"""MetaCLIP loading, visual conditioning, and visual-only PEFT adapters."""
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from peft import set_peft_model_state_dict
from transformers import CLIPModel


def load_metaclip(path):
    model = CLIPModel.from_pretrained(path, local_files_only=True)
    vision = model.vision_model.config
    if (vision.hidden_size, vision.num_hidden_layers, vision.patch_size, vision.image_size) != (1024, 24, 14, 224):
        raise ValueError("Expected MetaCLIP ViT-L/14 (224px) vision configuration.")
    return model


def encode_condition(model, images, repeat_tokens):
    outputs = model.vision_model(
        pixel_values=images, return_dict=True, interpolate_pos_encoding=True,
    )
    pooled = model.visual_projection(outputs.pooler_output)
    return pooled.unsqueeze(1).expand(-1, repeat_tokens, -1)


def attach_visual_lora(model, config):
    model.vision_model = get_peft_model(model.vision_model, LoraConfig(
        r=config.r, lora_alpha=config.alpha, lora_dropout=config.dropout,
        target_modules=list(config.target_modules), bias="none",
    ))


def visual_lora_state(model):
    return get_peft_model_state_dict(model.vision_model)


def load_visual_lora(model, state):
    expected = visual_lora_state(model)
    if set(expected) != set(state):
        raise ValueError("Visual LoRA keys do not match the configured adapter.")
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape:
            raise ValueError(f"Visual LoRA shape mismatch for {name}.")
    set_peft_model_state_dict(model.vision_model, state)
