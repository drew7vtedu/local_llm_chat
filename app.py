import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


model_id = "/home/drew/base_models/gpt-oss-20b/"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device)

# encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

def chat_function(message, history):

    # Define your conversation in the standard chat format
    conversation = [
        {"role": "user", "content": message},
    ]

    # Apply the chat template and encode the input
    input_ids = tokenizer.apply_chat_template(conversation, return_tensors="pt").to(device)

    # Generate the response
    output_ids = model.generate(input_ids, max_new_tokens=256)

    # Decode the generated output and filter the parts
    raw_output_text = tokenizer.decode(output_ids[0])

    # Clean the output by keeping only the final assistant response
    print(raw_output_text)
    thinking_split = raw_output_text.split("<|channel|>analysis<|message|>")
    thinking_trace = thinking_split[1].split("<|end|>")[0] if len(thinking_split) > 1  else ""
    final_split = raw_output_text.split("<|channel|>final<|message|>")
    if len(final_split) <= 1:
        print("final response appears cut off\n")
        split_partial_response = final_split[0].split("<|start|>final<|message|>")
        final_response = split_partial_response[1] if len(split_partial_response) > 1 else "Error: The model thought too long and had no tokens left for response"
    else:
        final_response = final_split[1].split("<|return|>")[0]
    print(thinking_trace)

    return final_response


if __name__ == "__main__":

    # print(f"Model loaded to device: {pipe.device}")
    print(f"Model loaded to device: {model.device}")

    gr.ChatInterface(
        fn=chat_function, 
        type="messages"
    ).launch()

