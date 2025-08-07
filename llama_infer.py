from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
from tqdm import tqdm

SYS_MESSAGE = "You are a semantic rewriting assistant responsible for converting input sentences into different sentences with the same meaning. Each transformation should exhibit diversity."
SPLIT_1 = "Concludable Part:"
SPLIT_2 = "Non-concludable Part:"


def read_data(data_add):
    return pd.read_csv(data_add)


def conclusion_filter(data, model_path, prompt_prefix, save_add):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.float16)

    data["Conclusion Transformed"] = ""
    for index in tqdm(range(len(data))):
        sub_data = data.iloc[index].copy()
        orin_conclusion = data.iloc[index]["Conclusion Filterd"]
        if len(orin_conclusion) < 20:
            sub_data["Conclusion Transformed"] = ""
            data.iloc[index] = sub_data
            continue
        prompt = prompt_prefix + orin_conclusion

        chat_prompt = f"""
            <s>[INST] <<SYS>>
            {SYS_MESSAGE}
            <</SYS>>
            {prompt} [/INST]
        """

        inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

        generate_kwargs = {
            "input_ids": inputs.input_ids,
            "max_new_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "pad_token_id": tokenizer.eos_token_id,
        }

        with torch.no_grad():
            outputs = model.generate(**generate_kwargs)

        results = tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)

        try:
            import pdb

            pdb.set_trace()
            final_res = results.split(SPLIT_1)[1].split(SPLIT_2)[0]
        except:
            sub_data["Conclusion Transformed"] = ""
            data.iloc[index] = sub_data
            continue
        final_res = final_res.replace("\n", "")
        sub_data["Conclusion Transformed"] = final_res
        data.iloc[index] = sub_data

    data.to_csv(save_add)
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="F:/huddging_face_model/Llama-2-7b-chat-hf")
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_simple_filtered.csv")
    parser.add_argument("--prompt-prefix", type=str, default="Please transform the parts of the following sentences:")
    parser.add_argument("--save-add", type=str, default="F:/T5_fintune_set/mwr_simple_filtered_transformed.csv")
    args = parser.parse_args()

    model_path = args.model_path
    data_add = args.data_add
    prompt_prefix = args.prompt_prefix
    save_add = args.save_add

    data = read_data(data_add)
    data = conclusion_filter(data, model_path, prompt_prefix, save_add)
