import torch
from InferDataset import InferMWRDataset, read_data
from binary_mode import BinaryModel
from model import MWRModel
from transformers import T5Tokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import pickle as pkl

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

TEXT_DICT = {
    "skin_rms": "The root mean squared difference of skin temperature between the mirrored points from the left onto the right mammary gland is {}, which is greater than normal value {}.",
    "int_rms": "The root mean squared difference of interior temperature between the mirrored points from the left onto the right mammary gland is {}, which is greater than normal value {}.",
    "left_skin_std": "The standard deviation of all skin points of left gland is {}, but the maximum normal value is {}.",
    "left_inte_std": "The standard deviation of all interior points of left gland is {}, but the maximum normal value is {}.",
    "right_skin_std": "The standard deviation of all skin points of right gland is {}, but the maximum normal value is {}.",
    "right_inte_std": "The standard deviation of all interior points of right gland is {}, but the maximum normal value is {}.",
    "left_nipple_skin": "Increased left nipple temperature of skin in the affected mammary gland in comparison with the average temperature of the gland is {}, the upper limit of normal is {}.",
    "left_nipple_inte": "Increased left nipple temperature of interior in the affected mammary gland in comparison with the average temperature of the gland is {}, the upper limit of normal is {}.",
    "right_nipple_skin": "Increased right nipple temperature of skin in the affected mammary gland in comparison with the average temperature of the gland is {}, the upper limit of normal is {}.",
    "right_nipple_inte": "Increased right nipple temperature of interior in the affected mammary gland in comparison with the average temperature of the gland is {}, the upper limit of normal is {}.",
}


def _load_checkpoint(model, binary_model, ckpt_model, ckpt_binary):
    ckpt_model = torch.load(ckpt_model, map_location=DEVICE)
    ckpt_binary = torch.load(ckpt_binary, map_location=DEVICE)

    model.load_state_dict(ckpt_model["state_dict"], strict=True)
    binary_model.load_state_dict(ckpt_binary["state_dict"], strict=True)

    return model, binary_model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_multcls_processed.csv")
    parser.add_argument("--model-path", type=str, default="F:/huddging_face_model/t5-small")
    parser.add_argument("--binary-resume", type=str, default="v1_30_only_binary_task/model_best.pth")
    parser.add_argument("--resume", type=str, default="v1_29_focal_loss_all_cls_aug/model_best.pth")
    parser.add_argument("--input-dim", type=int, default=2)
    parser.add_argument("--tokenize", type=bool, default=True)
    parser.add_argument("--freeze", type=bool, default=False)
    parser.add_argument("--apply-lora", type=bool, default=True)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--merged", type=bool, default=False)
    parser.add_argument("--decoupled", type=bool, default=False)
    parser.add_argument("--encode-fintune", type=bool, default=True)
    parser.add_argument("--mlp-nums", type=int, default=1)
    parser.add_argument("--truncate", type=bool, default=False)
    parser.add_argument("--filtered", type=bool, default=True)
    args = parser.parse_args()

    prefix = "F:/logs/t5_v1/"
    data_add = args.data_add
    model_path = args.model_path
    binary_resume = args.binary_resume
    resume = args.resume
    input_dim = args.input_dim
    tokenize = args.tokenize
    freeze = args.freeze
    apply_lora = args.apply_lora
    merged = args.merged
    decoupled = args.decoupled
    mlp_nums = args.mlp_nums
    encode_fintune = args.encode_fintune
    truncate = args.truncate
    filtered = args.filtered
    num_classes = args.num_classes

    resume = prefix + resume
    binary_resume = prefix + binary_resume

    data_analysis = pkl.load(open("analysis_res.pkl", "rb"))

    tokenizer = T5Tokenizer.from_pretrained(model_path, local_files_only=True)
    data = read_data(data_add)
    dataset = InferMWRDataset(data, tokenizer, truncate=truncate, filtered=filtered, merged=merged)
    model = MWRModel(
        input_dim,
        model_path,
        tokenize,
        freeze,
        apply_lora,
        merged=merged,
        decoupled_loss=decoupled,
        mlp_nums=mlp_nums,
        encoder_fintune=encode_fintune,
        temp_size=dataset.temp_unique,
        num_classes=num_classes,
        tokenizer=dataset.tokenizer,
        num_features=dataset.first_input_dim,
    )
    binary_model = BinaryModel(dataset.second_input_dim)

    model, binary_model = _load_checkpoint(model, binary_model, resume, binary_resume)
    model.to(DEVICE)
    model.eval()
    binary_model.to(DEVICE)
    binary_model.eval()
    dataloader = DataLoader(dataset, batch_size=1)
    for features, label, input_ids, target_ids, inp_mask, binary_label, binary_feaures, analy_feat in tqdm(dataloader):
        features, label, input_ids, target_ids, inp_mask, binary_label, binary_feaures = (
            features.to(DEVICE),
            label.to(DEVICE),
            input_ids.to(DEVICE),
            target_ids.to(DEVICE),
            inp_mask.to(DEVICE),
            binary_label.to(DEVICE),
            binary_feaures.to(DEVICE),
        )
        with torch.no_grad():
            logits, cls_res = model.eval_forward(features, input_ids, None, None)
            binary_cls = binary_model(binary_feaures)
        binary_cls = torch.argmax(binary_cls, dim=-1)
        cls_res = torch.argmax(cls_res, dim=-1)
        decode_text = tokenizer.batch_decode(logits, skip_special_tokens=True)
        decode_text = random.sample(decode_text, k=1)
        target_text = tokenizer.batch_decode(target_ids, skip_special_tokens=True)

        if cls_res != 0:
            for key in analy_feat.keys():
                if round(analy_feat[key].item(), 2) > data_analysis[key]:
                    decode_text = [
                        decode_text[0]
                        + TEXT_DICT[key].format(str(round(analy_feat[key].item(), 2)), str(data_analysis[key]))
                    ]

        with open("infer_res.txt", "a") as f:
            f.write(f"cls_label : {str(label[0].item())}\n")
            f.write(f"cls_res : {str(cls_res)}\n")
            f.write(f"binary_label : {str(binary_label[0].item())}\n")
            f.write(f"binary_cls : {str(binary_cls)}\n")
            f.write(f"input : {tokenizer.batch_decode(input_ids, skip_special_tokens=True)}\n")
            f.write(f"output : {decode_text}\n")
            f.write(f"target : {target_text}\n")
            f.write(f"****************SPLIT LINE****************\n")
