import torch
from torch import nn
from transformers import T5ForConditionalGeneration, T5Tokenizer, ConstrainedBeamSearchScorer, PhrasalConstraint
from peft import LoraConfig, get_peft_model, TaskType
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, inchannels, outchannels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(inchannels, outchannels // 2, bias=False),
            nn.LayerNorm(outchannels // 2),
            nn.SiLU(),
            nn.Linear(outchannels // 2, outchannels),
        )

    def forward(self, x):
        return self.mlp(x)


class InPutMLP(nn.Module):
    def __init__(self, in_channels, hidden_dims, out_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dims, bias=False),
            nn.LayerNorm(hidden_dims),
            nn.SiLU(),
            nn.Linear(hidden_dims, hidden_dims, bias=False),
            nn.LayerNorm(hidden_dims),
            nn.SiLU(),
            nn.Linear(hidden_dims, out_channels, bias=False),
        )

    def forward(self, x):
        return self.mlp(x)


class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dims):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, output_dims),
            nn.LayerNorm(output_dims),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.classifier(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce)
        loss = self.alpha * (1 - p_t) ** self.gamma * ce
        return loss.mean()


# Text Generation Model with Multiple Classifier
class MWRModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        model_path: str,
        tokenize: bool = True,
        freeze: bool = True,
        apply_lora: bool = False,
        merged=False,
        decoupled_loss=False,
        start_length=6,
        mlp_nums=1,
        encoder_fintune=False,
        temp_size=None,
        num_classes=None,
        num_features=213,
        single_classifer=True,
        tokenizer=None,
    ):  # 73
        super().__init__()
        self.pretrained_model = T5ForConditionalGeneration.from_pretrained(model_path, local_files_only=True)
        self.embedding_dim = self.pretrained_model.shared.embedding_dim
        self.tokenize = tokenize
        self.merged = merged
        self.decoupled_loss = decoupled_loss
        if self.decoupled_loss:
            self.start_length = start_length

        self.tokenizer = tokenizer
        self.num_classes = num_classes
        # single_classifier represent an independent classifier
        # num_classes serves as a switch to enable or disable multi-class classification.
        if num_classes is not None:
            if single_classifer:
                self.classifier = Classifier(num_features, self.embedding_dim // 2, self.embedding_dim)
            else:
                self.classifier = Classifier(self.embedding_dim, self.embedding_dim // 2, self.embedding_dim)
            self.cls_head = nn.Sequential(nn.Linear(self.embedding_dim, num_classes))

        self.single_classifer = single_classifer

        self.temp_size = temp_size
        # temp_size indicates the number of embedding tokens when inputting temperature numerical features.
        if temp_size is not None:
            self.feat_embedding = nn.Embedding(temp_size, self.embedding_dim)
        else:
            self.feat_embedding = InPutMLP(input_dim, self.embedding_dim, mlp_nums=mlp_nums)
        # Freeze all T5 parameters and perform inference using the pre-trained weights.
        if freeze:
            for param in self.pretrained_model.parameters():
                param.requires_grad = False
        else:
            if apply_lora:
                self.apply_lora()
            if encoder_fintune:
                pass
            else:
                for param in self.pretrained_model.encoder.parameters():
                    param.requires_grad = False

        orig_emb = self.pretrained_model.shared.weight.data  # [vocab_size, d_model]
        self.mean, self.std = orig_emb.mean().item(), orig_emb.std().item()
        self.bias_init = orig_emb.mean(dim=0)
        self._init_weights()
        self.loss = nn.CrossEntropyLoss()

    # apply_lora constructs the LoRA (Low-Rank Adaptation) matrices.
    def apply_lora(self, r=128, lora_alpha=512, lora_dropout=0.05, target_modules=["q", "v", "wi", "wo"]):
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            inference_mode=False,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        self.pretrained_model = get_peft_model(self.pretrained_model, peft_config)
        self.pretrained_model.print_trainable_parameters()

    def _init_weights(self):
        if not self.temp_size:
            for m in self.input_mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal(m.weight)
                    if m.bias is not None:
                        # m.bias.data.copy_(self.bias_init)
                        nn.init.zeros_(m.bias)
        else:
            nn.init.normal_(self.feat_embedding.weight, mean=self.mean, std=self.std)

    def forward(self, features, input_ids=None, attention_mask=None, trg_ids=None, trg_mask=None, token_mask=None):
        if trg_mask is not None:
            trg_mask_clone = trg_mask.clone()
            trg_mask_clone[:, 1:] = trg_mask[:, :-1]
            trg_mask_clone[:, 0] = 1
            trg_mask = trg_mask_clone
        if self.merged:
            feature_embedding = self.feat_embedding(features)
            token_embedding = self.pretrained_model.encoder.embed_tokens(input_ids)
            token_embedding[token_mask == 1] = feature_embedding.view(-1, feature_embedding.shape[-1])

            enc_output = self.pretrained_model.encoder(
                inputs_embeds=token_embedding,
                attention_mask=None,
            )
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(enc_output.last_hidden_state, dim=1)
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
                    # enc_output.last_hidden_state += cls_hidden[:, None]
            decoder_output = self.pretrained_model.decoder(
                encoder_hidden_states=enc_output.last_hidden_state,
                encoder_attention_mask=None,
                input_ids=self.pretrained_model._shift_right(trg_ids),
                attention_mask=trg_mask,
            )

            logits = self.pretrained_model.lm_head(decoder_output.last_hidden_state)
            loss = self.loss(logits.view(-1, self.pretrained_model.config.vocab_size), trg_ids.view(-1))
        elif not self.tokenize:
            feature_embedding = self.feat_embedding(features)
            enc_output = self.pretrained_model.encoder(
                inputs_embeds=feature_embedding,
                attention_mask=None,
            )
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(enc_output.last_hidden_state, dim=1)
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
                    # enc_output.last_hidden_state += cls_hidden[:, None]
            decoder_output = self.pretrained_model.decoder(
                encoder_hidden_states=enc_output.last_hidden_state,
                encoder_attention_mask=None,
                input_ids=self.pretrained_model._shift_right(trg_ids),
                attention_mask=trg_mask,
            )

            logits = self.pretrained_model.lm_head(decoder_output.last_hidden_state)
            loss = self.loss(logits.view(-1, self.pretrained_model.config.vocab_size), trg_ids.view(-1))
        else:
            feature_embedding = self.pretrained_model.encoder.embed_tokens(input_ids)
            enc_output = self.pretrained_model.encoder(
                inputs_embeds=feature_embedding,
                attention_mask=attention_mask,
            )
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(enc_output.last_hidden_state, dim=1)
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
                    # enc_output.last_hidden_state += cls_hidden[:, None]
            decoder_output = self.pretrained_model.decoder(
                encoder_hidden_states=enc_output.last_hidden_state,
                encoder_attention_mask=attention_mask,
                input_ids=self.pretrained_model._shift_right(trg_ids),
                attention_mask=trg_mask,
            )

            logits = self.pretrained_model.lm_head(decoder_output.last_hidden_state)
            loss = self.loss(logits.view(-1, self.pretrained_model.config.vocab_size), trg_ids.view(-1))

        if self.decoupled_loss:
            content_logits = logits[:, self.start_length :]
            content_labels = trg_ids[:, self.start_length :]
            content_loss = F.cross_entropy(content_logits.reshape(-1, content_logits.size(-1)), content_labels.reshape(-1))

            loss = 0.3 * loss + 0.7 * content_loss  # + 0.001*diversity_loss

            return (loss, logits, cls_res if self.num_classes is not None else None)
        else:
            return (loss, logits, cls_res if self.num_classes is not None else None)

    # eval_forward is the forward propagation function used during inference, including rule-based preprocessing based on the multi-class results.
    def eval_forward(self, features, input_ids, attention_mask, token_mask):
        if self.merged:
            feature_embedding = self.feat_embedding(features)
            token_embedding = self.pretrained_model.encoder.embed_tokens(input_ids)
            token_embedding[token_mask == 1] = feature_embedding.view(-1, feature_embedding.shape[-1])
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(
                        self.pretrained_model.encoder(
                            inputs_embeds=token_embedding, attention_mask=attention_mask
                        ).last_hidden_state,
                        dim=1,
                    )
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
            outputs = self.pretrained_model.generate(
                inputs_embeds=token_embedding, attention_mask=None, max_length=128, num_beams=8, early_stopping=True
            )

        elif not self.tokenize:
            feature_embedding = self.feat_embedding(features)
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(
                        self.pretrained_model.encoder(
                            inputs_embeds=token_embedding, attention_mask=attention_mask
                        ).last_hidden_state,
                        dim=1,
                    )
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
            outputs = self.pretrained_model.generate(
                inputs_embeds=feature_embedding, attention_mask=None, max_length=128, num_beams=8, early_stopping=True
            )
        else:
            token_embedding = self.pretrained_model.encoder.embed_tokens(input_ids)
            if self.num_classes is not None:
                if not self.single_classifer:
                    cls_input = torch.mean(
                        self.pretrained_model.encoder(
                            inputs_embeds=token_embedding, attention_mask=attention_mask
                        ).last_hidden_state,
                        dim=1,
                    )
                    cls_hidden = self.classifier(cls_input)
                    cls_res = self.cls_head(cls_hidden)
                else:
                    cls_hidden = self.classifier(features)
                    cls_res = self.cls_head(cls_hidden)
                    cls_pred = torch.argmax(cls_res, dim=-1).item()
                    # Set the decoder prefix
                    cls_text = {
                        0: "There is no change between two glands, ",
                        1: "The temperature on the surface is moderately elevated, ",
                        2: "Temperature of the surface and depth is all moderately elevated, ",
                        3: "Moderately elevated surface and deep breast temperatures may indicate a mild abnormality, ",
                        4: "Elevated surface and deep breast temperatures with localized asymmetry suggest a potential abnormality, ",
                        5: "Markedly elevated surface and deep breast temperatures with pronounced asymmetry suggest a significant abnormality, ",
                    }
                    cls_token = {
                        0: self.tokenizer(cls_text[0], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                        1: self.tokenizer(cls_text[1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                        2: self.tokenizer(cls_text[2], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                        3: self.tokenizer(cls_text[3], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                        4: self.tokenizer(cls_text[4], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                        5: self.tokenizer(cls_text[5], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                            input_ids.device
                        ),
                    }

                    outputs = self.pretrained_model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_length=128,
                        num_beams=8,
                        num_beam_groups=4,
                        early_stopping=True,
                        no_repeat_ngram_size=3,
                        diversity_penalty=1.0,
                        decoder_input_ids=cls_token[cls_pred],
                        num_return_sequences=4,
                    )
            else:
                outputs = self.pretrained_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=128,
                    num_beams=8,
                    num_beam_groups=4,
                    early_stopping=True,
                    diversity_penalty=1.0,
                    num_return_sequences=4,
                    no_repeat_ngram_size=3,
                )

        return outputs, cls_res if self.num_classes is not None else None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dim", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--model-path", type=str, default="F:/huddging_face_model/t5-small")
    parser.add_argument("--tokenize", type=bool, default=True)
    parser.add_argument("--freeze", type=bool, default=True)
    parser.add_argument("--apply-lora", type=bool, default=False)
    args = parser.parse_args()

    input_dim = args.input_dim
    hidden_dim = args.hidden_dim
    model_path = args.model_path
    tokenize = args.tokenize
    freeze = args.freeze
    apply_lora = args.apply_lora

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = T5Tokenizer.from_pretrained(model_path, local_files_only=True)
    model = MWRModel(input_dim, hidden_dim, model_path, tokenize, freeze, apply_lora)
    model.to(device)

    features = torch.ones(size=(1, 44, 1), dtype=torch.float32, device=device)
    input_ids = torch.randint(0, 10000, size=(1, 32), dtype=torch.int64, device=device)
    attn_mask = torch.ones(size=(1, 32), dtype=torch.float32, device=device)
    trg_ids = torch.randint(0, 10000, size=(1, 45), dtype=torch.int64, device=device)
    trg_mask = torch.ones(size=(1, 45), dtype=torch.float32, device=device)

    out = model(features, input_ids, attn_mask, trg_ids, trg_mask)
    out_log = model.eval_forward(features, input_ids, attn_mask)
    import pdb

    pdb.set_trace()
    out_text = tokenizer.batch_decode(out_log, skip_special_tokens=True)
    import pdb

    pdb.set_trace()
