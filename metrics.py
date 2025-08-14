import torch
import torch.nn.functional as F
from collections import Counter
import numpy as np
import math
from transformers import AutoModel, AutoTokenizer
from nltk.translate.meteor_score import meteor_score


class NLPEvaluator:
    def __init__(self, bert_model_name="bert-base-uncased", device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.bert_model_name = bert_model_name

        # Initialize the BERT model for BERTScore computation
        self.bert_tokenizer = None
        self.bert_model = None
        if bert_model_name:
            self._init_bert_model()

    def _init_bert_model(self):
        """Initialize the BERT model and tokenizer"""
        self.bert_tokenizer = AutoTokenizer.from_pretrained(self.bert_model_name)
        self.bert_model = AutoModel.from_pretrained(self.bert_model_name).to(self.device)
        self.bert_model.eval()

    def calculate_bertscore(self, candidates, references, batch_size=8, return_all=False):
        if not self.bert_model:
            self._init_bert_model()

        all_precision = []
        all_recall = []
        all_f1 = []

        # Batch processing
        for i in range(0, len(candidates), batch_size):
            batch_cands = candidates[i : i + batch_size]
            batch_refs = references[i : i + batch_size]

            # Tokenization and encoding
            cand_inputs = self.bert_tokenizer(
                batch_cands, padding=True, truncation=True, return_tensors="pt", max_length=512
            ).to(self.device)

            ref_inputs = self.bert_tokenizer(
                batch_refs, padding=True, truncation=True, return_tensors="pt", max_length=512
            ).to(self.device)

            # Obtain BERT embeddings
            with torch.no_grad():
                cand_outputs = self.bert_model(**cand_inputs)
                ref_outputs = self.bert_model(**ref_inputs)

            # Obtain the final-layer token embeddings [batch, seq_len, hidden_size]
            cand_embeddings = cand_outputs.last_hidden_state
            ref_embeddings = ref_outputs.last_hidden_state

            # Compute the cosine similarity matrix [batch, cand_len, ref_len]
            similarity_matrix = F.cosine_similarity(cand_embeddings.unsqueeze(2), ref_embeddings.unsqueeze(1), dim=-1)

            # Compute precision (candidate to reference)
            cand_max_sim, _ = similarity_matrix.max(dim=2)
            precision = cand_max_sim.mean(dim=1)

            # Compute recall (reference to candidate)
            ref_max_sim, _ = similarity_matrix.max(dim=1)
            recall = ref_max_sim.mean(dim=1)

            # Calculate F1
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

            all_precision.extend(precision.cpu().tolist())
            all_recall.extend(recall.cpu().tolist())
            all_f1.extend(f1.cpu().tolist())

        if return_all:
            return np.mean(all_precision), np.mean(all_recall), np.mean(all_f1)
        return np.mean(all_f1)

    def calculate_bleu(self, candidates, references, n=4, weights=None):
        if weights is None:
            weights = [1 / n] * n

        total_score = 0.0
        count = 0

        for cand, ref_list in zip(candidates, references):
            # Convert text into a list of words
            cand_tokens = cand.split()
            ref_tokens_list = [ref.split() for ref in ref_list]

            # Compute the modified n-gram precision
            bleu_n = []
            for i in range(1, n + 1):
                cand_ngrams = self._get_ngrams(cand_tokens, i)
                max_ref_count = {}

                # For each n-gram, take the maximum count across all references
                for ref_tokens in ref_tokens_list:
                    ref_ngrams = self._get_ngrams(ref_tokens, i)
                    for ngram in set(cand_ngrams + ref_ngrams):
                        count_ref = ref_ngrams.count(ngram)
                        if ngram not in max_ref_count or count_ref > max_ref_count[ngram]:
                            max_ref_count[ngram] = count_ref

                # Compute the number of matches
                match_count = 0
                for ngram in set(cand_ngrams):
                    count_cand = cand_ngrams.count(ngram)
                    count_ref = max_ref_count.get(ngram, 0)
                    match_count += min(count_cand, count_ref)

                # Avoid division by zero
                if len(cand_ngrams) == 0:
                    precision = 0
                else:
                    precision = match_count / len(cand_ngrams)

                bleu_n.append(precision)

            # Compute the geometric mean
            log_bleu = 0
            for i in range(n):
                if bleu_n[i] == 0:
                    log_bleu = -float("inf")
                    break
                log_bleu += weights[i] * math.log(bleu_n[i])

            # Compute the brevity penalty
            cand_len = len(cand_tokens)
            ref_lens = [len(ref) for ref in ref_tokens_list]
            closest_ref_len = min(ref_lens, key=lambda x: abs(x - cand_len))

            if cand_len > closest_ref_len:
                bp = 1
            else:
                bp = math.exp(1 - closest_ref_len / (cand_len + 1e-8))

            # Compute the final BLEU score
            score = bp * math.exp(log_bleu) if log_bleu != -float("inf") else 0
            total_score += score
            count += 1

        return total_score / count

    def _get_ngrams(self, tokens, n):
        """Generate n-grams"""
        return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    def calculate_rouge(self, candidates, references, rouge_n=1):
        scores = []

        for cand, ref in zip(candidates, references):
            cand_tokens = cand.split()
            ref_tokens = ref.split()

            cand_ngrams = self._get_ngrams(cand_tokens, rouge_n)
            ref_ngrams = self._get_ngrams(ref_tokens, rouge_n)

            if not ref_ngrams:
                scores.append(0.0)
                continue

            # Compute the number of matching n-grams
            match_count = 0
            ref_ngram_counter = Counter(ref_ngrams)

            for ngram in cand_ngrams:
                if ref_ngram_counter.get(ngram, 0) > 0:
                    match_count += 1
                    ref_ngram_counter[ngram] -= 1

            # ROUGE-N is based on recall
            rouge_score = match_count / len(ref_ngrams)
            scores.append(rouge_score)

        return np.mean(scores)

    def calculate_distinct(self, candidates, n=2):
        all_ngrams = []
        total_tokens = 0

        for cand in candidates:
            tokens = cand.split()
            total_tokens += len(tokens)
            ngrams = self._get_ngrams(tokens, n)
            all_ngrams.extend(ngrams)

        if not all_ngrams:
            return 0.0

        # Compute the proportion of unique n-grams
        distinct_ngrams = len(set(all_ngrams))
        return distinct_ngrams / len(all_ngrams)

    def calculate_meteor(self, candidates, references, alpha=0.9, gamma=0.5):
        scores = []

        for cand, ref in zip(candidates, references):
            cand_tokens = cand.split()
            ref_tokens = ref.split()

            # Compute exact matches
            common_tokens = set(cand_tokens) & set(ref_tokens)
            precision = len(common_tokens) / len(cand_tokens) if cand_tokens else 0
            recall = len(common_tokens) / len(ref_tokens) if ref_tokens else 0

            if precision == 0 or recall == 0:
                fmean = 0
            else:
                fmean = (precision * recall) / (alpha * precision + (1 - alpha) * recall)

            # Compute the number of aligned chunks
            chunks = 0
            i, j = 0, 0
            while i < len(cand_tokens) and j < len(ref_tokens):
                if cand_tokens[i] == ref_tokens[j]:
                    # Identify contiguous matching chunks
                    k = 1
                    while i + k < len(cand_tokens) and j + k < len(ref_tokens) and cand_tokens[i + k] == ref_tokens[j + k]:
                        k += 1
                    chunks += 1
                    i += k
                    j += k
                else:
                    i += 1
                    j += 1

            # Compute the fragmentation penalty
            if chunks == 0:
                penalty = 0
            else:
                penalty = gamma * (chunks / len(common_tokens)) ** 3 if common_tokens else 0

            # Compute the final score
            score = (1 - penalty) * fmean
            scores.append(score)

        return np.mean(scores)

    def calculate_perplexity(self, model, tokenizer, texts, batch_size=8, device=None):
        if device is None:
            device = self.device

        model.eval()
        total_loss = 0
        total_tokens = 0

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # Tokenize and prepare inputs
            inputs = tokenizer(
                batch_texts, padding=True, truncation=True, return_tensors="pt", return_attention_mask=True, max_length=512
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            # Create labels
            labels = input_ids.clone()
            labels[labels == tokenizer.pad_token_id] = -100  # Ignore padding positions

            # Forward pass
            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            # Compute the number of valid tokens
            valid_tokens = (labels != -100).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

        # Compute the average perplexity
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        return perplexity

    def metor_new(self, candidates, references):
        meteor_scores = []
        for gen, ref in zip(candidates, references):
            meteor_scores.append(meteor_score([ref.lower().split()], gen.lower().split()))

        meteor_mean_score = np.mean(meteor_scores)

        return meteor_mean_score

    def evaluate_all(self, candidates, references, model=None, tokenizer=None):
        # Ensure the references are in a consistent format
        if isinstance(references[0], str):
            refs_for_bleu = [[ref] for ref in references]
        else:
            refs_for_bleu = references

        results = {
            "meteor_new": self.metor_new(candidates, references),
            "bert_score_f1": self.calculate_bertscore(candidates, references),
            "bleu_4": self.calculate_bleu(candidates, refs_for_bleu, n=4),
            "rouge_1": self.calculate_rouge(candidates, references, rouge_n=1),
            "distinct_1": self.calculate_distinct(candidates, n=1),
            "meteor": self.calculate_meteor(candidates, references),
        }

        # If a model and tokenizer are provided, compute perplexity
        if model and tokenizer:
            results["perplexity"] = self.calculate_perplexity(model, tokenizer, candidates)

        return results


# ===================== Sample Test =====================
if __name__ == "__main__":
    # Initialize the evaluator
    model_path = "F:/huddging_face_model/bert-base-uncased"
    evaluator = NLPEvaluator(bert_model_name=model_path)

    # Sample Data
    candidates = [
        "Generate thermal assessment from readings: R1_int=35.9, L1_int=36.1, R2_int=36.0, L2_int=36.2, R3_int=36.1, R2_int=36.0, L2_int=36.2, R3_int=36.0, L7_int=35.7, R8_int=36.0, L4_int=36.1, R4_int"
    ]

    references = [
        "1/ The temperature in the breasts is symmetrically distributed. No signs of local hyperthermia in the breasts are detected. I recommend regular self-examination once a month and a systematic check-up in one year, 6-9 days from the first day of menstruation"
    ]

    # Compute a single metric
    print("BERTScore F1:", evaluator.calculate_bertscore(candidates, references))
    print("BLEU-4:", evaluator.calculate_bleu(candidates, [[ref] for ref in references]))
    print("ROUGE-2:", evaluator.calculate_rouge(candidates, references, rouge_n=2))
    print("Distinct-2:", evaluator.calculate_distinct(candidates, n=2))
    print("METEOR:", evaluator.calculate_meteor(candidates, references))

    # Compute all metrics
    all_metrics = evaluator.evaluate_all(candidates, references)
    print("/nAll Metrics:")
    for metric, score in all_metrics.items():
        print(f"{metric}: {score:.4f}")
