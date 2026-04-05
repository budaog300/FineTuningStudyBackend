from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq, \
    DataCollatorForLanguageModeling
from transformers.integrations import WandbCallback
from datasets import load_dataset
import wandb
import math
import torch

def preprocess(batch):
    texts = []
    for instruction, inp, out in zip(batch["instruction"], batch["input"], batch["output"]):
        dialog = [

            {"role": "user", "content": instruction + ("\n" + inp if inp else "")},
            {"role": "assistant", "content": out}
        ]
        text = tokenizer.apply_chat_template(dialog, tokenize=False,)
        texts.append(text)

    tokens = tokenizer(
        texts,
        max_length=2200,
        padding=False,
        truncation=True,
        return_special_tokens_mask=True,
    )

    tokens['labels'] = tokens['input_ids'].copy()

    return tokens


base_model = "Qwen/Qwen2.5-3B-Instruct"
# tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained(
#     base_model,
#     torch_dtype=torch.float16,
#     device_map="auto",
#     trust_remote_code=True
# ).eval()
checkpoint = "../fine_tuning/models/qwen3b_full_ft"
suffix = checkpoint.split("_")[-1]
if suffix in ['lora', 'qlora']:
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tmp_model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    tuned_model = PeftModel.from_pretrained(tmp_model, checkpoint)
else:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    tuned_model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
tuned_model.eval()
dataset = load_dataset('json', data_files='../dataset/dataset.jsonl')['train']
split_dataset = dataset.shuffle(seed=42).train_test_split(test_size=0.2, seed=42)
train_ds = split_dataset['train'].map(preprocess, batched=True, remove_columns=dataset.column_names)
eval_ds = split_dataset['test'].map(preprocess, batched=True, remove_columns=dataset.column_names)
eval_ds = eval_ds.with_format('torch')

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
)

eval_loader = DataLoader(
    eval_ds,
    batch_size=2,
    collate_fn=data_collator
)

@torch.no_grad()
def compute_perplexity(model):
    losses = []

    for batch in tqdm(eval_loader):
        batch = {k: v.to(model.device) for k, v in batch.items()}
        loss = model(**batch).loss
        losses.append(loss.item())

    return math.exp(sum(losses) / len(losses))

# print(f"Base Model Perplexity: {compute_perplexity(model):.2f}")
print(f"Tuned Model Perplexity: {compute_perplexity(tuned_model):.2f}")