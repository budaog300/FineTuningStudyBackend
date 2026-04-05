from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq, \
    DataCollatorForLanguageModeling
from transformers.integrations import WandbCallback
from datasets import load_dataset
import wandb
import math
import torch

# def preprocess(batch):
#     texts = []
#     for instruction, inp, out in zip(batch["instruction"], batch["input"], batch["output"]):
#         dialog = [
#
#             {"role": "user", "content": instruction + ("\n" + inp if inp else "")},
#             {"role": "assistant", "content": out}
#         ]
#         text = tokenizer.apply_chat_template(dialog, tokenize=False,)
#         texts.append(text)
#
#     tokens = tokenizer(
#         texts,
#         max_length=2200,
#         padding=False,
#         truncation=True,
#         return_special_tokens_mask=True,
#     )
#
#     tokens['labels'] = tokens['input_ids'].copy()
#
#     return tokens

# model_name = "ai-forever/rugpt3large_based_on_gpt2"

def preprocess(sample):
    dialog = [
        {"role": "system", "content": sample["instruction"]},
        {"role": "user", "content": sample["input"]},
        {"role": "assistant", "content": sample["output"]}
    ]
    text = tokenizer.apply_chat_template(
        dialog,
        tokenize=False,
        add_generation_prompt=False,
    )

    tokens = tokenizer(
        text,
        max_length=2200,
        padding=False,
        truncation=True,
    )

    assistant_start = text.find("<|im_start|>assistant")
    prompt_text = text[:assistant_start]
    prompt_tokens = tokenizer(prompt_text, truncation=False, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(prompt_tokens) + tokens["input_ids"][len(prompt_tokens):]
    tokens["labels"] = labels

    return tokens


model_name = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset('json', data_files='../dataset/dataset.jsonl')['train']
split_dataset = dataset.shuffle(seed=42).train_test_split(test_size=0.2, seed=42)
train_ds = split_dataset['train'].map(preprocess, remove_columns=dataset.column_names)
eval_ds = split_dataset['test'].map(preprocess, remove_columns=dataset.column_names)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map='auto',
    trust_remote_code=True,
    torch_dtype=torch.float16,  # torch.float16
)
model.config.use_cache = False
print('Number of parameters:', model.num_parameters())

out_name = "qwen3b_sft"

wandb.init(
    project="sft-study",
    config={
        "method": "sft",
        "model": out_name,
    }
)

train_args = TrainingArguments(
    output_dir=f"./models-checkpoints/{out_name}",
    num_train_epochs=3,
    warmup_steps=50,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    learning_rate=1e-5,
    logging_steps=5,
    remove_unused_columns=False,
    dataloader_pin_memory=True,
    bf16=True,
    fp16=False,
    optim="adamw_8bit",
    save_strategy="steps",
    save_steps=100,
    # eval_strategy="steps",
    # eval_steps=100,
    report_to="wandb",  # tensorboard  wandb
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
)


trainer = Trainer(
    model=model,
    args=train_args,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    # eval_dataset=eval_ds,
    data_collator=data_collator,
    callbacks=[WandbCallback()],
    # compute_metrics=compute_metrics
)

trainer.train()
save_path = f"./models/{out_name}"
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)