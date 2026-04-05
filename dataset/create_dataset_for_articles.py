from pathlib import Path
import sys
import time
import json
import os
import random
from pandas import DataFrame, read_csv
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import pandas as pd
from inputs import inputs
sys.path.append(str(Path(__file__).resolve().parent.parent))
from call_openai import gen_openai

# import torch


class CreateDataset:
    def __init__(self, mypath):
        base_model = "Qwen/Qwen2.5-3B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        self.paths = self.load_data(mypath)
        self.texts = self.preprocess_text()
        self.analyze_text()

    def __len__(self):
        return len(self.texts)

    def load_data(self, path):
        return Path(path).iterdir()

    def analyze_text(self):
        tokens_count = [text['token_count'] for text in self.texts]
        print(f"\n=== DATASET ANALYSIS ===")
        print('Total articles: ', len(self.texts))
        print('Max token count: ', max(tokens_count))
        print('Min token count: ', min(tokens_count))
        print('Average token count: ', round(sum(tokens_count) / len(tokens_count), 2))
        print(f'Articles under 2k tokens: {sum(1 for c in tokens_count if c <= 2000)}')
        print(f'Articles under 4k tokens: {sum(1 for c in tokens_count if c <= 4000)}')
        print(f'Articles under 16k tokens: {sum(1 for c in tokens_count if c <= 16000)}')
        print(f'Articles under 32k tokens: {sum(1 for c in tokens_count if c <= 32000)}')
        print(f'Articles with over 32k tokens: {sum(1 for c in tokens_count if c >= 32000)}')
        print()

    def read_file(self, path) -> str | None:
        try:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    return text
        except FileNotFoundError:
            print('File not found')
            return None
        except Exception as e:
            print('Exception: ', e)
            return None

    def preprocess_text(self, min_tokens=1000, max_tokens=2000) -> list:
        texts = []
        paths = list(self.paths)
        with tqdm(total=len(paths), desc="Чтение файлов") as pbar:
            for path in paths:
                text = self.read_file(path)
                if not text:
                    continue
                tokens = self.tokenizer.encode(text)
                token_count = len(tokens)
                # if min_tokens <= token_count < max_tokens:
                texts.append(
                    {
                        'path': str(path),
                        'title': os.path.splitext(os.path.basename(str(path)))[0],
                        'text': text.strip(),
                        'token_count': token_count,
                    }
                )
                pbar.update(1)
        return texts

    @staticmethod
    def make_title(title):
        new_title = random.choice(inputs).format(title=title)
        return new_title

    def create_jsonl(self, file):
        instruction = """Ты — профессиональный автор технических статей на русском языке. 
        Пиши подробные, точные и грамотные статьи для опытной аудитории (например, как на Habr).
        Правила:
        - Язык — русский, для русскоязычных читателей.
        - Объём до 2000 токенов.
        - Не выдумывай факты. Если не знаешь — опусти или обобщи.
        - Стиль: профессиональный, без излишней формальности.
        - Начинай сразу с содержания — без вводных фраз вроде «Вот статья…».
        - Каждый абзац должен давать новую информацию — избегай повторов.
        - При необходимости используй подзаголовки и примеры кода с пояснениями.
        - Заверши статью выводом, резюме или перспективой.
        """
        try:
            with tqdm(total=len(self.texts), desc='Creating jsonl') as pbar:
                with open(file, 'w', encoding='utf-8') as f:
                    for text in self.texts:
                        if 1000 <= text['token_count'] < 2000:
                            inp = self.make_title(text['title'])
                            output = text['text']
                            try:
                                f.write(json.dumps({'instruction': instruction, 'input': inp, 'output': output}, ensure_ascii=False) + '\n')
                            except Exception as e:
                                print('Exception: ', e)
                        pbar.update(1)
        except Exception as e:
            print('Full Exception: ', e)


data = CreateDataset(r'E:\!!!\QB\md')
print(len(data))
data.create_jsonl('dataset/dataset.jsonl')