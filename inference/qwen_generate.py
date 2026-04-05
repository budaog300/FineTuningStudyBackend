import time
import os
import re
import asyncio
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig


class Inference:
    def __init__(self):
        self.base_model = None
        self.tokenizer = None
        self.model = None

    async def unload(self):
        try:
            if self.model:
                del self.model
                torch.cuda.empty_cache()
            self.model = None
            self.tokenizer = None
            return True
        except Exception as e:
            print("Ошибка при выгрузке модели:", e)
            return False

    async def load(self, model_path):
        try:
            base_model = "Qwen/Qwen2.5-3B-Instruct"
            loop = asyncio.get_running_loop()
            suffix = model_path.split('_')[-1]
            if suffix in ['lora', 'qlora']:
                tokenizer = await loop.run_in_executor(None, lambda: AutoTokenizer.from_pretrained(base_model))
                model = await loop.run_in_executor(None, lambda: AutoModelForCausalLM.from_pretrained(
                    base_model,  # f"./fine_tuning/models/qwen3b_sft"
                    torch_dtype="auto",
                    device_map="auto",
                    trust_remote_code=True
                ))
                model = PeftModel.from_pretrained(
                    model,
                    model_path
                ).eval()
            else:
                tokenizer = await loop.run_in_executor(None, lambda: AutoTokenizer.from_pretrained(model_path))
                model = await loop.run_in_executor(None, lambda: AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype="auto",
                    device_map="auto",
                    trust_remote_code=True
                ))

            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self.model = model
            self.tokenizer = tokenizer
            print("MODEL LOADED:", self.model is not None)
            print("TOKENIZER LOADED:", self.tokenizer is not None)
            return True
        except Exception as e:
            print(e)
            return False

    def generate(self, title):
        system_prompt = """Ты — профессиональный автор технических и аналитических статей на русском языке. Твоя задача — писать 
        подробные, логически выстроенные, фактологически точные и стилистически грамотные статьи для опытной аудитории.
        # СТИЛИСТИКА И ФОРМАТ:
        - Пиши в стиле профессиональных бизнес-публикаций (как vc.ru, Habr)
        - Используй подзаголовки для структурирования материала
        - Используй списки для улучшения читаемости сложных моментов
        - Используй где возможно таблицы

        # ТРЕБОВАНИЯ К КАЧЕСТВУ:
        - Язык только русский
        - Строго следуй теме, которую задает тебе пользователь. 
        - Только проверенная информация, без вымысла
        - Каждый абзац должен добавлять новую ценность
        - Избегай шаблонных фраз и "воды"
        - Конкретика вместо общих фраз
        - Логичные переходы между разделами
        - Заверши статью логически: выводом, резюме или перспективой.

        # ЗАПРЕЩЕНО:
        - Начинать, например, с "В этой статье я расскажу..." и т.д.
        - Использовать шаблонные вступления
        - Повторять одни и те же мысли
        - Давать непроверенные советы
        - Нарушать логическую структуру

        Начинай сразу с содержательного текста, без вступлений.
        """
        system_prompt = """Ты — профессиональный автор технических статей на русском языке.
                Пиши подробные, точные и грамотные статьи для опытной аудитории (например, как на Habr).
                Правила:
                - Язык — русский, для русскоязычных читателей.
                - Не выдумывай факты. Если не знаешь — опусти или обобщи.
                - Стиль: профессиональный, без излишней формальности.
                - Начинай сразу с содержания — без вводных фраз вроде «Вот статья…».
                - Каждый абзац должен давать новую информацию — избегай повторов.
                - При необходимости используй подзаголовки и примеры кода с пояснениями.
                - Заверши статью выводом, резюме или перспективой.
                """
        query = f"Напиши статью на тему: {title}"
        messages = [
            # {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]

        tokens = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        model_inputs = self.tokenizer([tokens], return_tensors="pt").to(self.model.device)

        start = time.time()
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=2600,
            do_sample=True,
            temperature=0.7,
            repetition_penalty=1.2,
        )
        end = time.time()
        execution_time = end - start

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        article = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print(f"Количество токенов в статье: {len(self.tokenizer.encode(article))}")
        filename = self.save(title, article)
        return {
            "filename": filename,
            "article": article,
            "execution_time": execution_time,
        }

    def save(self, title, text):
        filename = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ]+", "_", title)
        filename = f"{filename}.md"
        folder  = "./inference/articles"
        os.makedirs(folder, exist_ok=True)
        try:
            with open(f"{folder}/{filename}", "w", encoding='utf-8') as f:
                f.write(text)
            return filename
        except Exception as e:
            print(f'\n❌ Ошибка записи в файл: {e}')


themes = [
    # 'Зачем бизнесу IT-аутстаффинг в 2025 году: снижение рисков и оптимизация расходов',
    'Аутсорс vs. Аутстафф: что выбрать для стартапа и крупной компании',
    'Как избежать кассовых разрывов при найме дорогих IT-специалистов — опыт Quick Brainz',
    'Топ-5 ошибок при выборе IT-подрядчика',
    'Как выстроить долгосрочные отношения с IT-компанией и не потерять контроль над проектом'
]

# base_model = "Qwen/Qwen2.5-3B-Instruct"
# checkpoint = "../fine_tuning/models/qwen3b_lora"
# model = Inference()
# model.load(checkpoint)
# res = model.generate('Аутсорс vs. Аутстафф: что выбрать для стартапа и крупной компании')
# print(res)