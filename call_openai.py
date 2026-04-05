import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url='https://api.vsegpt.ru/v1',
)


def gen_openai(system_prompt, user_prompt, temperature=0.5, max_tokens=256):
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini", # openai/gpt-4o-mini  openai/gpt-4.1-nano
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{user_prompt}"}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
    except Exception as e:
        print('Ошибка при генерации ответа')
        return

    return response.choices[0].message.content