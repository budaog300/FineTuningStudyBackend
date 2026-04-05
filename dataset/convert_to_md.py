import pathlib
import re
import os
from tqdm import tqdm
from markdownify import markdownify as md


def read_file(path: pathlib.Path) -> str | None:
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


# paths = pathlib.Path('articles/companies_2').iterdir()
# d = [{'path': str(path), 'text': read_file(path)} for path in paths]
paths = []
for batch_dir in pathlib.Path(r'E:\!!!\QB\batches').iterdir():
    if batch_dir.is_dir():
        for html_file in batch_dir.glob('*.html'):
            paths.append({'path': str(html_file), 'text': read_file(html_file)})

print(f"Найдено HTML файлов: {len(paths)}")

OUTPUT_DIR = r'E:\!!!\QB\batches\md'
os.makedirs(OUTPUT_DIR, exist_ok=True)
with tqdm(total=len(paths), desc="Конвертация в MD") as pbar:
    for path in paths:
        res = md(path['text']).replace(' ', ' ')
        filename = os.path.splitext(os.path.basename(path["path"]))[0].split('_')[:-1]
        filename = ' '.join(filename)
        try:
            with open(f'{OUTPUT_DIR}/{filename}.md', 'w', encoding='utf-8') as f:
                f.write(res)
        except Exception as e:
            print(f"✗ Ошибка при конвертации файла '{filename}' в md: {e}")
        pbar.update(1)