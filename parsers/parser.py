import time
import re
import os
import random

from pyarrow import timestamp
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


def html_to_markdown(text: str) -> str | None:
    if '<ul>' in text:
        text = re.sub(r'(<li>)+', '* ', text)
        text =  text.replace('<ul>', '').replace('</ul>', '').replace('</li>', '')
    if 'ol' in text:
        text = text.replace('<ol>', '').replace('</ol>', '').replace('</li>', '')
        li_count = text.count('<li>')
        for i in range(1, li_count + 1):
            text = text.replace('<li>', f'{i}. ', 1)

    text = re.sub(r'<blockquote[^>]*>', '> ', text)
    text = text.replace('</blockquote>', '')

    text = re.sub(r'<b[^>]*>', '**', text)
    text = text.replace('</b>', '**')
    text = re.sub(r'<strong[^>]*>', '**', text)
    text = text.replace('</strong>', '**')
    text = text.replace('<i>', '_').replace('</i>', '_')
    text = text.replace('<em>', '_').replace('</em>', '_')
    text = text.replace('<s>', '~~').replace('</s>', '~~')

    for i in range(1, 7):
        text = re.sub(f'<h{i}[^>]*>', '#' * i + ' ', text)
        text = text.replace(f'</h{i}>', '')

    text = re.sub(r'<code[^>]*>', '```', text)
    text = text.replace('</code>', '```')
    # <a href = "https://slurm.io/docker-intensive?ut&amp;utm_content=post_23_01_2021&amp;utm_term=shvalov" title="dsdsd"> двухдневный </a>
    text = re.sub(r'<a href="([^"]*)"[^>]*>(.*?)</a>', r'[\2](\1)',text)

    # <img decode="async" loading="lazy" sizes="(max-width: 780px) 100vw, 50vw" src="https://habrastorage.org/r/w1560/webt/kv/3x/mt/kv3xmtsbfb2quia4lqg_7utq3tw.jpeg" srcset="https://habrastorage.org/r/w780/webt/kv/3x/mt/kv3xmtsbfb2quia4lqg_7utq3tw.jpeg 780w,
    #        https://habrastorage.org/r/w1560/webt/kv/3x/mt/kv3xmtsbfb2quia4lqg_7utq3tw.jpeg 781w"/>
    text = re.sub(r'<img[^>]*src="([^"]*)"[^>]*>', r'![Изображение](\1)', text)

    text = text.replace('<p>', '').replace('</p>', '')
    text = text.replace('<pre>', '').replace('</pre>', '')
    text = re.sub(r'<div[^>]*>', '', text)
    text = text.replace('</div>', '')

    return text


def fetch_url(url: str):
    options = Options()
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(url)
        content_element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CLASS_NAME, "article-formatted-body"))
        )
        content = content_element.get_attribute('innerHTML')
        title_element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CLASS_NAME, "tm-title_h1"))
        )
        title = title_element.text.split(' ')
        title = '_'.join(title).strip()
        return {
            'url': url,
            'title': title,
            'content': content,
            'success': True,
        }
    except Exception as e:
        print(f"✗ Ошибка: {e}")
        return {
            'url': url,
            'error': 'error',
            'success': False,
        }
    finally:
        driver.quit()

def clean_filename(filename: str) -> str:
    filename = re.sub(r'\s+', ' ', filename)
    filename = re.sub(r'[<>:"/\\|?*.]', "_", filename)
    return filename.strip()

def thread_fetch(urls, max_workers=5, output_dir='articles'):
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_url = {executor.submit(fetch_url, url): url for url in urls}
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            try:
                result = future.result()
                if result['success']:
                    # print(f"✓ Успешно: {url} ({result['title']})")
                    timest = int(time.time() * 1000)
                    filename = clean_filename(result['title'])
                    filepath = f'{output_dir}/{filename}_{timest}.html'
                    try:
                        with open(filepath, 'w', encoding='utf-8') as f:
                            f.write(result['content'])
                    except Exception as e:
                        print(f"✗ Ошибка сохранения {filepath}: {e}")
                else:
                    print(f"✗ Ошибка: {url} - {result['error']}")
            except Exception as e:
                print(f"✗ Критическая ошибка для {url}")

    end_time = time.time()
    print(f"\nВыполнено за {end_time - start_time:.2f} секунд")


# url = 'https://habr.com/ru/articles/948276'
# response = fetch_url(url)
# print(response['title'])
# with open('urls.txt', 'r') as f:
#     urls = f.read().split('\n')
urls = []
OUTPUT_DIR = 'articles/batches'
for root, dirs, files in os.walk('articles/urls/'):
    for file in files:
        if file.endswith('.txt'):
            with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                urls.extend([line.strip() for line in f if line.strip()])
print(len(urls))
start_index = 10500
urls = urls[:start_index]
batch_size = 500
total_batches = (len(urls) - 1) // batch_size + 1
with tqdm(total=total_batches, desc="Обработка батчей") as pbar:
    for i in range(0, len(urls), batch_size):
        batch_dir = f'{OUTPUT_DIR}/batch_{i // batch_size + 1}'
        os.makedirs(batch_dir, exist_ok=True)
        thread_fetch(urls[i:i+batch_size], 10, batch_dir)
        pbar.update(1)