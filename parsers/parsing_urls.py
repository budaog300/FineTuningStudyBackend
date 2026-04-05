import time
import re
import os
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


def fetch_urls(url):
    options = Options()
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(url)
        href_elements = WebDriverWait(driver, 10).until(
                EC.presence_of_all_elements_located((By.CLASS_NAME, "tm-title__link"))
            )
        if href_elements:
            hrefs = [elem.get_attribute('href') for elem in href_elements]
            return {
                'url': url,
                'hrefs': hrefs,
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


def thread_fetch(urls, max_workers=5, output_dir='articles'):
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_url = {executor.submit(fetch_urls, url): url for url in urls}
        for future in tqdm(as_completed(future_to_url)):
            url = future_to_url[future]
            try:
                result = future.result()
                if result['success']:
                    print(f"✓ Успешно: {url}")
                    page_num = url.split('/')[-2].replace('/', '')
                    with open(f'{output_dir}/{page_num}.txt', 'w', encoding='utf-8') as f:
                        f.write('\n'.join(result['hrefs']))
                else:
                    print(f"✗ Ошибка: {url} - {result['error']}")
            except Exception as e:
                print(f"✗ Критическая ошибка для {url}")

    end_time = time.time()
    print(f"\nВыполнено за {end_time - start_time:.2f} секунд")



# url = 'https://habr.com/ru/companies/sberbank/articles/page1/'
# response = fetch_urls(url)
# print(response)

COMPANIES = {
    'sberbank': 'sberbank',
    'yandex': 'yandex',
    'avito': 'avito',
    'selectel': 'selectel',
    'tbank': 'tbank',
    'ozontech': 'ozontech',
    'ruvds': 'ruvds',
    'ru_mts': 'ru_mts',
    'vktech': 'vktech',
    'kaspersky': 'kaspersky',
    'postgrespro': 'postgrespro',
    'sberdevices': 'sberdevices',
    'pvs-studio': 'pvs-studio',
    'psb': 'psb',
    'bercut': 'bercut',
    'kts': 'kts',
    'bitrix': 'bitrix',
    'flant': 'flant',
    '2gis': '2gis',
    'ispsystem': 'ispsystem',
    'cloud_ru': 'cloud_ru',
    'yandex_praktikum': 'yandex_praktikum',
    'x-com': 'x-com',
    'surfstudio': 'surfstudio',
    'jetinfosystems': 'jetinfosystems',
    'ncloudtech': 'ncloudtech',
    'croc': 'croc',
    'ua-hosting': 'ua-hosting',
    'reksoft': 'reksoft',
    'amvera': 'amvera',
    'habr': 'habr',
    'rostelecom': 'rostelecom',
    'wildberries': 'wildberries',
    'ssp-soft': 'ssp-soft',
    'agima': 'agima',
    'hh': 'hh',
    'samsung': 'samsung',
    'ibs': 'ibs',
    'yoomoney': 'yoomoney',
    'X5Tech': 'X5Tech',
    'gnivc': 'gnivc',
    'ispring': 'ispring',
    'ivi': 'ivi',
    'runity': 'runity',
    'regionsoft': 'regionsoft',
    'ods': 'ods',
    'searchinform': 'searchinform',
    'just_ai': 'just_ai',
    'leader-id': 'leader-id',
    'magnit': 'magnit',
    'magnus-tech': 'magnus-tech',
    'cleverpumpkin': 'cleverpumpkin',
    'vtb': 'vtb',
    'habr_career': 'habr_career',
    'finam_broker': 'finam_broker',
    'megafon': 'megafon',
    'contentai': 'contentai',
    'nanosoft': 'nanosoft',
    'bizone': 'bizone',
    'dododev': 'dododev',
    'F6': 'F6',
    'lamoda': 'lamoda',
    'tuturu': 'tuturu',
    'spring_aio': 'spring_aio',
    'productradar': 'productradar',
    'maxilect': 'maxilect',
    'raiffeisenbank': 'raiffeisenbank',
    'slurm': 'slurm',
    'otus': 'otus'
}


for company in COMPANIES.keys():
    OUTPUT_DIR = f'articles/urls/{company}'
    options = Options()
    driver = webdriver.Chrome(options=options)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    url = f'https://habr.com/ru/companies/{company}/articles/'
    try:
        print('=' * 50)
        print(f'Парсим компанию {company}')
        driver.get(url)
        pages = WebDriverWait(driver, 10).until(
                    EC.presence_of_all_elements_located((By.CLASS_NAME, "tm-pagination__page"))
                )

        if pages:
            PAGES = [int(page.text) for page in pages if page.text.isdigit()]
            print(PAGES)
            urls = [f'{url}page{i}/' for i in range(1, max(PAGES) + 1)]
            thread_fetch(urls, 10, OUTPUT_DIR)
        else:
            urls = [url]
            thread_fetch(urls, 10, OUTPUT_DIR)
        print(f'Ссылки компании {company} получены')
    except Exception as e:
        print(f"Ошибка для компании {company}: {e}")
    finally:
        print('=' * 50)
        driver.quit()
# COMPANY = COMPANIES['ods']
# OUTPUT_DIR = f'articles/urls/{COMPANY}'
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# thread_fetch([f'https://habr.com/ru/companies/{COMPANY}/articles/page1/'], 10, OUTPUT_DIR)

