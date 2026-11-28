# Аналіз музейних колекцій та тенденцій світового мистецтва (галерея Tate)

Курсовий проєкт з дисципліни **«Мови програмування для аналізу даних»**  
Національний університет «Полтавська політехніка імені Юрія Кондратюка»  
Спеціальність: **122 «Комп’ютерні науки»**

## Мета проєкту
Розробка відтворюваного програмного проєкту мовою Python для очищення, об’єднання, статистичного аналізу й візуалізації реальних відкритих даних британської галереї **Tate** (1545–2013 рр.), а також створення інтерактивної аналітичної панелі в **Tableau Public**.

## Джерело та склад даних
Оригінальний відкритий набір даних **Tate Collection Metadata** (ліцензія CC0 / Creative Commons Public Domain Dedication):  
`https://github.com/tategallery/collection`

У проєкті використовуються 3 пов’язані CSV-таблиці (`data/raw/`):
- `artwork_data.csv` — 69 201 запис, 20 ознак (твори мистецтва, роки створення та придбання, техніки, розміри в мм, канали надходження);
- `artist_data.csv` — 3 532 записи, 9 ознак (біографічні відомості митців, стать, роки та місця народження і смерті);
- `country_regions.csv` — 150 записів, 3 ознаки (довідник нормалізації оригінальних ендонімів країн із поля `placeOfBirth` у стандартизовані назви країн українською та 7 географічних макрорегіонів).

## Технології
- **Python 3.10+**
- **Pandas, NumPy, SciPy** — очищення, багатотабличні об’єднання (`merge`, `concat`), описова статистика, зведені таблиці (`pivot_table`, `crosstab`), аналіз викидів (IQR), кореляційний аналіз (Спірмен, Пірсон) та непараметрична перевірка гіпотез (критерій Манна-Уітні);
- **Matplotlib, Seaborn** — 7 змістовних графіків (300 DPI);
- **Jupyter Notebook** — інтерактивний ноутбук із повним циклом аналізу;
- **Tableau Public** — інтерактивний дашборд (KPI + 4 аркуші + 4 інтерактивні фільтри).

## Структура репозиторію
```text
tate-course-project/
├── data/
│   ├── raw/                     # Оригінальні artwork_data.csv, artist_data.csv + довідник country_regions.csv
│   └── processed/               # Очищені вітрини tate_artworks_clean.csv та tate_artists_enriched.csv
├── notebooks/
│   └── analysis.ipynb           # Основний ноутбук із повним EDA
├── src/
│   └── run_analysis.py          # Автоматизований пайплайн очищення, розрахунків та побудови графіків
├── results/
│   ├── figures/                 # 7 аналітичних графіків (fig1–fig7) + макет Tableau (fig8)
│   └── exports/                 # Готові CSV для Tableau Public, зведені таблиці Excel та JSON-метрики
├── tableau/
│   └── TABLEAU_GUIDE.md         # Покрокова інструкція побудови дашборду в Tableau Public
├── README.md
├── requirements.txt
└── .gitignore
```

## Інструкція із запуску
```bash
cd tate-course-project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_analysis.py       # Генерація очищених таблиць, експортів і 8 графіків
jupyter notebook notebooks/analysis.ipynb
```
