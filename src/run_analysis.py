
 #Повний аналітичний пайплайн курсової роботи:
 #«Аналіз музейних колекцій та тенденцій світового мистецтва
 #(на основі відкритих даних галереї Tate)»

import os
import json
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8
sns.set_style("whitegrid", {"grid.color": "#EAEAEA", "grid.linestyle": "--"})

TURNER_ID = 558  # Turner, Joseph Mallord William


def classify_medium(m):
    if pd.isna(m):
        return "Не вказано"
    ml = str(m).lower()
    if any(k in ml for k in ["photograph", "gelatin silver", "c-print", "chromogenic",
                              "bromide", "photogravure", "albumen", "polaroid", "digital print"]):
        return "Фотографія"
    elif any(k in ml for k in ["video", "film", "16mm", "35mm", "super 8",
                                "projection", "audio", "sound", "dvd", "monitor"]):
        return "Відео та медіамистецтво"
    elif any(k in ml for k in ["oil paint", "oil on", "acrylic", "tempera",
                                "enamel paint", "emulsion", "encaustic"]):
        return "Живопис (олія / акрил)"
    elif any(k in ml for k in ["watercolour", "gouache", "pastel", "bodycolour"]):
        return "Акварель / Гуаш / Пастель"
    elif any(k in ml for k in ["screenprint", "lithograph", "etching", "engraving",
                                "intaglio", "aquatint", "woodcut", "linocut",
                                "mezzotint", "print", "monotype", "drypoint"]):
        return "Друкована графіка (естамп)"
    elif any(k in ml for k in ["graphite", "ink", "chalk", "charcoal", "pencil",
                                "crayon", "pen ", "drawing", "wash on paper", "felt-tip"]):
        return "Рисунок (графіт / туш / крейда)"
    elif any(k in ml for k in ["bronze", "steel", "wood", "stone", "marble", "plaster",
                                "clay", "ceramic", "glass", "iron", "aluminium", "copper",
                                "brass", "resin", "fibreglass", "concrete", "sculpture",
                                "installation", "fabric", "textile", "plastic", "mixed media"]):
        return "Скульптура / Інсталяція / Об'єкт"
    else:
        return "Інші та змішані техніки"


def classify_acquisition_channel(s):
    if pd.isna(s):
        return "Не вказано"
    sl = str(s).lower()
    if "bequest" in sl or "bequeathed" in sl or "accepted by the nation" in sl:
        return "Заповіт / Бенефіція"
    elif "purchased" in sl or "purchase" in sl:
        return "Придбання (Purchase)"
    elif "presented" in sl or "gift" in sl:
        return "Дарунок (Gift / Presented)"
    elif "transferred" in sl:
        return "Передача з іншої установи"
    else:
        return "Інше"


def run_pipeline(base_dir: str = "."):
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    fig_dir = os.path.join(base_dir, "results", "figures")
    exp_dir = os.path.join(base_dir, "results", "exports")
    for d in [proc_dir, fig_dir, exp_dir]:
        os.makedirs(d, exist_ok=True)

    metrics = {}

    # =========================================================================
    # 1. ЗАВАНТАЖЕННЯ ТА ПЕРВИННЕ ДОСЛІДЖЕННЯ ДАНИХ
    # =========================================================================
    artworks = pd.read_csv(os.path.join(raw_dir, "artwork_data.csv"), low_memory=False)
    artists = pd.read_csv(os.path.join(raw_dir, "artist_data.csv"))
    country_ref = pd.read_csv(os.path.join(raw_dir, "country_regions.csv"))

    metrics["raw_shapes"] = {
        "artwork_data.csv": {
            "rows": int(artworks.shape[0]),
            "cols": int(artworks.shape[1]),
            "missing_total": int(artworks.isna().sum().sum()),
            "duplicates": int(artworks.duplicated().sum()),
        },
        "artist_data.csv": {
            "rows": int(artists.shape[0]),
            "cols": int(artists.shape[1]),
            "missing_total": int(artists.isna().sum().sum()),
            "duplicates": int(artists.duplicated().sum()),
        },
        "country_regions.csv": {
            "rows": int(country_ref.shape[0]),
            "cols": int(country_ref.shape[1]),
            "missing_total": int(country_ref.isna().sum().sum()),
            "duplicates": int(country_ref.duplicated().sum()),
        },
    }

    metrics["missing_before"] = {
        "artworks_year": int(artworks["year"].isna().sum()),
        "artworks_acquisitionYear": int(artworks["acquisitionYear"].isna().sum()),
        "artworks_medium": int(artworks["medium"].isna().sum()),
        "artworks_width": int(artworks["width"].isna().sum()),
        "artworks_height": int(artworks["height"].isna().sum()),
        "artworks_depth": int(artworks["depth"].isna().sum()),
        "artworks_creditLine": int(artworks["creditLine"].isna().sum()),
        "artists_gender": int(artists["gender"].isna().sum()),
        "artists_yearOfBirth": int(artists["yearOfBirth"].isna().sum()),
        "artists_yearOfDeath": int(artists["yearOfDeath"].isna().sum()),
        "artists_placeOfBirth": int(artists["placeOfBirth"].isna().sum()),
    }

    # =========================================================================
    # 2. ПОПЕРЕДНЄ ОПРАЦЮВАННЯ (ОЧИЩЕННЯ) ДАНИХ
    # =========================================================================
    clean_log = {}

    # 2.1 Видалення потенційних дублікатів
    art_dup = int(artworks.duplicated().sum())
    art_id_dup = int(artworks.duplicated(subset=["accession_number"]).sum())
    artworks = artworks.drop_duplicates().copy()
    artists_dup = int(artists.duplicated().sum())
    artists = artists.drop_duplicates(subset=["id"]).copy()
    clean_log["artworks_exact_dups"] = art_dup
    clean_log["artworks_accession_dups"] = art_id_dup
    clean_log["artists_dups"] = artists_dup

    # 2.2 Очищення поля year (18 'no date', 1 'c.1997-9' -> 1997)
    year_non_num_before = int((artworks["year"].notna() & pd.to_numeric(artworks["year"], errors="coerce").isna()).sum())
    year_c1997_cnt = int((artworks["year"] == "c.1997-9").sum())
    year_nodate_cnt = int((artworks["year"] == "no date").sum())
    artworks["year_clean"] = (
        artworks["year"]
        .replace({"c.1997-9": "1997", "no date": np.nan})
    )
    artworks["year_clean"] = pd.to_numeric(artworks["year_clean"], errors="coerce")
    clean_log["year_non_numeric_total"] = year_non_num_before
    clean_log["year_parsed_c1997"] = year_c1997_cnt
    clean_log["year_nodate_to_nan"] = year_nodate_cnt

    # 2.3 Очищення width та height (видалення нечислових текстових міток, парсинг 'ea.316' -> 316)
    w_non_num = int((artworks["width"].notna() & pd.to_numeric(artworks["width"], errors="coerce").isna()).sum())
    h_non_num = int((artworks["height"].notna() & pd.to_numeric(artworks["height"], errors="coerce").isna()).sum())
    w_ea316 = int((artworks["width"] == "ea.316").sum())

    artworks["width_mm"] = pd.to_numeric(artworks["width"].replace({"ea.316": "316"}), errors="coerce")
    artworks["height_mm"] = pd.to_numeric(artworks["height"], errors="coerce")

    # Перевірка некоректних <= 0 розмірів
    w_nonpos = int((artworks["width_mm"] <= 0).sum())
    h_nonpos = int((artworks["height_mm"] <= 0).sum())
    artworks.loc[artworks["width_mm"] <= 0, "width_mm"] = np.nan
    artworks.loc[artworks["height_mm"] <= 0, "height_mm"] = np.nan

    clean_log["width_non_numeric_raw"] = w_non_num
    clean_log["width_ea316_recovered"] = w_ea316
    clean_log["height_non_numeric_raw"] = h_non_num
    clean_log["width_nonpos_fixed"] = w_nonpos
    clean_log["height_nonpos_fixed"] = h_nonpos

    # 2.4 Нормалізація текстових полів artists (gender, placeOfBirth -> birth_country_raw)
    gender_miss = int(artists["gender"].isna().sum())
    artists["gender_clean"] = artists["gender"].map({"Male": "Чоловіки", "Female": "Жінки"}).fillna("Не вказано / Колектив")
    artists["birth_country_raw"] = artists["placeOfBirth"].dropna().apply(lambda x: x.split(",")[-1].strip())
    clean_log["artists_gender_filled"] = gender_miss

    # 2.5 Очищення medium_clean (явне позначення пропусків)
    medium_miss = int(artworks["medium"].isna().sum())
    medium_miss_turner = int(artworks.loc[artworks["artistId"] == TURNER_ID, "medium"].isna().sum())
    medium_miss_non_turner = medium_miss - medium_miss_turner
    clean_log["medium_missing_total"] = medium_miss
    clean_log["medium_missing_turner"] = medium_miss_turner
    clean_log["medium_missing_non_turner"] = medium_miss_non_turner

    # =========================================================================
    # 3. ОБ'ЄДНАННЯ ПОВ'ЯЗАНИХ ТАБЛИЦЬ (3 ОБҐРУНТОВАНІ MERGE + CONCAT)
    # =========================================================================
    # Об'єднання 1: artworks + artists (LEFT JOIN по artistId = id, щоб не втратити 6 творів)
    artists_renamed = artists.rename(columns={
        "id": "artist_ref_id",
        "name": "artist_full_name",
        "url": "artist_url",
    })
    master = pd.merge(
        artworks,
        artists_renamed[["artist_ref_id", "artist_full_name", "gender", "gender_clean",
                         "yearOfBirth", "yearOfDeath", "placeOfBirth", "birth_country_raw"]],
        left_on="artistId",
        right_on="artist_ref_id",
        how="left",
    )
    matched_artists_rows = int(master["artist_ref_id"].notna().sum())
    unmatched_artists_rows = int(master["artist_ref_id"].isna().sum())
    master["gender_clean"] = master["gender_clean"].fillna("Не вказано / Колектив")

    # Об'єднання 2: master + country_regions (LEFT JOIN по birth_country_raw -> стандартизація країн і макрорегіонів)
    master = pd.merge(master, country_ref, on="birth_country_raw", how="left")
    master["country_ua"] = np.where(master["country_ua"].notna(), master["country_ua"], np.where(master["birth_country_raw"].isna(), "Не вказано", "Інші країни"))
    master["macro_region"] = np.where(master["macro_region"].notna(), master["macro_region"], np.where(master["birth_country_raw"].isna(), "Не вказано", "Інші регіони"))

    # =========================================================================
    # 4. СТВОРЕННЯ НОВИХ АНАЛІТИЧНИХ ОЗНАК (9 ОЗНАК)
    # =========================================================================
    raw_lag = master["acquisitionYear"] - master["year_clean"]
    neg_lag_cnt = int((raw_lag < 0).sum())
    clean_log["negative_acquisition_lag_count"] = neg_lag_cnt

    raw_age = np.where(master["artistRole"] == "artist", master["year_clean"] - master["yearOfBirth"], np.nan)
    implausible_age_cnt = int(((raw_age < 5) | (raw_age > 105)).sum())
    clean_log["implausible_artist_age_nulled"] = implausible_age_cnt

    master = master.assign(
        is_turner=lambda df: np.where(df["artistId"] == TURNER_ID, 1, 0),
        acquisition_lag_years=np.where(raw_lag >= 0, raw_lag, np.nan),
        artist_age_at_creation=np.where((raw_age >= 5) & (raw_age <= 105), raw_age, np.nan),
        area_m2=lambda df: (df["width_mm"] * df["height_mm"]) / 1_000_000.0,
        aspect_ratio=lambda df: df["width_mm"] / df["height_mm"],
        creation_decade=lambda df: (df["year_clean"] // 10) * 10,
        acquisition_decade=lambda df: (df["acquisitionYear"] // 10) * 10,
        medium_group=lambda df: df["medium"].apply(classify_medium),
        acquisition_channel=lambda df: df["creditLine"].apply(classify_acquisition_channel),
    )

    # Категоріальна ознака століття створення (pd.cut)
    master["creation_century"] = pd.cut(
        master["year_clean"],
        bins=[1500, 1699, 1799, 1899, 1999, 2020],
        labels=["XVI–XVII ст.", "XVIII ст.", "XIX ст.", "XX ст.", "XXI ст."],
    )

    # Категоріальна ознака формату твору за площею (pd.cut)
    master["size_category"] = pd.cut(
        master["area_m2"],
        bins=[0, 0.05, 0.25, 1.0, 4.0, np.inf],
        labels=["Мініатюрний (≤0,05 м²)", "Малий (0,05–0,25 м²)", "Середній (0,25–1 м²)",
                "Великий (1–4 м²)", "Монументальний (>4 м²)"],
    )

    # Об'єднання 3: формування збагаченої таблиці митців (artists + агреговані метрики з master + country_ref)
    artist_stats = master.groupby("artistId", as_index=False).agg(
        artworks_count=("id", "count"),
        first_work_year=("year_clean", "min"),
        last_work_year=("year_clean", "max"),
        first_acq_year=("acquisitionYear", "min"),
        median_area_m2=("area_m2", "median"),
        median_lag_years=("acquisition_lag_years", "median"),
        main_medium=("medium_group", lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else "Не вказано"),
    )
    artists_enriched = pd.merge(artists, country_ref, on="birth_country_raw", how="left")
    artists_enriched["country_ua"] = np.where(artists_enriched["country_ua"].notna(), artists_enriched["country_ua"], np.where(artists_enriched["birth_country_raw"].isna(), "Не вказано", "Інші країни"))
    artists_enriched["macro_region"] = np.where(artists_enriched["macro_region"].notna(), artists_enriched["macro_region"], np.where(artists_enriched["birth_country_raw"].isna(), "Не вказано", "Інші регіони"))
    artists_enriched = pd.merge(artists_enriched, artist_stats, left_on="id", right_on="artistId", how="left")
    artists_enriched["artworks_count"] = artists_enriched["artworks_count"].fillna(0).astype(int)

    metrics["clean_log"] = clean_log
    metrics["merge_audit"] = {
        "artworks_total": int(len(master)),
        "matched_to_artists": matched_artists_rows,
        "unmatched_to_artists": unmatched_artists_rows,
        "artists_enriched_rows": int(len(artists_enriched)),
        "artists_with_country_mapped": int(artists_enriched["country_ua"].isin(country_ref["country_ua"]).sum()),
        "artists_with_placeOfBirth": int(artists_enriched["placeOfBirth"].notna().sum()),
    }

    # Збереження очищених датасетів
    clean_cols_export = [
        "id", "accession_number", "artist", "artistId", "artistRole", "title",
        "year_clean", "acquisitionYear", "acquisition_lag_years", "artist_age_at_creation",
        "creation_century", "creation_decade", "acquisition_decade",
        "medium_group", "acquisition_channel", "width_mm", "height_mm", "area_m2", "size_category",
        "gender_clean", "country_ua", "macro_region", "is_turner",
    ]
    master[clean_cols_export].to_csv(os.path.join(proc_dir, "tate_artworks_clean.csv"), index=False)
    artists_enriched.to_csv(os.path.join(proc_dir, "tate_artists_enriched.csv"), index=False)

    # =========================================================================
    # 5. СТАТИСТИЧНИЙ ТА АНАЛІТИЧНИЙ АНАЛІЗ 
    # =========================================================================
    non_turner = master[master["is_turner"] == 0].copy()
    turner_cnt = int((master["is_turner"] == 1).sum())

    # 5.1 Порівняння «Уся колекція (з Тернером)» vs «Без спадщини В. Тернера» через pd.concat()
    def summarize_subset(df, label):
        return pd.DataFrame([{
            "subset": label,
            "artworks": int(len(df)),
            "unique_artists": int(df["artistId"].nunique()),
            "mean_works_per_artist": round(float(len(df) / df["artistId"].nunique()), 2),
            "median_works_per_artist": round(float(df.groupby("artistId")["id"].count().median()), 1),
            "year_median": round(float(df["year_clean"].median()), 0),
            "acq_year_median": round(float(df["acquisitionYear"].median()), 0),
            "lag_mean": round(float(df["acquisition_lag_years"].mean()), 2),
            "lag_median": round(float(df["acquisition_lag_years"].median()), 1),
            "area_mean_m2": round(float(df["area_m2"].mean()), 3),
            "area_median_m2": round(float(df["area_m2"].median()), 3),
            "female_share_known_pct": round(float((df["gender_clean"] == "Жінки").sum() / df["gender_clean"].isin(["Чоловіки", "Жінки"]).sum() * 100), 2),
        }])

    turner_comp = pd.concat([
        summarize_subset(master, "Уся колекція Tate (з В. Тернером)"),
        summarize_subset(non_turner, "Колекція без спадщини В. Тернера"),
    ], ignore_index=True)
    metrics["turner_comparison"] = turner_comp.to_dict(orient="records")

    metrics["kpi"] = {
        "total_artworks": int(len(master)),
        "total_artists_table": int(len(artists)),
        "unique_artists_in_artworks": int(master["artistId"].nunique()),
        "turner_artworks": turner_cnt,
        "turner_share_pct": round(float(turner_cnt / len(master) * 100), 2),
        "non_turner_artworks": int(len(non_turner)),
        "year_min": int(master["year_clean"].min()),
        "year_max": int(master["year_clean"].max()),
        "acq_year_min": int(master["acquisitionYear"].min()),
        "acq_year_max": int(master["acquisitionYear"].max()),
        "median_lag_all": round(float(master["acquisition_lag_years"].median()), 1),
        "median_lag_non_turner": round(float(non_turner["acquisition_lag_years"].median()), 1),
        "mean_lag_non_turner": round(float(non_turner["acquisition_lag_years"].mean()), 2),
        "median_area_all": round(float(master["area_m2"].median()), 4),
        "median_area_non_turner": round(float(non_turner["area_m2"].median()), 4),
        "mean_area_non_turner": round(float(non_turner["area_m2"].mean()), 4),
        "female_artists_cnt": int((artists["gender"] == "Female").sum()),
        "male_artists_cnt": int((artists["gender"] == "Male").sum()),
        "female_artists_pct_known": round(float((artists["gender"] == "Female").sum() / artists["gender"].isin(["Male", "Female"]).sum() * 100), 2),
        "female_artworks_non_turner_pct": round(float((non_turner["gender_clean"] == "Жінки").sum() / non_turner["gender_clean"].isin(["Чоловіки", "Жінки"]).sum() * 100), 2),
        "ukrainian_artists_cnt": int((artists_enriched["country_ua"] == "Україна").sum()),
        "ukrainian_artworks_cnt": int((master["country_ua"] == "Україна").sum()),
    }

    # 5.2 Описова статистика + аналіз викидів (IQR) на колекції без Тернера (та по повній для площі/лагу)
    stat_series = {
        "year_clean_non_turner": non_turner["year_clean"].dropna(),
        "acquisitionYear_non_turner": non_turner["acquisitionYear"].dropna(),
        "acquisition_lag_non_turner": non_turner["acquisition_lag_years"].dropna(),
        "artist_age_non_turner": non_turner["artist_age_at_creation"].dropna(),
        "area_m2_non_turner": non_turner["area_m2"].dropna(),
        "area_m2_all": master["area_m2"].dropna(),
    }
    desc_stats = {}
    outlier_impact = {}
    for k, s in stat_series.items():
        q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outs = s[(s < lo) | (s > hi)]
        no_out = s[(s >= lo) & (s <= hi)]
        desc_stats[k] = {
            "count": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "q1": round(float(q1), 3),
            "median": round(float(q2), 3),
            "q3": round(float(q3), 3),
            "max": round(float(s.max()), 3),
            "iqr": round(float(iqr), 3),
            "skew": round(float(s.skew()), 2),
        }
        outlier_impact[k] = {
            "upper_bound": round(float(hi), 3),
            "outlier_count": int(len(outs)),
            "outlier_pct": round(float(len(outs) / len(s) * 100), 2),
            "mean_with_outliers": round(float(s.mean()), 3),
            "mean_without_outliers": round(float(no_out.mean()), 3),
            "mean_shift_pct": round(float((s.mean() - no_out.mean()) / s.mean() * 100), 2) if s.mean() != 0 else 0.0,
        }
    metrics["descriptive_stats"] = desc_stats
    metrics["outlier_impact"] = outlier_impact

    # 5.3 Топ-10 митців (nlargest + rank)
    top_artists = master.groupby(["artistId", "artist", "gender_clean", "country_ua"], as_index=False).agg(
        artworks=("id", "count"),
        median_year=("year_clean", "median"),
        median_area_m2=("area_m2", "median"),
    ).sort_values("artworks", ascending=False).reset_index(drop=True)
    top_artists["share_all_pct"] = top_artists["artworks"] / len(master) * 100
    top_artists["rank"] = top_artists["artworks"].rank(ascending=False, method="min").astype(int)
    metrics["top10_artists"] = top_artists.head(10).round(3).to_dict(orient="records")

    # Концентрація колекції без Тернера (Топ-10, Топ-50, 1 робота на митця)
    nt_artist_counts = non_turner.groupby("artistId")["id"].count().sort_values(ascending=False)
    metrics["concentration_non_turner"] = {
        "top10_artists_share_pct": round(float(nt_artist_counts.head(10).sum() / len(non_turner) * 100), 2),
        "top50_artists_share_pct": round(float(nt_artist_counts.head(50).sum() / len(non_turner) * 100), 2),
        "single_work_artists_cnt": int((nt_artist_counts == 1).sum()),
        "single_work_artists_pct": round(float((nt_artist_counts == 1).sum() / len(nt_artist_counts) * 100), 2),
    }

    # 5.4 Техніки мистецтва (Питання 3): порівняння з Тернером і без нього + зведена таблиця (pivot_table: Техніка × Століття)
    med_all = master.groupby("medium_group").size().rename("count_all")
    med_nt = non_turner.groupby("medium_group").agg(
        count_nt=("id", "count"),
        median_area_m2=("area_m2", "median"),
        mean_area_m2=("area_m2", "mean"),
        median_lag=("acquisition_lag_years", "median"),
        median_year=("year_clean", "median"),
    )
    med_table = pd.concat([med_all, med_nt], axis=1).fillna(0).sort_values("count_nt", ascending=False).reset_index()
    med_table["share_all_pct"] = med_table["count_all"] / len(master) * 100
    med_table["share_nt_pct"] = med_table["count_nt"] / len(non_turner) * 100
    metrics["medium_summary"] = med_table.round(3).to_dict(orient="records")

    piv_med_cent = pd.pivot_table(
        non_turner[non_turner["medium_group"] != "Не вказано"],
        values="id",
        index="medium_group",
        columns="creation_century",
        aggfunc="count",
        fill_value=0,
        observed=False,
    )
    metrics["pivot_medium_century"] = piv_med_cent.to_dict()

    # Еволюція площі живопису по століттях + тест Манна-Уітні (XIX ст. vs XX–XXI ст.)
    paintings = non_turner[non_turner["medium_group"] == "Живопис (олія / акрил)"].dropna(subset=["area_m2", "creation_century"])
    paint_cent = paintings.groupby("creation_century", observed=True)["area_m2"].agg(["count", "median", "mean"]).round(3)
    metrics["painting_area_by_century"] = paint_cent.to_dict(orient="index")

    area_19 = non_turner[(non_turner["medium_group"] == "Живопис (олія / акрил)") & (non_turner["creation_century"] == "XIX ст.")]["area_m2"].dropna()
    area_20_21 = non_turner[(non_turner["medium_group"] == "Живопис (олія / акрил)") & (non_turner["creation_century"].isin(["XX ст.", "XXI ст."]))]["area_m2"].dropna()
    u_area, p_area = stats.mannwhitneyu(area_19, area_20_21, alternative="two-sided")
    metrics["test_painting_area_19_vs_20_21"] = {
        "n_19": int(len(area_19)), "median_19": round(float(area_19.median()), 3), "mean_19": round(float(area_19.mean()), 3),
        "n_20_21": int(len(area_20_21)), "median_20_21": round(float(area_20_21.median()), 3), "mean_20_21": round(float(area_20_21.mean()), 3),
        "mannwhitney_u": round(float(u_area), 1), "p_value": float(p_area),
    }

    # 5.5 Історична динаміка придбань (Питання 1) + resample/rolling за роками
    acq_ts = non_turner.dropna(subset=["acquisitionYear"]).copy()
    acq_ts["acq_dt"] = pd.to_datetime(acq_ts["acquisitionYear"].astype(int).astype(str) + "-01-01")
    yearly_nt = acq_ts.set_index("acq_dt").resample("YS").agg(
        acquisitions=("id", "count"),
        median_lag=("acquisition_lag_years", "median"),
        female_works=("gender_clean", lambda s: (s == "Жінки").sum()),
        known_gender_works=("gender_clean", lambda s: s.isin(["Чоловіки", "Жінки"]).sum()),
    )
    yearly_nt["year"] = yearly_nt.index.year
    yearly_nt["acq_rolling_10y"] = yearly_nt["acquisitions"].rolling(10, min_periods=1).mean()
    yearly_nt["female_share_pct"] = np.where(
        yearly_nt["known_gender_works"] > 0,
        yearly_nt["female_works"] / yearly_nt["known_gender_works"] * 100,
        np.nan,
    )
    yearly_nt["female_rolling_10y"] = yearly_nt["female_share_pct"].rolling(10, min_periods=3).mean()

    # Десятиліття придбання (1900–2010+) для таблиці й тренду жінок + міжнародних митців
    dec_nt = non_turner[non_turner["acquisition_decade"] >= 1900].groupby("acquisition_decade", as_index=False).agg(
        artworks=("id", "count"),
        unique_artists=("artistId", "nunique"),
        median_lag=("acquisition_lag_years", "median"),
        female_works=("gender_clean", lambda s: (s == "Жінки").sum()),
        known_gender=("gender_clean", lambda s: s.isin(["Чоловіки", "Жінки"]).sum()),
        non_uk_works=("country_ua", lambda s: (~s.isin(["Велика Британія", "Не вказано"])).sum()),
        known_country=("country_ua", lambda s: (s != "Не вказано").sum()),
    )
    dec_nt["female_share_pct"] = (dec_nt["female_works"] / dec_nt["known_gender"] * 100).round(2)
    dec_nt["non_uk_share_pct"] = (dec_nt["non_uk_works"] / dec_nt["known_country"] * 100).round(2)
    metrics["decade_acquisitions_1900_plus"] = dec_nt.round(2).to_dict(orient="records")

    peak_acq_yr = yearly_nt.loc[yearly_nt["acquisitions"].idxmax()]
    metrics["acquisition_highlights"] = {
        "turner_bequest_1856_count": int(((master["is_turner"] == 1) & (master["acquisitionYear"] == 1856)).sum()),
        "peak_non_turner_year": int(peak_acq_yr["year"]),
        "peak_non_turner_count": int(peak_acq_yr["acquisitions"]),
        "female_share_1900s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 1900, "female_share_pct"].iloc[0]),
        "female_share_1970s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 1970, "female_share_pct"].iloc[0]),
        "female_share_2000s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 2000, "female_share_pct"].iloc[0]),
        "female_share_2010s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 2010, "female_share_pct"].iloc[0]),
        "non_uk_share_1900s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 1900, "non_uk_share_pct"].iloc[0]),
        "non_uk_share_2000s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 2000, "non_uk_share_pct"].iloc[0]),
        "non_uk_share_2010s": float(dec_nt.loc[dec_nt["acquisition_decade"] == 2010, "non_uk_share_pct"].iloc[0]),
    }

    # 5.6 Гендерний, географічний аналіз та crosstab (Питання 4)
    # Crosstab: Стать × Канал надходження (%) без Тернера
    gen_sub = non_turner[non_turner["gender_clean"].isin(["Чоловіки", "Жінки"])].copy()
    ct_gen_chan = pd.crosstab(gen_sub["gender_clean"], gen_sub["acquisition_channel"], normalize="index") * 100
    metrics["crosstab_gender_channel_pct"] = ct_gen_chan.round(2).to_dict(orient="index")

    # Тест Манна-Уітні для лагу придбання: Чоловіки vs Жінки
    lag_m = gen_sub.loc[gen_sub["gender_clean"] == "Чоловіки", "acquisition_lag_years"].dropna()
    lag_f = gen_sub.loc[gen_sub["gender_clean"] == "Жінки", "acquisition_lag_years"].dropna()
    u_lag, p_lag = stats.mannwhitneyu(lag_m, lag_f, alternative="two-sided")
    metrics["test_lag_male_vs_female"] = {
        "n_male": int(len(lag_m)), "median_male": round(float(lag_m.median()), 1), "mean_male": round(float(lag_m.mean()), 2),
        "n_female": int(len(lag_f)), "median_female": round(float(lag_f.median()), 1), "mean_female": round(float(lag_f.mean()), 2),
        "mannwhitney_u": round(float(u_lag), 1), "p_value": float(p_lag),
    }

    # Географія: митці та твори за країнами й макрорегіонами
    country_stats = artists_enriched[artists_enriched["country_ua"] != "Не вказано"].groupby(
        ["country_ua", "macro_region"], as_index=False
    ).agg(
        artists_cnt=("id", "count"),
        female_artists=("gender_clean", lambda s: (s == "Жінки").sum()),
        artworks_total=("artworks_count", "sum"),
    ).sort_values("artists_cnt", ascending=False).reset_index(drop=True)
    country_stats["artists_share_pct"] = country_stats["artists_cnt"] / country_stats["artists_cnt"].sum() * 100
    country_stats["female_artists_pct"] = country_stats["female_artists"] / country_stats["artists_cnt"] * 100
    metrics["top15_countries_artists"] = country_stats.head(15).round(2).to_dict(orient="records")

    region_stats = artists_enriched.groupby("macro_region", as_index=False).agg(
        artists_cnt=("id", "count"),
        female_artists=("gender_clean", lambda s: (s == "Жінки").sum()),
        artworks_total=("artworks_count", "sum"),
    ).sort_values("artists_cnt", ascending=False).reset_index(drop=True)
    region_stats["artists_share_pct"] = region_stats["artists_cnt"] / region_stats["artists_cnt"].sum() * 100
    metrics["region_summary"] = region_stats.round(2).to_dict(orient="records")

    # Українські митці у колекції Tate (детальний перелік для розділу географії)
    ua_df = artists_enriched[artists_enriched["country_ua"] == "Україна"].sort_values("artworks_count", ascending=False)
    metrics["ukrainian_artists_list"] = ua_df[["name", "gender_clean", "dates", "placeOfBirth", "artworks_count"]].to_dict(orient="records")

    # 5.7 Кореляційний аналіз (Пірсон і Спірмен, Питання 5) на вибірці без Тернера
    corr_cols = ["year_clean", "acquisitionYear", "acquisition_lag_years",
                 "artist_age_at_creation", "width_mm", "height_mm", "area_m2"]
    corr_df = non_turner[corr_cols].dropna()
    corr_spearman = corr_df.corr(method="spearman").round(3)
    corr_pearson = corr_df.corr(method="pearson").round(3)
    metrics["corr_n"] = int(len(corr_df))
    metrics["corr_spearman"] = corr_spearman.to_dict()
    metrics["corr_pearson"] = corr_pearson.to_dict()

    # =========================================================================
    # 6. ЕКСПОРТ ДАНИХ ДЛЯ TABLEAU PUBLIC ТА EXCEL
    # =========================================================================
    tableau_df = master[[
        "id", "artist", "artistRole", "title", "year_clean", "acquisitionYear",
        "acquisition_lag_years", "artist_age_at_creation", "creation_century",
        "acquisition_decade", "medium_group", "acquisition_channel",
        "width_mm", "height_mm", "area_m2", "size_category",
        "gender_clean", "country_ua", "macro_region", "is_turner"
    ]].copy()
    tableau_df["turner_flag_ua"] = np.where(tableau_df["is_turner"] == 1, "Спадщина В. Тернера", "Інші митці колекції")
    tableau_df.to_csv(os.path.join(exp_dir, "tableau_tate_artworks.csv"), index=False)
    yearly_nt.reset_index(drop=True).round(2).to_csv(os.path.join(exp_dir, "tableau_yearly_dynamics.csv"), index=False)
    country_stats.round(2).to_csv(os.path.join(exp_dir, "tableau_country_stats.csv"), index=False)
    dec_nt.round(2).to_csv(os.path.join(exp_dir, "tableau_decade_trends.csv"), index=False)

    with pd.ExcelWriter(os.path.join(exp_dir, "tate_summary_tables.xlsx"), engine="openpyxl") as writer:
        turner_comp.to_excel(writer, sheet_name="Turner_vs_NonTurner", index=False)
        med_table.round(3).to_excel(writer, sheet_name="Mediums", index=False)
        piv_med_cent.to_excel(writer, sheet_name="Pivot_Medium_Century")
        dec_nt.round(2).to_excel(writer, sheet_name="Decades_1900_2013", index=False)
        country_stats.head(25).round(2).to_excel(writer, sheet_name="Top_Countries", index=False)
        ct_gen_chan.round(2).to_excel(writer, sheet_name="Crosstab_Gender_Channel")
        corr_spearman.to_excel(writer, sheet_name="Spearman_Corr")

    # =========================================================================
    # 7. ВІЗУАЛІЗАЦІЇ MATPLOTLIB & SEABORN 
    # =========================================================================

    # --- FIG 1: Гістограми розподілу часового лагу придбання та площі творів (без Тернера) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    lag_sub = non_turner.loc[non_turner["acquisition_lag_years"] <= 150, "acquisition_lag_years"].dropna()
    sns.histplot(lag_sub, bins=38, kde=True, color="#2874A6", edgecolor="white", alpha=0.84, ax=axes[0])
    axes[0].axvline(non_turner["acquisition_lag_years"].mean(), color="#C0392B", linestyle="--", linewidth=2,
                    label=f"Середнє: {non_turner['acquisition_lag_years'].mean():.1f} р.")
    axes[0].axvline(non_turner["acquisition_lag_years"].median(), color="#117A65", linestyle="-", linewidth=2,
                    label=f"Медіана: {non_turner['acquisition_lag_years'].median():.1f} р.")
    axes[0].set_title("Часовий лаг між створенням і придбанням (≤150 р.)", fontsize=11.3, fontweight="bold", pad=10)
    axes[0].set_xlabel("Лаг придбання (acquisitionYear − year), років", fontsize=10)
    axes[0].set_ylabel("Кількість творів, шт.", fontsize=10)
    axes[0].legend(frameon=True, facecolor="white", fontsize=9.5)

    p95_area = non_turner["area_m2"].quantile(0.95)
    area_sub = non_turner.loc[non_turner["area_m2"] <= p95_area, "area_m2"].dropna()
    sns.histplot(area_sub, bins=40, kde=True, color="#117A65", edgecolor="white", alpha=0.84, ax=axes[1])
    axes[1].axvline(non_turner["area_m2"].mean(), color="#C0392B", linestyle="--", linewidth=2,
                    label=f"Середнє (усі): {non_turner['area_m2'].mean():.2f} м²")
    axes[1].axvline(non_turner["area_m2"].median(), color="#1B4F72", linestyle="-", linewidth=2,
                    label=f"Медіана: {non_turner['area_m2'].median():.2f} м²")
    axes[1].set_title("Розподіл площі творів мистецтва (до 95-го перцентиля)", fontsize=11.3, fontweight="bold", pad=10)
    axes[1].set_xlabel("Площа твору, м²", fontsize=10)
    axes[1].set_ylabel("Кількість творів, шт.", fontsize=10)
    axes[1].legend(frameon=True, facecolor="white", fontsize=9.5)

    fig.suptitle("Розподіл ключових числових показників колекції Tate (без спадщини В. Тернера)", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_distributions.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 2: Ефект В. Тернера — Топ-8 митців та зсув структури художніх технік ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # 2a: Топ-8 митців (лог-шкала для наочності колосального відриву Тернера)
    top8 = top_artists.head(8).sort_values("artworks", ascending=True)
    short_names = [n.split(",")[0] + (" (Тернер)" if "Turner" in n else "") for n in top8["artist"]]
    bar_colors = ["#C0392B" if "Turner" in n else "#2874A6" for n in top8["artist"]]
    axes[0].barh(short_names, top8["artworks"], color=bar_colors, alpha=0.9)
    axes[0].set_xscale("log")
    axes[0].set_xlim(100, 140000)
    for i, val in enumerate(top8["artworks"]):
        axes[0].text(val * 1.15, i, f"{val:,}".replace(",", " "), va="center", fontsize=8.8,
                     fontweight="bold" if val > 10000 else "normal",
                     color="#922B21" if val > 10000 else "#1B4F72")
    axes[0].set_title("Топ-8 митців за кількістю робіт (лог-шкала)", fontsize=11.3, fontweight="bold", pad=10)
    axes[0].set_xlabel("Кількість творів у колекції (лог. шкала)", fontsize=10)

    # 2b: Порівняння структури технік (%): Уся колекція vs Без Тернера
    med_p = med_table[med_table["medium_group"] != "Не вказано"].sort_values("share_nt_pct", ascending=True)
    y_m = np.arange(len(med_p))
    hb = 0.37
    axes[1].barh(y_m + hb/2, med_p["share_all_pct"], height=hb, color="#AED6F1", label="Уся колекція (з В. Тернером)")
    axes[1].barh(y_m - hb/2, med_p["share_nt_pct"], height=hb, color="#1B4F72", label="Без В. Тернера")
    axes[1].set_yticks(y_m)
    axes[1].set_yticklabels(med_p["medium_group"], fontsize=9.2)
    axes[1].set_xlim(0, max(med_p["share_all_pct"].max(), med_p["share_nt_pct"].max()) + 10)
    for i, (sa, sn) in enumerate(zip(med_p["share_all_pct"], med_p["share_nt_pct"])):
        axes[1].text(sa + 0.6, i + hb/2, f"{sa:.1f}%", va="center", fontsize=8.2, color="#2E86C1")
        axes[1].text(sn + 0.6, i - hb/2, f"{sn:.1f}%", va="center", fontsize=8.2, color="#1B4F72", fontweight="bold")
    axes[1].set_title("Як викид В. Тернера (56,9%) змінює структуру технік", fontsize=11.3, fontweight="bold", pad=10)
    axes[1].set_xlabel("Частка у відповідній вибірці, %", fontsize=10)
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    fig.suptitle("Аномальна концентрація колекції Tate та вплив спадщини Вільяма Тернера", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_turner_effect.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 3: Лінійний графік динаміки придбань за роками (1823–2013) + ковзне середнє ---
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    yr_plot = yearly_nt[yearly_nt["year"] >= 1840].copy()
    ax.bar(yr_plot["year"], yr_plot["acquisitions"], color="#AED6F1", alpha=0.75, width=0.85, label="Річні придбання (без В. Тернера), шт.")
    ax.plot(yr_plot["year"], yr_plot["acq_rolling_10y"], color="#1B4F72", linewidth=2.5, label="Ковзне середнє (10 років), шт.")

    # Позначка про 1856 Turner Bequest та пікові роки
    ax.axvline(1856, color="#C0392B", linestyle=":", linewidth=1.6, alpha=0.85)
    ax.text(1858, yr_plot["acquisitions"].max() * 0.88,
            f"1856: Turner Bequest\n({metrics['acquisition_highlights']['turner_bequest_1856_count']:,} робіт,\nвинесено за масштаб)".replace(",", " "),
            fontsize=8.6, color="#922B21", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor="#E6B0AA"))

    pk_y = metrics["acquisition_highlights"]["peak_non_turner_year"]
    pk_c = metrics["acquisition_highlights"]["peak_non_turner_count"]
    ax.annotate(
        f"Пік без Тернера:\n{pk_y} р. ({pk_c:,} робіт)".replace(",", " "),
        xy=(pk_y, pk_c), xytext=(pk_y - 38, pk_c * 0.85),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.4),
        fontsize=9, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor="#AED6F1"),
    )

    ax.set_title("Історична динаміка поповнення колекції Tate (1840–2013 рр., без спадщини В. Тернера)", fontsize=12.8, fontweight="bold", pad=12)
    ax.set_xlabel("Рік придбання твору музеєм", fontsize=10.5)
    ax.set_ylabel("Кількість придбаних творів за рік, шт.", fontsize=10.5)
    ax.set_xlim(1840, 2016)
    ax.set_ylim(0, pk_c * 1.15)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_acquisition_timeline.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 4: Boxplot площі творів за художніми техніками та еволюція живопису за століттями ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    top_meds_box = [
        "Рисунок (графіт / туш / крейда)", "Акварель / Гуаш / Пастель",
        "Фотографія", "Друкована графіка (естамп)",
        "Скульптура / Інсталяція / Об'єкт", "Живопис (олія / акрил)"
    ]
    med_short = {
        "Рисунок (графіт / туш / крейда)": "Рисунок",
        "Акварель / Гуаш / Пастель": "Акварель /\nгуаш",
        "Фотографія": "Фотографія",
        "Друкована графіка (естамп)": "Естамп /\nграфіка",
        "Скульптура / Інсталяція / Об'єкт": "Скульптура /\nоб'єкт",
        "Живопис (олія / акрил)": "Живопис\n(олія/акрил)",
    }
    box_df = non_turner[non_turner["medium_group"].isin(top_meds_box)].dropna(subset=["area_m2"]).copy()
    box_df["med_short"] = box_df["medium_group"].map(med_short)
    order_b = [med_short[m] for m in top_meds_box]

    sns.boxplot(
        data=box_df, x="med_short", y="area_m2", order=order_b,
        palette="YlGnBu", width=0.56,
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor="#C0392B", alpha=0.3, linestyle="none"),
        ax=axes[0],
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Площа творів за художніми техніками (лог-шкала)", fontsize=11.3, fontweight="bold", pad=10)
    axes[0].set_xlabel("Категорія художньої техніки", fontsize=10)
    axes[0].set_ylabel("Площа твору, м² (лог. шкала)", fontsize=10)

    # 4b: Boxplot площі живопису за століттями (XVI-XVII -> XXI)
    paint_box = paintings.copy()
    sns.boxplot(
        data=paint_box, x="creation_century", y="area_m2",
        palette="Blues", width=0.52,
        flierprops=dict(marker="o", markersize=2.8, markerfacecolor="#C0392B", alpha=0.35, linestyle="none"),
        ax=axes[1],
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Еволюція площі живопису (олія/акрил) за століттями", fontsize=11.3, fontweight="bold", pad=10)
    axes[1].set_xlabel("Століття створення твору", fontsize=10)
    axes[1].set_ylabel("Площа полотна, м² (лог. шкала)", fontsize=10)
    axes[1].tick_params(axis="x", rotation=18)

    fig.suptitle("Фізичні параметри творів мистецтва та монументалізація сучасного живопису", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_area_boxplots.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 5: Теплова карта кореляційної матриці Спірмена ---
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    labels_ua = {
        "year_clean": "Рік створення",
        "acquisitionYear": "Рік придбання",
        "acquisition_lag_years": "Лаг придбання (р.)",
        "artist_age_at_creation": "Вік митця (р.)",
        "width_mm": "Ширина (мм)",
        "height_mm": "Висота (мм)",
        "area_m2": "Площа (м²)",
    }
    corr_ren = corr_spearman.rename(index=labels_ua, columns=labels_ua)
    mask = np.triu(np.ones_like(corr_ren, dtype=bool), k=1)
    sns.heatmap(
        corr_ren, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-0.9, vmax=0.9, linewidths=0.8, square=True,
        cbar_kws={"shrink": 0.8, "label": "Коефіцієнт кореляції Спірмена (ρ)"},
        annot_kws={"size": 10, "weight": "bold"}, ax=ax,
    )
    n_fmt = f"{len(corr_df):,}".replace(",", " ")
    ax.set_title(f"Кореляційна матриця Спірмена (без В. Тернера, n = {n_fmt})", fontsize=12.6, fontweight="bold", pad=14)
    plt.xticks(rotation=30, ha="right", fontsize=9.8)
    plt.yticks(rotation=0, fontsize=9.8)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_correlation_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 6: Гендерний тренд у закупівлях (1900–2013) + Топ-12 міжнародних країн походження ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # 6a: Частка жінок та іноземних (non-UK) митців у придбаннях по десятиліттях
    dec_labels = [f"{int(d)}s" for d in dec_nt["acquisition_decade"]]
    x_d = np.arange(len(dec_nt))
    axes[0].plot(x_d, dec_nt["female_share_pct"], color="#C0392B", marker="o", linewidth=2.5, markersize=6.5, label="Частка творів жінок-мисткинь, %")
    axes[0].plot(x_d, dec_nt["non_uk_share_pct"], color="#1B4F72", marker="s", linestyle="--", linewidth=2.3, markersize=6, label="Частка творів небританських митців, %")
    for i, (fv, nv) in enumerate(zip(dec_nt["female_share_pct"], dec_nt["non_uk_share_pct"])):
        if i in (0, 5, 7, 10, 11):
            axes[0].annotate(f"{fv:.1f}%", (i, fv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.3, color="#922B21", fontweight="bold")
            y_off_n = -14 if i == 7 else 7
            axes[0].annotate(f"{nv:.1f}%", (i, nv), xytext=(0, y_off_n), textcoords="offset points", ha="center", fontsize=8.3, color="#1B4F72", fontweight="bold")
    axes[0].set_xticks(x_d)
    axes[0].set_xticklabels(dec_labels, rotation=35, ha="right", fontsize=9)
    axes[0].set_ylim(0, max(dec_nt["non_uk_share_pct"].max(), dec_nt["female_share_pct"].max()) + 12)
    axes[0].set_title("Інклюзивність та інтернаціоналізація закупівель (1900–2013)", fontsize=11.3, fontweight="bold", pad=10)
    axes[0].set_xlabel("Десятиліття придбання твору галереєю", fontsize=10)
    axes[0].set_ylabel("Частка у придбаннях десятиліття, %", fontsize=10)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    # 6b: Топ-12 країн народження митців за межами Великої Британії (підсвітимо також Україну, якщо в Топ-20)
    intl = country_stats[country_stats["country_ua"] != "Велика Британія"].copy()
    top11_intl = intl.head(11)
    ua_row = intl[intl["country_ua"] == "Україна"]
    intl_plot = pd.concat([top11_intl, ua_row]).drop_duplicates(subset=["country_ua"]).sort_values("artists_cnt", ascending=True)
    c_cols = ["#D4AC0D" if c == "Україна" else "#2874A6" for c in intl_plot["country_ua"]]
    axes[1].barh(intl_plot["country_ua"], intl_plot["artists_cnt"], color=c_cols, alpha=0.9)
    for i, val in enumerate(intl_plot["artists_cnt"]):
        axes[1].text(val + 4, i, f"{val}", va="center", fontsize=8.6,
                     fontweight="bold" if intl_plot["country_ua"].iloc[i] == "Україна" else "normal",
                     color="#9A7D0A" if intl_plot["country_ua"].iloc[i] == "Україна" else "#1B4F72")
    axes[1].set_xlim(0, intl_plot["artists_cnt"].max() * 1.15)
    axes[1].set_title("Провідні країни народження митців (поза В. Британією) + Україна", fontsize=10.8, fontweight="bold", pad=10)
    axes[1].set_xlabel("Кількість унікальних митців у каталозі, осіб", fontsize=10)

    fig.suptitle("Гендерна та географічна трансформація колекції Tate Gallery", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig6_gender_geography.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # --- FIG 7: Scatterplot (Рік створення vs Лаг придбання) + Канали надходження за статтю ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    sc_df = non_turner.dropna(subset=["year_clean", "acquisition_lag_years"]).copy()
    sc_df = sc_df[sc_df["year_clean"] >= 1700]
    sc_sample = sc_df.sample(n=min(5000, len(sc_df)), random_state=42)
    axes[0].scatter(sc_sample["year_clean"], sc_sample["acquisition_lag_years"],
                    c="#2874A6", alpha=0.14, s=12, edgecolors="none")

    # Медіанний тренд по десятиліттях створення
    dec_lag = sc_df.groupby("creation_decade")["acquisition_lag_years"].agg(["median", "count"]).reset_index()
    dec_lag = dec_lag[dec_lag["count"] >= 25]
    axes[0].plot(dec_lag["creation_decade"] + 5, dec_lag["median"], color="#C0392B", marker="o",
                 linewidth=2.5, markersize=5, label="Медіанний лаг за десятиліттям")
    axes[0].set_title("Скорочення лагу потрапляння творів до музею (1700–2012)", fontsize=11.2, fontweight="bold", pad=10)
    axes[0].set_xlabel("Рік створення твору", fontsize=10)
    axes[0].set_ylabel("Лаг придбання (років від створення)", fontsize=10)
    axes[0].set_ylim(-5, 310)
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", fontsize=9)

    # 7b: Структура каналів надходження для чоловіків та жінок (crosstab)
    ch_order = ["Дарунок (Gift / Presented)", "Придбання (Purchase)", "Заповіт / Бенефіція", "Інше", "Передача з іншої установи"]
    ch_short = ["Дарунок", "Придбання", "Заповіт", "Інше", "Передача"]
    ct_m = [ct_gen_chan.loc["Чоловіки", c] if c in ct_gen_chan.columns else 0 for c in ch_order]
    ct_f = [ct_gen_chan.loc["Жінки", c] if c in ct_gen_chan.columns else 0 for c in ch_order]
    x_c = np.arange(len(ch_short))
    wb = 0.37
    b1 = axes[1].bar(x_c - wb/2, ct_m, width=wb, color="#2874A6", label="Чоловіки")
    b2 = axes[1].bar(x_c + wb/2, ct_f, width=wb, color="#C0392B", label="Жінки")
    for bars_g in (b1, b2):
        for b in bars_g:
            h = b.get_height()
            if h >= 1.0:
                axes[1].text(b.get_x() + b.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels(ch_short, fontsize=9.2)
    axes[1].set_ylim(0, max(max(ct_m), max(ct_f)) + 11)
    axes[1].set_title("Канали надходження творів за статтю митця (%)", fontsize=11.2, fontweight="bold", pad=10)
    axes[1].set_ylabel("Частка у групі, %", fontsize=10)
    axes[1].legend(frameon=True, facecolor="white", fontsize=9)

    fig.suptitle("Стратегія формування колекції: часовий лаг та канали надходження", fontsize=13.2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig7_lag_channels.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # ========================================================================='

    with open(os.path.join(exp_dir, "tate_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("Tate pipeline completed successfully!")
    return metrics


if __name__ == "__main__":
    run_pipeline(".")
