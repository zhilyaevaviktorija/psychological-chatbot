import pandas as pd

path = "data/raw/client_diary.csv"

# Перебираем разделители и кодировки, чтобы найти рабочую комбинацию
for sep in ["\t", ",", ";"]:
    for enc in ["utf-8-sig", "utf-8", "cp1251"]:
        try:
            df = pd.read_csv(path, sep=sep, encoding=enc)
            if len(df.columns) >= 5:  # у нас 8 колонок, значит это наш разделитель
                print(f"sep={repr(sep)}, encoding={enc}")
                print(f"Строк: {len(df)}, колонок: {len(df.columns)}")
                print(f"Колонки: {df.columns.tolist()}")
                print("\nПервые 2 строки:")
                print(df.head(2).to_string())
                print("\nУникальных text_id:", df[df.columns[0]].nunique())
                print("\nПропуски:")
                print(df.isnull().sum())
                
                # Проверка весов
                if "weight_base" in df.columns:
                    print("\nСтатистика weight_base:")
                    print(df["weight_base"].describe())
                    print(f"Пропуски в weight_base: {df['weight_base'].isnull().sum()}")
                    print(f"Диапазон весов: {df['weight_base'].min()} - {df['weight_base'].max()}")
                
                raise SystemExit  # нашли — выходим
        except SystemExit:
            raise
        except Exception as e:
            print(f"sep={repr(sep)}, encoding={enc}: {type(e).__name__}")