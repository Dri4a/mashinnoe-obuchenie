import pandas as pd
from pathlib import Path


data = pd.read_csv(Path(__file__).with_name("titanic_train.csv"), index_col="PassengerId")

print("1.")
print(data["Sex"].value_counts())
print()

print("2.")
print(data["Pclass"].value_counts().sort_index())
print(pd.crosstab(data["Sex"], data["Pclass"]))
print("Людей второго класса:", data[data["Pclass"] == 2].shape[0])
print()

print("3.")
print("Медиана Fare:", round(data["Fare"].median(), 2))
print("Стандартное отклонение Fare:", round(data["Fare"].std(), 2))
print()

print("4.")
age_by_survival = data.groupby("Survived")["Age"].mean()
print(age_by_survival)
print("Ответ:", "Да" if age_by_survival[1] > age_by_survival[0] else "Нет")
print()

print("5.")
young_survived = data[data["Age"] < 30]["Survived"].mean() * 100
old_survived = data[data["Age"] > 60]["Survived"].mean() * 100
print("Моложе 30:", round(young_survived, 1))
print("Старше 60:", round(old_survived, 1))
print()

print("6.")
survival_by_sex = data.groupby("Sex")["Survived"].mean() * 100
print("Мужчины:", round(survival_by_sex["male"], 1))
print("Женщины:", round(survival_by_sex["female"], 1))
print("Ответ:", "Да" if survival_by_sex["female"] > survival_by_sex["male"] else "Нет")
print()

print("7.")
male_names = data[data["Sex"] == "male"]["Name"]
first_names = male_names.str.extract(r",\s*\w+\.\s*([A-Za-z]+)")[0]
print(first_names.value_counts().head())
print("Самое популярное имя:", first_names.value_counts().idxmax())
print()

print("8.")
age_by_class_and_sex = data.pivot_table(values="Age", index="Pclass", columns="Sex", aggfunc="mean")
print(age_by_class_and_sex)
print("Мужчины 1 класса старше 40:", age_by_class_and_sex.loc[1, "male"] > 40)
print("Женщины 1 класса старше 40:", age_by_class_and_sex.loc[1, "female"] > 40)
print("Мужчины всех классов старше женщин того же класса:", (age_by_class_and_sex["male"] > age_by_class_and_sex["female"]).all())
print("Возраст уменьшается от 1 класса к 3:", data.groupby("Pclass")["Age"].mean().is_monotonic_decreasing)