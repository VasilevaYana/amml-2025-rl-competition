import pandas as pd
import numpy as np
import lightgbm as lgb
import os

def create_submission():
    """
    Основная функция для генерации файла submission.csv.
    Эта функция будет вызвана при запуске Docker-контейнера.
    """
    print("--- Запуск финального пайплайна: Ансамблирование лучших моделей ---")

    # --- 1. Загрузка данных из папки /data ---
    print("1. Загрузка данных...")
    try:
        train_df = pd.read_csv('data/train.csv')
        test_df = pd.read_csv('data/test.csv')
    except FileNotFoundError:
        print("Ошибка: Файлы train.csv или test.csv не найдены в папке /data.")
        print("Пожалуйста, убедитесь, что данные лежат в правильной директории.")
        return

    # --- 2. Подготовка данных и определение параметров ---
    print("2. Подготовка данных и определение гиперпараметров...")
    train_processed = train_df.copy()
    test_processed = test_df.copy()

    categorical_features = ['zip_code', 'channel', 'history_segment']
    for col in categorical_features:
        train_processed[col] = train_processed[col].astype('category')
        test_processed[col] = test_processed[col].astype('category')

    features = [col for col in train_processed.columns if col not in ['id', 'visit', 'segment']]
    actions = ['Mens E-Mail', 'Womens E-Mail', 'No E-Mail']

    # Лучшие параметры, найденные с помощью Optuna (из вашего исследования)
    best_params = {
        'n_estimators': 101,
        'learning_rate': 0.01125,
        'num_leaves': 50,
        'max_depth': 7,
        'min_child_samples': 99,
        'reg_alpha': 0.1808,
        'reg_lambda': 0.0777,
        'objective': 'binary',
        'n_jobs': -1,
        'verbose': -1
    }
    best_temperature = 0.01084

    # --- 3. Обучение ансамбля ---
    N_ENSEMBLE = 5  # Количество моделей в ансамбле
    ensemble_policies = []

    print(f"3. Обучение ансамбля из {N_ENSEMBLE} моделей...")

    for i in range(N_ENSEMBLE):
        print(f"  - Обучение модели {i + 1}/{N_ENSEMBLE}...")

        current_params = best_params.copy()
        current_params['random_state'] = 42 + i  # Меняем сид для разнообразия моделей

        final_models = {}
        for action in actions:
            action_full_train_data = train_processed[train_processed['segment'] == action]
            X_train_full, y_train_full = action_full_train_data[features], action_full_train_data['visit']

            model = lgb.LGBMClassifier(**current_params)
            model.fit(X_train_full, y_train_full, categorical_feature=categorical_features)
            final_models[action] = model

        # --- Генерация политики для этой модели ---
        rewards_test = {}
        for action, model in final_models.items():
            rewards_test[action] = model.predict_proba(test_processed[features])[:, 1]
        rewards_df_test = pd.DataFrame(rewards_test)

        def softmax(x, temperature=1.0):
            x = x / temperature
            e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
            return e_x / e_x.sum(axis=1, keepdims=True)

        policy_probs = softmax(rewards_df_test.values, temperature=best_temperature)
        ensemble_policies.append(policy_probs)

    print("4. Ансамблирование завершено. Усреднение политик...")
    final_policy = np.mean(ensemble_policies, axis=0)

    # --- 5. Создание и сохранение финального сабмита ---
    print("5. Создание и сохранение submission.csv...")
    submission_df_final = pd.DataFrame({
        'id': test_df['id'],
        'p_mens_email': final_policy[:, 0],
        'p_womens_email': final_policy[:, 1],
        'p_no_email': final_policy[:, 2]
    })

    # Создаем папку 'results', если она не существует
    os.makedirs('results', exist_ok=True)
    
    # Сохраняем файл в папку 'results'
    submission_path = 'results/submission.csv'
    submission_df_final.to_csv(submission_path, index=False)
    
    print(f"--- Файл submission.csv успешно сохранен в папку {submission_path}! ---")


if __name__ == '__main__':
    create_submission()