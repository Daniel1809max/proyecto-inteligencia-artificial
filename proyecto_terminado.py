# ===== CONFIGURACIÓN INICIAL =====
try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.datasets import make_classification
    from sklearn.preprocessing import LabelEncoder
    from sklearn.feature_selection import RFECV
    
    # Intentar importar seaborn, si no está disponible, usar matplotlib
    try:
        import seaborn as sns
        sns.set_palette("husl")
        HAS_SEABORN = True
    except ImportError:
        print("⚠️  Seaborn no está instalado. Usando matplotlib para gráficos.")
        HAS_SEABORN = False
    
    # Algoritmos de boosting - importar con manejo de errores
    try:
        import xgboost as xgb
        HAS_XGBOOST = True
    except ImportError:
        print("❌ XGBoost no está instalado. Instala con: pip install xgboost")
        HAS_XGBOOST = False
    
    try:
        import lightgbm as lgb
        HAS_LIGHTGBM = True
    except ImportError:
        print("❌ LightGBM no está instalado. Instala con: pip install lightgbm")
        HAS_LIGHTGBM = False
    
    try:
        from catboost import CatBoostClassifier
        HAS_CATBOOST = True
    except ImportError:
        print("❌ CatBoost no está instalado. Instala con: pip install catboost")
        HAS_CATBOOST = False
    
    try:
        from skopt import BayesSearchCV
        HAS_SKOPT = True
    except ImportError:
        print("⚠️  scikit-optimize no está instalado. Usando RandomizedSearch en su lugar.")
        HAS_SKOPT = False

except ImportError as e:
    print(f"❌ Error crítico de importación: {e}")
    print("Instala las dependencias básicas con: pip install numpy pandas matplotlib scikit-learn")
    exit()

# Configuración de visualización
plt.style.use('default')

# ===== 1. PREPARACIÓN DE DATOS =====
def crear_dataset_ejemplo():
    """Crear dataset sintético para pruebas"""
    # Dataset sintético numérico
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Convertir a DataFrame
    feature_names = [f'feature_{i}' for i in range(20)]
    df = pd.DataFrame(X, columns=feature_names)
    
    # Agregar características categóricas
    df['categoria_1'] = np.random.choice(['A', 'B', 'C'], size=1000)
    df['categoria_2'] = np.random.choice(['X', 'Y'], size=1000)
    
    # Codificar variables categóricas
    le1 = LabelEncoder()
    le2 = LabelEncoder()
    df['categoria_1'] = le1.fit_transform(df['categoria_1'])
    df['categoria_2'] = le2.fit_transform(df['categoria_2'])
    
    return df, y

print("📊 Creando dataset de ejemplo...")
X, y = crear_dataset_ejemplo()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Datos preparados - Entrenamiento: {X_train.shape}, Prueba: {X_test.shape}")

# ===== 2. XGBOOST =====
def xgboost_basico(X_train, X_test, y_train, y_test):
    """Implementación básica de XGBoost"""
    if not HAS_XGBOOST:
        return None, None
    
    print("🚀 Entrenando XGBoost básico...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ XGBoost - Precisión básica: {accuracy:.4f}")
    return model, y_pred

def xgboost_optimizado(X_train, X_test, y_train, y_test):
    """Optimización con GridSearchCV"""
    if not HAS_XGBOOST:
        return None, None
    
    print("🔍 Optimizando XGBoost con GridSearch...")
    param_grid = {
        'max_depth': [3, 6],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [100, 150]
    }
    
    xgb_model = xgb.XGBClassifier(random_state=42)
    
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"📋 Mejores parámetros: {grid_search.best_params_}")
    print(f"✅ XGBoost - Precisión optimizada: {accuracy:.4f}")
    
    return best_model, y_pred

# ===== 3. LIGHTGBM =====
def lightgbm_basico(X_train, X_test, y_train, y_test):
    """Implementación básica de LightGBM"""
    if not HAS_LIGHTGBM:
        return None, None
    
    print("🚀 Entrenando LightGBM básico...")
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ LightGBM - Precisión básica: {accuracy:.4f}")
    return model, y_pred

def lightgbm_optimizado(X_train, X_test, y_train, y_test):
    """Optimización con RandomizedSearchCV"""
    if not HAS_LIGHTGBM:
        return None, None
    
    print("🔍 Optimizando LightGBM con RandomizedSearch...")
    param_dist = {
        'num_leaves': [31, 50],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [100, 150],
        'min_child_samples': [20, 50]
    }
    
    lgb_model = lgb.LGBMClassifier(random_state=42)
    
    random_search = RandomizedSearchCV(
        estimator=lgb_model,
        param_distributions=param_dist,
        n_iter=8,
        cv=3,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    
    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"📋 Mejores parámetros: {random_search.best_params_}")
    print(f"✅ LightGBM - Precisión optimizada: {accuracy:.4f}")
    
    return best_model, y_pred

# ===== 4. CATBOOST =====
def catboost_basico(X_train, X_test, y_train, y_test):
    """Implementación básica de CatBoost"""
    if not HAS_CATBOOST:
        return None, None
    
    print("🚀 Entrenando CatBoost básico...")
    # Identificar columnas categóricas por índice
    categorical_features = [X_train.columns.get_loc('categoria_1'), 
                          X_train.columns.get_loc('categoria_2')]
    
    model = CatBoostClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        cat_features=categorical_features,
        random_state=42,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ CatBoost - Precisión básica: {accuracy:.4f}")
    return model, y_pred

def catboost_optimizado(X_train, X_test, y_train, y_test):
    """Optimización de CatBoost"""
    if not HAS_CATBOOST:
        return None, None
    
    print("🔍 Optimizando CatBoost...")
    categorical_features = [X_train.columns.get_loc('categoria_1'),
                          X_train.columns.get_loc('categoria_2')]
    
    if HAS_SKOPT:
        # Usar Bayesian Optimization si está disponible
        search_spaces = {
            'depth': (4, 8),
            'learning_rate': (0.01, 0.2),
            'l2_leaf_reg': (1, 9),
            'iterations': (100, 200)
        }
        
        cb_model = CatBoostClassifier(
            cat_features=categorical_features,
            random_state=42,
            verbose=0
        )
        
        bayes_search = BayesSearchCV(
            estimator=cb_model,
            search_spaces=search_spaces,
            n_iter=8,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        bayes_search.fit(X_train, y_train)
        best_model = bayes_search.best_estimator_
        print("✅ Usando Bayesian Optimization")
        
    else:
        # Usar RandomizedSearch como alternativa
        param_dist = {
            'depth': [4, 6, 8],
            'learning_rate': [0.01, 0.1, 0.2],
            'l2_leaf_reg': [1, 3, 5],
            'iterations': [100, 150, 200]
        }
        
        cb_model = CatBoostClassifier(
            cat_features=categorical_features,
            random_state=42,
            verbose=0
        )
        
        random_search = RandomizedSearchCV(
            estimator=cb_model,
            param_distributions=param_dist,
            n_iter=8,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        random_search.fit(X_train, y_train)
        best_model = random_search.best_estimator_
        print("✅ Usando RandomizedSearch (scikit-optimize no disponible)")
    
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ CatBoost - Precisión optimizada: {accuracy:.4f}")
    
    return best_model, y_pred

# ===== EJECUCIÓN PRINCIPAL =====
def main():
    """Función principal que ejecuta todos los modelos"""
    modelos_opt = []
    nombres_modelos = []
    resultados = []
    
    # XGBoost
    if HAS_XGBOOST:
        print("\n" + "="*50)
        print("🎯 XGBOOST")
        print("="*50)
        model_xgb_basic, pred_xgb_basic = xgboost_basico(X_train, X_test, y_train, y_test)
        model_xgb_opt, pred_xgb_opt = xgboost_optimizado(X_train, X_test, y_train, y_test)
        
        if model_xgb_opt is not None:
            modelos_opt.append(model_xgb_opt)
            nombres_modelos.append('XGBoost')
            accuracy = accuracy_score(y_test, pred_xgb_opt)
            cv_score = cross_val_score(model_xgb_opt, X_train, y_train, cv=3, scoring='accuracy').mean()
            resultados.append({'Modelo': 'XGBoost', 'Accuracy': accuracy, 'CV Score': cv_score})
    
    # LightGBM
    if HAS_LIGHTGBM:
        print("\n" + "="*50)
        print("🎯 LIGHTGBM")
        print("="*50)
        model_lgb_basic, pred_lgb_basic = lightgbm_basico(X_train, X_test, y_train, y_test)
        model_lgb_opt, pred_lgb_opt = lightgbm_optimizado(X_train, X_test, y_train, y_test)
        
        if model_lgb_opt is not None:
            modelos_opt.append(model_lgb_opt)
            nombres_modelos.append('LightGBM')
            accuracy = accuracy_score(y_test, pred_lgb_opt)
            cv_score = cross_val_score(model_lgb_opt, X_train, y_train, cv=3, scoring='accuracy').mean()
            resultados.append({'Modelo': 'LightGBM', 'Accuracy': accuracy, 'CV Score': cv_score})
    
    # CatBoost
    if HAS_CATBOOST:
        print("\n" + "="*50)
        print("🎯 CATBOOST")
        print("="*50)
        model_cb_basic, pred_cb_basic = catboost_basico(X_train, X_test, y_train, y_test)
        model_cb_opt, pred_cb_opt = catboost_optimizado(X_train, X_test, y_train, y_test)
        
        if model_cb_opt is not None:
            modelos_opt.append(model_cb_opt)
            nombres_modelos.append('CatBoost')
            accuracy = accuracy_score(y_test, pred_cb_opt)
            cv_score = cross_val_score(model_cb_opt, X_train, y_train, cv=3, scoring='accuracy').mean()
            resultados.append({'Modelo': 'CatBoost', 'Accuracy': accuracy, 'CV Score': cv_score})
    
    # ===== EVALUACIÓN COMPARATIVA =====
    if resultados:
        print("\n" + "="*60)
        print("📊 COMPARACIÓN FINAL DE MODELOS")
        print("="*60)
        
        resultados_df = pd.DataFrame(resultados)
        print("\n" + resultados_df.to_string(index=False))
        
        # Encontrar el mejor modelo
        mejor_idx = resultados_df['Accuracy'].idxmax()
        mejor_modelo = resultados_df.loc[mejor_idx, 'Modelo']
        mejor_accuracy = resultados_df.loc[mejor_idx, 'Accuracy']
        
        print(f"\n🏆 MEJOR MODELO: {mejor_modelo} (Accuracy: {mejor_accuracy:.4f})")
        
        # ===== VISUALIZACIÓN SIMPLIFICADA =====
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Gráfico de accuracy
            ax1.bar(resultados_df['Modelo'], resultados_df['Accuracy'], color=['blue', 'orange', 'green'])
            ax1.set_title('Comparación de Accuracy', fontweight='bold')
            ax1.set_ylabel('Accuracy')
            ax1.grid(axis='y', alpha=0.3)
            
            # Añadir valores en las barras
            for i, v in enumerate(resultados_df['Accuracy']):
                ax1.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
            
            # Gráfico de CV Score
            ax2.bar(resultados_df['Modelo'], resultados_df['CV Score'], color=['blue', 'orange', 'green'])
            ax2.set_title('Validación Cruzada (3-fold)', fontweight='bold')
            ax2.set_ylabel('CV Score')
            ax2.grid(axis='y', alpha=0.3)
            
            # Añadir valores en las barras
            for i, v in enumerate(resultados_df['CV Score']):
                ax2.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"⚠️  Error en visualización: {e}")
            print("📋 Resultados:")
            print(resultados_df)
    
    else:
        print("\n❌ No se pudo ejecutar ningún modelo. Instala al menos uno de los algoritmos de boosting.")
        print("\n💡 Comandos de instalación:")
        print("pip install xgboost lightgbm catboost")

# ===== EJECUCIÓN =====
if __name__ == "__main__":
    main()