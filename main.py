import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. Загрузка и масштабирование (обязательно для K-Means)
df = pd.read_csv('data (1).csv')
X = StandardScaler().fit_transform(df)

# 2. Подбор оптимального количества кластеров (k=2..10) по Silhouette Score
best_k, best_score = 2, -1
for k in range(2, 11):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    score = silhouette_score(X, labels)
    if score > best_score:
        best_k, best_score = k, score
print(f"✅ Оптимальное k={best_k} (Silhouette={best_score:.3f})")

# 3. Финальная кластеризация
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

# 4. Вывод метрик и распределения
print(f"📊 Итоговый Silhouette Score: {silhouette_score(X, df['cluster']):.3f}")
print("📦 Распределение по кластерам:")
print(df['cluster'].value_counts().sort_index())

# 5. Визуализация в 2D через PCA
X_pca = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(6, 4))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['cluster'], cmap='viridis', s=30, alpha=0.8, edgecolors='k')
plt.title(f'Кластеры (k={best_k})')
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 6. Сохранение результата
df.to_csv('result_clustered.csv', index=False)
print("💾 Готово! Файл result_clustered.csv сохранён.")