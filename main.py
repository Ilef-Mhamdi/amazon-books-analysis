import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

# Step 1-4: Load, Explore, Clean (same as tutorial)
df = pd.read_csv('bestsellers.csv')
df.drop_duplicates(inplace=True)
df.rename(columns={"Name": "Title", "Year": "Publication Year", "User Rating": "Rating"}, inplace=True)
df["Price"] = df["Price"].astype(float)

print("Dataset loaded and cleaned:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nShape:", df.shape)
print("\nColumns:", df.columns)
print("\nSummary stats:")
print(df.describe())

## VISUALIZATIONS
print("\nGenerating visualizations...")
plt.figure(figsize=(15, 12))

# 1. Top Authors Bar Chart
plt.subplot(3, 3, 1)
top_authors = df['Author'].value_counts().head(10)
sns.barplot(x=top_authors.values, y=top_authors.index)
plt.title('Top 10 Authors by Book Count')
plt.xlabel('Number of Books')

# 2. Rating vs Price Scatter
plt.subplot(3, 3, 2)
sns.scatterplot(data=df, x='Price', y='Rating', hue='Genre', alpha=0.7)
plt.title('Rating vs Price by Genre')

# 3. Reviews Distribution
plt.subplot(3, 3, 3)
plt.hist(df['Reviews'], bins=20, edgecolor='black', alpha=0.7)
plt.title('Distribution of Reviews')
plt.yscale('log')

# 4. Genre Comparison Boxplot
plt.subplot(3, 3, 4)
sns.boxplot(data=df, x='Genre', y='Rating')
plt.title('Rating Distribution by Genre')

# 5. Year vs Rating Heatmap
plt.subplot(3, 3, 5)
pivot = df.pivot_table(values='Rating', index='Genre', columns='Publication Year', aggfunc='mean')
sns.heatmap(pivot, annot=True, cmap='YlOrRd', fmt='.2f')
plt.title('Avg Rating by Year & Genre')

# 6. Price vs Reviews Correlation
plt.subplot(3, 3, 6)
sns.regplot(data=df, x='Reviews', y='Price', scatter_kws={'alpha':0.6})
plt.title('Price vs Reviews Correlation')

plt.tight_layout()
plt.savefig('book_analysis_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()

## COMPLEX FEATURE ENGINEERING
print("\n=== ADVANCED FEATURES ===")
# 1. Price per Review (efficiency metric)
df['Price_Per_Review'] = df['Price'] / (df['Reviews'] + 1)

# 2. Binned Ratings
df['Rating_Category'] = pd.cut(df['Rating'], bins=[0, 4.0, 4.5, 5.0], labels=['Low', 'Medium', 'High'])

# 3. Year groups
df['Decade'] = pd.cut(df['Publication Year'], bins=[2009, 2014, 2019], labels=['2009-2014', '2015-2019'])

print("New features created:")
print(df[['Price_Per_Review', 'Rating_Category', 'Decade']].head())

## ADVANCED STATISTICS
print("\n=== ADVANCED STATS ===")
genre_stats = df.groupby('Genre').agg({
    'Rating': ['mean', 'std', 'count'],
    'Price': ['mean', 'median'],
    'Reviews': 'sum'
}).round(2)
print("Genre Comparison Stats:")
print(genre_stats)

# Correlation matrix
corr_matrix = df[['Rating', 'Reviews', 'Price', 'Publication Year']].corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

# Basic analysis from original tutorial
print("\n=== ORIGINAL TUTORIAL ANALYSIS ===")
print("Top Authors:")
author_counts = df['Author'].value_counts()
print(author_counts.head(10))

print("\nAvg Rating by Genre:")
avg_rating_by_genre = df.groupby("Genre")["Rating"].mean()
print(avg_rating_by_genre)

## MACHINE LEARNING: K-Means Clustering
print("\n=== MACHINE LEARNING ===")
features = df[['Rating', 'Reviews', 'Price', 'Publication Year']]
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(features_scaled)

# Visualize clusters
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='Reviews', y='Rating', hue='Cluster', palette='Set1', alpha=0.7)
plt.title('Book Clusters: Rating vs Reviews')

plt.subplot(1, 2, 2)
genre_cluster = df.groupby(['Genre', 'Cluster']).size().unstack(fill_value=0)
genre_cluster.plot(kind='bar', stacked=True)
plt.title('Books per Cluster by Genre')
plt.xlabel('Genre')
plt.ylabel('Count')
plt.legend(title='Cluster')
plt.tight_layout()
plt.savefig('book_clusters.png', dpi=300, bbox_inches='tight')
plt.show()

print("Cluster Summary:")
print(df.groupby('Cluster')[['Rating', 'Reviews', 'Price']].mean().round(2))

## EXPORT ALL RESULTS
print("\n=== EXPORTING RESULTS ===")
# Original tutorial exports
author_counts.head(10).to_csv("top_authors.csv")
avg_rating_by_genre.to_csv("avg_rating_by_genre.csv")

# Enhanced exports
df.to_csv('enhanced_books_analysis.csv', index=False)
genre_stats.to_csv('genre_advanced_stats.csv')
corr_matrix.to_csv('correlation_matrix.csv')

print("✅ COMPLETE ANALYSIS FINISHED!")
print("Generated files:")
print("- book_analysis_visualizations.png")
print("- book_clusters.png") 
print("- top_authors.csv")
print("- avg_rating_by_genre.csv")
print("- enhanced_books_analysis.csv")
print("- genre_advanced_stats.csv")
print("- correlation_matrix.csv")
