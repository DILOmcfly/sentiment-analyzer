"""
Visualization Module for Hospitality Sentiment Analysis
=========================================================
Publication-quality visualizations for portfolio presentation.

Author: Diego Farango Lopez
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
import numpy as np
import pandas as pd
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STYLE CONFIGURATION — Professional, portfolio-ready
# ============================================================

# Color palette inspired by Swiss Alps
COLORS = {
    'positive': '#2ecc71',    # Fresh green
    'negative': '#e74c3c',    # Alert red
    'neutral': '#3498db',     # Calm blue
    'primary': '#2c3e50',     # Dark navy
    'secondary': '#7f8c8d',   # Gray
    'background': '#fafafa',  # Light bg
    'accent': '#f39c12',      # Warm gold
}

SENTIMENT_COLORS = [COLORS['negative'], COLORS['neutral'], COLORS['positive']]
SENTIMENT_ORDER = ['negative', 'neutral', 'positive']

# Set global style
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
})


def plot_sentiment_distribution(df, save_path=None):
    """
    Plot overall sentiment distribution with counts and percentages.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    sentiment_counts = df['sentiment'].value_counts().reindex(SENTIMENT_ORDER)
    colors = [COLORS[s] for s in SENTIMENT_ORDER]
    
    bars = axes[0].bar(SENTIMENT_ORDER, sentiment_counts.values, color=colors, 
                        edgecolor='white', linewidth=2, width=0.6)
    
    # Add value labels
    for bar, count in zip(bars, sentiment_counts.values):
        pct = count / len(df) * 100
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                     f'{count}\n({pct:.1f}%)', ha='center', va='bottom',
                     fontweight='bold', fontsize=11)
    
    axes[0].set_title('Sentiment Distribution', fontweight='bold', fontsize=14)
    axes[0].set_ylabel('Number of Reviews')
    axes[0].set_ylim(0, max(sentiment_counts.values) * 1.25)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    # Pie chart
    axes[1].pie(sentiment_counts.values, labels=[s.capitalize() for s in SENTIMENT_ORDER],
                colors=colors, autopct='%1.1f%%', startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 2},
                textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1].set_title('Sentiment Proportion', fontweight='bold', fontsize=14)
    
    fig.suptitle('Customer Review Sentiment Analysis — Hospitality Industry',
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_rating_distribution(df, save_path=None):
    """Plot rating distribution by sentiment."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Overall rating distribution
    rating_counts = df['rating'].value_counts().sort_index()
    color_map = {1: COLORS['negative'], 2: COLORS['negative'], 
                 3: COLORS['neutral'], 4: COLORS['positive'], 5: COLORS['positive']}
    bar_colors = [color_map[r] for r in rating_counts.index]
    
    axes[0].bar(rating_counts.index, rating_counts.values, color=bar_colors,
                edgecolor='white', linewidth=2, width=0.6)
    axes[0].set_title('Rating Distribution', fontweight='bold')
    axes[0].set_xlabel('Star Rating')
    axes[0].set_ylabel('Count')
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    # Rating by sentiment
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['sentiment'] == sentiment]
        rating_dist = subset['rating'].value_counts().sort_index()
        axes[1].plot(rating_dist.index, rating_dist.values, 'o-',
                     color=COLORS[sentiment], label=sentiment.capitalize(),
                     linewidth=2, markersize=8)
    
    axes[1].set_title('Rating Distribution by Sentiment', fontweight='bold')
    axes[1].set_xlabel('Star Rating')
    axes[1].set_ylabel('Count')
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].legend(frameon=True, fancybox=True, shadow=True)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_category_sentiment(df, save_path=None):
    """Plot sentiment distribution by category (hotel vs restaurant)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, cat in enumerate(['hotel', 'restaurant']):
        subset = df[df['category'] == cat]
        counts = subset['sentiment'].value_counts().reindex(SENTIMENT_ORDER)
        colors = [COLORS[s] for s in SENTIMENT_ORDER]
        
        bars = axes[idx].bar(SENTIMENT_ORDER, counts.values, color=colors,
                             edgecolor='white', linewidth=2, width=0.6)
        
        for bar, count in zip(bars, counts.values):
            pct = count / len(subset) * 100
            axes[idx].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                          f'{count}\n({pct:.1f}%)', ha='center', va='bottom',
                          fontweight='bold', fontsize=10)
        
        axes[idx].set_title(f'{cat.capitalize()} Reviews', fontweight='bold', fontsize=14)
        axes[idx].set_ylabel('Count')
        axes[idx].set_ylim(0, max(counts.values) * 1.3)
        axes[idx].spines['top'].set_visible(False)
        axes[idx].spines['right'].set_visible(False)
    
    fig.suptitle('Sentiment by Category: Hotels vs Restaurants',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_wordclouds(df, text_column='cleaned_text', save_path=None):
    """Generate word clouds for each sentiment class."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, sentiment in enumerate(SENTIMENT_ORDER):
        subset = df[df['sentiment'] == sentiment]
        text = ' '.join(subset[text_column].fillna('').values)
        
        if not text.strip():
            axes[idx].text(0.5, 0.5, 'No data', ha='center', va='center')
            axes[idx].set_title(f'{sentiment.capitalize()} Reviews')
            continue
        
        wc = WordCloud(
            width=800, height=400,
            background_color='white',
            colormap={
                'positive': 'Greens',
                'negative': 'Reds',
                'neutral': 'Blues'
            }[sentiment],
            max_words=100,
            max_font_size=80,
            random_state=42,
            contour_width=2,
            contour_color=COLORS[sentiment]
        ).generate(text)
        
        axes[idx].imshow(wc, interpolation='bilinear')
        axes[idx].set_title(f'{sentiment.capitalize()} Reviews',
                           fontweight='bold', fontsize=14,
                           color=COLORS[sentiment])
        axes[idx].axis('off')
    
    fig.suptitle('Most Common Words by Sentiment',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_review_length_distribution(df, save_path=None):
    """Plot review length distribution by sentiment."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['sentiment'] == sentiment]
        axes[0].hist(subset['review_length'], bins=30, alpha=0.5,
                     color=COLORS[sentiment], label=sentiment.capitalize(),
                     edgecolor='white')
    
    axes[0].set_title('Review Length Distribution', fontweight='bold')
    axes[0].set_xlabel('Review Length (characters)')
    axes[0].set_ylabel('Frequency')
    axes[0].legend(frameon=True, fancybox=True)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    
    # Box plot
    data_for_box = [df[df['sentiment'] == s]['review_length'].values for s in SENTIMENT_ORDER]
    bp = axes[1].boxplot(data_for_box, labels=[s.capitalize() for s in SENTIMENT_ORDER],
                         patch_artist=True, notch=True)
    
    for patch, color in zip(bp['boxes'], [COLORS[s] for s in SENTIMENT_ORDER]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    axes[1].set_title('Review Length by Sentiment', fontweight='bold')
    axes[1].set_ylabel('Review Length (characters)')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_seasonal_trends(df, save_path=None):
    """Plot sentiment trends by season."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    season_order = ['winter', 'spring', 'summer', 'autumn']
    
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['sentiment'] == sentiment]
        seasonal_counts = subset['season'].value_counts().reindex(season_order, fill_value=0)
        total_per_season = df['season'].value_counts().reindex(season_order, fill_value=1)
        seasonal_pct = (seasonal_counts / total_per_season * 100)
        
        ax.plot(season_order, seasonal_pct.values, 'o-',
                color=COLORS[sentiment], label=sentiment.capitalize(),
                linewidth=2.5, markersize=10)
    
    ax.set_title('Sentiment Trends by Season', fontweight='bold', fontsize=14)
    ax.set_xlabel('Season')
    ax.set_ylabel('Percentage of Reviews (%)')
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add season emojis
    season_labels = ['❄️ Winter', '🌸 Spring', '☀️ Summer', '🍂 Autumn']
    ax.set_xticklabels(season_labels, fontsize=11)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_top_businesses(df, n=10, save_path=None):
    """Plot top businesses by rating and review volume."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Top rated businesses
    business_stats = df.groupby('business_name').agg(
        avg_rating=('rating', 'mean'),
        review_count=('rating', 'count'),
        positive_pct=('sentiment', lambda x: (x == 'positive').mean() * 100)
    ).sort_values('avg_rating', ascending=False)
    
    # Filter businesses with at least 10 reviews
    business_stats = business_stats[business_stats['review_count'] >= 10].head(n)
    
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(business_stats)))
    
    axes[0].barh(range(len(business_stats)), business_stats['avg_rating'].values,
                 color=colors, edgecolor='white', linewidth=1)
    axes[0].set_yticks(range(len(business_stats)))
    axes[0].set_yticklabels(business_stats.index, fontsize=10)
    axes[0].set_xlabel('Average Rating')
    axes[0].set_title(f'Top {n} Businesses by Rating', fontweight='bold')
    axes[0].set_xlim(0, 5.5)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    axes[0].invert_yaxis()
    
    # Add rating labels
    for i, (_, row) in enumerate(business_stats.iterrows()):
        axes[0].text(row['avg_rating'] + 0.05, i,
                    f'{row["avg_rating"]:.1f} ★ ({int(row["review_count"])} reviews)',
                    va='center', fontsize=9)
    
    # Most reviewed businesses
    most_reviewed = df['business_name'].value_counts().head(n)
    
    axes[1].barh(range(len(most_reviewed)), most_reviewed.values,
                 color=COLORS['primary'], alpha=0.7, edgecolor='white')
    axes[1].set_yticks(range(len(most_reviewed)))
    axes[1].set_yticklabels(most_reviewed.index, fontsize=10)
    axes[1].set_xlabel('Number of Reviews')
    axes[1].set_title(f'Top {n} Most Reviewed Businesses', fontweight='bold')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_confusion_matrix(y_true, y_pred, labels=None, save_path=None):
    """Plot a styled confusion matrix."""
    if labels is None:
        labels = SENTIMENT_ORDER
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[l.capitalize() for l in labels],
                yticklabels=[l.capitalize() for l in labels],
                ax=ax, linewidths=2, linecolor='white',
                annot_kws={'size': 14, 'fontweight': 'bold'})
    
    ax.set_title('Confusion Matrix — Best Model', fontweight='bold', fontsize=14)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_model_comparison(results_df, save_path=None):
    """Plot model comparison chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'F1 Score', 'Precision', 'Recall']
    x = np.arange(len(results_df))
    width = 0.18
    
    colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
    
    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i * width, results_df[metric].values, width,
                      label=metric, color=colors[i], edgecolor='white',
                      linewidth=1, alpha=0.85)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df['Model'].values, rotation=15, ha='right')
    ax.legend(frameon=True, fancybox=True, shadow=True, loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.85, color='red', linestyle='--', alpha=0.5, label='85% target')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig


def plot_nationality_sentiment(df, top_n=10, save_path=None):
    """Plot sentiment distribution by reviewer nationality."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    top_nations = df['nationality'].value_counts().head(top_n).index
    subset = df[df['nationality'].isin(top_nations)]
    
    pivot = pd.crosstab(subset['nationality'], subset['sentiment'], normalize='index')
    pivot = pivot.reindex(columns=SENTIMENT_ORDER, fill_value=0)
    pivot = pivot.loc[top_nations]
    
    pivot.plot(kind='barh', stacked=True, ax=ax,
               color=[COLORS[s] for s in SENTIMENT_ORDER],
               edgecolor='white', linewidth=1)
    
    ax.set_title('Sentiment by Reviewer Nationality', fontweight='bold', fontsize=14)
    ax.set_xlabel('Proportion')
    ax.set_ylabel('')
    ax.legend([s.capitalize() for s in SENTIMENT_ORDER],
              frameon=True, fancybox=True, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return fig
