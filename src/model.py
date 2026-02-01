"""
Sentiment Classification Model
================================
Machine learning pipeline for hospitality review sentiment analysis.
Compares multiple models and provides the best classifier.

Author: Diego Farango Lopez
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


class SentimentClassifier:
    """
    Multi-model sentiment classifier for hospitality reviews.
    
    Trains and evaluates multiple models, selects the best one,
    and provides prediction capabilities.
    """
    
    def __init__(self, max_features=10000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.is_fitted = False
    
    def _get_models(self):
        """Define model candidates."""
        return {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, C=1.0, class_weight='balanced',
                solver='lbfgs', multi_class='multinomial'
            ),
            'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),
            'Linear SVM': LinearSVC(
                max_iter=2000, C=1.0, class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=50,
                class_weight='balanced', n_jobs=-1, random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                random_state=42
            ),
        }
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test, verbose=True):
        """
        Train all models and evaluate them.
        
        Parameters:
        -----------
        X_train, X_test : preprocessed text data
        y_train, y_test : sentiment labels
        verbose : print progress
        
        Returns:
        --------
        dict : Results for each model
        """
        if verbose:
            print("🔄 Vectorizing text with TF-IDF...")
        
        # Fit vectorizer on training data
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        if verbose:
            print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_):,}")
            print(f"   Feature matrix: {X_train_tfidf.shape}")
        
        models = self._get_models()
        best_f1 = 0
        
        for name, model in models.items():
            if verbose:
                print(f"\n📊 Training {name}...")
            
            # Train
            model.fit(X_train_tfidf, y_train)
            
            # Predict
            y_pred = model.predict(X_test_tfidf)
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            
            # Cross-validation on training set
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train_tfidf, y_train, 
                                         cv=cv, scoring='accuracy')
            
            self.models[name] = model
            self.results[name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'precision': precision,
                'recall': recall,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, output_dict=True),
                'y_pred': y_pred
            }
            
            if verbose:
                print(f"   Accuracy: {accuracy:.4f}")
                print(f"   F1 Score: {f1:.4f}")
                print(f"   CV Score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            
            # Track best model
            if f1 > best_f1:
                best_f1 = f1
                self.best_model = model
                self.best_model_name = name
        
        self.is_fitted = True
        
        if verbose:
            print(f"\n🏆 Best Model: {self.best_model_name}")
            print(f"   F1 Score: {best_f1:.4f}")
            print(f"   Accuracy: {self.results[self.best_model_name]['accuracy']:.4f}")
        
        return self.results
    
    def predict(self, texts):
        """
        Predict sentiment for new texts.
        
        Parameters:
        -----------
        texts : str or list of str
        
        Returns:
        --------
        predictions : array of sentiment labels
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet. Call train_and_evaluate first.")
        
        if isinstance(texts, str):
            texts = [texts]
        
        X_tfidf = self.vectorizer.transform(texts)
        predictions = self.best_model.predict(X_tfidf)
        
        return predictions
    
    def predict_with_confidence(self, texts):
        """
        Predict sentiment with confidence scores.
        Only works for models that support predict_proba.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        
        if isinstance(texts, str):
            texts = [texts]
        
        X_tfidf = self.vectorizer.transform(texts)
        predictions = self.best_model.predict(X_tfidf)
        
        # Try to get probabilities
        if hasattr(self.best_model, 'predict_proba'):
            probabilities = self.best_model.predict_proba(X_tfidf)
            confidence = np.max(probabilities, axis=1)
            return predictions, confidence, probabilities
        else:
            return predictions, None, None
    
    def get_feature_importance(self, top_n=20):
        """
        Get most important features (words/ngrams) for each sentiment class.
        Works for linear models.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet.")
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Use Logistic Regression for interpretability
        if 'Logistic Regression' in self.models:
            model = self.models['Logistic Regression']
            if hasattr(model, 'coef_'):
                importance = {}
                classes = model.classes_
                
                for i, cls in enumerate(classes):
                    coefs = model.coef_[i]
                    top_indices = np.argsort(coefs)[-top_n:][::-1]
                    bottom_indices = np.argsort(coefs)[:top_n]
                    
                    importance[cls] = {
                        'top_positive': [(feature_names[j], coefs[j]) for j in top_indices],
                        'top_negative': [(feature_names[j], coefs[j]) for j in bottom_indices],
                    }
                
                return importance
        
        return None
    
    def get_comparison_df(self):
        """Get a DataFrame comparing all model results."""
        if not self.results:
            return pd.DataFrame()
        
        rows = []
        for name, metrics in self.results.items():
            rows.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'F1 Score': metrics['f1_score'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'CV Mean': metrics['cv_mean'],
                'CV Std': metrics['cv_std'],
            })
        
        df = pd.DataFrame(rows)
        df = df.sort_values('F1 Score', ascending=False).reset_index(drop=True)
        df.index = df.index + 1  # 1-indexed ranking
        
        return df
    
    def save(self, path='models/'):
        """Save the best model and vectorizer."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(self.best_model, path / 'best_model.joblib')
        
        # Save vectorizer
        joblib.dump(self.vectorizer, path / 'vectorizer.joblib')
        
        # Save metadata
        metadata = {
            'best_model_name': self.best_model_name,
            'max_features': self.max_features,
            'ngram_range': list(self.ngram_range),
            'accuracy': self.results[self.best_model_name]['accuracy'],
            'f1_score': self.results[self.best_model_name]['f1_score'],
        }
        
        with open(path / 'model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save comparison results
        comparison = self.get_comparison_df()
        comparison.to_csv(path / 'model_comparison.csv', index=True)
        
        print(f"✅ Model saved to {path}/")
        print(f"   Best model: {self.best_model_name}")
        return path
    
    @classmethod
    def load(cls, path='models/'):
        """Load a saved model."""
        path = Path(path)
        
        instance = cls()
        instance.best_model = joblib.load(path / 'best_model.joblib')
        instance.vectorizer = joblib.load(path / 'vectorizer.joblib')
        
        with open(path / 'model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        instance.best_model_name = metadata['best_model_name']
        instance.is_fitted = True
        
        return instance


if __name__ == "__main__":
    print("🤖 Sentiment Classifier Module")
    print("Import and use SentimentClassifier class")
    print("See notebook for full training pipeline")
