import os
import sys
import unittest
import pandas as pd
import numpy as np

# Ensure src/ is on Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_raw_data, ThyroidPreprocessor
from src.predict import engine
from src.database import save_prediction, get_history, get_monitoring_stats, clear_history

class TestThyroScanPipeline(unittest.TestCase):
    def setUp(self):
        # Create small synthetic test df mimicking the raw schema
        self.synthetic_patient = {
            'age': 45.0,
            'sex': 'F',
            'on_thyroxine': False,
            'query_on_thyroxine': False,
            'on_antithyroid_medication': False,
            'sick': False,
            'pregnant': False,
            'thyroid_surgery': False,
            'I131_treatment': False,
            'query_hypothyroid': True,
            'query_hyperthyroid': False,
            'lithium': False,
            'goitre': False,
            'tumor': False,
            'hypopituitary': False,
            'psych': False,
            'TSH': 12.5,
            'T3': 1.1,
            'TT4': 54.0,
            'T4U': 0.95,
            'FTI': 56.0,
            'referral_source': 'SVHC'
        }
        
    def test_preprocessing(self):
        # Create a small dataframe using engine.prepare_input to include measured flags
        df = engine.prepare_input(self.synthetic_patient)
        # Add target
        df['Class'] = 'primary_hypothyroid'
        
        # Test clean_raw_data
        df_clean = clean_raw_data(df)
        self.assertIn('binaryClass', df_clean.columns)
        self.assertEqual(df_clean['binaryClass'].iloc[0], 1)
        self.assertNotIn('Class', df_clean.columns)
        
        # Test ThyroidPreprocessor fitting & transformation
        preprocessor = ThyroidPreprocessor()
        X = df_clean.drop(columns=['binaryClass'])
        preprocessor.fit(X)
        X_proc = preprocessor.transform(X)
        
        # Check output is numeric array and has expected length
        self.assertIsInstance(X_proc, np.ndarray)
        self.assertEqual(X_proc.shape[0], 1)
        # Numerical + sex + binary flags + referral source one-hot classes
        self.assertGreater(X_proc.shape[1], 10)
        
    def test_inference_and_db_logging(self):
        # Clear history first
        clear_history()
        
        # Run inference
        results = engine.predict(self.synthetic_patient)
        self.assertIn('prediction', results)
        self.assertIn('probability', results)
        self.assertIn('risk_level', results)
        self.assertGreaterEqual(results['probability'], 0.0)
        self.assertLessEqual(results['probability'], 1.0)
        
        # Save to database
        save_prediction(self.synthetic_patient, results)
        
        # Verify saved in history
        history = get_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history['age'].iloc[0], 45.0)
        self.assertEqual(history['risk_level'].iloc[0], results['risk_level'])
        
        # Verify monitoring stats
        stats = get_monitoring_stats()
        self.assertEqual(stats['total_predictions'], 1)
        self.assertGreaterEqual(stats['tsh_stats']['avg'], 12.0)
        
if __name__ == '__main__':
    unittest.main()
